from __future__ import annotations

import triton
import triton.language as tl

from .frame_background import _cmin, _deviance


@triton.jit
def fit_dev(
    X,
    S,
    READ,
    BINS,
    VALID,
    PROF,
    DMAP,
    P,
    NB,
    BLOCKS,
    F0,
    G,
    K,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    f = F0 + pid // BLOCKS
    offs = (pid % BLOCKS) * BLOCK + tl.arange(0, BLOCK)
    inside = offs < P
    x = tl.load(X + f * P + offs, mask=inside, other=0.0)
    s = tl.load(S + offs, mask=inside, other=0.0)
    read = tl.load(READ + offs, mask=inside, other=0.0)
    vf = tl.load(VALID + offs, mask=inside, other=0).to(tl.float32)
    b = tl.load(BINS + offs, mask=inside, other=-1)
    ok = inside & (b >= 0) & (b < NB)
    mean = s * tl.load(PROF + f * NB + b, mask=ok, other=0.0)
    d = _deviance(x, mean, read, G, False)
    tl.store(DMAP + f * P + offs, d * vf, mask=inside)


@triton.jit
def fit_sums(
    X,
    S,
    READ,
    BINS,
    VALID,
    MASK,
    PROF,
    BRAGG,
    SUMS,
    LONE,
    CLIP,
    Z,
    OK,  # SUMS (7, P), LONE (P,): float32
    B,
    P,
    NB,
    G,
    K,
    HOT_K,
    CLIP_K,
    RHO_CLIP,
    LAST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    inside = offs < P
    s = tl.load(S + offs, mask=inside, other=0.0)
    read = tl.load(READ + offs, mask=inside, other=0.0)
    vf = tl.load(VALID + offs, mask=inside, other=0).to(tl.float32)
    b = tl.load(BINS + offs, mask=inside, other=-1)
    ok = inside & (b >= 0) & (b < NB)
    zero = tl.zeros((BLOCK,), dtype=tl.float32)
    a_num, a_den, a_w, a_ee, a_mu, a_x, a_xx, lone = (
        zero,
        zero,
        zero,
        zero,
        zero,
        zero,
        zero,
        zero,
    )
    if LAST:
        m = tl.load(MASK + offs, mask=inside, other=0).to(tl.float32)
    for f in range(0, B):
        at = f * P + offs
        x = tl.load(X + at, mask=inside, other=0.0)
        rb = tl.load(PROF + f * NB + b, mask=ok, other=0.0)
        mean = s * rb
        var = _cmin(read + G * _cmin(mean, 0.0), 1e-12)
        d = _deviance(x, mean, read, G, False)
        wgt = vf * tl.where(d > K, tl.div_rn(K, _cmin(d, 1e-12)), 1.0)
        e = x - mean
        if LAST:
            clear = tl.load(BRAGG + at, mask=inside, other=1) == 0
            lone += tl.where(((d * vf) > HOT_K) & clear, 1.0, 0.0)
            wgt = wgt * clear.to(tl.float32)
        a_num += tl.div_rn(wgt * rb * e, var)
        a_den += tl.div_rn(wgt * rb * rb, var)
        a_w += wgt
        a_ee += wgt * e * e
        a_mu += wgt * mean
        a_x += wgt * x
        a_xx += wgt * x * x
        if LAST:
            sd = tl.sqrt_rn(var)
            lim = CLIP_K * sd
            c = tl.where(e > lim, lim, e)  # torch.minimum: NaN in either gives NaN
            c = tl.where(lim != lim, lim, c)
            tl.store(CLIP + at, c * m, mask=inside)
            heavy = wgt >= 1.0
            z = tl.div_rn(e, sd)
            z = tl.where(z < -RHO_CLIP, -RHO_CLIP, z)  # torch.clamp: NaN passes
            z = tl.where(z > RHO_CLIP, RHO_CLIP, z)
            tl.store(Z + at, z * heavy.to(tl.float32), mask=inside)
            tl.store(OK + at, heavy.to(tl.int8), mask=inside)
    tl.store(SUMS + offs, a_num, mask=inside)
    tl.store(SUMS + P + offs, a_den, mask=inside)
    tl.store(SUMS + 2 * P + offs, a_w, mask=inside)
    tl.store(SUMS + 3 * P + offs, a_ee, mask=inside)
    tl.store(SUMS + 4 * P + offs, a_mu, mask=inside)
    tl.store(SUMS + 5 * P + offs, a_x, mask=inside)
    tl.store(SUMS + 6 * P + offs, a_xx, mask=inside)
    if LAST:
        tl.store(LONE + offs, lone, mask=inside)


_BLOCK = 1024
_MAX_PROGRAMS = 2**31 - 1


def run_fit_pass(
    x,
    s,
    read,
    cap,
    fitmask,
    bins,
    n_bins: int,
    gain: float,
    valid_mask,
    panel_map,
    last: bool,
    ring_steps: int,
    huber_k: float,
    hot_k: float,
    bragg_k: float,
    bragg_neighbour_k: float,
    clip_k: float,
    rho_clip: float,
    local_inner: int,
    local_outer: int,
    bragg_mask_fn,
    local_of_fn,
    correlations_fn,
):
    # radial_frame._run_fit_pass on CUDA; per-pixel terms in the reference's order
    import torch

    from . import frame_background as fk

    dtype, dev = x.dtype, x.device
    B, P = x.shape
    H, W = valid_mask.shape
    NB, G = int(n_bins), float(gain)
    empty = x.new_zeros(0)
    profile = torch.zeros((B, NB), dtype=dtype, device=dev)
    if B == 0 or P == 0:
        z = x.new_zeros
        return (
            profile,
            z((7, P)),
            z((P,)) if last else empty,
            z((3, P)) if last else empty,
            z((4, 4)) if last else empty,
        )
    sums = torch.empty((7, P), dtype=dtype, device=dev)
    lone = torch.empty((P,), dtype=dtype, device=dev) if last else empty
    cdiv = triton.cdiv
    # no FMA fusion, IEEE div and sqrt: only the order of the sums differs from torch
    opts = dict(num_warps=4, enable_fp_fusion=False)
    with torch.cuda.device(dev):
        x = x.contiguous()
        s, read, cap = (t.to(dtype).contiguous() for t in (s, read, cap))
        bins = bins.to(torch.int64).contiguous()
        valid8 = fitmask.contiguous().view(torch.uint8)
        mask8 = valid_mask.reshape(-1).contiguous().view(torch.uint8)
        blocks = cdiv(P, _BLOCK)
        per = max(1, _MAX_PROGRAMS // max(blocks, 1))

        for mode in [0] + [1] * ring_steps:
            ring = torch.zeros((B, 2, NB), dtype=dtype, device=dev)
            if NB:
                for f0 in range(0, B, per):
                    n = min(per, B - f0)
                    fk.ring_sums[(n * blocks,)](
                        x,
                        s,
                        read,
                        cap,
                        bins,
                        valid8,
                        profile,
                        ring,
                        P,
                        NB,
                        blocks,
                        f0,
                        G,
                        0.0,
                        huber_k,
                        0.0,
                        MODE=mode,
                        F64=False,
                        AGG=True,
                        BLOCK=_BLOCK,
                        **opts,
                    )
                fk.ring_update[(cdiv(B * NB, _BLOCK),)](
                    ring,
                    profile,
                    NB,
                    B * NB,
                    MODE=mode,
                    F64=False,
                    BLOCK=_BLOCK,
                    **opts,
                )

        consts = (B, P, NB, G, huber_k, hot_k, clip_k, rho_clip)
        if not last:
            fit_sums[(blocks,)](
                x,
                s,
                read,
                bins,
                valid8,
                mask8,
                profile,
                mask8,
                sums,
                sums,
                x,
                x,
                x,
                *consts,
                LAST=False,
                BLOCK=_BLOCK,
                **opts,
            )
            return profile, sums, empty, empty, empty

        d3 = torch.empty_like(x)
        for f0 in range(0, B, per):
            n = min(per, B - f0)
            fit_dev[(n * blocks,)](
                x,
                s,
                read,
                bins,
                valid8,
                profile,
                d3,
                P,
                NB,
                blocks,
                f0,
                G,
                huber_k,
                BLOCK=_BLOCK,
                **opts,
            )
        bragg = bragg_mask_fn(
            d3.view(B, H, W), valid_mask.to(dtype), bragg_k, bragg_neighbour_k
        )
        del d3
        clipped, z = torch.empty_like(x), torch.empty_like(x)
        ok = torch.empty((B, P), dtype=torch.int8, device=dev)
        fit_sums[(blocks,)](
            x,
            s,
            read,
            bins,
            valid8,
            mask8,
            profile,
            bragg.contiguous().view(torch.uint8),
            sums,
            lone,
            clipped,
            z,
            ok,
            *consts,
            LAST=True,
            BLOCK=_BLOCK,
            **opts,
        )
        ell, ell_var = local_of_fn(
            clipped.view(B, H, W), valid_mask.to(dtype), local_inner, local_outer
        )
        local = torch.stack(
            [
                ell.flatten(1).sum(0),
                (ell * ell).flatten(1).sum(0),
                ell_var.flatten(1).sum(0),
            ]
        )
        rho = correlations_fn(z.view(B, H, W), ok.view(B, H, W).bool(), panel_map)
    return profile, sums, lone, local, rho
