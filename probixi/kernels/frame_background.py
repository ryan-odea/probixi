from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _cmin(v, lo):
    # torch.clamp_min: NaN passes
    return tl.where(v < lo, lo, v)


@triton.jit
def _div(a, b, F64: tl.constexpr):
    if F64:
        return a / b
    else:
        return tl.div_rn(a, b)


@triton.jit
def _sqrt(v, F64: tl.constexpr):
    if F64:
        return tl.sqrt(v)
    else:
        return tl.sqrt_rn(v)


@triton.jit
def _scalar(hi, lo, F64: tl.constexpr):
    if F64:
        return hi.to(tl.float64) + lo.to(tl.float64)
    else:
        return hi


@triton.jit
def _deviance(x, mean, read, G, F64: tl.constexpr):
    # radial_frame.deviance_z, operation by operation
    off = _div(read, G, F64)
    lam = _cmin(_div(mean + off, G, F64), 1e-6)
    n = _cmin(_div(x + off, G, F64), 0.0)
    t = tl.where(n > 0, n * tl.log(_div(n, lam, F64)), 0.0) - (n - lam)
    sgn = tl.where(n - lam > 0, 1.0, tl.where(n - lam < 0, -1.0, 0.0))
    return sgn * _sqrt(2.0 * _cmin(t, 0.0), F64)


@triton.jit
def _seg(u1, v1, f1, u2, v2, f2):
    # segmented sum: a set flag starts a new run
    start = f2 != 0
    return tl.where(start, u2, u1 + u2), tl.where(start, v2, v1 + v2), f1 | f2


@triton.jit
def ring_sums(
    X,
    S,
    READ,
    CAP,
    BINS,
    VALID,
    PROF,
    OUT,
    P,
    NB,
    BLOCKS,
    F0,
    G_HI,
    G_LO,
    K_HI,
    K_LO,
    MODE: tl.constexpr,
    F64: tl.constexpr,
    AGG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    f = F0 + pid // BLOCKS
    lane = tl.arange(0, BLOCK)
    offs = (pid % BLOCKS) * BLOCK + lane
    inside = offs < P
    x = tl.load(X + f * P + offs, mask=inside, other=0.0)
    s = tl.load(S + offs, mask=inside, other=0.0)
    vf = tl.load(VALID + offs, mask=inside, other=0).to(x.dtype)
    b = tl.load(BINS + offs, mask=inside, other=-1)
    ok = inside & (b >= 0) & (b < NB)
    if MODE == 0:
        cap = tl.load(CAP + offs, mask=inside, other=0.0)
        keep = vf * (x < cap).to(x.dtype)
        u = x * keep
        v = s * keep
    else:
        G = _scalar(G_HI, G_LO, F64)
        K = _scalar(K_HI, K_LO, F64)
        read = tl.load(READ + offs, mask=inside, other=0.0)
        pb = tl.load(PROF + f * NB + b, mask=ok, other=0.0)
        mean = s * pb
        var = _cmin(read + G * _cmin(mean, 0.0), 1e-12)
        d = _deviance(x, mean, read, G, F64)
        wgt = vf * tl.where(d > K, _div(K, _cmin(d, 1e-12), F64), 1.0)
        ws = wgt * s
        u = _div(ws * (x - mean), var, F64)
        v = _div(ws * s, var, F64)
    at = OUT + f * 2 * NB + b
    if AGG:
        # one atomic per run of equal ring ids in the block
        first = lane == 0
        prev = tl.load(BINS + offs - 1, mask=inside & (lane > 0), other=-2)
        start = first | (b != prev) | (offs >= P)
        last = (lane == BLOCK - 1) | (offs + 1 >= P)
        nxt = tl.load(BINS + offs + 1, mask=inside & ~last, other=-2)
        end = last | (b != nxt)
        cu, cv, _ = tl.associative_scan((u, v, start.to(tl.int32)), 0, _seg)
        tl.atomic_add(at, cu, mask=ok & end)
        tl.atomic_add(at + NB, cv, mask=ok & end)
    else:
        tl.atomic_add(at, u, mask=ok)
        tl.atomic_add(at + NB, v, mask=ok)


@triton.jit
def ring_update(
    SUMS,
    PROF,
    NB,
    TOTAL,
    MODE: tl.constexpr,
    F64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = i < TOTAL
    f = i // NB
    j = i % NB
    a = tl.load(SUMS + f * 2 * NB + j, mask=m, other=0.0)
    c = tl.load(SUMS + f * 2 * NB + NB + j, mask=m, other=1.0)
    if MODE == 0:
        prof = _div(a, _cmin(c, 1e-12), F64)
    else:
        prof = tl.load(PROF + i, mask=m, other=0.0) + tl.where(
            c > 0, _div(a, _cmin(c, 1e-30), F64), 0.0
        )
    tl.store(PROF + i, prof, mask=m)


@triton.jit
def ring_final(
    PROF,
    RINFO,
    GOOD,
    REF,
    PROFILE,
    LEVEL,
    NB,
    F64: tl.constexpr,
    RB: tl.constexpr,
):
    f = tl.program_id(0).to(tl.int64)
    num = tl.zeros((RB,), dtype=PROF.dtype.element_ty)
    den = tl.zeros((RB,), dtype=PROF.dtype.element_ty)
    for c in range(0, NB, RB):
        j = c + tl.arange(0, RB)
        m = j < NB
        pr = tl.load(PROF + f * NB + j, mask=m, other=0.0)
        info = tl.load(RINFO + j, mask=m, other=0.0) * tl.load(
            GOOD + j, mask=m, other=0
        ).to(pr.dtype)
        ref = tl.load(REF + j, mask=m, other=0.0)
        num += pr * info
        den += ref * info
    level = _div(tl.sum(num, 0), _cmin(tl.sum(den, 0), 1e-30), F64)
    for c in range(0, NB, RB):
        j = c + tl.arange(0, RB)
        m = j < NB
        pr = tl.load(PROF + f * NB + j, mask=m, other=0.0)
        good = tl.load(GOOD + j, mask=m, other=0) != 0
        ref = tl.load(REF + j, mask=m, other=0.0)
        tl.store(PROFILE + f * NB + j, tl.where(good, pr, ref * level), mask=m)
    tl.store(LEVEL + f, level)


@triton.jit
def pixels(
    X,
    S,
    READ,
    BINS,
    VALID,
    PROFILE,
    MEAN,
    VAR,
    CLIP,
    PART,
    P,
    NB,
    BLOCKS,
    F0,
    G_HI,
    G_LO,
    C_HI,
    C_LO,
    F64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    fl = pid // BLOCKS
    f = F0 + fl
    blk = pid % BLOCKS
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    inside = offs < P
    G = _scalar(G_HI, G_LO, F64)
    CK = _scalar(C_HI, C_LO, F64)
    x = tl.load(X + f * P + offs, mask=inside, other=0.0)
    s = tl.load(S + offs, mask=inside, other=0.0)
    read = tl.load(READ + offs, mask=inside, other=0.0)
    vf = tl.load(VALID + offs, mask=inside, other=0).to(x.dtype)
    b = tl.load(BINS + offs, mask=inside, other=-1)
    ok = inside & (b >= 0) & (b < NB)
    prior = s * tl.load(PROFILE + f * NB + b, mask=ok, other=0.0)
    var = _cmin(read + G * _cmin(prior, 0.0), 1e-12)
    tl.store(MEAN + f * P + offs, prior, mask=inside)
    tl.store(VAR + f * P + offs, var, mask=inside)
    e = x - prior
    lim = CK * _sqrt(var, F64)
    c = tl.where(e > lim, lim, e)  # torch.minimum: NaN in either gives NaN
    c = tl.where(lim != lim, lim, c)
    tl.store(CLIP + fl * P + offs, c * vf, mask=inside)
    tl.store(PART + f * BLOCKS + blk, tl.sum(tl.where(inside, prior * vf, 0.0), 0))


@triton.jit
def vertical(
    SRC,
    VO,
    VI,
    H,
    W,
    TILES_W,
    TILES,
    RO,
    RI,
    R,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    base = (pid // TILES) * H * W
    t = pid % TILES
    rows = (t // TILES_W) * BH + tl.arange(0, BH)[:, None]
    cols = (t % TILES_W) * BW + tl.arange(0, BW)[None, :]
    inside = (rows < H) & (cols < W)
    so = tl.zeros((BH, BW), dtype=VO.dtype.element_ty)
    si = tl.zeros((BH, BW), dtype=VO.dtype.element_ty)
    for d in range(-R, R + 1):
        rr = rows + d
        v = tl.load(
            SRC + base + rr * W + cols, mask=inside & (rr >= 0) & (rr < H), other=0.0
        )
        so += tl.where((d >= -RO) & (d <= RO), v, 0.0)
        si += tl.where((d >= -RI) & (d <= RI), v, 0.0)
    at = base + rows * W + cols
    tl.store(VO + at, so, mask=inside)
    tl.store(VI + at, si, mask=inside)


@triton.jit
def horizontal(
    VO,
    VI,
    COUNT,
    MEAN,
    WEIGHT,
    H,
    W,
    TILES_W,
    TILES,
    F0,
    RO,
    RI,
    R,
    TO_COUNT: tl.constexpr,
    F64: tl.constexpr,
    BH: tl.constexpr,
    BW: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    fl = pid // TILES
    base = fl * H * W
    t = pid % TILES
    rows = (t // TILES_W) * BH + tl.arange(0, BH)[:, None]
    cols = (t % TILES_W) * BW + tl.arange(0, BW)[None, :]
    inside = (rows < H) & (cols < W)
    so = tl.zeros((BH, BW), dtype=VO.dtype.element_ty)
    si = tl.zeros((BH, BW), dtype=VO.dtype.element_ty)
    for d in range(-R, R + 1):
        cc = cols + d
        ok = inside & (cc >= 0) & (cc < W)
        at = base + rows * W + cc
        so += tl.load(VO + at, mask=ok & (d >= -RO) & (d <= RO), other=0.0)
        si += tl.load(VI + at, mask=ok & (d >= -RI) & (d <= RI), other=0.0)
    pix = rows * W + cols
    n = so - si
    if TO_COUNT:
        tl.store(COUNT + pix, tl.where(n < 1.0, 1.0, n), mask=inside)  # clamp_min(1)
    else:
        ell = _div(n, tl.load(COUNT + pix, mask=inside, other=1.0), F64)
        at = (F0 + fl) * H * W + pix
        prior = tl.load(MEAN + at, mask=inside, other=0.0)
        wgt = tl.load(WEIGHT + pix, mask=inside, other=0.0)
        tl.store(MEAN + at, prior + wgt * ell, mask=inside)


@triton.jit
def finish(
    PART,
    LEVEL,
    SIGMA,
    BLOCKS,
    G_HI,
    G_LO,
    HAS_GAIN: tl.constexpr,
    F64: tl.constexpr,
    RB: tl.constexpr,
):
    f = tl.program_id(0).to(tl.int64)
    acc = tl.zeros((RB,), dtype=LEVEL.dtype.element_ty)
    for c in range(0, BLOCKS, RB):
        j = c + tl.arange(0, RB)
        acc += tl.load(PART + f * BLOCKS + j, mask=j < BLOCKS, other=0.0)
    if HAS_GAIN:
        level = tl.load(LEVEL + f)
        photons = _div(tl.sum(acc, 0), _scalar(G_HI, G_LO, F64), F64)
        sigma = tl.where(
            photons > 0, _div(level, _sqrt(_cmin(photons, 1e-30), F64), F64), 0.0
        )
    else:
        sigma = tl.full([], 0.0, LEVEL.dtype.element_ty)  # no photons without a gain
    tl.store(SIGMA + f, sigma)


_BLOCK, _RB = 1024, 1024
_BH, _BW = 4, 128
_MAX_PROGRAMS = 2**31 - 1
_WORK = 2**25


def _pair(value: float) -> tuple[float, float]:
    import numpy as np

    hi = float(np.float32(value))
    return hi, float(np.float32(value - hi))


def _frames_per_launch(per_frame: int, limit: int) -> int:
    return max(1, limit // max(per_frame, 1))


def run_frame_background(
    x,
    s,
    read,
    gain: float,
    bins,
    n_bins: int,
    cap,
    good,
    ring_info,
    weight,
    reference_profile,
    valid_mask,
    frame_steps: int,
    huber_k: float,
    clip_k: float,
    local_inner: int,
    local_outer: int,
):
    # radial_frame._run_frame_background on CUDA; per-pixel terms in the reference's order
    import torch

    dtype, dev = x.dtype, x.device
    B, P = x.shape
    H, W = valid_mask.shape
    NB = int(n_bins)
    G = float(gain)
    mean = torch.empty((B, P), dtype=dtype, device=dev)
    var = torch.empty((B, P), dtype=dtype, device=dev)
    profile = torch.empty((B, NB), dtype=dtype, device=dev)
    level = torch.empty((B,), dtype=dtype, device=dev)
    sigma = torch.empty((B,), dtype=dtype, device=dev)
    if B == 0:
        return mean, var, profile, level, sigma

    cdiv = triton.cdiv
    f64 = dtype == torch.float64
    # no FMA fusion, IEEE div and sqrt: only the order of the sums differs from torch
    opts = dict(num_warps=4, enable_fp_fusion=False)
    g_hi, g_lo = _pair(G)
    k_hi, k_lo = _pair(huber_k)
    c_hi, c_lo = _pair(clip_k)
    ro, ri = int(local_outer), int(local_inner)
    R = max(ro, ri)
    with torch.cuda.device(dev):
        x = x.contiguous()
        s, read, cap, weight = (
            t.to(dtype).contiguous() for t in (s, read, cap, weight)
        )
        bins = bins.to(torch.int64).contiguous()
        valid = valid_mask.reshape(-1).contiguous().view(torch.uint8)
        good8 = good.to(torch.bool).contiguous().view(torch.uint8)
        rinfo = ring_info.to(dtype).contiguous()
        ref = reference_profile.to(dtype).contiguous()

        blocks = cdiv(P, _BLOCK)
        prof = torch.empty((B, NB), dtype=dtype, device=dev)
        for mode in [0] + [1] * frame_steps:
            sums = torch.zeros((B, 2, NB), dtype=dtype, device=dev)
            if blocks and NB:
                per = _frames_per_launch(blocks, _MAX_PROGRAMS)
                for f0 in range(0, B, per):
                    n = min(per, B - f0)
                    ring_sums[(n * blocks,)](
                        x,
                        s,
                        read,
                        cap,
                        bins,
                        valid,
                        prof,
                        sums,
                        P,
                        NB,
                        blocks,
                        f0,
                        g_hi,
                        g_lo,
                        k_hi,
                        k_lo,
                        MODE=mode,
                        F64=f64,
                        AGG=True,
                        BLOCK=_BLOCK,
                        **opts,
                    )
            total = B * NB
            if total:
                ring_update[(cdiv(total, _BLOCK),)](
                    sums, prof, NB, total, MODE=mode, F64=f64, BLOCK=_BLOCK, **opts
                )

        ring_final[(B,)](
            prof, rinfo, good8, ref, profile, level, NB, F64=f64, RB=_RB, **opts
        )

        part = torch.zeros((B, max(blocks, 1)), dtype=dtype, device=dev)
        if P:
            tiles_w = cdiv(W, _BW)
            tiles = cdiv(H, _BH) * tiles_w
            m = valid_mask.to(dtype).contiguous()
            vo = torch.empty((1, H, W), dtype=dtype, device=dev)
            vi = torch.empty_like(vo)
            count = torch.empty((H, W), dtype=dtype, device=dev)
            box = dict(BH=_BH, BW=_BW, **opts)
            vertical[(tiles,)](m, vo, vi, H, W, tiles_w, tiles, ro, ri, R, **box)
            horizontal[(tiles,)](
                vo,
                vi,
                count,
                count,
                count,
                H,
                W,
                tiles_w,
                tiles,
                0,
                ro,
                ri,
                R,
                TO_COUNT=True,
                F64=f64,
                **box,
            )
            per = min(
                _frames_per_launch(P, _WORK),
                _frames_per_launch(blocks, _MAX_PROGRAMS),
                _frames_per_launch(tiles, _MAX_PROGRAMS),
            )
            n0 = min(per, B)
            clip = torch.empty((n0, P), dtype=dtype, device=dev)
            vo = torch.empty((n0, P), dtype=dtype, device=dev)
            vi = torch.empty_like(vo)
            for f0 in range(0, B, per):
                n = min(per, B - f0)
                pixels[(n * blocks,)](
                    x,
                    s,
                    read,
                    bins,
                    valid,
                    profile,
                    mean,
                    var,
                    clip,
                    part,
                    P,
                    NB,
                    blocks,
                    f0,
                    g_hi,
                    g_lo,
                    c_hi,
                    c_lo,
                    F64=f64,
                    BLOCK=_BLOCK,
                    **opts,
                )
                vertical[(n * tiles,)](
                    clip, vo, vi, H, W, tiles_w, tiles, ro, ri, R, **box
                )
                horizontal[(n * tiles,)](
                    vo,
                    vi,
                    count,
                    mean,
                    weight,
                    H,
                    W,
                    tiles_w,
                    tiles,
                    f0,
                    ro,
                    ri,
                    R,
                    TO_COUNT=False,
                    F64=f64,
                    **box,
                )

        finish[(B,)](
            part,
            level,
            sigma,
            part.shape[1],
            g_hi,
            g_lo,
            HAS_GAIN=G > 0,
            F64=f64,
            RB=_RB,
            **opts,
        )
    return mean, var, profile, level, sigma
