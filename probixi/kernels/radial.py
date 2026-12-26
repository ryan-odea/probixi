import torch
import triton
import triton.language as tl


@triton.jit
def _floor(v, lo):
    # torch.clamp_min: NaN passes
    return tl.where(v < lo, lo, v)


@triton.jit
def _huber_weight(x, mean, read, G, K):
    # radial_frame._huber, operation by operation
    off = tl.div_rn(read, G)
    lam = _floor(tl.div_rn(mean + off, G), 1e-6)
    n = _floor(tl.div_rn(x + off, G), 0.0)
    t = tl.where(n > 0, n * tl.log(tl.div_rn(n, lam)), 0.0) - (n - lam)
    d = tl.sqrt_rn(2.0 * _floor(t, 0.0))
    return tl.where((n > lam) & (d > K), tl.div_rn(K, _floor(d, 1e-12)), 1.0)


@triton.jit
def _segment(u1, v1, f1, u2, v2, f2):
    # segmented sum: a set flag starts a new run
    start = f2 != 0
    return tl.where(start, u2, u1 + u2), tl.where(start, v2, v1 + v2), f1 | f2


@triton.jit
def _ring_sums(
    X,
    S,
    READ,
    CAP,
    BINS,
    MASK,
    PROF,
    OUT,
    P,
    NB,
    G,
    K,
    STEP: tl.constexpr,
    B: tl.constexpr,
):
    f = tl.program_id(1)
    lane = tl.arange(0, B)
    i = tl.program_id(0) * B + lane
    live = i < P
    x = tl.load(X + f * P + i, live, 0.0)
    s = tl.load(S + i, live, 0.0)
    m = tl.load(MASK + i, live, 0).to(tl.float32)
    b = tl.load(BINS + i, live, 0)
    if STEP:
        read = tl.load(READ + i, live, 0.0)
        mean = s * tl.load(PROF + f * NB + b, live, 0.0)
        var = _floor(read + G * _floor(mean, 0.0), 1e-12)
        w = m * _huber_weight(x, mean, read, G, K) * s
        u, v = tl.div_rn(w * (x - mean), var), tl.div_rn(w * s, var)
    else:
        keep = m * (x < tl.load(CAP + i, live, 0.0)).to(tl.float32)
        u, v = x * keep, s * keep
    # one atomic per run of equal ring ids in the block
    before = tl.load(BINS + i - 1, live & (lane > 0), -1)
    after = tl.load(BINS + i + 1, (i + 1 < P) & (lane < B - 1), -1)
    u, v, _ = tl.associative_scan((u, v, (b != before).to(tl.int32)), 0, _segment)
    end = live & (b != after)
    tl.atomic_add(OUT + f * 2 * NB + b, u, end)
    tl.atomic_add(OUT + f * 2 * NB + NB + b, v, end)


def ring_sums(x, p, mask, prof, huber_k):
    # radial_frame._ring_sums; only the order of the sums differs from torch
    n_frames, n = x.shape
    out = x.new_zeros(n_frames, 2, p["n_bins"])
    _ring_sums[(triton.cdiv(n, 1024), n_frames)](
        x.contiguous(),
        p["s"],
        p["read"],
        p["cap"],
        p["bins"],
        mask.view(torch.uint8),
        out if prof is None else prof.contiguous(),
        out,
        n,
        p["n_bins"],
        p["gain"],
        huber_k,
        STEP=prof is not None,
        B=1024,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out
