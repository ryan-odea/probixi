from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

# Upper clip, in sigma, on residuals entering the local-background annulus
LOCAL_BG_CLIP_K = 5.0


def gaussian_kernel_2d(
    size: int,
    sigma: float,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    if size < 1 or size % 2 != 1:
        raise ValueError("size must be a positive odd integer")
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    ax = torch.arange(size, dtype=dtype, device=device) - (size - 1) / 2.0
    g1 = torch.exp(-0.5 * (ax / sigma) ** 2)
    k = g1.view(-1, 1) * g1.view(1, -1)
    return k / k.sum()


def _separable_1d(kernel: Tensor) -> Tensor:
    # 1D factor of a separable kernel K = outer(a, a): a = K[:, c] / sqrt(K[c, c])
    c = kernel.shape[0] // 2
    center = kernel[c, c].clamp_min(1e-30)
    return kernel[:, c] / center.sqrt()


def _sep_correlate(x4d: Tensor, a: Tensor, pad_mode: str = "constant") -> Tensor:
    # correlate (N,1,H,W) with outer(a, a) as two 1D convs (rows then cols)
    k = int(a.numel())
    p = k // 2
    kr = a.view(1, 1, k, 1)
    kc = a.view(1, 1, 1, k)
    if pad_mode == "constant":
        xr = F.pad(x4d, (0, 0, p, p))
        t = F.conv2d(xr, kr)
        tc = F.pad(t, (p, p, 0, 0))
    else:
        xr = F.pad(x4d, (0, 0, p, p), mode=pad_mode)
        t = F.conv2d(xr, kr)
        tc = F.pad(t, (p, p, 0, 0), mode=pad_mode)
    return F.conv2d(tc, kc)


_BOX_KERNEL_CACHE: dict = {}


def _box_kernels(radius: int, device: torch.device, dtype):
    key = (radius, device, dtype)
    got = _BOX_KERNEL_CACHE.get(key)
    if got is None:
        k = 2 * radius + 1
        kr = torch.ones(1, 1, k, 1, device=device, dtype=dtype)
        kc = torch.ones(1, 1, 1, k, device=device, dtype=dtype)
        got = (kr, kc)
        _BOX_KERNEL_CACHE[key] = got
    return got


def _box_sum_pool(xb: Tensor, radius: int) -> Tensor:
    # the same window sums as two native pooling passes, which skip cuDNN's per-call setup
    k = 2 * radius + 1
    t = F.avg_pool2d(xb, (k, 1), stride=1, padding=(radius, 0), divisor_override=1)
    return F.avg_pool2d(t, (1, k), stride=1, padding=(0, radius), divisor_override=1)


@torch.no_grad()
def _box_sum(x: Tensor, radius: int) -> Tensor:
    # (2r+1)^2 box sum with zero-pad edges, as two 1D ones-convolutions
    if radius < 1:
        return x.clone()
    xb = x.view(1, 1, *x.shape) if x.ndim == 2 else x.unsqueeze(1)
    if x.is_cuda:
        return _box_sum_pool(xb, radius).reshape(x.shape)
    kr, kc = _box_kernels(radius, x.device, x.dtype)
    t = F.conv2d(F.pad(xb, (0, 0, radius, radius)), kr)
    t = F.conv2d(F.pad(t, (radius, radius, 0, 0)), kc)
    return t.reshape(x.shape)


@torch.no_grad()
def annulus_count(
    mask: Tensor, inner_radius: int, outer_radius: int, dtype: torch.dtype
) -> Tensor:
    # per-pixel valid-pixel count over the (outer minus inner) box annulus
    m = mask.to(dtype)
    co = _box_sum(m, outer_radius)
    ci = _box_sum(m, inner_radius) if inner_radius >= 1 else torch.zeros_like(co)
    return (co - ci).clamp_min(1.0)


@torch.no_grad()
def local_mean_var(
    residual: Tensor,
    mask: Tensor,
    inner_radius: int,
    outer_radius: int,
    count: Optional[Tensor] = None,
    clip_hi: Optional[Tensor] = None,
) -> tuple[Tensor, Tensor]:
    # Masked mean, var of min(residual, clip_hi) over inner < |offset|_inf <= outer
    m = mask.to(residual.dtype)
    if clip_hi is not None:
        residual = torch.minimum(residual, clip_hi.to(residual.dtype))
    rm = residual * m
    rm2 = residual * rm
    so = _box_sum(rm, outer_radius)
    s2o = _box_sum(rm2, outer_radius)
    if inner_radius >= 1:
        si = _box_sum(rm, inner_radius)
        s2i = _box_sum(rm2, inner_radius)
    else:
        si = torch.zeros_like(so)
        s2i = torch.zeros_like(s2o)
    if count is None:
        co = _box_sum(m, outer_radius)
        ci = _box_sum(m, inner_radius) if inner_radius >= 1 else torch.zeros_like(co)
        count = (co - ci).clamp_min(1.0)
    mean = (so - si) / count
    ex2 = (s2o - s2i) / count
    var = (ex2 - mean * mean).clamp_min(0.0)
    return mean, var


@torch.no_grad()
def matched_filter_z(
    z: Tensor,
    kernel: Tensor,
    mask: Tensor,
    den: Optional[Tensor] = None,
    zm: Optional[Tensor] = None,
) -> Tensor:
    # u = K/||K|| = outer(uhat, uhat); numerator is two 1D convs
    u = (kernel / kernel.norm().clamp_min(1e-12)).to(z)
    kH, kW = u.shape
    uhat = _separable_1d(u)
    if zm is None:
        zb = z.view(1, 1, *z.shape) if z.ndim == 2 else z.unsqueeze(1)
        zm = zb * mask.to(z).view(1, 1, *mask.shape)
    num = _sep_correlate(zm, uhat, "constant")
    if den is None:
        pad = (kW // 2, kW // 2, kH // 2, kH // 2)
        m = mask.to(z).view(1, 1, *mask.shape)
        den = F.conv2d(F.pad(m, pad), (u * u).view(1, 1, kH, kW)).reshape(mask.shape)
    # den = sum(u^2 m): unit variance under H0 however much of u is masked
    return num.reshape(z.shape) / den.clamp_min(1e-12).sqrt()


@torch.no_grad()
def matched_filter_z_stack(
    z: Tensor, kernel: Tensor, mask: Tensor, den: Optional[Tensor] = None
) -> Tensor:
    # matched_filter_z of a (B, H, W) stack as two depthwise (grouped) 1D
    # convolutions, the frames as channels: 5-9x faster on a GPU than a
    # single-channel convolution per frame
    u = (kernel / kernel.norm().clamp_min(1e-12)).to(z)
    uhat = _separable_1d(u)
    n = uhat.numel()
    B, H, W = z.shape
    zm = (z * mask.to(z)).view(1, B, H, W)
    rows = uhat.view(1, 1, 1, n).expand(B, 1, 1, n).contiguous()
    cols = uhat.view(1, 1, n, 1).expand(B, 1, n, 1).contiguous()
    num = F.conv2d(zm, rows, padding=(0, n // 2), groups=B)
    num = F.conv2d(num, cols, padding=(n // 2, 0), groups=B).view(B, H, W)
    if den is None:
        den = matched_filter_denominator(mask.to(z), kernel)
    return num / den.clamp_min(1e-12).sqrt()


@torch.no_grad()
def matched_filter_denominator(mask: Tensor, kernel: Tensor) -> Tensor:
    # Per-pixel valid kernel energy sum(u^2 * mask)
    u = kernel / kernel.norm().clamp_min(1e-12)
    kH, kW = u.shape
    pad = (kW // 2, kW // 2, kH // 2, kH // 2)
    m = mask.to(u).view(1, 1, *mask.shape)
    return F.conv2d(F.pad(m, pad), (u * u).view(1, 1, kH, kW)).reshape(mask.shape)


@torch.no_grad()
def mask_denominator(mask: Tensor, kernel: Tensor) -> Tensor:
    # Per-pixel kernel weight on valid pixels, the normaliser of smooth_logits
    if kernel.ndim != 2:
        raise ValueError("kernel must be 2D")
    kH, kW = kernel.shape
    pad = (kW // 2, kW // 2, kH // 2, kH // 2)
    k = kernel.view(1, 1, kH, kW)
    m = mask.to(kernel).view(1, 1, *mask.shape)
    return (
        F.conv2d(F.pad(m, pad, mode="reflect"), k).reshape(mask.shape).clamp_min(1e-12)
    )


@torch.no_grad()
def smooth_logits(
    logits: Tensor,
    kernel: Tensor,
    mask: Optional[Tensor] = None,
    den: Optional[Tensor] = None,
) -> Tensor:
    # mask-weighted local average, K separable (2x 1D conv)
    if logits.ndim != 2 or kernel.ndim != 2:
        raise ValueError("logits and kernel must be 2D")
    a = _separable_1d(kernel).to(logits)
    if mask is None:
        return _sep_correlate(logits.view(1, 1, *logits.shape), a, "reflect").reshape(
            logits.shape
        )
    m = mask.to(logits)
    num = _sep_correlate((logits * m).view(1, 1, *logits.shape), a, "reflect").reshape(
        logits.shape
    )
    return num / (den if den is not None else mask_denominator(m, kernel))


@torch.no_grad()
def smooth_logits_batch(
    logits: Tensor,
    kernel: Tensor,
    mask: Optional[Tensor] = None,
    den: Optional[Tensor] = None,
) -> Tensor:
    # Batched smooth_logits; logits (B,H,W), den (H,W) broadcasts over the batch
    if logits.ndim != 3 or kernel.ndim != 2:
        raise ValueError("logits must be 3D (B,H,W) and kernel must be 2D")
    a = _separable_1d(kernel).to(logits)
    if mask is None:
        return _sep_correlate(logits.unsqueeze(1), a, "reflect").squeeze(1)
    m = mask.to(logits)
    num = _sep_correlate((logits * m).unsqueeze(1), a, "reflect").squeeze(1)
    return num / (den if den is not None else mask_denominator(mask, kernel))
