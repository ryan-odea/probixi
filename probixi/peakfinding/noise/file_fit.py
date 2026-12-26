from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import NamedTuple, Optional

import torch

from .model import ROBUST_K, NoiseModel, value_ok
from .radial_frame import FrameRadialNoise, RadialFit, _wide

__all__ = ["BatchFit", "fit_batch", "clean"]

# Frames spread over a file whose trimmed statistics give its reference and clip
REFERENCE_FRAMES = 64
# Share of each pixel's largest reference values left out (Bragg peaks)
REFERENCE_TRIM = 0.05
# Below this fraction of the reference level a frame is blank; below DARK_FRACTION, dark
BLANK_FRACTION, DARK_FRACTION = 0.1, 1e-3
# Frames decoded per GPU call
DECODE_BATCH = 16


@dataclass
class BatchFit:
    # what fit_batch used: frames folded in, blank and dark frames, the clip, the radial fit
    n_frames: int
    n_used: int
    n_blank: int
    level: float
    seconds: float
    ceiling: Optional[torch.Tensor] = None
    blank: list = field(default_factory=list)
    radial: Optional[RadialFit] = None
    dark: list = field(default_factory=list)


class Cleaned(NamedTuple):
    frames: torch.Tensor
    ok: torch.Tensor


def clean(
    noise: Optional[NoiseModel],
    frames: torch.Tensor,
    dtype: torch.dtype,
    fill: Optional[torch.Tensor] = None,
) -> Cleaned:
    # a value failing the geometry's flags or not finite is missing and takes `fill`
    if noise is None:
        frames = frames.to(dtype)
        return Cleaned(frames, torch.ones_like(frames, dtype=torch.bool))
    wide = (torch.int32, torch.int64, torch.uint32, torch.uint64, torch.float64)
    v = frames.to(_wide(frames.device) if frames.dtype in wide else torch.float32)
    ok = torch.isfinite(v)
    if noise.value_regions:
        ok = ok & value_ok(v, noise.value_regions)
    x = frames.to(dtype)
    if fill is not None:
        x = torch.where(ok, x, fill.to(dtype))
    return Cleaned(x, ok)


def _levels(frames: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # mean over valid pixels per frame; a mean stays continuous on integer counts
    m = mask.reshape(-1)
    return frames.reshape(frames.shape[0], -1)[:, m].mean(dim=1)


@torch.no_grad()
def fit_batch(
    noise: NoiseModel,
    source,
    dtype: torch.dtype = torch.float32,
    views: bool = True,
) -> BatchFit:
    # pass 1: the trimmed reference, then the model; views also feeds the running views
    t0 = time.perf_counter()
    n = source.n_frames
    mask = noise.valid_mask
    k = min(REFERENCE_FRAMES, n)
    picks = sorted({int(round(i * (n - 1) / max(k - 1, 1))) for i in range(k)})
    cleaned = [
        clean(noise, source.decode(picks[s : s + DECODE_BATCH]), dtype)
        for s in range(0, len(picks), DECODE_BATCH)
    ]
    ref = torch.cat([c.frames for c in cleaned])
    ok = torch.cat([c.ok for c in cleaned])
    del cleaned
    drop = max(1, math.ceil(REFERENCE_TRIM * len(picks)))
    # missing values out: neither summed nor among each pixel's largest
    n_ok = ok.sum(0)
    kept = torch.where(ok, ref, 0.0)
    if len(picks) > 1:
        # each pixel's largest values out: a top-k is far cheaper than a sort
        top = (
            torch.where(ok, ref, -torch.inf)
            .topk(min(drop, len(picks) - 1), dim=0)
            .values
        )
        real = torch.isfinite(top)
        top = torch.where(real, top, 0.0)
        n_keep = n_ok - real.sum(0)
        total = kept.sum(0) - top.sum(0)
        squares = (kept * kept).sum(0) - (top * top).sum(0)
        del top, real
    else:
        n_keep = n_ok
        total, squares = kept.sum(0), (kept * kept).sum(0)
    keep = n_keep.to(dtype).clamp_min(1.0)
    centre = total / keep
    spread = torch.where(
        n_keep > 1,
        ((squares - keep * centre * centre) / (keep - 1.0).clamp_min(1.0))
        .clamp_min(0.0)
        .sqrt(),
        0.0,
    )
    ceiling = centre + ROBUST_K * torch.maximum(spread, centre.clamp_min(1.0).sqrt())
    level_ref = float(_levels(torch.where(ok, ref, centre), mask).median())
    del ref, ok, kept

    noise.reset()
    noise.frame_fill = centre
    robust, noise.robust_update = noise.robust_update, False
    views = views or not isinstance(noise, FrameRadialNoise)
    used, blank, dark = 0, [], []
    try:
        for s in range(0, n, DECODE_BATCH):
            cleaned = clean(
                noise, source.decode(range(s, min(s + DECODE_BATCH, n))), dtype, centre
            )
            frames = cleaned.frames
            levels = _levels(frames, mask).tolist()
            # the dark test over the values read: a missing value takes the reference level
            n_read = _levels(cleaned.ok.to(frames.dtype), mask).clamp_min(1e-12)
            dark_levels = (
                _levels(torch.where(cleaned.ok, frames, 0.0), mask) / n_read
            ).tolist()
            del cleaned
            clipped = torch.minimum(frames, ceiling) if views else frames
            for j, (frame, lv, dl) in enumerate(zip(clipped, levels, dark_levels)):
                if level_ref > 0 and lv < BLANK_FRACTION * level_ref:
                    blank.append(s + j)
                    if dl < DARK_FRACTION * level_ref:
                        dark.append(s + j)
                    continue
                if views:
                    noise.update(frame.contiguous())
                used += 1
    finally:
        noise.robust_update = robust
    fit = BatchFit(n, used, len(blank), level_ref, 0.0, ceiling, blank, dark=dark)
    if isinstance(noise, FrameRadialNoise):

        def cleaned_frames(idx):
            c = clean(noise, source.decode(idx), dtype, centre)
            return c.frames, c.ok

        fit.radial = noise.fit_radial(
            lambda idx: clean(noise, source.decode(idx), dtype, centre).frames,
            n,
            ceiling,
            centre,
            spread,
            skip=set(blank),
            dark=noise.dark_variance(cleaned_frames, dark),
        )
    fit.seconds = time.perf_counter() - t0
    return fit
