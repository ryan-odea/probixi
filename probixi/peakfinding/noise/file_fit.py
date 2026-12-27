from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import torch

from .model import ROBUST_K, NoiseModel
from .radial_frame import FIT_FRAMES, FrameRadialNoise, RadialFit

__all__ = ["FileFit", "fit_file"]

# Frames spread over a file whose trimmed statistics give its reference and clip
REFERENCE_FRAMES = 64
# Share of each pixel's largest reference values left out (Bragg peaks)
REFERENCE_TRIM = 0.05
# A blank frame below this fraction of the reference level is dark
DARK_FRACTION = 1e-3


@dataclass
class FileFit:
    # what fit_file used: frames given, blank and dark ones among them, the radial fit
    n_frames: int
    blank: list = field(default_factory=list)
    dark: list = field(default_factory=list)
    radial: Optional[RadialFit] = None


def _reference(x: torch.Tensor, ok: torch.Tensor):
    # per-pixel mean and sd over the frames, missing and each pixel's largest values out
    n_out = min(max(1, math.ceil(REFERENCE_TRIM * len(x))), len(x) - 1)
    # a top-k is far cheaper than a sort
    top = torch.where(ok, x, -torch.inf).topk(n_out, dim=0).values
    real = torch.isfinite(top)
    top, x = torch.where(real, top, 0.0), torch.where(ok, x, 0.0)
    n = ok.sum(0) - real.sum(0)
    keep = n.to(x).clamp_min(1.0)
    mean = (x.sum(0) - top.sum(0)) / keep
    square = (x * x).sum(0) - (top * top).sum(0) - keep * mean * mean
    var = square / (keep - 1.0).clamp_min(1.0)
    return mean, torch.where(n > 1, var.clamp_min(0.0).sqrt(), 0.0)


@torch.no_grad()
def fit_file(
    noise: NoiseModel,
    source,
    views: bool = True,
    n_fit: int = FIT_FRAMES,
    blank: float = 0.1,
    batch: int = 16,
) -> FileFit:
    # the trimmed reference, then the model over up to n_fit frames, batch at a time;
    # below `blank` of the reference level a frame is left out; views also feeds a
    # radial model's running views
    n, mask = len(source), noise.valid_mask

    def read(idx):
        x = source.stack(idx)
        return x, noise.usable(x)

    def level(x):
        # mean over valid pixels per frame; a mean stays continuous on integer counts
        return x[:, mask].mean(1)

    k = min(REFERENCE_FRAMES, n)
    picks = sorted({round(i * (n - 1) / max(k - 1, 1)) for i in range(k)})
    x, ok = read(picks)
    centre, spread = _reference(x, ok)
    ceiling = centre + ROBUST_K * torch.maximum(spread, centre.clamp_min(1.0).sqrt())
    reference = float(level(torch.where(ok, x, centre)).median())
    del x, ok

    noise.reset()
    noise.frame_fill = centre
    radial = isinstance(noise, FrameRadialNoise)
    robust, noise.robust_update = noise.robust_update, False
    fit = FileFit(n)
    use = []
    try:
        for lo in range(0, n, batch):
            x, ok = read(range(lo, min(lo + batch, n)))
            # the dark test over the values read: a missing value takes the reference level
            read_level = level(torch.where(ok, x, 0.0)) / level(ok.to(x)).clamp_min(
                1e-12
            )
            x = torch.where(ok, x, centre)
            levels = zip(level(x).tolist(), read_level.tolist())
            for i, (lv, rl) in enumerate(levels, lo):
                if min(blank, reference) > 0 and lv < blank * reference:
                    fit.blank.append(i)
                    if rl < DARK_FRACTION * reference:
                        fit.dark.append(i)
                    continue
                use.append(i)
                if views or not radial:
                    noise.update(torch.minimum(x[i - lo], ceiling))
    finally:
        noise.robust_update = robust
    if radial:

        def filled(idx):
            x, ok = read(idx)
            return torch.where(ok, x, centre)

        dark = noise.dark_variance(read, fit.dark, batch)
        fit.radial = noise.fit_radial(
            filled, use, ceiling, centre, spread, dark, n_fit, batch
        )
    return fit
