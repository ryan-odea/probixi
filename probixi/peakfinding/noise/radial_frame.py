from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from ...kernels import select
from ..peaks.neighborhood import _box_sum, annulus_count, local_mean_var
from .calibrate import binned_line
from .model import NoiseModel
from .scale import FrameScale

__all__ = ["FrameRadialNoise", "RadialFit", "RadialScale", "deviance_z"]

# Upper clip (sigma) on residuals entering the local evidence
CLIP_K = 5.0
# Valid pixels a ring needs for its own profile value
MIN_RING_PIXELS = 20
# Bragg pixel: z above BRAGG_K, its 8 neighbours' mean above BRAGG_NEIGHBOUR_K
BRAGG_K, BRAGG_NEIGHBOUR_K = 3.0, 1.0
# Hot pixel: above HOT_K without coherent neighbours in HOT_COUNT frames or more of a file
HOT_K, HOT_COUNT = 6.0, 3
# Local evidence: residual mean over inner < |offset|_inf <= outer, as the finder
LOCAL_INNER, LOCAL_OUTER = 4, 9
# Fisher steps per ring fit (file fit, per frame), passes over a file
RING_STEPS, FRAME_STEPS, FIT_STEPS = 2, 1, 2
# Frames, spread over the file and blanks left out, that the file fit uses
FIT_FRAMES = 400
# One-sided Huber weight on the deviance residual, so Bragg values weigh themselves out
HUBER_K = 4.0
# Pixels responding below this fraction of their ring are shadowed and left out
S_MIN = 0.05
# Residual clip (sigma) for the neighbour correlations
RHO_CLIP = 4.0
# Read variance: dark frames needed, outlier clip (sigma), panel median's weight
DARK_MIN, DARK_CLIP, DARK_PRIOR = 8, 6.0, 30.0
# Neighbour offsets of the correlations: row, column, both diagonals
_CORR_OFFSETS = ((0, 1), (1, 0), (1, 1), (1, -1))


def deviance_z(x: Tensor, mean: Tensor, read: Tensor, gain: float) -> Tensor:
    # signed deviance residual under the shifted Poisson of mean, variance read + G mean
    off = read / gain
    lam = ((mean + off) / gain).clamp_min(1e-6)
    n = ((x + off) / gain).clamp_min(0.0)
    t = torch.where(n > 0, n * torch.log(n / lam), 0.0) - (n - lam)
    return torch.sign(n - lam) * (2.0 * t.clamp_min(0.0)).sqrt()


def _photon_transfer(level: Tensor, var: Tensor) -> float:
    # slope of the binned photon-transfer line, else the median variance-to-level ratio
    if level.numel() == 0:
        raise ValueError("radial fit: no pixel varies across the fit frames")
    line = binned_line(level, var)
    if line is not None and line[1] > 1e-6:
        return float(line[1])
    return float((var / level.clamp_min(1e-12)).median().clamp_min(1e-6))


def _gain_through(
    level: Tensor, var: Tensor, read: Tensor, g: float, iters: int = 4
) -> float:
    # G of var = read + G level with r known per pixel: WLS, weights 1 / var^2
    for _ in range(iters):
        w = 1.0 / (read + g * level).clamp_min(1e-12) ** 2
        den = float((w * level * level).sum())
        if den <= 0:
            break
        g = float((w * level * (var - read)).sum()) / den
    return g if g > 1e-6 else _photon_transfer(level, var - read)


@dataclass
class RadialFit:
    # one file's fit; sharing_factor: 1 + 2 sum rho, a photon's charge in the neighbours too
    gain: float
    read_var_median: float
    n_hot: int
    sharing_factor: float


class RadialScale:
    # per-frame fluence scale from the radial model, in place of ScaleReference
    def __init__(self, noise_model: "FrameRadialNoise"):
        self.noise_model = noise_model

    def _combination(self) -> str:
        return "calibrated"

    def estimate_later(self, frame: Tensor, index: Optional[int], pred=None):
        return FrameScale(index, *self.noise_model.frame_scale, 0.0)

    def estimate(self, frame: Tensor, frame_index: Optional[int] = None) -> FrameScale:
        self.noise_model.clean(frame)
        return self.estimate_later(frame, frame_index)


class FrameRadialNoise(NoiseModel):
    # ring profile per frame over a per-file pixel model; a plain NoiseModel until fit_radial
    _radial: Optional[dict] = None
    _last: Optional[tuple] = None
    _count: Optional[tuple] = None

    @property
    def per_frame(self) -> bool:
        return self._radial is not None

    def __getstate__(self):
        # the frame in hand is a weak reference that belongs to this process
        return {**self.__dict__, "_last": None}

    def reset(self) -> None:
        # refitting: plain running updates until fit_radial
        self._radial = self._last = None
        super().reset()

    @torch.no_grad()
    def dark_variance(
        self, frames: Callable, dark: list, batch: int = 16
    ) -> Optional[Tensor]:
        # per-pixel variance over the dark frames, shrunk toward its panel median
        if len(dark) < DARK_MIN:
            return None
        valid = self.valid_mask.flatten()

        def moments(centre, limit=None):
            # sums of the distance to `centre`: small numbers, so none cancel
            n, sx, sxx = torch.zeros((3, *centre.shape), device=centre.device)
            for lo in range(0, len(dark), batch):
                x, ok = frames(dark[lo : lo + batch])
                d = x.flatten(1) - centre
                ok = ok.flatten(1) & valid
                if limit is not None:
                    ok &= d.abs() <= limit
                d = torch.where(ok, d, 0.0)
                n += ok.sum(0)
                sx += d.sum(0)
                sxx += (d * d).sum(0)
            off = sx / n.clamp_min(1.0)
            var = ((sxx - n * off * off) / (n - 1.0).clamp_min(1.0)).clamp_min(0.0)
            return n, centre + off, var

        x, ok = frames(dark[:1])
        _, mean, var = moments(torch.where(ok, x, 0.0).flatten())
        # the margin keeps a pixel whose dark values are all equal (var 0)
        n, _, var = moments(mean, DARK_CLIP * var.sqrt() + 1e-6 * (1.0 + mean.abs()))
        df = (n - 1.0).clamp_min(0.0)
        live = valid & (df >= 1.0)
        pid = self.panel.panel_map.flatten().long()
        m = torch.full_like(var, float(var[live].median()) if bool(live.any()) else 0.0)
        for k in pid[live].unique().tolist():
            if k >= 0:
                m[pid == k] = var[live & (pid == k)].median()
        weight = df / (df + DARK_PRIOR)
        return torch.where(valid, weight * var + (1.0 - weight) * m, m)

    @torch.no_grad()
    def fit_radial(
        self,
        frames: Callable,
        use: list,
        ceiling: Tensor,
        centre: Tensor,
        spread: Tensor,
        dark: Optional[Tensor] = None,
        batch: int = 16,
    ) -> RadialFit:
        # s, G and r over the frames `use`; the last pass adds hot pixels, local weight, rho
        if len(use) > FIT_FRAMES:
            step = (len(use) - 1) / (FIT_FRAMES - 1)
            use = [use[i] for i in sorted({round(i * step) for i in range(FIT_FRAMES)})]
        valid = self.valid_mask.flatten()
        bins = self.rotational.bin_idx.flatten().long()
        n_bins = int(bins.max()) + 1

        def ring_sum(v: Tensor) -> Tensor:
            return v.new_zeros(n_bins).index_add_(0, bins, v)

        # seed: response and noise from the trimmed reference
        c = centre.flatten()
        ring = ring_sum(c * valid) / ring_sum(valid.to(c)).clamp_min(1.0)
        s = torch.where(ring[bins] > 0, c / ring[bins].clamp_min(1e-30), 0.0)
        if getattr(self, "_reference_profile", None) is None:
            self._reference_profile = ring
        # the reference spread holds the frame-to-frame changes too: a generous seed
        v0 = spread.flatten() ** 2
        seed = valid & (c > 0) & (v0 > 0)
        g = _photon_transfer(c[seed], v0[seed])
        read = (v0 - g * c).clamp_min(0.0) if dark is None else dark
        p = dict(
            bins=bins, n_bins=n_bins, cap=ceiling.flatten(), s=s, read=read, gain=g
        )
        for step in range(FIT_STEPS):
            last = step == FIT_STEPS - 1
            mask = valid & (p["s"] > S_MIN)
            total = None
            for lo in range(0, len(use), batch):
                part = self._fit_pass(frames(use[lo : lo + batch]), p, mask, last)
                total = [a + b for a, b in zip(total, part)] if total else part
            num, den, w, ee, mu = total[0]
            # Fisher step for s, then the variance from the second moment
            s = (
                p["s"] + torch.where(den > 0, num / den.clamp_min(1e-30), 0.0)
            ).clamp_min(0.0)
            v, level = ee / w.clamp_min(1.0), mu / w.clamp_min(1.0)
            live = valid & (w >= max(2, len(use) // 2)) & (s > S_MIN) & (v > 0)
            if dark is None:
                g = _photon_transfer(level[live], v[live])
                read = (v - g * level).clamp_min(0.0)
            else:
                g = _gain_through(level[live], v[live], read[live], p["gain"])
            p.update(s=s, read=read, gain=g)
        (lone, ell, ell2, ell_var), (ab, aa, bb) = total[1], total[2].T
        rho = ab / (aa * bb).sqrt().clamp_min(1e-30)
        n = float(len(use))
        tau2 = (ell2 / n - (ell / n) ** 2 - ell_var / n).clamp_min(0.0)
        hot = (lone >= HOT_COUNT) & valid
        ok = live & ~hot
        self.valid_mask &= ok.view_as(self.valid_mask)
        self._mask_version += 1
        self._radial = dict(
            p,
            good=ring_sum(live.to(s)) >= MIN_RING_PIXELS,
            info=ring_sum(s * s * live),
            weight=tau2 / (tau2 + ell_var / n).clamp_min(1e-30),
            rho=dict(zip(_CORR_OFFSETS, rho.tolist())),
        )
        self.pixel.n_.fill_(2)
        self.gain, self.read_var = g, float(read[ok].median())
        return RadialFit(g, self.read_var, int(hot.sum()), 1.0 + 2.0 * float(rho.sum()))

    def _fit_pass(self, x: Tensor, p: dict, mask: Tensor, last: bool):
        # one stack's per-pixel sums, and in the last pass those of hot, local and rho
        x = x.flatten(1)
        stack = (-1, *self.valid_mask.shape)
        rings = _ring_profiles(x, p, mask, RING_STEPS)[:, p["bins"]]
        mean = p["s"] * rings
        var, d, w = _huber(x, mean, p, mask)
        e = x - mean
        if last:
            d = (d * mask).view(stack)
            bragg = _bragg_mask(d, self.valid_mask.to(d))
            lone = ((d > HOT_K) & ~bragg).flatten(1).sum(0)
            w = w * ~bragg.flatten(1)
        terms = (w * rings * e / var, w * rings * rings / var, w, w * e * e, w * mean)
        sums = torch.stack([t.sum(0) for t in terms])
        if not last:
            return (sums,)
        ell, spread = local_mean_var(
            e.view(stack),
            self.valid_mask,
            LOCAL_INNER,
            LOCAL_OUTER,
            self._annulus(),
            clip_hi=CLIP_K * var.sqrt().view(stack),
        )
        local = torch.stack(
            [
                lone.view_as(self.valid_mask),
                ell.sum(0),
                (ell * ell).sum(0),
                (spread / self._annulus()).sum(0),
            ]
        ).flatten(1)
        whole = (w >= 1.0).view(stack)
        z = (e / var.sqrt()).clamp(-RHO_CLIP, RHO_CLIP).view(stack) * whole
        return sums, local, _correlations(z, whole, self.panel.panel_map)

    def _annulus(self) -> Tensor:
        # valid pixels of each pixel's local annulus, until the mask changes
        if self._count is None or self._count[0] != self._mask_version:
            n = annulus_count(self.valid_mask, LOCAL_INNER, LOCAL_OUTER, torch.float32)
            self._count = self._mask_version, n
        return self._count[1]

    @torch.no_grad()
    def _frame_models(self, x: Tensor):
        # x (B, P) -> mean and variance per pixel, fluence level and its Poisson sd
        p, valid = self._radial, self.valid_mask.flatten()
        prof = _ring_profiles(x, p, valid, FRAME_STEPS)
        ref, info = self._reference_profile, p["info"] * p["good"]
        level = (prof * info).sum(1) / (ref * info).sum().clamp_min(1e-30)
        prof = torch.where(p["good"], prof, ref * level[:, None])
        prior = p["s"] * prof[:, p["bins"]]
        var = (p["read"] + p["gain"] * prior.clamp_min(0.0)).clamp_min(1e-12)
        # the clipped residual's mean over the local annulus, weighted into the mean
        e = torch.minimum(x - prior, CLIP_K * var.sqrt()) * valid
        e = e.view(-1, *self.valid_mask.shape)
        ell = _box_sum(e, LOCAL_OUTER) - _box_sum(e, LOCAL_INNER)
        mean = prior + p["weight"] * (ell / self._annulus()).flatten(1)
        photons = (prior * valid).sum(1) / p["gain"]
        sigma = torch.where(photons > 0, level / photons.clamp_min(1e-30).sqrt(), 0.0)
        return mean, var, level, sigma

    @torch.no_grad()
    def clean(self, frame: Tensor) -> tuple[Tensor, Optional[Tensor]]:
        # also puts the frame's own mean and variance in the pixel view
        if self._radial is None:
            return super().clean(frame)
        if self._last is None or self._last[0]() is not frame:
            x = frame.to(self.pixel.mean_)
            ok = self.usable(x)
            x = torch.where(ok, x, self.frame_fill)
            mean, var, level, sigma = self._frame_models(x.reshape(1, -1))
            self.pixel.mean_.copy_(mean.view_as(x))
            self.pixel.M2_.copy_(var.view_as(x))
            self.frame_scale = tuple(torch.cat([level, sigma]).tolist())
            self._n_updates += 1
            self._last = (weakref.ref(frame), x, ok)
        return self._last[1:]

    def mf_scale(self, kernel: Tensor) -> float:
        # filter response sd under neighbour correlations: sqrt(1 + 2 sum_d rho_d A_d)
        if self._radial is None:
            return 1.0
        h, w = kernel.shape
        total = float((kernel * kernel).sum())
        energy = total
        for (dy, dx), r in self._radial["rho"].items():
            a = kernel[: h - dy, max(0, -dx) : w - max(0, dx)]
            b = kernel[dy:, max(0, dx) : w - max(0, -dx)]
            total += 2.0 * r * float((a * b).sum())
        return math.sqrt(max(total / energy, 1e-6))


def _huber(x: Tensor, mean: Tensor, p: dict, mask: Tensor):
    # model variance, deviance residual and its one-sided Huber weight
    var = (p["read"] + p["gain"] * mean.clamp_min(0.0)).clamp_min(1e-12)
    d = deviance_z(x, mean, p["read"], p["gain"])
    return var, d, mask * torch.where(d > HUBER_K, HUBER_K / d.clamp_min(1e-12), 1.0)


def _ring_sums(x: Tensor, p: dict, mask: Tensor, prof: Optional[Tensor]):
    # (B, 2, rings) numerators and denominators: clipped means, or a Fisher step from prof
    kernel = select("radial", x.is_cuda and x.dtype == torch.float32)
    if kernel is not None:
        return kernel.ring_sums(x, p, mask, prof, HUBER_K)
    if prof is None:
        keep = mask * (x < p["cap"])
        num, den = x * keep, p["s"] * keep
    else:
        mean = p["s"] * prof[:, p["bins"]]
        var, _, w = _huber(x, mean, p, mask)
        num, den = w * p["s"] * (x - mean) / var, w * p["s"] ** 2 / var
    out = x.new_zeros(len(x), 2, p["n_bins"])
    return out.index_add_(2, p["bins"], torch.stack([num, den], 1))


def _ring_profiles(x: Tensor, p: dict, mask: Tensor, steps: int) -> Tensor:
    # ring profiles of x (B, P): clipped ring means, then Huber-weighted Fisher steps
    num, den = _ring_sums(x, p, mask, None).unbind(1)
    prof = num / den.clamp_min(1e-12)
    for _ in range(steps):
        num, den = _ring_sums(x, p, mask, prof).unbind(1)
        prof = prof + torch.where(den > 0, num / den.clamp_min(1e-30), 0.0)
    return prof


def _bragg_mask(z: Tensor, m: Tensor) -> Tensor:
    # coherent excess grown by one pixel: z and its neighbours' mean both high
    k = torch.ones(1, 1, 3, 3).to(z)
    k[0, 0, 1, 1] = 0.0
    num = F.conv2d((z * m).unsqueeze(1), k, padding=1).squeeze(1)
    den = F.conv2d(m[None, None], k, padding=1)[0, 0]
    core = (z > BRAGG_K) & (num / den.clamp_min(1.0) > BRAGG_NEIGHBOUR_K)
    return F.max_pool2d(core.unsqueeze(1).to(z), 3, stride=1, padding=1).squeeze(1) > 0


def _correlations(z: Tensor, ok: Tensor, pid: Tensor) -> Tensor:
    # sums of za zb, za^2 and zb^2 per neighbour offset, within a panel
    H, W = z.shape[-2:]
    rows = []
    for dy, dx in _CORR_OFFSETS:
        a = (..., slice(0, H - dy), slice(max(0, -dx), W - max(0, dx)))
        b = (..., slice(dy, H), slice(max(0, dx), W - max(0, -dx)))
        pair = ok[a] & ok[b] & (pid[a] == pid[b]) & (pid[a] >= 0)
        za, zb = z[a] * pair, z[b] * pair
        rows.append(torch.stack([(za * zb).sum(), (za * za).sum(), (zb * zb).sum()]))
    return torch.stack(rows)
