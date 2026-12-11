"""Background with a radial profile per frame and a per-pixel model per batch.

Only the radial background is allowed to change from frame to frame: solvent and
jet scatter, air, the fluence and the spectrum act on it, and FEL spectra change
too much from shot to shot to be described by a few shared shapes. Everything
that belongs to a pixel (its response, its noise, a hot pixel) and the shape of
the noise are properties of the batch and are frozen for the file. For a pixel
``p`` of ring ``b(p)`` (the 2 px annuli of the radial view) on frame ``f``

    mean_f(p) = s(p) R_f(b(p)) + w(p) l_f(p),        var_f(p) = r(p) + G s(p) R_f(b(p))

``R_f`` is the frame's own ring profile, estimated from that frame alone by
pooling each ring's pixels (hundreds to thousands per ring; Bragg peaks are sparse
within a ring and clipped). ``s R_f`` is the prior for a pixel's background; the
neighbours are evidence about it: ``l_f(p)``, the frame's residual about the prior
averaged over the finder's local annulus, updates it with the weight
``w = tau2 / (tau2 + var(l))``, where ``tau2(p)`` is how much that local mean
varies across the batch beyond its sampling variance. Where the radial prior is
nearly exact the weight is about 0; where the background has structure of its
own on each frame (jet streaks, diffuse scatter) the local evidence takes over. :meth:`FrameRadialNoise.fit_radial` fits the batch on
every frame of a file:

- ``s``, a pixel's response: its mean over its ring's profiles (polarisation,
  solid angle, pixel gain, shadows);
- ``v = r + G mean``, a pixel's variance about ``s R_f`` at the batch's mean
  level. Only Bragg values are left out, recognised by spatial coherence: a pixel
  and its neighbours high together, with a 1 px margin. A pixel's own isolated
  excursions stay in its variance. ``G`` (ADU per photon) is the photon-transfer
  slope across pixels;
- ``r``, the read variance, from the file's dark frames (shots without X-rays,
  :meth:`FrameRadialNoise.dark_variance`) when it has them: each pixel's own,
  moderated toward its panel's median, and ``G`` the slope through it (weighted
  least squares). Bright frames cannot give it: there it is a few hundredths of
  the photon term, below the sampling noise of ``v``. A file without dark frames
  keeps each pixel's intercept ``v - G mean``, clamped at 0, ``G`` through the
  binned medians: on bright frames it also holds what the photon term misses of
  the pixel's variance, but it is that sampling noise (0 for most pixels), so a
  frame far below the batch's level, a shot without X-rays above all, has almost
  no variance;
- hot pixels: a pixel that still exceeds ``HOT_K`` on its own in ``HOT_COUNT`` or
  more frames of the file is left out for the file;
- the noise distribution: Gaussian z overstates low counts (2 photons on a 0.1
  photon background read as 6 sigma), so the significance of a value is taken
  from the batch's own residuals. In bins of the expected count ``lam = mean / G
  + r / G**2`` (the shifted Poisson with the model's mean and variance), the
  distribution of ``u = (x - mean) / sqrt(var)`` gives a table, and a value's
  ``z = Phi^-1(P(below) + U P(at))`` with ``U`` uniform, which is exactly N(0, 1)
  under the background even for discrete low counts (a mid-p z is not: at 0.1
  photons, nine pixels in ten would share z = -0.12); cells too sparse for an empirical tail take the signed
  deviance residual of that shifted Poisson, which follows the exact Poisson tail
  to within 0.1-0.3 from 0.1 to 10 photons. The tests inside the fit (Bragg
  coherence, hot pixels) use the deviance residual, since the table is what they
  build.

:class:`FrameRadialNoise` is a :class:`NoiseModel` whose :meth:`observe` writes
the frame's mean and variance into the pixel view before the frame is scored, and
whose :meth:`calibrated_z` gives the finder and the calibrations the significance
of every pixel. :meth:`NoiseModel.clean` calls :meth:`observe` on every frame.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from ...kernels import select
from .model import NoiseModel
from .scale import FrameScale

__all__ = ["DarkFit", "FrameRadialNoise", "RadialFit", "RadialScale", "deviance_z"]

#: clip a pixel above mean + CLIP_K sigma + CLIP_PHOTONS photons as Bragg signal
CLIP_K = 5.0
#: the extra photons keep the clip off the Poisson tail of low-count backgrounds
CLIP_PHOTONS = 3.0
#: a ring needs this many valid pixels for its own profile value
MIN_RING_PIXELS = 20
#: quantile bins of the photon-transfer fit, and pixels a bin needs
PTC_BINS, PTC_MIN = 24, 500
#: Bragg: the pixel above BRAGG_K and its 8 neighbours above BRAGG_NEIGHBOUR_K on
#: average (one neighbour mean has sd 1/sqrt(8) = 0.35 under the null)
BRAGG_K, BRAGG_NEIGHBOUR_K = 3.0, 1.0
#: hot: above HOT_K without coherent neighbours in HOT_COUNT frames or more
HOT_K, HOT_COUNT = 6.0, 3
#: noise table: expected-count bins (log, photons) and residual bins
LAM_MIN, LAM_DECADES, LAM_PER_DECADE = 1e-2, 7, 8
U_MIN, U_MAX, U_STEP = -10.0, 40.0, 0.05
#: an empirical tail needs this many samples beyond the cell, a row this many in all
TAIL_MIN, ROW_MIN = 30, 10_000
#: seed of the uniform draws of the randomised probability transform
RANDOM_SEED = 1988
#: the local evidence: the residual's mean over inner < |offset|_inf <= outer px,
#: as the finder's local annulus, with values above CLIP_K sigma clipped
LOCAL_INNER, LOCAL_OUTER = 4, 9
#: Fisher steps per ring fit in the batch fit and per frame, passes per batch fit
RING_STEPS, FRAME_STEPS, FIT_STEPS = 2, 1, 2
#: frames, spread over the file, that the batch fit uses (blank shots left out)
FIT_FRAMES = 400
#: one-sided Huber weight on the deviance residual: Bragg values weigh themselves out
HUBER_K = 4.0
#: a pixel responding below this fraction of its ring is shadowed: left out
S_MIN = 0.05
#: residuals are clipped at this many sigma for the neighbour correlations, so a
#: few wild pixels cannot decide them
RHO_CLIP = 4.0
#: the read variance needs DARK_MIN dark frames; a dark value more than DARK_CLIP
#: sigma from its pixel's dark mean (a stray photon, an unflagged glitch) is left
#: out; the panel's median weighs as DARK_PRIOR dark frames of the pixel's own (a
#: variance from 30 frames is uncertain by 26%, about the spread across pixels)
DARK_MIN, DARK_CLIP, DARK_PRIOR = 8, 6.0, 30.0

_RING3 = torch.ones(1, 1, 3, 3)
_RING3[0, 0, 1, 1] = 0.0


def deviance_z(x: Tensor, mean: Tensor, read: Tensor, gain: float) -> Tensor:
    """Signed deviance residual of ``x`` under the shifted Poisson with ``mean``
    and variance ``read + gain * mean`` (ADU): ``n = (x + read / G) / G`` counts
    against ``lam = (mean + read / G) / G``."""
    off = read / gain
    lam = ((mean + off) / gain).clamp_min(1e-6)
    n = ((x + off) / gain).clamp_min(0.0)
    t = torch.where(n > 0, n * torch.log(n / lam), torch.zeros_like(n)) - (n - lam)
    return torch.sign(n - lam) * (2.0 * t.clamp_min(0.0)).sqrt()


def _box_sum(x: Tensor, r: int) -> Tensor:
    # (2r+1)^2 box sums of x (..., H, W), zero outside: two 1D pools, which run far
    # faster than a single-channel convolution with a (2r+1)-long kernel
    shape = x.shape
    y = x.reshape(-1, 1, *shape[-2:])
    k = 2 * r + 1
    y = F.avg_pool2d(y, (k, 1), stride=1, padding=(r, 0), count_include_pad=True)
    y = F.avg_pool2d(y, (1, k), stride=1, padding=(0, r), count_include_pad=True)
    return (y * float(k * k)).reshape(shape)


def _box_sums(x: Tensor, inner: int, outer: int) -> Tensor:
    # sums over the annulus inner < |offset|_inf <= outer
    return _box_sum(x, outer) - _box_sum(x, inner)


def _neighbour_mean(z: Tensor, w: Tensor) -> Tensor:
    # mean of the 8 valid neighbours of every pixel; z (B, H, W), w (H, W) 0/1
    k = _RING3.to(z)
    num = F.conv2d((z * w).unsqueeze(1), k, padding=1).squeeze(1)
    den = F.conv2d(w[None, None], k, padding=1)[0, 0]
    return num / den.clamp_min(1.0)


def _bragg(z: Tensor, w: Tensor) -> Tensor:
    # coherent excess, grown by one pixel: the values a pixel's variance leaves out
    core = (z > BRAGG_K) & (_neighbour_mean(z, w) > BRAGG_NEIGHBOUR_K)
    return F.max_pool2d(core.unsqueeze(1).to(z), 3, stride=1, padding=1).squeeze(1) > 0


@dataclass
class RadialFit:
    """Batch-level parameters and what the fit saw.

    ``pixel_var_inflation`` is how much a frozen per-pixel variance (all frames
    about the pixel's mean) exceeds the variance about the per-frame model;
    ``table_empirical`` the share of residuals whose table cell is empirical.
    """

    gain: float
    read_var_median: float
    n_frames: int
    level_cv: float
    pixel_var_inflation: float
    n_hot: int
    table_empirical: float
    local_weight_median: float
    local_weight_above_half: float
    rho: dict
    sharing_factor: float
    n_dark: int = 0


@dataclass
class DarkFit:
    """The read variance from a file's dark frames (:meth:`FrameRadialNoise.dark_variance`).

    ``read`` is each pixel's moderated variance ``(P,)``, ``n_frames`` the dark
    frames, ``median`` the median over valid pixels and ``pixel_weight_median``
    the median weight of a pixel's own frames against its panel's median.
    """

    read: Tensor
    n_frames: int
    median: float
    pixel_weight_median: float


class RadialScale:
    """Per-frame fluence scale from the radial model, in place of ScaleReference.

    ``scale`` is the frame's ring profile over the reference profile (the
    calibration file's mean), summed over the rings both cover.
    """

    def __init__(self, noise_model: "FrameRadialNoise"):
        self.noise_model = noise_model

    def _combination(self) -> str:
        return "calibrated"

    def estimate_later(
        self, frame: Tensor, frame_index: Optional[int], pred=None
    ) -> FrameScale:
        return self.estimate(frame, frame_index)

    def estimate(self, frame: Tensor, frame_index: Optional[int] = None) -> FrameScale:
        m = self.noise_model
        return FrameScale(
            frame_index, float(m.frame_scale), float(m.frame_scale_sigma), 0.0
        )


class FrameRadialNoise(NoiseModel):
    """:class:`NoiseModel` with a radial profile per frame; see the module docstring.

    Until :meth:`fit_radial` has run it behaves as a plain :class:`NoiseModel`.
    """

    _radial: Optional[dict] = None
    _last = None
    #: also fit the empirical noise distribution (a check of bg and A; slow)
    noise_table = False

    @property
    def per_frame(self) -> bool:
        return self._radial is not None

    def reset(self) -> None:
        # the statistics are being refitted: plain running updates until fit_radial
        self._radial = None
        self._last = None
        self._cache = ()
        super().reset()

    # -- the frame model ---------------------------------------------------------

    @staticmethod
    def _ring_fit(
        x: Tensor, p: dict, valid: Tensor, iters: int = RING_STEPS, full: bool = True
    ):
        # Ring profiles of a stack of frames x (B, P) under the model p: seeded by
        # the clipped ring mean, then Fisher steps on the quasi-likelihood with mean
        # s R(b) and variance read + G s R(b), Bragg values weighted out by a
        # one-sided Huber weight on the deviance residual. Returns the profiles
        # (B, n_bins), the mean, variance, deviance residual and weight (B, P).
        bins, s, read, G, n_bins = p["bins"], p["s"], p["read"], p["gain"], p["n_bins"]
        B = x.shape[0]
        flat = (
            bins[None, :] + n_bins * torch.arange(B, device=x.device)[:, None]
        ).flatten()
        vf = valid.to(x.dtype)

        def ring_sum(v: Tensor) -> Tensor:
            out = torch.zeros(B * n_bins, dtype=x.dtype, device=x.device)
            return out.index_add_(0, flat, v.flatten()).view(B, n_bins)

        keep = vf * (x < p["cap"]).to(x.dtype)
        prof = ring_sum(x * keep) / ring_sum(s * keep).clamp_min(1e-12)
        for _ in range(iters):
            mean = s * prof[:, bins]
            var = (read + G * mean.clamp_min(0.0)).clamp_min(1e-12)
            d = deviance_z(x, mean, read, G)
            wgt = vf * torch.where(d > HUBER_K, HUBER_K / d.clamp_min(1e-12), 1.0)
            num = ring_sum(wgt * s * (x - mean) / var)
            den = ring_sum(wgt * s * s / var)
            prof = prof + torch.where(den > 0, num / den.clamp_min(1e-30), 0.0)
        if not full:
            return prof, None, None, None, None
        mean = s * prof[:, bins]
        var = (read + G * mean.clamp_min(0.0)).clamp_min(1e-12)
        d = deviance_z(x, mean, read, G)
        wgt = vf * torch.where(d > HUBER_K, HUBER_K / d.clamp_min(1e-12), 1.0)
        return prof, mean, var, d, wgt

    @staticmethod
    def _local(e: Tensor, mask: Tensor, sd: Tensor) -> tuple[Tensor, Tensor]:
        # the residual's mean over inner < |offset|_inf <= outer (B, H, W), clipped
        # above at CLIP_K sigma, and the sampling variance of that mean
        m = mask.to(e.dtype)
        clipped = torch.minimum(e, CLIP_K * sd) * m
        sums = _box_sums(
            torch.stack([clipped, clipped * clipped]), LOCAL_INNER, LOCAL_OUTER
        )
        count = _box_sums(m[None, None], LOCAL_INNER, LOCAL_OUTER)[0, 0].clamp_min(1.0)
        mean = sums[0] / count
        var = (sums[1] / count - mean * mean).clamp_min(0.0)
        return mean, var / count

    # -- batch level -----------------------------------------------------------

    @torch.no_grad()
    def dark_variance(
        self,
        frames: Callable[[list], tuple[Tensor, Tensor]],
        dark: list,
        batch: int = 16,
    ) -> Optional[DarkFit]:
        """Each pixel's read variance from the file's dark frames (shots without X-rays).

        A dark frame holds the detector's noise alone. A pixel's variance over the
        dark frames is taken twice, the second time without its values beyond
        ``DARK_CLIP`` sigma of the first pass's mean (stray photons, glitches),
        and is moderated toward the median ``m`` of its panel's pixels:
        ``(DARK_PRIOR m + df v) / (DARK_PRIOR + df)`` with ``df`` its dark values
        less one. Many dark frames give each pixel its own variance (a noisy
        pixel keeps its noise), a few give the panel's.

        Parameters
        ----------
        frames : callable
            ``frames(indices)`` -> the frames ``(n, H, W)`` and the mask of the
            values that were read (False: missing, filled in).
        dark : list of int
            The dark frames.

        Returns
        -------
        DarkFit or None
            ``None`` with fewer than ``DARK_MIN`` dark frames.
        """
        if len(dark) < DARK_MIN:
            return None
        valid = self.valid_mask.flatten()
        f64 = torch.float64

        def moments(centre=None, limit=None):
            n = torch.zeros(valid.shape, dtype=f64, device=valid.device)
            sx, sxx = torch.zeros_like(n), torch.zeros_like(n)
            for lo in range(0, len(dark), batch):
                x, ok = frames(dark[lo : lo + batch])
                x = x.flatten(1).to(f64)
                ok = ok.flatten(1) & valid
                if centre is not None:
                    ok &= (x - centre).abs() <= limit
                x = torch.where(ok, x, 0.0)
                n += ok.sum(0)
                sx += x.sum(0)
                sxx += (x * x).sum(0)
            mean = sx / n.clamp_min(1.0)
            var = ((sxx - n * mean * mean) / (n - 1.0).clamp_min(1.0)).clamp_min(0.0)
            return n, mean, var

        _, mean, var = moments()
        # the margin keeps a pixel whose dark values are all equal (var 0)
        n, _, var = moments(mean, DARK_CLIP * var.sqrt() + 1e-6 * (1.0 + mean.abs()))
        df = (n - 1.0).clamp_min(0.0)
        live = valid & (df >= 1.0)
        pid = self.panel.panel_map.flatten().long()
        typical = float(var[live].median()) if bool(live.any()) else 0.0
        m = torch.full_like(var, typical)
        for k in pid[live].unique().tolist():
            if k < 0:
                continue
            m[pid == k] = var[live & (pid == k)].median()
        weight = df / (df + DARK_PRIOR)
        read = torch.where(valid, weight * var + (1.0 - weight) * m, m)
        return DarkFit(
            read,
            len(dark),
            float(read[valid].median()) if bool(valid.any()) else 0.0,
            float(weight[live].median()) if bool(live.any()) else 0.0,
        )

    @torch.no_grad()
    def fit_radial(
        self,
        frames: Callable[[int, int], Tensor],
        n_frames: int,
        ceiling: Tensor,
        centre: Tensor,
        spread: Tensor,
        skip: Optional[set] = None,
        gain: Optional[float] = None,
        batch: int = 16,
        steps: int = FIT_STEPS,
        dark: Optional[DarkFit] = None,
    ) -> RadialFit:
        """Fit the batch on every frame of one file: seed, then Newton steps.

        The seed is the file's trimmed reference: ``s`` from ``centre`` over its
        ring mean, the variance from a photon-transfer line through ``centre``.
        Each step is one pass over the file: per batch of frames, every frame's
        ring profile is refined and the per-pixel sums added (the step
        ``fit_pass``), and the sums give a Fisher step for ``s`` and the second
        moment for ``G`` (and ``r`` without dark frames). The last step also finds
        hot pixels, the local weight and the neighbour correlations.

        Parameters
        ----------
        frames : callable
            ``frames(indices)`` -> ``(len(indices), H, W)`` float frames of the file.
        n_frames : int
            Frames in the file.
        ceiling, centre, spread : Tensor
            ``(H, W)`` clip, mean and spread of the file's trimmed reference.
        skip : set of int, optional
            Frames to leave out (blank shots).
        gain : float, optional
            Fixed ADU per photon; fitted by the photon-transfer line when None.
        steps : int
            Passes over the file (Newton steps for ``s``).
        dark : DarkFit, optional
            The read variance from the file's dark frames (:meth:`dark_variance`);
            without it, each pixel's intercept ``v - G mean`` (clamped at 0).
        """
        skip = skip or set()
        shape = self.valid_mask.shape
        H, W = shape
        bins = self.rotational.bin_idx.flatten()
        n_bins = int(bins.max()) + 1
        f32, f64 = torch.float32, torch.float64
        dev = bins.device
        valid = self.valid_mask.flatten()
        vf64 = valid.to(f64)
        use = [i for i in range(n_frames) if i not in skip]
        if len(use) > FIT_FRAMES:
            picks = {
                round(i * (len(use) - 1) / (FIT_FRAMES - 1)) for i in range(FIT_FRAMES)
            }
            use = [use[i] for i in sorted(picks)]
        n_use = len(use)
        pid = self.panel.panel_map

        def batches():
            for lo in range(0, n_use, batch):
                idx = use[lo : lo + batch]
                yield idx, frames(idx).flatten(1).to(f32)

        def ring_pixels_of(mask: Tensor) -> Tensor:
            return torch.zeros(n_bins, dtype=f64, device=dev).index_add_(
                0, bins, mask.to(f64)
            )

        # seed: response and noise from the trimmed reference
        c = centre.flatten().to(f64)
        cring = torch.zeros(n_bins, dtype=f64, device=dev).index_add_(0, bins, c * vf64)
        cring = cring / ring_pixels_of(valid).clamp_min(1.0)
        s = torch.where(cring[bins] > 0, c / cring[bins].clamp_min(1e-30), 0.0)
        # the reference spread holds the frame-to-frame changes too: a generous seed
        v0 = spread.flatten().to(f64) ** 2
        seed = valid & (c > 0) & (v0 > 0)
        g = self._photon_transfer(c[seed], v0[seed]) if gain is None else float(gain)
        dark_read = None if dark is None else dark.read.to(device=dev, dtype=f64)
        read = (v0 - g * c).clamp_min(0.0) if dark_read is None else dark_read
        ring_pixels = ring_pixels_of(valid & (s > 0))
        if getattr(self, "_reference_profile", None) is None:
            self._reference_profile = cring.clone()
        p = dict(
            bins=bins,
            n_bins=n_bins,
            s=s.to(f32),
            read=read.to(f32),
            gain=g,
            cap=ceiling.flatten().to(f32),
            good=ring_pixels >= MIN_RING_PIXELS,
            ring_pixels=ring_pixels,
        )
        hot = torch.zeros_like(valid)
        R = torch.zeros((n_frames, n_bins), dtype=f64, device=dev)
        offsets = ((0, 1), (1, 0), (1, 1), (1, -1))
        keys = ("num", "den", "w", "ee", "mu", "x", "xx")
        for step in range(steps):
            last = step == steps - 1
            total = torch.zeros((len(keys), vf64.numel()), dtype=f64, device=dev)
            S = dict(zip(keys, total.unbind(0)))
            fitmask = valid & ~hot & (p["s"] > S_MIN)
            if last:
                L = {k: torch.zeros_like(vf64) for k in ("l", "ll", "lv", "lone", "k")}
                rho = torch.zeros((len(offsets), 4), dtype=f64, device=dev)
            for idx, x in batches():
                # the batch's ring profiles and sums into the pass's totals
                prof_b, sums_b, lone_b, local_b, rho_b = _run_fit_pass(
                    x, p["s"], p["read"], p["cap"], fitmask, bins, n_bins, p["gain"],
                    self.valid_mask, pid, last,
                )
                R[idx] = prof_b.to(f64)
                total += sums_b.to(f64)
                if last:
                    L["lone"] += lone_b.to(f64)
                    L["l"] += local_b[0].to(f64)
                    L["ll"] += local_b[1].to(f64)
                    L["lv"] += local_b[2].to(f64)
                    L["k"] += len(idx)
                    # neighbour correlations of the background residual, same panel only
                    rho += rho_b.to(f64)
            # Fisher step for s, then the variance from the second moment
            step_s = torch.where(
                S["den"] > 0, S["num"] / S["den"].clamp_min(1e-30), 0.0
            )
            s = (p["s"].to(f64) + step_s).clamp_min(0.0)
            n = S["w"].clamp_min(1.0)
            v = S["ee"] / n
            level = S["mu"] / n
            live = valid & ~hot & (S["w"] >= max(2, n_use // 2)) & (s > S_MIN) & (v > 0)
            if dark_read is None:
                g = self._photon_transfer(level[live], v[live]) if gain is None else gain
                read = (v - g * level).clamp_min(0.0)
            else:
                read = dark_read
                if gain is None:
                    g = self._gain_through(level[live], v[live], read[live], p["gain"])
            ring_pixels = ring_pixels_of(live)
            ring_info = torch.zeros(n_bins, dtype=f64, device=dev).index_add_(
                0, bins, (s * s) * live.to(f64)
            )
            p.update(
                ring_info=ring_info,
                s=s.to(f32),
                read=read.to(f32),
                gain=float(g),
                ring_pixels=ring_pixels,
                good=ring_pixels >= MIN_RING_PIXELS,
            )
            if last:
                hot = (L["lone"] >= HOT_COUNT) & valid
                nl = L["k"].clamp_min(1.0)
                tau2 = (L["ll"] / nl - (L["l"] / nl) ** 2 - L["lv"] / nl).clamp_min(0.0)
                p["weight"] = (tau2 / (tau2 + L["lv"] / nl).clamp_min(1e-30)).to(f32)
                acc = rho.tolist()
                corr = {
                    o: r[0] / max(math.sqrt(r[1] * r[2]), 1e-30)
                    for o, r in zip(offsets, acc)
                }
                self.rho_pairs = {o: int(r[3]) for o, r in zip(offsets, acc)}
        ok = live & ~hot
        self.valid_mask &= ok.view(shape)
        self._mask_version += 1
        dtype = self.pixel.mean_.dtype
        self._radial = dict(
            p,
            s=p["s"].to(dtype),
            read=p["read"].to(dtype),
            weight=p["weight"].to(dtype),
            cap=ceiling.flatten().to(dtype),
            hot=hot.view(shape),
            rho=corr,
            n_lam=LAM_DECADES * LAM_PER_DECADE,
            n_u=int(round((U_MAX - U_MIN) / U_STEP)),
        )
        self._radial["table"] = None
        self._last = None
        self.pixel.n_.fill_(2)
        self.gain, self.read_var = float(g), float(read[ok].median())
        good = p["good"]
        frame_level = (R[use][:, good] * p["ring_info"][good]).sum(1)
        cv = float(frame_level.std() / frame_level.mean()) if n_use > 1 else 0.0
        # how much a frozen per-pixel variance (about the pixel's mean) would exceed v
        frozen = (S["xx"] / n - (S["x"] / n) ** 2).clamp_min(0.0)
        inflation = float(frozen[ok].sum() / v[ok].sum().clamp_min(1e-30))
        kappa_inf = 1.0 + 2.0 * sum(corr.values())
        return RadialFit(
            float(g),
            self.read_var,
            n_use,
            cv,
            inflation,
            int(hot.sum()),
            0.0,
            float(p["weight"][ok].median()),
            float((p["weight"][ok] > 0.5).to(f64).mean()),
            {f"{dy},{dx}": round(r, 4) for (dy, dx), r in corr.items()},
            kappa_inf,
            0 if dark is None else dark.n_frames,
        )

    @staticmethod
    def _cells(
        u: Tensor, mean: Tensor, read: Tensor, gain: float, n_lam: int, n_u: int
    ) -> Tensor:
        # table cell of every residual: log bin of the expected count, bin of u
        lam = (mean.clamp_min(0.0) + read / gain) / gain
        lb = (
            (torch.log10(lam.clamp_min(LAM_MIN)) - math.log10(LAM_MIN)) * LAM_PER_DECADE
        ).long()
        ub = ((u - U_MIN) / U_STEP).floor().long()
        return lb.clamp(0, n_lam - 1) * n_u + ub.clamp(0, n_u - 1)

    @staticmethod
    def _table(hist: Tensor, read: Tensor, gain: float, n_lam: int, n_u: int) -> dict:
        # per cell: the probability below it, above it and in it, whether the
        # empirical tail beyond the cell (and the row) is thick enough, and the
        # deviance residual at the cell centre for the cells where it is not
        dev = hist.device
        lam_c = LAM_MIN * 10 ** (
            (torch.arange(n_lam, device=dev, dtype=hist.dtype) + 0.5) / LAM_PER_DECADE
        )
        u_c = U_MIN + (torch.arange(n_u, device=dev, dtype=hist.dtype) + 0.5) * U_STEP
        # the deviance at the cell centre, with the batch's typical read variance
        r = float(read.median()) if read.numel() else 0.0
        off = r / gain
        mean = (lam_c * gain - off).clamp_min(0.0)[:, None]
        sd = (r + gain * mean).clamp_min(1e-12).sqrt()
        x = mean + u_c[None, :] * sd
        analytic = deviance_z(x, mean.expand_as(x), torch.full_like(x, r), gain)
        total = hist.sum(1, keepdim=True).clamp_min(1.0)
        below = hist.cumsum(1) - hist
        above = hist.sum(1, keepdim=True) - below - hist
        upper_mid = (above + 0.5 * hist) / total
        enough = torch.where(upper_mid < 0.5, above + hist, below + hist) >= TAIL_MIN
        enough &= hist.sum(1, keepdim=True) >= ROW_MIN
        return dict(
            below=below / total,
            above=above / total,
            mass=hist / total,
            enough=enough,
            analytic=analytic,
            empirical=float((hist * enough).sum() / hist.sum().clamp_min(1.0)),
        )

    @staticmethod
    def _photon_transfer(level: Tensor, var: Tensor) -> float:
        # OLS line through per-bin medians of (level, variance), as fit_photon_transfer
        qs = torch.quantile(
            level.float(), torch.linspace(0, 1, PTC_BINS + 1, device=level.device)
        )
        xs, ys = [], []
        for lo, hi in zip(qs[:-1], qs[1:]):
            sel = (level >= lo) & (level <= hi)
            if int(sel.sum()) >= PTC_MIN:
                xs.append(float(level[sel].median()))
                ys.append(float(var[sel].median()))
        if len(xs) >= 2:
            xm, ym = sum(xs) / len(xs), sum(ys) / len(ys)
            sxx = sum((x - xm) ** 2 for x in xs)
            if sxx > 0:
                b = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / sxx
                if b > 1e-6:
                    return b
        return float((var / level.clamp_min(1e-12)).median().clamp_min(1e-6))

    @staticmethod
    def _gain_through(level: Tensor, var: Tensor, read: Tensor, g0: float, iters: int = 4) -> float:
        # G of var = read + G level over pixels, the read variance known per pixel:
        # weighted least squares with weights 1 / (read + G level)^2 (a variance
        # estimate's own variance scales with its square), iterated from G = g0
        level, var, read = level.double(), var.double(), read.double()
        g = float(g0)
        for _ in range(iters):
            w = 1.0 / (read + g * level).clamp_min(1e-12) ** 2
            den = float((w * level * level).sum())
            if den <= 0:
                break
            g = float((w * level * (var - read)).sum()) / den
        if not g > 1e-6:
            return FrameRadialNoise._photon_transfer(level, var - read)
        return g

    # -- frame level -----------------------------------------------------------

    @torch.no_grad()
    def _frame_models(self, x: Tensor):
        # x (B, P) -> each frame's mean and variance (B, P), ring profile, level
        # against the reference profile and that level's Poisson uncertainty
        p = self._radial
        return _run_frame_background(
            x,
            p["s"],
            p["read"],
            p["gain"],
            p["bins"],
            p["n_bins"],
            p["cap"],
            p["good"],
            p["ring_info"],
            p["weight"],
            self._reference_profile,
            self.valid_mask,
        )

    @torch.no_grad()
    def prepare(self, batch: Tensor, views):
        """Fit the frame models of a stack of frames at once; :meth:`observe` then
        installs the one of each frame in ``views`` (the stack's frames, as they
        will be scored). Returns the stack's means and variances."""
        if self._radial is None:
            return None
        x = batch.reshape(batch.shape[0], -1).to(self._radial["s"])
        mean, var, prof, level, sigma = self._frame_models(x)
        lv, sg = level.tolist(), sigma.tolist()
        self._cache = [
            (weakref.ref(v), mean[k], var[k], prof[k], lv[k], sg[k])
            for k, v in enumerate(views)
        ]
        return mean, var

    @torch.no_grad()
    def observe(self, frame: Tensor) -> None:
        """Install the frame's mean and variance: from :meth:`prepare`'s cache, or
        fitted now."""
        if self._radial is None or frame.ndim != 2:
            return
        if self._last is not None and self._last() is frame:
            return
        for ref, mean, var, prof, level, sigma in getattr(self, "_cache", ()):
            if ref() is frame:
                break
        else:
            x = frame.reshape(1, -1).to(self._radial["s"])
            mean, var, prof, level, sigma = self._frame_models(x)
            mean, var, prof = mean[0], var[0], prof[0]
            level, sigma = float(level[0]), float(sigma[0])
        shape = self.pixel.mean_.shape
        self.pixel.mean_.copy_(mean.view(shape))
        self.pixel.M2_.copy_(var.view(shape))
        self.frame_profile = prof
        self.frame_scale = level
        self.frame_scale_sigma = sigma
        self._n_updates += 1
        self._last = weakref.ref(frame)

    def mf_scale(self, kernel: Tensor) -> float:
        """Background spread of a unit-energy matched filter ``kernel`` under the
        batch's neighbour correlations: ``sqrt(1 + 2 sum_d rho_d A_d)``, with
        ``A_d`` the kernel's autocorrelation at offset ``d``. Dividing the filter's
        response by it puts the response back on a unit scale."""
        rho = self._radial.get("rho") if self._radial else None
        if not rho:
            return 1.0
        # per kernel and batch fit: the fit replaces _radial and with it the cache
        cache = self._radial.setdefault("mf_scales", {})
        key = (kernel.data_ptr(), tuple(kernel.shape))
        if key in cache:
            return cache[key]
        k = kernel.detach().reshape(kernel.shape[-2:]).to("cpu", torch.float64)
        h, w = k.shape
        energy = float((k * k).sum())
        total = 1.0
        for (dy, dx), r in rho.items():
            a = k[: h - dy, max(0, -dx) : w - max(0, dx)]
            b = k[dy:, max(0, dx) : w - max(0, -dx)]
            total += 2.0 * r * float((a * b).sum()) / max(energy, 1e-30)
        cache[key] = math.sqrt(max(total, 1e-6))
        return cache[key]

    @torch.no_grad()
    def calibrated_z(self, frame: Tensor, mean: Tensor) -> Tensor:
        """Significance of every pixel of ``frame`` about ``mean``.

        The batch's noise table gives the probability below, above and at the
        pixel's value; ``z = Phi^-1(P(below) + U P(at))`` with ``U`` uniform (a
        randomised probability transform) is then exactly N(0, 1) under the
        background, continuous and symmetric even for counts of 0 and 1. A cell
        with a thin tail, and a residual beyond the table's range, takes the
        deviance residual instead.
        """
        p = self._radial
        t = p["table"]
        read = p["read"].view(mean.shape).to(mean)
        G = p["gain"]
        x = frame.to(mean)
        var = (read + G * mean.clamp_min(0.0)).clamp_min(1e-12)
        u = (x - mean) / var.sqrt()
        cell = self._cells(u, mean, read, G, p["n_lam"], p["n_u"]).flatten()
        rnd = torch.rand(
            cell.shape, generator=self._rng, device=cell.device, dtype=torch.float64
        )
        mass = t["mass"][cell]
        lower = t["below"][cell] + rnd * mass
        upper = t["above"][cell] + (1.0 - rnd) * mass
        z = torch.where(
            upper < 0.5,
            -torch.special.ndtri(upper.clamp_min(1e-300)),
            torch.special.ndtri(lower.clamp_min(1e-300)),
        )
        z = (
            torch.where(t["enough"][cell], z, t["analytic"][cell])
            .view(mean.shape)
            .to(mean)
        )
        outside = (u < U_MIN) | (u >= U_MAX)
        if bool(outside.any()):
            z = torch.where(outside, deviance_z(x, mean, read, G), z)
        return torch.where(self.valid_mask, z, torch.zeros_like(z))


_CORR_OFFSETS = ((0, 1), (1, 0), (1, 1), (1, -1))


def _box_sum_ref(x: Tensor, r: int) -> Tensor:
    shape = x.shape
    y = x.reshape(-1, 1, *shape[-2:])
    k = 2 * r + 1
    y = F.avg_pool2d(y, (k, 1), stride=1, padding=(r, 0), count_include_pad=True)
    y = F.avg_pool2d(y, (1, k), stride=1, padding=(0, r), count_include_pad=True)
    return (y * float(k * k)).reshape(shape)


def _ring_fit_ref(
    x: Tensor,
    s: Tensor,
    read: Tensor,
    cap: Tensor,
    valid: Tensor,
    bins: Tensor,
    n_bins: int,
    G: float,
    iters: int,
    huber_k: float,
):
    B = x.shape[0]
    flat = (bins[None, :] + n_bins * torch.arange(B, device=x.device)[:, None]).flatten()
    vf = valid.to(x.dtype)

    def ring_sum(v: Tensor) -> Tensor:
        out = torch.zeros(B * n_bins, dtype=x.dtype, device=x.device)
        return out.index_add_(0, flat, v.flatten()).view(B, n_bins)

    keep = vf * (x < cap).to(x.dtype)
    prof = ring_sum(x * keep) / ring_sum(s * keep).clamp_min(1e-12)
    for _ in range(iters):
        mean = s * prof[:, bins]
        var = (read + G * mean.clamp_min(0.0)).clamp_min(1e-12)
        d = deviance_z(x, mean, read, G)
        wgt = vf * torch.where(d > huber_k, huber_k / d.clamp_min(1e-12), 1.0)
        num = ring_sum(wgt * s * (x - mean) / var)
        den = ring_sum(wgt * s * s / var)
        prof = prof + torch.where(den > 0, num / den.clamp_min(1e-30), 0.0)
    mean = s * prof[:, bins]
    var = (read + G * mean.clamp_min(0.0)).clamp_min(1e-12)
    d = deviance_z(x, mean, read, G)
    wgt = vf * torch.where(d > huber_k, huber_k / d.clamp_min(1e-12), 1.0)
    return prof, mean, var, d, wgt


def _bragg_mask_ref(z: Tensor, w: Tensor, bragg_k: float, neighbour_k: float) -> Tensor:
    k = _RING3.to(z)
    num = F.conv2d((z * w).unsqueeze(1), k, padding=1).squeeze(1)
    den = F.conv2d(w[None, None], k, padding=1)[0, 0]
    core = (z > bragg_k) & (num / den.clamp_min(1.0) > neighbour_k)
    return F.max_pool2d(core.unsqueeze(1).to(z), 3, stride=1, padding=1).squeeze(1) > 0


def _local_of_ref(clipped: Tensor, m: Tensor, inner: int, outer: int) -> tuple[Tensor, Tensor]:
    st = torch.stack([clipped, clipped * clipped])
    sums = _box_sum_ref(st, outer) - _box_sum_ref(st, inner)
    mm = m[None, None]
    count = (_box_sum_ref(mm, outer) - _box_sum_ref(mm, inner))[0, 0].clamp_min(1.0)
    mean = sums[0] / count
    var = (sums[1] / count - mean * mean).clamp_min(0.0)
    return mean, var / count


def _correlations_ref(z: Tensor, ok: Tensor, pid: Tensor) -> Tensor:
    H, W = z.shape[-2:]
    rows = []
    for dy, dx in _CORR_OFFSETS:
        ya, yb = slice(0, H - dy), slice(dy, H)
        xa = slice(max(0, -dx), W - max(0, dx))
        xb = slice(max(0, dx), W - max(0, -dx))
        pair = ok[:, ya, xa] & ok[:, yb, xb]
        pair &= (pid[ya, xa] == pid[yb, xb]) & (pid[ya, xa] >= 0)
        za, zb = z[:, ya, xa], z[:, yb, xb]
        rows.append(
            torch.stack([(za * zb * pair).sum(), (za * za * pair).sum(), (zb * zb * pair).sum(), pair.sum()]).to(z.dtype)
        )
    return torch.stack(rows)


def _run_fit_pass(
    x: Tensor,
    s: Tensor,
    read: Tensor,
    cap: Tensor,
    fitmask: Tensor,
    bins: Tensor,
    n_bins: int,
    gain: float,
    valid_mask: Tensor,
    panel_map: Tensor,
    last: bool,
):
    supported = (
        x.is_cuda
        and x.dtype == torch.float32
        and not any(t.requires_grad for t in (x, s, read, cap))
    )
    kernel = select("radial_fit", supported)
    if kernel is not None:
        return kernel.run_fit_pass(
            x, s, read, cap, fitmask, bins, n_bins, gain, valid_mask, panel_map, last,
            RING_STEPS, HUBER_K, HOT_K, BRAGG_K, BRAGG_NEIGHBOUR_K, CLIP_K, RHO_CLIP,
            LOCAL_INNER, LOCAL_OUTER, _bragg_mask_ref, _local_of_ref, _correlations_ref,
        )
    dtype = x.dtype
    B, _ = x.shape
    H, W = valid_mask.shape
    s, read, cap = (t.to(dtype) for t in (s, read, cap))
    bins = bins.long()
    prof, mean, var, d, wgt = _ring_fit_ref(
        x, s, read, cap, fitmask, bins, int(n_bins), float(gain), RING_STEPS, HUBER_K
    )
    rb = prof[:, bins]
    e = x - mean
    empty = x.new_zeros(0)
    lone = local = rho = empty
    if last:
        d3 = (d * fitmask).view(B, H, W)
        bragg = _bragg_mask_ref(d3, valid_mask.to(dtype), BRAGG_K, BRAGG_NEIGHBOUR_K)
        lone = ((d3 > HOT_K) & ~bragg).flatten(1).to(dtype).sum(0)
        wgt = wgt * (~bragg).flatten(1).to(dtype)
    sums = torch.stack([
        (wgt * rb * e / var).sum(0),
        (wgt * rb * rb / var).sum(0),
        wgt.sum(0),
        (wgt * e * e).sum(0),
        (wgt * mean).sum(0),
        (wgt * x).sum(0),
        (wgt * x * x).sum(0),
    ])
    if last:
        sd = var.sqrt()
        m = valid_mask.to(dtype)
        clipped = torch.minimum(e.view(B, H, W), CLIP_K * sd.view(B, H, W)) * m
        ell, ell_var = _local_of_ref(clipped, m, LOCAL_INNER, LOCAL_OUTER)
        local = torch.stack([ell.flatten(1).sum(0), (ell * ell).flatten(1).sum(0), ell_var.flatten(1).sum(0)])
        z = ((e / sd).clamp(-RHO_CLIP, RHO_CLIP) * (wgt >= 1.0)).view(B, H, W)
        rho = _correlations_ref(z, (wgt >= 1.0).view(B, H, W), panel_map)
    return prof, sums, lone, local, rho


def _run_frame_background(
    x: Tensor,
    s: Tensor,
    read: Tensor,
    gain: float,
    bins: Tensor,
    n_bins: int,
    cap: Tensor,
    good: Tensor,
    ring_info: Tensor,
    weight: Tensor,
    reference_profile: Tensor,
    valid_mask: Tensor,
):
    supported = (
        x.is_cuda
        and x.dtype in (torch.float32, torch.float64)
        and not any(t.requires_grad for t in (x, s, read, cap, ring_info, weight, reference_profile))
    )
    kernel = select("frame_background", supported)
    if kernel is not None:
        return kernel.run_frame_background(
            x, s, read, gain, bins, n_bins, cap, good, ring_info, weight, reference_profile,
            valid_mask, FRAME_STEPS, HUBER_K, CLIP_K, LOCAL_INNER, LOCAL_OUTER,
        )
    dtype = x.dtype
    B, P = x.shape
    H, W = valid_mask.shape
    nb, G = int(n_bins), float(gain)
    s, read, cap, weight = (t.to(dtype) for t in (s, read, cap, weight))
    bins = bins.long()
    w = valid_mask.reshape(-1)
    prof, _, _, _, _ = _ring_fit_ref(x, s, read, cap, w, bins, nb, G, FRAME_STEPS, HUBER_K)
    ref = reference_profile.to(prof)
    info = ring_info.to(prof) * good
    level = (prof * info).sum(1) / (ref * info).sum().clamp_min(1e-30)
    prof = torch.where(good, prof, ref * level[:, None])
    prior = s * prof[:, bins]
    var = (read + G * prior.clamp_min(0.0)).clamp_min(1e-12)
    if B and P:
        m = valid_mask.to(dtype)
        e = (x - prior).view(B, H, W)
        sd = var.sqrt().view(B, H, W)
        clipped = torch.minimum(e, CLIP_K * sd) * m
        count = (_box_sum_ref(m[None, None], LOCAL_OUTER) - _box_sum_ref(m[None, None], LOCAL_INNER))[0, 0].clamp_min(1.0)
        ell = (_box_sum_ref(clipped, LOCAL_OUTER) - _box_sum_ref(clipped, LOCAL_INNER)) / count
        mean = prior + weight * ell.flatten(1)
    else:
        mean = prior.clone()
    photons = (prior * w).sum(1) / G if G > 0 else torch.zeros_like(level)
    sigma = torch.where(photons > 0, level / photons.clamp_min(1e-30).sqrt(), 0.0)
    return mean, var, prof, level, sigma
