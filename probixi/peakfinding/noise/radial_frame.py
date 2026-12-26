from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from ...kernels import select
from ..peaks.neighborhood import _box_sum
from .calibrate import binned_line
from .model import NoiseModel
from .scale import FrameScale

__all__ = ["DarkFit", "FrameRadialNoise", "RadialFit", "RadialScale", "deviance_z"]

# Upper clip (sigma) on residuals entering the local evidence
CLIP_K = 5.0
# Valid pixels a ring needs for its own profile value
MIN_RING_PIXELS = 20
# Quantile bins of the photon-transfer fit, and pixels a bin needs
PTC_BINS, PTC_MIN = 24, 500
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

_RING3 = torch.ones(1, 1, 3, 3)
_RING3[0, 0, 1, 1] = 0.0


def deviance_z(x: Tensor, mean: Tensor, read: Tensor, gain: float) -> Tensor:
    # signed deviance residual under the shifted Poisson of mean, variance read + G mean
    off = read / gain
    lam = ((mean + off) / gain).clamp_min(1e-6)
    n = ((x + off) / gain).clamp_min(0.0)
    t = torch.where(n > 0, n * torch.log(n / lam), torch.zeros_like(n)) - (n - lam)
    return torch.sign(n - lam) * (2.0 * t.clamp_min(0.0)).sqrt()


def _photon_transfer(level: Tensor, var: Tensor) -> float:
    # slope of the binned photon-transfer line, else the median variance-to-level ratio
    if level.numel() == 0:
        raise ValueError("radial fit: no pixel varies across the fit frames")
    line = binned_line(level, var, PTC_BINS, PTC_MIN)
    if line is not None and line[1] > 1e-6:
        return float(line[1])
    return float((var / level.clamp_min(1e-12)).median().clamp_min(1e-6))


def _wide(device) -> torch.dtype:
    # dtype of the accumulated sums: MPS has no float64
    return torch.float32 if torch.device(device).type == "mps" else torch.float64


@dataclass
class RadialFit:
    # one file's fit; pixel_var_inflation: frozen per-pixel variance over the model's
    gain: float
    read_var_median: float
    n_frames: int
    level_cv: float
    pixel_var_inflation: float
    n_hot: int
    local_weight_median: float
    local_weight_above_half: float
    rho: dict
    sharing_factor: float
    n_dark: int = 0


@dataclass
class DarkFit:
    # per-pixel read variance (P,) from a file's dark frames
    read: Tensor
    n_frames: int
    median: float
    pixel_weight_median: float


class RadialScale:
    # per-frame fluence scale from the radial model, in place of ScaleReference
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
    # ring profile per frame over a per-file pixel model; a plain NoiseModel until fit_radial
    _radial: Optional[dict] = None
    _last = None

    @property
    def per_frame(self) -> bool:
        return self._radial is not None

    def __getstate__(self):
        # cached frame models are weak references that belong to this process
        state = super().__getstate__()
        state.pop("_cache", None)
        state.pop("_last", None)
        return state

    def reset(self) -> None:
        # refitting: plain running updates until fit_radial
        self._radial = None
        self._last = None
        self._cache = ()
        super().reset()

    @torch.no_grad()
    def dark_variance(
        self,
        frames: Callable[[list], tuple[Tensor, Tensor]],
        dark: list,
        batch: int = 16,
    ) -> Optional[DarkFit]:
        # per-pixel variance over the dark frames, shrunk toward its panel median
        if len(dark) < DARK_MIN:
            return None
        valid = self.valid_mask.flatten()
        f64 = _wide(valid.device)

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
        # s, G and r of one file; the last pass adds hot pixels, local weight and rho
        skip = skip or set()
        shape = self.valid_mask.shape
        H, W = shape
        bins = self.rotational.bin_idx.flatten()
        n_bins = int(bins.max()) + 1
        dev = bins.device
        f32, f64 = torch.float32, _wide(dev)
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
        g = _photon_transfer(c[seed], v0[seed]) if gain is None else float(gain)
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
        keys = ("num", "den", "w", "ee", "mu", "x", "xx")
        for step in range(steps):
            last = step == steps - 1
            total = torch.zeros((len(keys), vf64.numel()), dtype=f64, device=dev)
            S = dict(zip(keys, total.unbind(0)))
            fitmask = valid & ~hot & (p["s"] > S_MIN)
            if last:
                L = {k: torch.zeros_like(vf64) for k in ("l", "ll", "lv", "lone", "k")}
                rho = torch.zeros((len(_CORR_OFFSETS), 4), dtype=f64, device=dev)
            for idx, x in batches():
                # the batch's ring profiles and sums into the pass's totals
                prof_b, sums_b, lone_b, local_b, rho_b = _run_fit_pass(
                    x,
                    p["s"],
                    p["read"],
                    p["cap"],
                    fitmask,
                    bins,
                    n_bins,
                    p["gain"],
                    self.valid_mask,
                    pid,
                    last,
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
                g = _photon_transfer(level[live], v[live]) if gain is None else gain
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
                    for o, r in zip(_CORR_OFFSETS, acc)
                }
                self.rho_pairs = {o: int(r[3]) for o, r in zip(_CORR_OFFSETS, acc)}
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
        )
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
            float(p["weight"][ok].median()),
            float((p["weight"][ok] > 0.5).to(f64).mean()),
            {f"{dy},{dx}": round(r, 4) for (dy, dx), r in corr.items()},
            kappa_inf,
            0 if dark is None else dark.n_frames,
        )

    @staticmethod
    def _gain_through(
        level: Tensor, var: Tensor, read: Tensor, g0: float, iters: int = 4
    ) -> float:
        # G of var = read + G level with r known per pixel: WLS, weights 1 / var^2
        f64 = _wide(level.device)
        level, var, read = level.to(f64), var.to(f64), read.to(f64)
        g = float(g0)
        for _ in range(iters):
            w = 1.0 / (read + g * level).clamp_min(1e-12) ** 2
            den = float((w * level * level).sum())
            if den <= 0:
                break
            g = float((w * level * (var - read)).sum()) / den
        if not g > 1e-6:
            return _photon_transfer(level, var - read)
        return g

    @torch.no_grad()
    def _frame_models(self, x: Tensor):
        # x (B, P) -> mean, variance, ring profile, level and its Poisson sd per frame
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
        # frame models of a stack at once, cached for observe; returns means, variances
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
        # the frame's mean and variance into the pixel view, from the cache or fitted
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
        # filter response sd under neighbour correlations: sqrt(1 + 2 sum_d rho_d A_d)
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


def _ring_fit(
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
    # ring profiles of x (B, P): clipped ring means, then Huber-weighted Fisher steps
    B = x.shape[0]
    flat = (
        bins[None, :] + n_bins * torch.arange(B, device=x.device)[:, None]
    ).flatten()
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


def _bragg_mask(z: Tensor, w: Tensor, bragg_k: float, neighbour_k: float) -> Tensor:
    # coherent excess grown by one pixel: z and its neighbours' mean both high
    k = _RING3.to(z)
    num = F.conv2d((z * w).unsqueeze(1), k, padding=1).squeeze(1)
    den = F.conv2d(w[None, None], k, padding=1)[0, 0]
    core = (z > bragg_k) & (num / den.clamp_min(1.0) > neighbour_k)
    return F.max_pool2d(core.unsqueeze(1).to(z), 3, stride=1, padding=1).squeeze(1) > 0


def _local_mean(
    clipped: Tensor, m: Tensor, inner: int, outer: int
) -> tuple[Tensor, Tensor]:
    # clipped residual's mean over the local annulus, and that mean's sampling variance
    st = torch.stack([clipped, clipped * clipped])
    sums = _box_sum(st, outer) - _box_sum(st, inner)
    mm = m[None, None]
    count = (_box_sum(mm, outer) - _box_sum(mm, inner))[0, 0].clamp_min(1.0)
    mean = sums[0] / count
    var = (sums[1] / count - mean * mean).clamp_min(0.0)
    return mean, var / count


def _correlations(z: Tensor, ok: Tensor, pid: Tensor) -> Tensor:
    # sums of za zb, za^2, zb^2 and pairs per neighbour offset, within a panel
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
            torch.stack(
                [
                    (za * zb * pair).sum(),
                    (za * za * pair).sum(),
                    (zb * zb * pair).sum(),
                    pair.sum(),
                ]
            ).to(z.dtype)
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
    # one pass of the file fit over a batch: ring profiles and per-pixel sums
    supported = (
        x.is_cuda
        and x.dtype == torch.float32
        and not any(t.requires_grad for t in (x, s, read, cap))
    )
    kernel = select("radial_fit", supported)
    if kernel is not None:
        return kernel.run_fit_pass(
            x,
            s,
            read,
            cap,
            fitmask,
            bins,
            n_bins,
            gain,
            valid_mask,
            panel_map,
            last,
            RING_STEPS,
            HUBER_K,
            HOT_K,
            BRAGG_K,
            BRAGG_NEIGHBOUR_K,
            CLIP_K,
            RHO_CLIP,
            LOCAL_INNER,
            LOCAL_OUTER,
            _bragg_mask,
            _local_mean,
            _correlations,
        )
    dtype = x.dtype
    B, _ = x.shape
    H, W = valid_mask.shape
    s, read, cap = (t.to(dtype) for t in (s, read, cap))
    bins = bins.long()
    prof, mean, var, d, wgt = _ring_fit(
        x, s, read, cap, fitmask, bins, int(n_bins), float(gain), RING_STEPS, HUBER_K
    )
    rb = prof[:, bins]
    e = x - mean
    empty = x.new_zeros(0)
    lone = local = rho = empty
    if last:
        d3 = (d * fitmask).view(B, H, W)
        bragg = _bragg_mask(d3, valid_mask.to(dtype), BRAGG_K, BRAGG_NEIGHBOUR_K)
        lone = ((d3 > HOT_K) & ~bragg).flatten(1).to(dtype).sum(0)
        wgt = wgt * (~bragg).flatten(1).to(dtype)
    sums = torch.stack(
        [
            (wgt * rb * e / var).sum(0),
            (wgt * rb * rb / var).sum(0),
            wgt.sum(0),
            (wgt * e * e).sum(0),
            (wgt * mean).sum(0),
            (wgt * x).sum(0),
            (wgt * x * x).sum(0),
        ]
    )
    if last:
        sd = var.sqrt()
        m = valid_mask.to(dtype)
        clipped = torch.minimum(e.view(B, H, W), CLIP_K * sd.view(B, H, W)) * m
        ell, ell_var = _local_mean(clipped, m, LOCAL_INNER, LOCAL_OUTER)
        local = torch.stack(
            [
                ell.flatten(1).sum(0),
                (ell * ell).flatten(1).sum(0),
                ell_var.flatten(1).sum(0),
            ]
        )
        z = ((e / sd).clamp(-RHO_CLIP, RHO_CLIP) * (wgt >= 1.0)).view(B, H, W)
        rho = _correlations(z, (wgt >= 1.0).view(B, H, W), panel_map)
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
    # per-frame model of a stack: ring profile, mean with local term, variance, level
    supported = (
        x.is_cuda
        and x.dtype in (torch.float32, torch.float64)
        and not any(
            t.requires_grad
            for t in (x, s, read, cap, ring_info, weight, reference_profile)
        )
    )
    kernel = select("frame_background", supported)
    if kernel is not None:
        return kernel.run_frame_background(
            x,
            s,
            read,
            gain,
            bins,
            n_bins,
            cap,
            good,
            ring_info,
            weight,
            reference_profile,
            valid_mask,
            FRAME_STEPS,
            HUBER_K,
            CLIP_K,
            LOCAL_INNER,
            LOCAL_OUTER,
        )
    dtype = x.dtype
    B, P = x.shape
    H, W = valid_mask.shape
    nb, G = int(n_bins), float(gain)
    s, read, cap, weight = (t.to(dtype) for t in (s, read, cap, weight))
    bins = bins.long()
    w = valid_mask.reshape(-1)
    prof, _, _, _, _ = _ring_fit(x, s, read, cap, w, bins, nb, G, FRAME_STEPS, HUBER_K)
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
        ell, _ = _local_mean(clipped, m, LOCAL_INNER, LOCAL_OUTER)
        mean = prior + weight * ell.flatten(1)
    else:
        mean = prior.clone()
    photons = (prior * w).sum(1) / G if G > 0 else torch.zeros_like(level)
    sigma = torch.where(photons > 0, level / photons.clamp_min(1e-30).sqrt(), 0.0)
    return mean, var, prof, level, sigma
