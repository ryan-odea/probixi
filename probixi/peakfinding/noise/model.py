from __future__ import annotations

import math
import weakref
from typing import Iterable, Literal, Optional

import torch
from torch import Tensor, nn

from ...kernels import select

#: ADU^2; warmup variance <= this marks a dead pixel (stuck ~1e-13, live >= ~0.01)
DEAD_PIXEL_VAR = 1e-5
RADIAL_BIN_WIDTH = 2.0  # width of the radial annuli in pixels
ROBUST_K = 5.0  # clip level of the robust update in standard deviations
ROBUST_MIN_FRAMES = 4  # frames before the clip engages

# CrystFEL flag_* keys mapped to the test a good pixel passes
FLAG_TESTS = {
    "flag_lessthan": torch.ge,
    "flag_morethan": torch.le,
    "flag_equal": torch.ne,
}


def flag_regions(
    flags: Iterable[tuple], frame_size: tuple[int, int], device=None
) -> list[tuple[Tensor, str, float]]:
    # one region per distinct test so per panel entries cost one launch
    outside: dict[tuple, Tensor] = {}
    for rows, cols, key, value in flags:
        if (key, value) not in outside:
            outside[(key, value)] = torch.ones(
                frame_size, dtype=torch.bool, device=device
            )
        outside[(key, value)][rows, cols] = False
    return [(out, key, value) for (key, value), out in outside.items()]


def _integer_limit(key: str, value: float, top: int) -> Optional[int]:
    # integer whose FLAG_TESTS result is that of `value`; None where no pixel can fail
    if not math.isfinite(value):
        return None
    if key == "flag_equal":
        return min(int(value), top + 1) if value == int(value) else None
    limit = math.ceil(value) if key == "flag_lessthan" else math.floor(value)
    return max(-top, min(limit, top))


def value_ok(frame: Tensor, regions: list[tuple[Tensor, str, float]]) -> Tensor:
    ok = torch.ones_like(frame, dtype=torch.bool)
    whole = not frame.is_floating_point()
    if whole:
        # exact: single precision merges neighbouring values past 2^24
        unsigned = frame.dtype == torch.uint64
        wide = torch.iinfo(frame.dtype).bits > 16
        frame = frame.to(torch.int64 if wide else torch.int32)
        top = torch.iinfo(frame.dtype).max - 1
        if unsigned:  # past 2^63 - 1 the values wrap below 0
            frame = torch.where(frame < 0, top + 1, frame)
    for outside, key, value in regions:
        limit = _integer_limit(key, value, top) if whole else value
        if limit is not None:
            ok &= FLAG_TESTS[key](frame, limit) | outside
    return ok


class NoiseStats(nn.Module):
    # Streaming base; M2_ is the Welford sum of squares at decay 1, else EWMA variance

    mean_: Tensor
    M2_: Tensor
    n_: Tensor

    def __init__(
        self,
        stat_shape,
        mode: Literal["per_frame", "online"],
        decay: float,
        device: Optional[torch.device],
        dtype: torch.dtype,
    ):
        super().__init__()
        if mode not in ("online", "per_frame"):
            raise ValueError("mode must be 'online' or 'per_frame'")
        self.mode = mode
        self.decay = float(decay)
        self.register_buffer(
            "mean_", torch.zeros(stat_shape, dtype=dtype, device=device)
        )
        self.register_buffer("M2_", torch.zeros(stat_shape, dtype=dtype, device=device))
        self.register_buffer("n_", torch.zeros((), dtype=torch.long, device=device))

    @torch.no_grad()
    def update(self, frame: Tensor, mask: Optional[Tensor] = None) -> None:
        if self.mode == "per_frame":
            self.reset()
        x = self._project(self._coerce(frame), mask)
        self.n_ += 1
        if self.decay == 1.0:
            kernel = select(
                "noise",
                x.is_cuda
                and x.dtype == self.mean_.dtype == torch.float32
                and x.shape == self.mean_.shape
                and x.is_contiguous()
                and self.mean_.is_contiguous()
                and self.M2_.is_contiguous(),
            )
            if kernel is not None:
                kernel.update_stat(self, x)
                return
            # Welford (1962): delta * (x - new mean) avoids float32 cancellation
            delta = x - self.mean_
            self.mean_.add_(delta / self.n_)
            self.M2_.add_(delta * (x - self.mean_))
        else:
            # EWMA with alpha = max(decay, 1/n): a plain running mean until 1/n < decay
            a = (1.0 / self.n_.to(self.mean_.dtype)).clamp_min(self.decay)
            delta = x - self.mean_
            self.mean_.add_(a * delta)
            self.M2_.mul_(1.0 - a).add_((1.0 - a) * a * delta * delta)

    def reset(self) -> None:
        self.mean_.zero_()
        self.M2_.zero_()
        self.n_.zero_()

    def mean(self) -> Tensor:
        return self.mean_

    def var(self) -> Tensor:
        if self.decay == 1.0:
            return torch.where(
                self.n_ >= 2,
                self.M2_ / (self.n_ - 1).clamp_min(1),
                torch.zeros_like(self.mean_),
            )
        return self.M2_

    def std(self) -> Tensor:
        return self.var().clamp_min(0.0).sqrt()

    def _project(self, frame: Tensor, mask: Optional[Tensor]) -> Tensor:
        # Subclasses reduce the frame to stat_shape (bins, panels)
        return frame

    def _coerce(self, frame: Tensor) -> Tensor:
        if not isinstance(frame, Tensor):
            frame = torch.as_tensor(frame)
        if tuple(frame.shape) != self.frame_size:
            raise ValueError(
                f"frame shape {tuple(frame.shape)} != frame_size {self.frame_size}"
            )
        return frame.to(self.mean_)


from ._panel import PanelNoise, PanelSpec  # noqa: E402
from ._pixel import PixelNoise  # noqa: E402
from ._radial import RotationalNoise  # noqa: E402


class NoiseModel(nn.Module):
    """Running background model blending pixel, radial, and panel estimators.

    Each estimator keeps a running mean and variance over the frame stream, and
    :meth:`predict` blends their means. With ``robust_update``, each frame is clipped
    from above at ``mean + 5 sigma`` before it updates the statistics, which
    keeps Bragg peaks out of the variance that detection tests against. See
    docs/overview/peakfinding.md.

    Parameters
    ----------
    frame_size : tuple[int, int]
        Frame shape ``(rows, cols)``.
    mode : {"online", "per_frame"}
        ``online`` accumulates over the stream; ``per_frame`` resets before every frame.
    decay : float
        Forgetting weight in ``(0, 1]``, a memory of about ``1 / decay`` frames;
        ``1.0`` averages the whole stream.
    beam_center : tuple[float, float], optional
        Centre ``(row, col)`` of the radial annuli in pixels; the frame centre by
        default. Ignored when ``radial_radius`` is given.
    radial_radius : Tensor, optional
        ``(rows, cols)`` lab-frame distance of each pixel from the beam, in pixels.
    panels : PanelSpec, optional
        One ``(r0, r1, c0, c1)`` per panel; ``None`` is one panel spanning the frame.
    warmup_frames : int
        Frames before the dead-pixel mask is committed and the ``shrinkage`` blend
        reaches the pixel mean.
    robust_update : bool
        Clip each frame from above at ``mean + 5 sigma`` before it updates the
        statistics, from the fourth frame on; online mode only.
    valid_mask : Tensor, optional
        ``(rows, cols)`` static mask, True where a pixel is usable; applied from the
        first frame.
    value_flags : iterable of tuple, optional
        CrystFEL ``flag_lessthan``, ``flag_morethan``, and ``flag_equal`` tests as
        ``(rows, cols, key, value)``. A pixel that fails one on a frame takes its
        running mean on that frame.
    device, dtype
        Placement and precision of the statistics.

    Attributes
    ----------
    read_var, gain : float or None
        Photon-transfer fit ``var = read_var + gain * level``, set by
        :func:`fit_photon_transfer`.
    var_scale : float
        Scale on the per-pixel standard deviation that gives the calibrated
        background unit variance.
    calibrated_weights : dict or None
        Convex weights over ``pixel``, ``rotational``, and ``panel``, set by
        :meth:`CalibrationResult.apply`.
    """

    valid_mask: Tensor
    static_mask: Tensor

    def __init__(
        self,
        frame_size: tuple[int, int],
        mode: Literal["per_frame", "online"] = "online",
        decay: float = 1.0,
        beam_center: Optional[tuple[float, float]] = None,
        radial_radius: Optional[Tensor] = None,
        panels: Optional[PanelSpec] = None,
        warmup_frames: int = 16,
        robust_update: bool = True,
        valid_mask: Optional[Tensor] = None,
        value_flags: Iterable[tuple] = (),
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        if mode not in ("online", "per_frame"):
            raise ValueError("mode must be 'online' or 'per_frame'")
        if not 0.0 < decay <= 1.0:
            raise ValueError("decay must be in (0, 1]")
        if warmup_frames < 1:
            raise ValueError("warmup_frames must be >= 1")

        self.frame_size = tuple(int(s) for s in frame_size)
        self.mode = mode
        self.decay = float(decay)
        self.warmup_frames = int(warmup_frames)
        self.robust_update = bool(robust_update)
        self.robust_k = ROBUST_K
        self.robust_min_frames = ROBUST_MIN_FRAMES
        self.value_regions = flag_regions(value_flags, self.frame_size, device)

        self.pixel = PixelNoise(
            frame_size=frame_size, mode=mode, decay=decay, device=device, dtype=dtype
        )
        self.rotational = RotationalNoise(
            frame_size=frame_size,
            beam_center=beam_center,
            radius=radial_radius,
            bin_width=RADIAL_BIN_WIDTH,
            mode=mode,
            decay=decay,
            device=device,
            dtype=dtype,
        )
        self.panel = PanelNoise(
            frame_size=frame_size,
            panels=panels,
            mode=mode,
            decay=decay,
            device=device,
            dtype=dtype,
        )

        # static mask keeps bad pixels out of the radial and panel means from frame 1
        if valid_mask is not None:
            static = valid_mask.to(dtype=torch.bool, device=device)
            if tuple(static.shape) != self.frame_size:
                raise ValueError(
                    f"valid_mask shape {tuple(static.shape)} != frame_size "
                    f"{self.frame_size}"
                )
        else:
            static = torch.ones(self.frame_size, dtype=torch.bool, device=device)
        self.register_buffer("static_mask", static.clone())
        self.register_buffer("valid_mask", static.clone())

        self._mask_committed = False
        # frames seen; version bumped whenever valid_mask changes
        self._n_host = 0
        self._n_updates = 0
        self._mask_version = 0
        self.calibrated_weights: Optional[dict[str, float]] = None
        # None updates every source; pixel always updates (clip and mask read it)
        self.active_update_sources: Optional[set] = None
        self.var_scale: float = 1.0
        self.read_var: Optional[float] = None
        self.gain: Optional[float] = None

    @torch.no_grad()
    def _robust_clip(self, frame: Tensor) -> Tensor:
        # Upper clip at mean + k * sigma keeps peaks out of the stats that detect them
        if not self.robust_update or self.mode != "online":
            return frame
        if self._n_host < self.robust_min_frames:
            return frame
        frame = frame.to(self.pixel.mean_)
        std = self.pixel.std()
        cap = self.pixel.mean() + self.robust_k * std
        # leave pixels with no spread yet (std == 0) untouched
        return torch.where(std > 0, torch.minimum(frame, cap), frame)

    def _fused_pixel(self, frame: Tensor) -> bool:
        p = self.pixel
        return (
            self.mode == "online"
            and p.decay == 1.0
            and isinstance(frame, Tensor)
            and frame.is_cuda
            and frame.dtype == p.mean_.dtype == torch.float32
            and frame.shape == p.mean_.shape
            and frame.device == p.mean_.device
            and frame.is_contiguous()
            and not frame.requires_grad
            and p.mean_.is_contiguous()
            and p.M2_.is_contiguous()
        )

    # True for a model whose prediction depends on the frame being scored
    per_frame = False
    # per-pixel fill for missing or flagged values at load (batch.fit_batch)
    frame_fill: Optional[Tensor] = None

    def observe(self, frame: Tensor) -> None:
        # adapt the prediction to the frame before it is scored; a per-frame model overrides
        return

    def __getstate__(self):
        # masks remembered at load are weak references that belong to this process
        return {k: v for k, v in self.__dict__.items() if k != "_cleaned"}

    def remember_cleaned(self, frames: Iterable[Tensor], ok: Iterable[Tensor]) -> None:
        # frames cleaned at load and their masks, which clean returns instead of re-testing
        self._cleaned = [(weakref.ref(f), k) for f, k in zip(frames, ok)]

    def _cleaned_ok(self, frame: Tensor) -> Optional[Tensor]:
        for ref, ok in getattr(self, "_cleaned", ()):
            if ref() is frame:
                return ok
        return None

    @torch.no_grad()
    def clean(self, frame: Tensor) -> tuple[Tensor, Optional[Tensor]]:
        self.observe(frame)
        cached = self._cleaned_ok(frame)
        if cached is not None:
            return frame, cached
        if not self.value_regions:
            return frame, None
        frame = frame.to(self.pixel.mean_)
        ok = value_ok(frame, self.value_regions)
        return torch.where(ok, frame, self.pixel.mean_), ok

    @torch.no_grad()
    def update(self, frame: Tensor) -> None:
        frame = self.clean(frame)[0]
        if self.mode == "per_frame":
            self._soft_reset()
        kernel = select("noise", self._fused_pixel(frame))
        if kernel is not None:
            frame_for_stats = kernel.update_pixel(self, frame)
        else:
            frame_for_stats = self._robust_clip(frame)
            self.pixel.update(frame_for_stats)
        feed_mask = self.valid_mask
        active = self.active_update_sources
        if active is None or "rotational" in active:
            self.rotational.update(frame_for_stats, mask=feed_mask)
        if active is None or "panel" in active:
            self.panel.update(frame_for_stats, mask=feed_mask)
        self._n_host += 1
        self._n_updates += 1
        n = self._n_host
        if (
            self.mode == "online"
            and not self._mask_committed
            and n >= self.warmup_frames
        ):
            self._commit_mask()

    def set_active_update_sources(self, sources: Optional[Iterable[str]]) -> None:
        """Update only ``sources`` plus ``pixel`` per frame; ``None`` updates all."""
        if sources is None:
            self.active_update_sources = None
        else:
            self.active_update_sources = set(sources) | {"pixel"}

    def fit(self, frames: Iterable[Tensor]) -> "NoiseModel":
        for item in frames:
            if isinstance(item, Tensor) and item.ndim == 3:
                for frame in item:
                    self.update(frame)
            else:
                self.update(item)
        return self

    def diagnostics(self, frames: Iterable[Tensor], path, **kwargs):
        """Update the model on ``frames`` and write an animated GIF of its state.

        Each step of the animation follows one batch of frames and shows the standard
        error and mean of the background, its radial profile, and the mean absolute
        change of the pixel mean per batch.

        Parameters
        ----------
        frames : iterable of Tensor
            ``(H, W)`` frames or ``(B, H, W)`` batches; every frame updates the model.
        path : str or Path
            Output ``.gif``; parent directories are created.
        **kwargs
            ``batch_size`` (frames per step, default 15), ``fps``, ``dpi``,
            ``max_radius``, ``figsize``, and ``assemble`` with ``assembled_beam`` to
            draw an assembled detector image.

        Returns
        -------
        Path
            The written ``.gif`` path.
        """
        from ._diagnostics import animate_noise_diagnostics

        return animate_noise_diagnostics(self, frames, path, **kwargs)

    def _preset_weights(
        self, combination: Literal["pixel", "shrinkage", "calibrated"]
    ) -> dict[str, float]:
        if combination == "pixel":
            return {"pixel": 1.0}
        if combination == "shrinkage":
            # linear shrinkage from the radial mean to the pixel mean over warmup
            n = float(self._n_host)
            w = min(1.0, n / max(1.0, float(self.warmup_frames)))
            return {"pixel": w, "rotational": 1.0 - w}
        if combination == "calibrated":
            if self.calibrated_weights is None:
                raise ValueError("model not calibrated; call calibrate() first")
            return dict(self.calibrated_weights)
        raise ValueError(f"unknown combination: {combination!r}")

    @torch.no_grad()
    def predict(
        self,
        combination: Literal["pixel", "shrinkage", "calibrated"] = "shrinkage",
    ) -> dict[str, Tensor]:
        """Return the blended background mean and the pixel variance.

        Parameters
        ----------
        combination : {"pixel", "shrinkage", "calibrated"}
            Preset for the mean blend.

        Returns
        -------
        dict
            ``mean``, ``var``, and ``mask``, each ``(rows, cols)``. Under the
            ``calibrated`` preset the variance includes ``var_scale**2``.
        """
        sources = {
            "pixel": self.pixel,
            "rotational": self.rotational,
            "panel": self.panel,
        }
        weights = self._preset_weights(combination)
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("weights must sum to > 0")

        p = self.pixel
        kernel = select(
            "noise",
            p.decay == 1.0
            and p.mean_.is_cuda
            and p.mean_.dtype == torch.float32
            and p.mean_.is_contiguous()
            and p.M2_.is_contiguous(),
        )
        if kernel is not None:
            mean, var = kernel.predict_maps(
                self, weights, total, combination == "calibrated"
            )
            return {"mean": mean, "var": var, "mask": self.valid_mask}

        contributions = [
            (w / total) * sources[k].mean() for k, w in weights.items() if w > 0
        ]
        mean = (
            contributions[0]
            if len(contributions) == 1
            else torch.stack(contributions).sum(dim=0)
        )
        var = p.var()
        if combination == "calibrated":
            var = var * (self.var_scale**2)
        return {"mean": mean, "var": var, "mask": self.valid_mask}

    @torch.no_grad()
    def z_score(
        self,
        frame: Tensor,
        combination: Literal["pixel", "shrinkage", "calibrated"] = "shrinkage",
    ) -> Tensor:
        frame = self._coerce(frame)
        pred = self.predict(combination=combination)
        std = pred["var"].clamp_min(1e-12).sqrt()
        return torch.where(self.valid_mask, (frame - pred["mean"]) / std, 0.0)

    def reset(self) -> None:
        self.pixel.reset()
        self.rotational.reset()
        self.panel.reset()
        self._n_host = 0
        self.valid_mask.copy_(self.static_mask)
        self._mask_version += 1
        self._mask_committed = False

    def _soft_reset(self) -> None:
        self.pixel.reset()
        self.rotational.reset()
        self.panel.reset()
        self._n_host = 0

    @torch.no_grad()
    def _commit_mask(self) -> None:
        self.pixel.commit_dead_pixel_mask(tol=DEAD_PIXEL_VAR)
        self.valid_mask.copy_(self.pixel.valid_mask & self.static_mask)
        self._mask_version += 1
        self._mask_committed = True

    def _coerce(self, frame: Tensor) -> Tensor:
        if not isinstance(frame, Tensor):
            frame = torch.as_tensor(frame)
        if tuple(frame.shape) != self.frame_size:
            raise ValueError(
                f"frame shape {tuple(frame.shape)} != frame_size {self.frame_size}"
            )
        return frame.to(self.pixel.mean_)
