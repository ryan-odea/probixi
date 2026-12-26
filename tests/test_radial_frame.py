"""The per-frame radial background model, its ring kernel and the calibration helpers."""

from __future__ import annotations

import pytest
import torch

from probixi.kernels import use_engine
from probixi.peakfinding.noise.calibrate import _empirical_null_central_matching
from probixi.peakfinding.noise.file_fit import fit_file
from probixi.peakfinding.noise.radial_frame import (
    FrameRadialNoise,
    _photon_transfer,
    _ring_sums,
)

H, W = 48, 56
GAIN = 6.0


class _Stack:
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def stack(self, idx):
        return self.data[list(idx)]


def _fitted(n: int, device: str):
    g = torch.Generator().manual_seed(21)
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    lam = 10.0 * torch.exp(-torch.hypot(yy - 22.0, xx - 30.0) / 24.0) + 3.0
    level = 0.7 + 0.6 * torch.rand(n, 1, 1, generator=g)
    x = GAIN * torch.poisson(lam * level, generator=g)
    x = (x + 0.8 * torch.randn(x.shape, generator=g)).to(device)
    panels = [(0, 24, 0, W), (24, H, 0, W)]
    noise = FrameRadialNoise(
        (H, W), beam_center=(22.0, 30.0), panels=panels, device=device
    )
    return x, level.flatten(), noise, fit_file(noise, _Stack(x))


def test_each_frame_gets_its_own_background_and_level():
    x, level, noise, fit = _fitted(40, "cpu")
    assert fit.radial.gain == pytest.approx(GAIN, rel=0.15)
    scales = []
    for frame in x:
        clean, ok = noise.clean(frame)
        assert torch.equal(clean, frame) and bool(ok.all())
        z = noise.z_score(frame, combination="pixel")[noise.valid_mask]
        assert abs(float(z.mean())) < 0.1 and float(z.std()) == pytest.approx(
            1.0, abs=0.1
        )
        scales.append(noise.frame_scale[0])
    ratio = torch.tensor(scales) / level
    assert float(ratio.std() / ratio.mean()) < 0.03


@pytest.mark.cuda
def test_ring_kernel_matches_reference():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    x, _, noise, _ = _fitted(12, "cuda")
    x, mask, p = x.flatten(1), noise.valid_mask.flatten(), noise._radial
    prof = None
    for _ in range(2):  # the clipped means, then a Fisher step from them
        with use_engine("reference"):
            want = _ring_sums(x, p, mask, prof)
        with use_engine("accelerated"):
            got = _ring_sums(x, p, mask, prof)
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-3)
        prof = want[:, 0] / want[:, 1].clamp_min(1e-12)


def test_photon_transfer_slope_on_a_line():
    level = torch.linspace(1.0, 100.0, 50_000)
    assert _photon_transfer(level, 3.0 + 7.5 * level) == pytest.approx(7.5, rel=1e-3)
    # no usable bins: the median variance-to-level ratio
    assert _photon_transfer(level[:10], 2.0 * level[:10]) == pytest.approx(2.0)


def test_null_scale_ignores_far_negative_values():
    t = torch.randn(200_000, generator=torch.Generator().manual_seed(0)) + 0.3
    mu0, sigma0 = _empirical_null_central_matching(t)
    assert mu0 == pytest.approx(0.3, abs=0.01)
    assert sigma0 == pytest.approx(1.0, abs=0.02)
    # 0.1% of values far below, as where the background model overshoots
    t[:200] = -5e5
    assert _empirical_null_central_matching(t)[1] == pytest.approx(1.0, abs=0.02)


def test_the_threshold_is_calibrated_on_the_statistic_the_search_uses():
    # too little variance in the model: the null of T is the search's own, scale included
    from probixi.peakfinding import PeakFinder, calibrate_noise, calibrate_threshold

    x, _, noise, _ = _fitted(40, "cpu")
    x = x.mean(0) + 1.3 * (x - x.mean(0))
    finder = PeakFinder(noise, matched_filter=True)
    calibrate_noise(noise, x).apply(noise, finder)
    assert noise.var_scale > 1.1
    tc = calibrate_threshold(noise, x, finder=finder)
    scores = [finder.score(noise.clean(f)[0]) for f in x]
    t = torch.cat([s["mf_max"][noise.valid_mask] for s in scores])
    assert float(t.median()) == pytest.approx(tc.mu0, abs=1e-6)
