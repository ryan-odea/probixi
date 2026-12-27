"""The radial model's read variance from dark frames (shots without X-rays).

On bright frames a pixel's read variance is a few hundredths of its photon term,
below the sampling noise of its variance, so ``v - G level`` per pixel is that
noise (clamped at 0 for most pixels) and a frame without signal had almost no
variance. The read variance is now measured on the file's dark frames
(``FrameRadialNoise.dark_variance``), ``G`` fitted through it.
"""

from __future__ import annotations

import pytest
import torch

H, W = 48, 56
PANELS = [(0, 24, 0, 56), (24, 48, 0, 56)]
FLAGS = [(slice(None), slice(None), "flag_lessthan", -30000)]
G = 8.0  # ADU per photon


def _noise():
    from probixi.peakfinding.noise.radial_frame import FrameRadialNoise

    return FrameRadialNoise(
        (H, W), beam_center=(22.0, 30.0), panels=PANELS, value_flags=FLAGS
    )


def _read(g):
    # per-pixel read variance: the panels differ by 1.5x, pixels by about 20%, a few are noisy
    read = torch.full((H, W), 0.8, dtype=torch.float64)
    read[24:] = 1.2
    read = read * torch.exp(0.2 * torch.randn((H, W), generator=g, dtype=torch.float64))
    read[5, 7] = read[30, 40] = 20.0
    return read


def _dark(read, n, g):
    return (
        read.sqrt() * torch.randn((n, H, W), generator=g, dtype=torch.float64)
    ).float()


def test_dark_variance_recovers_the_pixels_and_leaves_out_photons_and_missing_values():
    from probixi.peakfinding.noise.radial_frame import DARK_PRIOR

    g = torch.Generator().manual_seed(11)
    read = _read(g)
    n = 200
    x = _dark(read, n, g)
    ok = torch.ones_like(x, dtype=torch.bool)
    x[3, 10, 10] += 5 * G  # a stray photon: far outside 6 sigma, left out
    x[[4, 9], 20, 20] += G
    x[7, 12:15, 30:33] = 999.0  # missing values, filled with something wild
    ok[7, 12:15, 30:33] = False
    noise = _noise()
    fit = noise.dark_variance(lambda idx: (x[list(idx)], ok[list(idx)]), list(range(n)))
    got = fit.view(H, W).double()
    # each pixel's own variance, pulled toward its panel's median by DARK_PRIOR of n frames
    w = (n - 1) / (n - 1 + DARK_PRIOR)
    expect = w * read + (1 - w) * torch.where(torch.arange(H)[:, None] < 24, 0.8, 1.2)
    rel = (got / expect - 1).abs()
    assert float(rel.median()) < 0.1 and float(rel.max()) < 0.5
    # the noisy pixels keep most of their noise; the photons and the missing block leave no trace
    assert float(got[5, 7]) > 0.8 * w * 20.0 and float(got[30, 40]) > 0.8 * w * 20.0
    for r, c in ((10, 10), (20, 20), (13, 31)):
        assert float(rel[r, c]) < 0.35, (r, c, float(got[r, c]), float(expect[r, c]))


def test_dark_variance_with_few_frames_takes_the_panels_and_needs_dark_min():
    from probixi.peakfinding.noise.radial_frame import DARK_MIN

    g = torch.Generator().manual_seed(12)
    read = _read(g)
    noise = _noise()
    x = _dark(read, DARK_MIN, g)
    ok = torch.ones_like(x, dtype=torch.bool)
    few = noise.dark_variance(
        lambda idx: (x[list(idx)], ok[list(idx)]), list(range(DARK_MIN))
    )
    got = few.view(H, W)
    # mostly the panel's median: the two panels stay apart, the pixels close to it
    top, bottom = float(got[:24].median()), float(got[24:].median())
    assert 1.2 < bottom / top < 1.8
    spread = (
        (got[:24] / top).flatten().quantile(torch.tensor([0.05, 0.95], dtype=got.dtype))
    )
    assert 0.8 < float(spread[0]) and float(spread[1]) < 1.3
    assert (
        noise.dark_variance(
            lambda idx: (x[list(idx)], ok[list(idx)]), list(range(DARK_MIN - 1))
        )
        is None
    )


def test_gain_through_a_known_read_variance():
    from probixi.peakfinding.noise.radial_frame import _gain_through

    g = torch.Generator().manual_seed(13)
    level = 0.5 + 20 * torch.rand(5000, generator=g, dtype=torch.float64)
    r = 0.05 + 0.1 * torch.rand(5000, generator=g, dtype=torch.float64)
    # exact on a line, whatever the weights
    assert _gain_through(level, r + 7.5 * level, r, 6.0) == pytest.approx(7.5, rel=1e-9)
    # and unbiased on noisy variances (each from 400 frames)
    noisy = (
        (r + 7.5 * level)
        * torch.distributions.Chi2(399.0).sample((5000,)).double()
        / 399.0
    )
    assert _gain_through(level, noisy, r, 6.0) == pytest.approx(7.5, rel=0.01)


class _Source:
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def stack(self, idx):
        return self.data[list(idx)]


def _file(g, read):
    # 40 bright frames, 3 weak (3% of the level: blank, not dark), 30 dark ones with a few
    # stray photons, a missing block in one dark frame
    yy, xx = torch.meshgrid(
        torch.arange(H, dtype=torch.float64),
        torch.arange(W, dtype=torch.float64),
        indexing="ij",
    )
    rr = ((yy - 22.0) ** 2 + (xx - 30.0) ** 2).sqrt()
    lam = 12.0 * torch.exp(-rr / 25.0) + 4.0  # photons per pixel
    kinds = ["bright"] * 40 + ["weak"] * 3 + ["dark"] * 30
    order = torch.randperm(len(kinds), generator=g).tolist()
    kinds = [kinds[i] for i in order]
    frames = []
    for k in kinds:
        level = {
            "bright": 0.8 + 0.4 * float(torch.rand((), generator=g)),
            "weak": 0.03,
            "dark": 0.0,
        }[k]
        x = (
            G * torch.poisson(lam * level, generator=g)
            if level > 0
            else torch.zeros(H, W, dtype=torch.float64)
        )
        frames.append(
            x + read.sqrt() * torch.randn((H, W), generator=g, dtype=torch.float64)
        )
    data = torch.stack(frames).float()
    dark = [i for i, k in enumerate(kinds) if k == "dark"]
    data[dark[0], 3, 4] += G
    data[dark[1], 40, 50] += 2 * G
    data[dark[2], 10:13, 20:23] = -32768.0
    return data, kinds


def test_fit_file_measures_the_read_variance_on_the_dark_frames():
    from probixi.peakfinding.noise.file_fit import fit_file

    g = torch.Generator().manual_seed(14)
    read = _read(g)
    data, kinds = _file(g, read)
    noise = _noise()
    fit = fit_file(noise, _Source(data))
    assert fit.dark == [i for i, k in enumerate(kinds) if k == "dark"]
    assert sorted(fit.blank) == [i for i, k in enumerate(kinds) if k != "bright"]
    p = noise._radial
    got = p["read"].view(H, W).double()
    ok = noise.valid_mask
    # the read variance is the dark frames', not the bright frames' intercept
    assert float((got[ok] / read[ok] - 1).abs().median()) < 0.2
    assert p["gain"] == pytest.approx(G, rel=0.05)
    # a dark frame's model: its variance is the read variance, its z unit
    dark = [i for i, k in enumerate(kinds) if k == "dark"][3:13]
    x = data[dark].reshape(len(dark), -1).to(p["s"])
    mean, var, *_ = noise._frame_models(x)
    m = ok.flatten()
    z2 = (x - mean)[:, m].double() ** 2 / var[:, m].double()
    assert 0.8 < float(z2.mean()) < 1.25
    assert float((var[:, m].double() / p["read"][m].double()).min()) >= 0.999


def test_fit_file_takes_every_frame_without_a_blank_level():
    from probixi.peakfinding.noise.file_fit import fit_file

    g = torch.Generator().manual_seed(14)
    data, _ = _file(g, _read(g))
    seen = []
    noise = _noise()
    real, noise.fit_radial = noise.fit_radial, lambda f, use, *a: seen.append(
        (len(use), *a[-2:])
    )
    fit = fit_file(noise, _Source(data), n_fit=50, blank=0.0, batch=4)
    assert fit.blank == fit.dark == [] and seen == [(len(data), 50, 4)]
    noise.fit_radial = real
    assert fit_file(noise, _Source(data), n_fit=50, batch=4).blank


def test_fit_file_without_dark_frames_keeps_the_pixel_intercepts():
    from probixi.peakfinding.noise.file_fit import fit_file
    from probixi.peakfinding.noise.radial_frame import FrameRadialNoise

    g = torch.Generator().manual_seed(15)
    read = _read(g)
    data, kinds = _file(g, read)
    bright = [i for i, k in enumerate(kinds) if k == "bright"]
    noise = _noise()
    calls = []
    real = FrameRadialNoise.dark_variance

    def spy(self, frames, dark, *a, **k):
        calls.append(list(dark))
        return real(self, frames, dark, *a, **k)

    FrameRadialNoise.dark_variance = spy
    try:
        fit = fit_file(noise, _Source(data[bright]))
    finally:
        FrameRadialNoise.dark_variance = real
    assert calls == [[]] and fit.dark == []
    p = noise._radial
    r = p["read"][noise.valid_mask.flatten()].double()
    # each pixel's own v - G mean, clamped at 0: the sampling noise of the bright frames' variance
    assert float(r.min()) == 0.0 and float((r == 0).double().mean()) > 0.2
    # the binned medians sit a little low (the median of a skewed variance estimate)
    assert p["gain"] == pytest.approx(G, rel=0.1)
