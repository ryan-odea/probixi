from __future__ import annotations

import math

import numpy as np
import pytest
import sim
import torch

from probixi.io import read_geometry
from probixi.peakfinding.noise._radial import RotationalNoise
from probixi.peakfinding.noise.calibrate import (
    background_fluctuation_ratio,
    calibrate_noise,
    calibrate_threshold,
    fit_photon_transfer,
)
from probixi.peakfinding.noise.model import NoiseModel
from probixi.probixi import _lab_radius_map

DTYPE = torch.float32


def _frames(shape, n, *, background=100.0, noise_sigma=10.0, seed=0):
    arr = sim.simulate_noise_frames(
        shape, n, background=background, noise_sigma=noise_sigma, seed=seed
    )
    return [torch.from_numpy(f).to(DTYPE) for f in arr]


def test_update_recovers_background_mean_and_noise_variance():
    shape = (96, 96)
    background, noise_sigma, n = 100.0, 10.0, 40
    frames = _frames(shape, n, background=background, noise_sigma=noise_sigma, seed=1)
    # disable robust clipping: pure background, want the raw streaming estimate
    nm = NoiseModel(shape, mode="online", robust_update=False, dtype=DTYPE)
    nm.fit(frames)
    pred = nm.predict(combination="pixel")
    mean = pred["mean"]
    var = pred["var"]
    # SE of the mean is noise_sigma/sqrt(n); allow a few SE across all pixels.
    se_mean = noise_sigma / (n**0.5)
    assert float((mean - background).abs().mean()) < 5.0 * se_mean
    assert abs(float(mean.mean()) - background) < 2.0 * se_mean
    # var ~ sigma^2; mean over pixels concentrates by 1/sqrt(n).
    assert abs(float(var.mean()) - noise_sigma**2) < 0.1 * noise_sigma**2


def test_robust_update_not_inflated_by_bright_peaks():
    shape = (96, 96)
    background, noise_sigma, n = 100.0, 10.0, 40
    clean = sim.simulate_noise_frames(
        shape, n, background=background, noise_sigma=noise_sigma, seed=2
    )
    poisoned = clean.copy()
    # bright 3x3 hits start after warm-up, when the robust clip has a sigma to clip at
    rr, cc = 48, 48
    for i in range(10, n, 5):
        poisoned[i, rr - 1 : rr + 2, cc - 1 : cc + 2] = 50000.0

    robust = NoiseModel(shape, mode="online", robust_update=True, dtype=DTYPE)
    robust.fit([torch.from_numpy(f).to(DTYPE) for f in poisoned])
    naive = NoiseModel(shape, mode="online", robust_update=False, dtype=DTYPE)
    naive.fit([torch.from_numpy(f).to(DTYPE) for f in poisoned])

    rp = robust.predict(combination="pixel")
    npred = naive.predict(combination="pixel")
    # the naive estimate blows up at the poisoned pixel: mean and var explode
    assert float(npred["mean"][rr, cc]) > background + 100.0 * noise_sigma
    assert float(npred["var"][rr, cc]) > 1e4 * noise_sigma**2
    # the clip keeps var orders of magnitude below naive; one early hit leaks a little
    assert float(rp["mean"][rr, cc]) < background + 5.0 * noise_sigma
    assert float(rp["var"][rr, cc]) < 1e-3 * float(npred["var"][rr, cc])
    # an unpoisoned control pixel matches the clean background statistics
    assert abs(float(rp["mean"][10, 10]) - background) < 5.0 * noise_sigma
    assert abs(float(rp["var"][10, 10]) - noise_sigma**2) < 0.5 * noise_sigma**2


def test_bad_pixels_masked_after_warmup():
    shape = (96, 96)
    n = 24
    clean = sim.simulate_noise_frames(shape, n, seed=3)
    sat = (10, 20)  # forced saturated every frame -> zero variance
    dead = (70, 60)  # forced dead every frame -> zero variance
    frames = clean.copy()
    frames[:, sat[0], sat[1]] = sim.SATURATED_VALUE
    frames[:, dead[0], dead[1]] = sim.DEAD_VALUE

    nm = NoiseModel(shape, mode="online", warmup_frames=8, dtype=DTYPE)
    nm.fit([torch.from_numpy(f).to(DTYPE) for f in frames])

    mask = nm.predict(combination="pixel")["mask"]
    # saturated and dead pixels have zero spread -> masked out after warmup
    assert not bool(mask[sat[0], sat[1]])
    assert not bool(mask[dead[0], dead[1]])
    # a normal background pixel stays valid
    assert bool(mask[48, 48])


def test_calibrate_noise_whitens_background_and_is_deterministic():
    shape = (96, 96)
    frames = _frames(shape, 32, background=100.0, noise_sigma=10.0, seed=4)
    nm = NoiseModel(shape, mode="online", dtype=DTYPE)
    cal = calibrate_noise(nm, frames, rng_seed=7)
    cal.apply(nm)

    z = nm.z_score(frames[0], combination="calibrated")
    valid = nm.valid_mask
    zv = z[valid]
    assert abs(float(zv.mean())) < 0.15
    assert abs(float(zv.std()) - 1.0) < 0.15
    assert cal.kappa > 1.0
    assert 0.0 < cal.prior_peak < 1.0

    # deterministic for a fixed rng_seed
    nm2 = NoiseModel(shape, mode="online", dtype=DTYPE)
    cal2 = calibrate_noise(nm2, _frames(shape, 32, seed=4), rng_seed=7)
    assert cal2.kappa == cal.kappa
    assert cal2.prior_peak == cal.prior_peak
    assert cal2.var_scale == cal.var_scale
    assert cal2.weights == cal.weights


def test_calibrate_threshold_meets_target_and_stays_in_grid():
    shape = (96, 96)
    frames = _frames(shape, 32, background=100.0, noise_sigma=10.0, seed=5)
    nm = NoiseModel(shape, mode="online", dtype=DTYPE)
    calibrate_noise(nm, frames, rng_seed=0).apply(nm)

    target = 5.0
    grid_min, grid_max = 3.0, 8.0
    tc = calibrate_threshold(
        nm,
        frames,
        target_noise_peaks=target,
        threshold_grid_min=grid_min,
        threshold_grid_max=grid_max,
        rng_seed=0,
    )
    # signal-free frames: the achieved noise-blob rate meets the target
    assert tc.achieved_noise_peaks <= target
    assert grid_min <= tc.threshold <= grid_max
    assert tc.n_quiet_frames >= 4


def test_calibrate_threshold_counts_noise_on_the_mirrored_tail_of_hit_only_frames():
    shape = (192, 192)
    quiet = _frames(shape, 32, background=100.0, noise_sigma=10.0, seed=5)
    nm = NoiseModel(shape, mode="online", dtype=DTYPE)
    calibrate_noise(nm, quiet, rng_seed=0).apply(nm)
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    hits = []
    for f in quiet:  # spots on every frame: none quiet
        spots = np.zeros(shape, dtype=np.float32)
        for r, c in rng.uniform(10, 182, size=(10, 2)):
            spots += 300.0 * np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / 2.0)
        hits.append(f + torch.from_numpy(spots))
    ref = calibrate_threshold(nm, quiet, target_noise_peaks=5.0, rng_seed=0)
    tc = calibrate_threshold(nm, hits, target_noise_peaks=5.0, rng_seed=0)
    assert ref.n_quiet_frames >= 4 and ref.threshold > 3.0
    assert tc.n_quiet_frames == 0
    assert abs(tc.threshold - ref.threshold) <= 0.5


def test_decaying_noise_model_starts_as_a_running_average():
    nm = NoiseModel((8, 8), mode="online", decay=0.01, dtype=DTYPE)
    for k in range(5):
        nm.update(torch.full((8, 8), 100.0 + k, dtype=DTYPE))
    # an EWMA from zero would sit near 5 % of the level
    assert float(nm.pixel.mean().mean()) == pytest.approx(102.0, abs=1e-3)


def test_fit_photon_transfer_recovers_positive_gain():
    shape = (96, 96)
    # poisson-like data: mean varies across pixels and var ~ read_var + gain*mean.
    rng = np.random.Generator(np.random.PCG64(11))
    read_sigma, gain = 3.0, 2.0
    levels = rng.uniform(20.0, 400.0, size=shape).astype(np.float32)
    n = 32
    frames = []
    for i in range(n):
        sub = np.random.Generator(np.random.PCG64(100 + i))
        var = read_sigma**2 + gain * levels
        f = sub.normal(levels, np.sqrt(var)).astype(np.float32)
        frames.append(torch.from_numpy(f).to(DTYPE))

    nm = NoiseModel(shape, mode="online", robust_update=False, dtype=DTYPE)
    calibrate_noise(nm, frames, rng_seed=0).apply(nm)
    read_var, fit_gain = fit_photon_transfer(nm)
    assert read_var >= 0.0
    assert fit_gain > 0.0
    # gain is the dominant var-vs-level slope; should land in the right ballpark
    assert 0.5 * gain < fit_gain < 2.0 * gain
    assert nm.gain == fit_gain
    assert nm.read_var == read_var


def test_background_fluctuation_ratio_flags_shot_to_shot_level_changes():
    shape = (64, 64)
    rng = np.random.Generator(np.random.PCG64(5))
    level = np.linspace(100.0, 200.0, shape[1], dtype=np.float32)[None].repeat(64, 0)

    def ratio(scales):
        frames = [
            torch.from_numpy(rng.poisson(level * s).astype(np.float32)).to(DTYPE)
            for s in scales
        ]
        nm = NoiseModel(shape, mode="online", robust_update=False, dtype=DTYPE)
        calibrate_noise(nm, frames, rng_seed=0).apply(nm)
        return background_fluctuation_ratio(nm, frames, 2, 5)

    # steady exposure
    assert ratio(np.ones(32)) < 1.3
    # +-30 % shot-to-shot level
    assert ratio(rng.uniform(0.7, 1.3, 32)) > 1.5


def _folded_geom(tmp_path):
    # 4x4 panels stacked in ss, mirrored in the lab: (ss, fs) and (ss + 4, fs) share |r|
    lines = [
        "clen = 0.1",
        "photon_energy = 12398.0",
        "res = 13333.3",
        "data = /entry/data/data",
        "dim0 = %",
        "dim1 = ss",
        "dim2 = fs",
        "0/min_fs = 0",
        "0/max_fs = 3",
        "0/min_ss = 0",
        "0/max_ss = 3",
        "0/corner_x = 10.0",
        "0/corner_y = -1.5",
        "0/fs = +1.0x +0.0y",
        "0/ss = +0.0x +1.0y",
        "1/min_fs = 0",
        "1/max_fs = 3",
        "1/min_ss = 4",
        "1/max_ss = 7",
        "1/corner_x = -10.0",
        "1/corner_y = -1.5",
        "1/fs = -1.0x +0.0y",
        "1/ss = +0.0x +1.0y",
    ]
    path = tmp_path / "folded.geom"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_lab_radius_map_follows_panel_placement_not_array_index(tmp_path):
    geom = read_geometry(_folded_geom(tmp_path))
    R = _lab_radius_map(geom, (8, 4))
    assert R is not None and tuple(R.shape) == (8, 4)

    # panel 0 pixel (0, 0) sits at lab (+10.5, -1.0)
    assert float(R[0, 0]) == pytest.approx(math.hypot(10.5, 1.0), abs=1e-4)
    # mirror pairs: equal lab radius from array rows four apart
    for ss in range(4):
        for fs in range(4):
            assert float(R[ss, fs]) == pytest.approx(
                float(R[ss + 4, fs]), abs=1e-4
            ), f"({ss}, {fs}) and ({ss + 4}, {fs}) are mirror pixels"

    # the array radius lacks that symmetry, so the check above discriminates
    rr = torch.arange(8, dtype=torch.float32).view(-1, 1)
    cc = torch.arange(4, dtype=torch.float32).view(1, -1)
    array_r = torch.sqrt((rr - 3.5) ** 2 + (cc - 1.5) ** 2)
    assert float(array_r[0, 0]) != pytest.approx(float(array_r[4, 0]), abs=1e-4)


def test_rotational_noise_bins_on_supplied_radius(tmp_path):
    geom = read_geometry(_folded_geom(tmp_path))
    R = _lab_radius_map(geom, (8, 4))

    lab = RotationalNoise(frame_size=(8, 4), radius=R, bin_width=1.0)
    assert torch.equal(lab.bin_idx, torch.floor(R).long())
    # mirror pixels land in one annulus
    assert int(lab.bin_idx[0, 0]) == int(lab.bin_idx[4, 0])

    # without a radius map the annuli follow the array, which splits them
    array_only = RotationalNoise(frame_size=(8, 4), bin_width=1.0)
    assert int(array_only.bin_idx[0, 0]) != int(array_only.bin_idx[4, 0])


def test_rotational_noise_rejects_mismatched_radius_shape():
    with pytest.raises(ValueError, match="radius shape"):
        RotationalNoise(frame_size=(8, 4), radius=torch.zeros(4, 8))


def test_calibration_streams_a_sized_source_identically_to_a_list():
    shape = (96, 96)
    frames = _frames(shape, 32, background=100.0, noise_sigma=10.0, seed=5)

    class Source:
        passes = 0

        def __len__(self):
            return len(frames)

        def __iter__(self):
            self.passes += 1
            return iter(frames)

    src = Source()
    nm_list = NoiseModel(shape, mode="online", dtype=DTYPE)
    nm_src = NoiseModel(shape, mode="online", dtype=DTYPE)
    cal_list = calibrate_noise(nm_list, frames, rng_seed=0).apply(nm_list)
    cal_src = calibrate_noise(nm_src, src, rng_seed=0).apply(nm_src)
    assert (cal_src.kappa, cal_src.var_scale, cal_src.weights) == (
        cal_list.kappa,
        cal_list.var_scale,
        cal_list.weights,
    )
    tc_list = calibrate_threshold(nm_list, frames, rng_seed=0)
    tc_src = calibrate_threshold(nm_src, src, rng_seed=0)
    assert tc_src == tc_list
    assert src.passes == 3


def test_value_flagged_pixels_stay_out_of_the_stats_and_the_peak_mask():
    from probixi.peakfinding import PeakFinder

    shape = (48, 48)
    flags = [(slice(0, 48), slice(0, 48), "flag_lessthan", -30000)]
    nm = NoiseModel(shape, mode="online", warmup_frames=4, value_flags=flags)
    nm.fit(_frames(shape, 8))
    mean = nm.pixel.mean_.clone()
    frame = _frames(shape, 1, seed=9)[0]
    frame[9:12, 9:12] += 400.0  # one spot, so the frame yields a mask
    frame[20, 30] = -32768.0  # an intermittent error pixel
    nm.update(frame)
    assert abs(float(nm.pixel.mean_[20, 30] - mean[20, 30])) < 1e-3
    (res,) = list(PeakFinder(nm).peak_stream([frame]))
    assert not bool(res.valid_mask[20, 30]) and bool(res.valid_mask[20, 31])


def test_grouped_value_flags_match_one_test_per_entry():
    from probixi.peakfinding.noise.model import FLAG_TESTS, flag_regions, value_ok

    shape = (40, 64)
    panels = [
        (slice(r, r + 20), slice(c, c + 16)) for r in (0, 20) for c in range(0, 64, 16)
    ]
    flags = [(r, c, "flag_morethan", 900) for r, c in panels]
    flags += [(slice(5, 30), slice(10, 50), "flag_morethan", 500)]
    flags += [(r, c, "flag_lessthan", -5) for r, c in panels[:3]]
    flags += [(slice(0, 40), slice(0, 64), "flag_equal", 7)]
    g = torch.Generator().manual_seed(3)
    frames = torch.randint(-20, 1000, (2, *shape), generator=g).to(DTYPE)
    frames[0, 3, 3], frames[1, 8, 20], frames[0, 30, 60] = float("nan"), 7.0, 7.0
    ref = torch.ones_like(frames, dtype=torch.bool)
    for rows, cols, key, value in flags:
        ref[..., rows, cols] &= FLAG_TESTS[key](frames[..., rows, cols], value)
    assert len(flag_regions(flags, shape)) == 4
    assert torch.equal(value_ok(frames, flag_regions(flags, shape)), ref)


def _poisson_frames(shape, n, lam=0.3, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [
        torch.poisson(torch.full(shape, float(lam)), generator=g).to(DTYPE)
        for _ in range(n)
    ]


def test_calibrate_threshold_uses_the_quietest_frames_on_skewed_low_count_noise():
    """Poisson noise at a fraction of a count: no frame passes the Gaussian extreme and
    the mirrored tail under-counts, so the quietest frames set the threshold; the
    noise-blob target then holds on the positive tail, with or without spots."""
    shape = (192, 192)
    quiet = _poisson_frames(shape, 32, lam=0.3, seed=7)
    nm = NoiseModel(shape, mode="online", dtype=DTYPE)
    calibrate_noise(nm, quiet, rng_seed=0).apply(nm)
    tc = calibrate_threshold(nm, quiet, target_noise_peaks=5.0, rng_seed=0)
    assert tc.tail_ratio > 1.5 and tc.n_quiet_frames >= 4
    assert tc.achieved_noise_peaks <= 5.0
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    hits = []
    for f in quiet:
        spots = np.zeros(shape, dtype=np.float32)
        for r, c in rng.uniform(10, 182, size=(10, 2)):
            spots += 30.0 * np.exp(-((yy - r) ** 2 + (xx - c) ** 2) / 2.0)
        hits.append(f + torch.from_numpy(spots))
    th = calibrate_threshold(nm, hits, target_noise_peaks=5.0, rng_seed=0)
    assert abs(th.threshold - tc.threshold) <= 0.5


def test_calibrate_threshold_default_budget_scales_with_the_valid_pixels():
    """Without a target the budget is 1.25 per million valid pixels, at least one."""
    from probixi.peakfinding.noise.calibrate import NOISE_PEAKS_PER_MPX

    shape = (96, 96)
    frames = _frames(shape, 32, background=100.0, noise_sigma=10.0, seed=5)
    nm = NoiseModel(shape, mode="online", dtype=DTYPE)
    calibrate_noise(nm, frames, rng_seed=0).apply(nm)
    tc = calibrate_threshold(nm, frames, rng_seed=0)
    assert tc.target_noise_peaks == max(1.0, round(NOISE_PEAKS_PER_MPX * 96 * 96 / 1e6))
    assert tc.achieved_noise_peaks <= tc.target_noise_peaks


def test_warmup_masks_stuck_pixels_whose_variance_is_only_rounding():
    """A pixel stuck at a constant level, whose float32 variance is rounding residue
    rather than zero, is masked with the dead ones; a live low-count pixel is not."""
    shape = (32, 32)
    frames = _frames(shape, 40, background=100.0, noise_sigma=10.0, seed=3)
    for i, f in enumerate(frames):
        f[5, 7] = 12.0 + 1e-6 * (i % 2)  # stuck: float32 variance ~2e-13
        f[9, 9] = 1.0 if i == 0 else 0.0  # one count in the warmup: variance ~0.02
    nm = NoiseModel(shape, mode="online", warmup_frames=len(frames), dtype=DTYPE)
    for f in frames:
        nm.update(f)
    assert not bool(nm.valid_mask[5, 7])
    assert bool(nm.valid_mask[9, 9]) and bool(nm.valid_mask[0, 0])


def test_per_frame_prediction_follows_each_frame():
    from probixi.peakfinding.peaks.peakfinder import PeakFinder

    shape = (48, 48)
    nm = NoiseModel(shape, mode="per_frame", dtype=DTYPE)
    finder = PeakFinder(nm)
    nm.update(torch.full(shape, 100.0, dtype=DTYPE))
    first = finder._pred()["mean"].clone()
    nm.update(torch.full(shape, 300.0, dtype=DTYPE))
    second = finder._pred()["mean"]
    assert float(first.mean()) == pytest.approx(100.0, rel=1e-4)
    assert float(second.mean()) == pytest.approx(300.0, rel=1e-4)
