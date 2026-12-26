from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F


def _box_sum_pool(x, r):
    # the radial model's former box sum, two average pools times (2r+1)^2
    y = x.reshape(-1, 1, *x.shape[-2:])
    k = 2 * r + 1
    y = F.avg_pool2d(y, (k, 1), stride=1, padding=(r, 0), count_include_pad=True)
    y = F.avg_pool2d(y, (1, k), stride=1, padding=(0, r), count_include_pad=True)
    return (y * float(k * k)).reshape(x.shape)


@pytest.mark.parametrize("shape", [(37, 41), (3, 37, 41), (2, 3, 37, 41)])
def test_box_sum_takes_any_leading_dims(shape):
    from probixi.peakfinding.peaks.neighborhood import _box_sum

    x = torch.rand(shape, dtype=torch.float64)
    for r in (1, 4, 9):
        torch.testing.assert_close(_box_sum(x, r), _box_sum_pool(x, r))


def test_local_mean_is_the_clipped_annulus_mean():
    from probixi.peakfinding.noise.radial_frame import _local_mean

    torch.manual_seed(0)
    e = torch.randn(2, 30, 30, dtype=torch.float64)
    m = (torch.rand(30, 30) > 0.1).to(torch.float64)
    mean, var = _local_mean(e * m, m, 2, 4)
    i, j = 15, 12
    win = (slice(i - 4, i + 5), slice(j - 4, j + 5))
    ring = torch.ones(9, 9, dtype=torch.bool)
    ring[2:7, 2:7] = False
    vals = (e[0] * m)[win][ring]
    n = m[win][ring].sum()
    assert float(mean[0, i, j]) == pytest.approx(float(vals.sum() / n))
    assert float(var[0, i, j]) == pytest.approx(
        float(((vals**2).sum() / n - (vals.sum() / n) ** 2) / n)
    )


def test_photon_transfer_slope_on_a_line():
    from probixi.peakfinding.noise.radial_frame import _photon_transfer

    level = torch.linspace(1.0, 100.0, 50_000, dtype=torch.float64)
    assert _photon_transfer(level, 3.0 + 7.5 * level) == pytest.approx(7.5, rel=1e-6)
    # no usable bins: the median variance-to-level ratio
    assert _photon_transfer(level[:10], 2.0 * level[:10]) == pytest.approx(2.0)


def test_runs_map_file_frames_to_run_frames():
    from probixi.batch import _runs

    assert _runs([5, 6, 7, 20, 21, 3]) == [(0, 3, 5), (3, 5, 20), (5, 6, 3)]
    assert _runs([]) == []


def test_frame_range_and_segments_pick_files_and_their_calibration_file():
    from probixi.batch import _in_range, _segments

    entries = {f"f{k}": [(SimpleNamespace(n_frames=10), 10 * k)] for k in range(4)}
    chosen = _in_range(entries, (15, 32))
    assert list(chosen) == ["f1", "f2", "f3"]
    assert chosen["f1"] == list(range(15, 20)) and chosen["f3"] == [30, 31]
    assert list(_in_range(entries, None)) == ["f0", "f1", "f2", "f3"]
    # segments of 20 frames: a file takes the segment of its first frame in range
    seg = _segments(chosen, 20)
    assert seg == {"f1": (0, "f1"), "f2": (20, "f2"), "f3": (20, "f2")}
    assert set(_segments(chosen, None).values()) == {(0, "f1")}


def test_partly_filtered_chunk_is_unsupported():
    from probixi.io._compressed import Layout, Unsupported, _stored_raw

    layout = Layout(np.dtype("<u2"), (4, 4), ((2, ()), (1, (4,))), "Deflate")
    assert _stored_raw(layout, layout.frame_bytes, 0b11) is True
    assert _stored_raw(layout, 10, 0) is False
    with pytest.raises(Unsupported):
        _stored_raw(layout, 10, 0b01)
    with pytest.raises(Unsupported):
        _stored_raw(layout, 0, 0)


def test_null_scale_ignores_far_negative_values():
    from probixi.peakfinding.noise.calibrate import _empirical_null_central_matching

    g = torch.Generator().manual_seed(0)
    t = torch.randn(200_000, generator=g) + 0.3
    mu0, sigma0 = _empirical_null_central_matching(t)
    assert mu0 == pytest.approx(0.3, abs=0.01) and sigma0 == pytest.approx(
        1.0, abs=0.02
    )
    # 0.1% of values far below, as where the background model overshoots
    t[:200] = -5e5
    assert _empirical_null_central_matching(t)[1] == pytest.approx(1.0, abs=0.02)


@pytest.mark.parametrize(
    "dtype", [torch.uint32, torch.int32, torch.uint64, torch.uint16]
)
def test_flags_of_integer_frames_are_exact(dtype):
    from probixi.peakfinding.noise.model import flag_regions, value_ok

    top = torch.iinfo(dtype).max
    values = [0, 7, 8, top - 2, top - 1, top]
    frame = torch.from_numpy(
        np.array(values, dtype=str(dtype).removeprefix("torch.")).reshape(1, -1)
    )
    everywhere = (slice(None), slice(None))
    for key, limit, ok in [
        ("flag_morethan", 7.5, [v <= 7.5 for v in values]),
        ("flag_lessthan", 7.5, [v >= 7.5 for v in values]),
        ("flag_equal", 7, [v != 7 for v in values]),
        ("flag_equal", 7.5, [True] * 6),
        ("flag_morethan", float("inf"), [True] * 6),
    ]:
        region = flag_regions([(*everywhere, key, limit)], (1, 6))
        assert value_ok(frame, region)[0].tolist() == ok, (key, limit)
    if dtype != torch.uint64:  # neighbours past 2^24, one value in single precision
        region = flag_regions([(*everywhere, "flag_morethan", float(top - 2))], (1, 6))
        assert value_ok(frame, region)[0].tolist() == [True] * 4 + [False] * 2


@pytest.mark.parametrize("keep", [None, 5, 0])
def test_cpu_decoded_frames_are_decompressed_once(tmp_path, monkeypatch, keep):
    import h5py

    import probixi.io.device_file as df
    from probixi.io.fetch import FilePool

    data = np.random.default_rng(0).poisson(3.0, (9, 32, 16)).astype(np.int16)
    path = tmp_path / "deflate.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset(
            "d", data=data, chunks=(1, 32, 16), compression="gzip", shuffle=True
        )
    info = SimpleNamespace(
        dataset="d", events=None, placements=None, event_start=0, n_frames=9
    )
    if keep is not None:
        monkeypatch.setattr(df, "_keep_budget", lambda device: keep * data[0].nbytes)
    pool = FilePool([str(path)], budget=1 << 20)
    try:
        source = df.DeviceFile(next(iter(pool)), info, torch.device("cpu"), {}, None)
        assert source.mode == "h5py"
        read = []
        decode = source._decode_h5py
        monkeypatch.setattr(
            source, "_decode_h5py", lambda i: read.extend(i) or decode(i)
        )
        for want in ([0, 4, 8], range(9), [3, 3, 1], range(9)):
            got = source.decode(want)
            assert torch.equal(got, torch.from_numpy(data[list(want)]))
            got.zero_()  # a caller's changes never reach the kept frames
        if keep is None:
            assert sorted(read) == list(range(9))
        assert len(source._kept) == (9 if keep is None else keep)
        source.close()
        assert not source._kept
    finally:
        pool.close()
