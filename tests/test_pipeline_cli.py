from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import sim
import torch
from click.testing import CliRunner

import probixi.cli as cli
from probixi.indexer import IndexStream
from probixi.indexer.indexer import IndexResult, RefineConfig, SeedConfig
from probixi.io import CellParams, read_crystfel_cell, read_geometry
from probixi.io.geometry import EV_ANGSTROM
from probixi.peakfinding import PeakStream
from probixi.peakfinding.noise import CalibrationResult, ThresholdCalibration
from probixi.peakfinding.peaks import PeakResult
from probixi.probixi import Probixi

# small single-panel detector: enough on-frame bR reflections to index, tiny on CPU
DET = 256
CLEN = 0.10
PIXEL_SIZE = 150e-6
WAVELENGTH = 1.3
N_NOISE = 8  # seed/calibration frames (indices 0..N_NOISE-1)
N_PLANTED = 2  # planted indexable frames following the noise frames
# planted spots are dim and compact so blobs stay under the finder's size_max
PEAK_INTENSITY = 350.0
PSF_SIGMA = 1.0
CELL_FIXTURE = Path(__file__).parent / "fixtures" / "bR.cell"

# narrow seed/refine search so a full index is ~1s per frame on CPU
SEED = SeedConfig(n_directions=1500, n_spin=60, top_directions=12, max_candidates=32)
REFINE = RefineConfig(max_iters=150, reassign_every=10)


def _geom_text() -> str:
    # corner_x = corner_y = -bc puts the beam at the frame centre; res = 1 / pixel_size
    bc = (DET - 1) / 2.0
    return (
        f"clen = {CLEN}\n"
        f"photon_energy = {EV_ANGSTROM / WAVELENGTH}\n"
        f"res = {1.0 / PIXEL_SIZE}\n"
        "max_adu = 65535\n"
        "data = /entry/data/data\n"
        "0/min_fs = 0\n"
        "0/min_ss = 0\n"
        f"0/max_fs = {DET - 1}\n"
        f"0/max_ss = {DET - 1}\n"
        f"0/corner_x = {-bc}\n"
        f"0/corner_y = {-bc}\n"
        "0/fs = +1.0x +0.0y\n"
        "0/ss = +0.0x +1.0y\n"
    )


@pytest.fixture(scope="module")
def geom_path(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("pipeline") / "sim.geom"
    path.write_text(_geom_text(), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def pipeline_cell() -> CellParams:
    return read_crystfel_cell(CELL_FIXTURE)


@pytest.fixture(scope="module")
def planted_U() -> torch.Tensor:
    # near-identity rotation so coarse seeding recovers it quickly
    return sim.proper_rotation(0, max_angle_deg=8)


@pytest.fixture(scope="module")
def run_files(tmp_path_factory, geom_path, pipeline_cell, planted_U):
    # noise frames first (calibration), then N_PLANTED copies of one planted frame
    geom = read_geometry(geom_path).to_dict()
    frame, truth = sim.simulate_indexable_frame(
        geom,
        pipeline_cell,
        planted_U,
        peak_intensity=PEAK_INTENSITY,
        psf_sigma=PSF_SIGMA,
        seed=1,
    )
    noise = sim.simulate_noise_frames((DET, DET), N_NOISE, seed=100)
    planted = np.repeat(frame[None], N_PLANTED, axis=0)
    frames = np.concatenate([noise, planted], axis=0)
    h5_path, lst_path = sim.write_run(tmp_path_factory.mktemp("run"), frames)
    return lst_path, h5_path, truth


def _build_pipeline(lst_path, geom_path, cell_file=CELL_FIXTURE) -> Probixi:
    return Probixi(
        list_file=lst_path,
        geometry_file=geom_path,
        cell_file=cell_file,
        seed=SEED,
        refine=REFINE,
        warmup_frames=4,
    )


def _calibrated_pipeline(lst_path, geom_path, cell_file=CELL_FIXTURE) -> Probixi:
    px = _build_pipeline(lst_path, geom_path, cell_file)
    px.calibrate(n_seed=N_NOISE, target_noise_peaks=5.0)
    return px


def test_calibrate_returns_result_and_sets_threshold_calibration(run_files, geom_path):
    lst_path, _, _ = run_files
    px = _build_pipeline(lst_path, geom_path)
    assert px.threshold_calibration is None
    result = px.calibrate(n_seed=N_NOISE, target_noise_peaks=5.0)
    assert isinstance(result, CalibrationResult)
    assert result.kappa > 1.0
    assert 0.0 < result.prior_peak < 1.0
    assert result.var_scale > 0.0
    assert isinstance(px.threshold_calibration, ThresholdCalibration)
    assert px.calibration_summary["cell"][3:] == pytest.approx((90, 90, 120), abs=1)
    # calibrating installs the learned matched-filter threshold on the finder
    assert px.finder.mf_threshold == pytest.approx(px.threshold_calibration.threshold)


def test_calibrate_without_threshold_leaves_calibration_unset(run_files, geom_path):
    lst_path, _, _ = run_files
    px = _build_pipeline(lst_path, geom_path)
    result = px.calibrate(n_seed=N_NOISE, target_noise_peaks=None)
    assert isinstance(result, CalibrationResult)
    assert px.threshold_calibration is None


def test_peak_stream_yields_peak_results_with_detections(run_files, geom_path):
    lst_path, _, truth = run_files
    px = _calibrated_pipeline(lst_path, geom_path)
    stream = px.peak_stream(
        px.frames(start=N_NOISE, stop=N_NOISE + N_PLANTED),
        start_index=N_NOISE,
        estimate_scale=False,
    )
    assert isinstance(stream, PeakStream)
    results = list(stream)
    assert len(results) == N_PLANTED
    assert all(isinstance(r, PeakResult) for r in results)
    assert all(r.frame_index is not None for r in results)
    # a planted lattice frame yields many real peaks
    assert all(len(r) > 20 for r in results)


def test_peak_stream_recovers_planted_positions(run_files, geom_path):
    lst_path, _, truth = run_files
    px = _calibrated_pipeline(lst_path, geom_path)
    peaks = px.peak_stream(
        px.frames(start=N_NOISE, stop=N_NOISE + 1),
        start_index=N_NOISE,
        estimate_scale=False,
    ).collect_peaks()
    det = torch.tensor([[p.row, p.col] for p in peaks], dtype=torch.float32)
    assert det.shape[0] > 0
    matched = 0
    for target in truth.positions:
        if float(torch.linalg.vector_norm(det - target, dim=1).min()) < 2.0:
            matched += 1
    # most planted spots are recovered
    assert matched >= int(0.7 * truth.positions.shape[0])


def _radial_pipeline(lst_path, geom_path) -> Probixi:
    px = Probixi(
        list_file=lst_path,
        geometry_file=geom_path,
        cell_file=CELL_FIXTURE,
        seed=SEED,
        refine=REFINE,
        warmup_frames=4,
        radial_noise=True,
    )
    px.calibrate(n_seed=N_NOISE, target_noise_peaks=5.0)
    return px


def test_radial_stream_fits_on_a_random_draw_and_models_each_frame(
    run_files, geom_path
):
    from probixi.peakfinding.noise.radial_frame import FrameRadialNoise, RadialScale

    lst_path, _, truth = run_files
    px = _radial_pipeline(lst_path, geom_path)
    assert isinstance(px.noise, FrameRadialNoise) and px.noise.per_frame
    assert px.flux_variance is False
    assert isinstance(px._scale_ref, RadialScale)
    # the draw takes the whole run when it has fewer frames than radial_frames
    assert px.noise_fit.n_frames == N_NOISE + N_PLANTED
    frames = list(px.frames(start=N_NOISE, stop=N_NOISE + 1))
    peaks = px.peak_stream(frames, start_index=N_NOISE).collect_peaks()
    # the stream left the fitted constants alone and modelled the frame itself
    assert px.noise.per_frame
    det = torch.tensor([[p.row, p.col] for p in peaks], dtype=torch.float32)
    assert det.shape[0] > 0
    matched = sum(
        float(torch.linalg.vector_norm(det - t, dim=1).min()) < 2.0
        for t in truth.positions
    )
    assert matched >= int(0.7 * truth.positions.shape[0])


@pytest.mark.parametrize("radial", [True, False])
def test_no_tensor_is_double_precision(run_files, geom_path, radial):
    from torch.utils._python_dispatch import TorchDispatchMode

    doubles = set()

    class Watch(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for t in out if isinstance(out, (tuple, list)) else (out,):
                if isinstance(t, torch.Tensor) and t.dtype == torch.float64:
                    doubles.add(str(func))
            return out

    lst_path, _, _ = run_files
    with Watch():
        px = Probixi(
            list_file=lst_path,
            geometry_file=geom_path,
            cell_file=CELL_FIXTURE,
            seed=SEED,
            refine=REFINE,
            warmup_frames=4,
            radial_noise=radial,
        )
        px.calibrate(n_seed=N_NOISE, target_noise_peaks=5.0)
        frames = px.frames(start=N_NOISE, stop=N_NOISE + N_PLANTED)
        px.index_frame_stream(frames, start_index=N_NOISE).collect()
    assert not doubles


def test_radial_calibration_survives_torch_save(tmp_path, run_files, geom_path):
    # multi-GPU ranks load the calibrated pipeline from a torch.save file
    lst_path, _, _ = run_files
    px = _radial_pipeline(lst_path, geom_path)
    list(
        px.peak_stream(px.frames(start=N_NOISE, stop=N_NOISE + 1), start_index=N_NOISE)
    )
    path = tmp_path / "cal.pt"
    torch.save(px, path)
    back = torch.load(path, weights_only=False)
    assert back.noise.per_frame
    peaks = back.peak_stream(
        back.frames(start=N_NOISE, stop=N_NOISE + 1), start_index=N_NOISE
    ).collect_peaks()
    assert len(peaks) > 20


def test_radial_recalibration_refits_each_segment(run_files, geom_path):
    lst_path, _, _ = run_files
    px = _radial_pipeline(lst_path, geom_path)
    first = px.noise
    results = px.index_frame_stream(
        px.frames(start=0, stop=N_NOISE + N_PLANTED),
        batch_size=N_PLANTED,
        recalibrate_every=5,
    ).collect()
    assert len(results) == N_NOISE + N_PLANTED
    assert px.noise is not first and px.noise.per_frame
    # the last segment's fit drew only from that segment, clipped to the run
    assert px.noise_fit.n_frames == N_NOISE + N_PLANTED - 5


def test_cli_radial_stream_writes_crystals(tmp_path, run_files, geom_path):
    lst_path, _, _ = run_files
    out = tmp_path / "radial.stream"
    with pytest.warns(UserWarning, match="Stream output"):
        result = _cli_run(out, lst_path, geom_path, "--radial-noise")
    assert result.exit_code == 0, result.output
    assert "--- Begin crystal" in out.read_text()


def test_index_stream_yields_index_results_recovering_cell(
    run_files, geom_path, pipeline_cell
):
    lst_path, _, truth = run_files
    px = _calibrated_pipeline(lst_path, geom_path)
    stream = px.index_stream(
        px.frames(start=N_NOISE, stop=N_NOISE + N_PLANTED),
        batch_size=N_PLANTED,
        start_index=N_NOISE,
    )
    assert isinstance(stream, IndexStream)
    results = stream.collect()
    assert len(results) == N_PLANTED
    tgt_edges = sorted([pipeline_cell.a, pipeline_cell.b, pipeline_cell.c])
    for r in results:
        assert isinstance(r, IndexResult)
        assert r.frame_index in (N_NOISE, N_NOISE + 1)
        assert r.n_peaks > 0
        assert 0 < r.n_indexed <= r.n_peaks
        assert r.rmsd < 0.01
        assert r.A.shape == (3, 3)
        assert r.U.shape == (3, 3)
        assert torch.isfinite(r.A).all()
        # the recovered cell matches the planted bR target (sorted edges)
        edges = sorted([r.cell.a, r.cell.b, r.cell.c])
        assert all(abs(o - t) / t < 0.02 for o, t in zip(edges, tgt_edges))
        # merge-ready stream predicts and integrates the full lattice
        assert r.predicted_hkl is not None
        assert r.predicted_positions.shape[0] == r.predicted_hkl.shape[0]


def test_index_stream_stats_track_frames_hits_and_indexed(run_files, geom_path):
    lst_path, _, _ = run_files
    px = _calibrated_pipeline(lst_path, geom_path)
    stream = px.index_stream(
        px.frames(start=N_NOISE, stop=N_NOISE + N_PLANTED),
        batch_size=N_PLANTED,
        start_index=N_NOISE,
    )
    # funnel starts empty; the tap wrapper in Probixi.index_stream must not drop it
    assert stream.stats.frames == 0
    n = 0
    for _ in stream:
        n += 1
        assert stream.stats.frames >= stream.stats.hits >= stream.stats.indexed
    # every planted frame is a hit (many peaks) and indexes here
    assert stream.stats.frames == N_PLANTED
    assert stream.stats.hits == N_PLANTED
    assert stream.stats.indexed == n == N_PLANTED
    assert stream.stats.hit_rate == pytest.approx(1.0)
    assert stream.stats.index_rate_of_hits == pytest.approx(1.0)


def test_index_stream_requires_cell(run_files, geom_path):
    lst_path, _, _ = run_files
    px = _build_pipeline(lst_path, geom_path, cell_file=None)
    assert px.indexer is None
    with pytest.raises(RuntimeError):
        px.index_stream(px.frames(start=N_NOISE, stop=N_NOISE + 1)).collect()


def test_cli_indexing_run_writes_nonempty_stream(tmp_path, run_files, geom_path):
    lst_path, _, _ = run_files
    out = tmp_path / "indexed.stream"
    runner = CliRunner()
    result = runner.invoke(
        cli.main,
        [
            "-i",
            str(lst_path),
            "-g",
            str(geom_path),
            "-p",
            str(CELL_FIXTURE),
            "-o",
            str(out),
            "--seed-frames",
            str(N_NOISE),
            "--warmup-frames",
            "4",
            "--start",
            str(N_NOISE),
            "--stop",
            str(N_NOISE + N_PLANTED),
            "--batch-size",
            str(N_PLANTED),
        ],
    )
    assert result.exit_code == 0, result.output
    # the citation comes first (the bundled entry, as tests run offline)
    assert result.output.startswith(
        "If you use probixi, please cite:\n@inproceedings{o'dea2026probixi"
    )
    assert out.is_file()
    text = out.read_text()
    assert len(text) > 0
    assert "CrystFEL stream format" in text
    assert "--- Begin crystal" in text
    # a CrystFEL-recognised method so partialator doesn't reject the indexer list
    assert "indexed_by = fromfile" in text
    assert "Generated by probixi" in text


def _cli_run(out, lst_path, geom_path, *extra):
    return CliRunner().invoke(
        cli.main,
        [
            "-i", str(lst_path), "-g", str(geom_path), "-p", str(CELL_FIXTURE),
            "-o", str(out), "--seed-frames", str(N_NOISE), "--warmup-frames", "4",
            "--start", str(N_NOISE), "--stop", str(N_NOISE + N_PLANTED),
            "--batch-size", str(N_PLANTED), "--quiet", *extra,
        ],
    )  # fmt: skip


def test_cli_stream_takes_one_disk_and_says_so(tmp_path, run_files, geom_path):
    # a stream header states one disk, so the CLI integrates every reflection with it
    lst_path, _, _ = run_files
    out = tmp_path / "indexed.stream"
    with pytest.warns(
        UserWarning, match="Stream output: every reflection is integrated"
    ):
        result = _cli_run(out, lst_path, geom_path, "--int-radius", "2.5,4,7.5")
    assert result.exit_code == 0, result.output
    header = out.read_text().split("----- Begin chunk -----")[0]
    assert "indexamajig --integration=rings-cen --int-radius=2.5,4,7.5" in header


def test_cli_rejects_bad_disk_options(tmp_path, run_files, geom_path):
    lst_path, _, _ = run_files
    out = tmp_path / "indexed.stream"
    for extra in (
        ("--int-radius", "4,3,7"),
        ("--int-radius", "3,4"),
        ("--int-radius", "3,4,7", "--disk", "shell"),
    ):
        result = _cli_run(out, lst_path, geom_path, *extra)
        assert result.exit_code != 0 and "--int-radius" in result.output


def test_shell_disk_off_and_given_radii_fix_the_disk(run_files, geom_path):
    from probixi.indexer import IntegrateConfig

    lst_path, _, _ = run_files
    kw = dict(
        list_file=str(lst_path),
        geometry_file=str(geom_path),
        cell_file=str(CELL_FIXTURE),
    )
    q = torch.tensor([0.05, 0.2, 0.4])
    grown = (torch.tensor([0.0, 0.1, 0.3, float("inf")]), [2.0, 2.5, 3.5])

    px = Probixi(**kw)
    px.indexer._measured_radii = (2.0, 3.0, 6.87)
    px.indexer._radius_by_q = grown
    assert px.indexer._reflection_radii(q)[0].tolist() == [2.0, 2.5, 3.5]
    assert px.integration_recipe["shell_radii"] == [2.0, 2.5, 3.5]

    fixed = Probixi(**kw, integrate=IntegrateConfig(shell_disk=False))
    fixed.indexer._measured_radii = (2.0, 3.0, 6.87)
    fixed.indexer._radius_by_q = grown
    assert fixed.indexer._reflection_radii(q) == (2.0, 3.0, 6.87)
    assert fixed.integration_recipe["shell_radii"] is None
    assert fixed.integration_recipe["radii"] == (2.0, 3.0, 6.87)

    given = Probixi(
        **kw, integrate=IntegrateConfig(shell_disk=False, radii=(3.0, 4.0, 7.0))
    )
    given.indexer._measured_radii = (2.0, 3.0, 6.87)
    assert given.indexer._reflection_radii(q) == (3.0, 4.0, 7.0)
    assert given.integration_radii == (3.0, 4.0, 7.0)
    assert given.integration_recipe["radii"] == (3.0, 4.0, 7.0)


@pytest.mark.slow
def test_cli_multi_device_run_spawns_ranks_and_merges(tmp_path, run_files, geom_path):
    lst_path, _, _ = run_files
    out = tmp_path / "indexed.stream"
    result = CliRunner().invoke(
        cli.main,
        [
            "-i",
            str(lst_path),
            "-g",
            str(geom_path),
            "-p",
            str(CELL_FIXTURE),
            "-o",
            str(out),
            "--seed-frames",
            str(N_NOISE),
            "--warmup-frames",
            "4",
            "--start",
            str(N_NOISE),
            "--stop",
            str(N_NOISE + N_PLANTED),
            "--batch-size",
            "1",
            "--devices",
            "cpu,cpu",
            "--force-all",
        ],
    )
    assert result.exit_code == 0, result.output
    text = out.read_text()
    assert text.count("CrystFEL stream format") == 1
    assert "--- Begin crystal" in text
    serials = [
        int(ln.split(":")[1])
        for ln in text.splitlines()
        if ln.startswith("Image serial")
    ]
    assert serials == list(range(1, len(serials) + 1))
    assert not list(tmp_path.glob("indexed.stream.rank*"))


def test_cli_peaks_only_without_cell_writes_cxi_dir(tmp_path, run_files, geom_path):
    lst_path, _, _ = run_files
    out = tmp_path / "peaks_out"
    runner = CliRunner()
    result = runner.invoke(
        cli.main,
        [
            "-i",
            str(lst_path),
            "-g",
            str(geom_path),
            "-o",
            str(out),
            "--peaks-only",
            "--seed-frames",
            str(N_NOISE),
            "--warmup-frames",
            "4",
            "--start",
            str(N_NOISE),
            "--stop",
            str(N_NOISE + N_PLANTED),
        ],
    )
    assert result.exit_code == 0, result.output
    # --peaks-only exports a CXI peak set directory for 'indexamajig --peaks=cxi'
    assert out.is_dir()
    cxi_files = sorted(out.glob("*.cxi"))
    assert len(cxi_files) == 1
    cxi = cxi_files[0]
    lst = out / "peaks.lst"
    assert lst.read_text().strip() == str(cxi.resolve())
    # companion geometry carries the CXI peak-list keys
    geom_out = out / (geom_path.stem + "_cxi.geom")
    geom_text = geom_out.read_text()
    assert "peak_list = /entry_1/result_1" in geom_text
    assert "peak_list_type = cxi" in geom_text
    with h5py.File(cxi, "r") as f:
        npeaks = f["/entry_1/result_1/nPeaks"][:]
    # the planted frames contribute peaks
    assert int(npeaks.sum()) > 0


def test_cli_indexing_run_writes_duckdb(tmp_path, run_files, geom_path):
    duckdb = pytest.importorskip("duckdb")
    lst_path, _, _ = run_files
    out = tmp_path / "indexed.duckdb"
    runner = CliRunner()
    result = runner.invoke(
        cli.main,
        [
            "-i",
            str(lst_path),
            "-g",
            str(geom_path),
            "-p",
            str(CELL_FIXTURE),
            "-o",
            str(out),
            "--seed-frames",
            str(N_NOISE),
            "--warmup-frames",
            "4",
            "--start",
            str(N_NOISE),
            "--stop",
            str(N_NOISE + N_PLANTED),
            "--batch-size",
            str(N_PLANTED),
        ],
    )
    assert result.exit_code == 0, result.output
    assert out.is_file()
    conn = duckdb.connect(str(out), read_only=True)
    try:
        tables = {r[0] for r in conn.execute("SHOW TABLES").fetchall()}
        assert {"geometry", "cell", "frames", "reflections", "peaks"} <= tables
        # only the processed [start, stop) range is recorded, all indexed
        n_frames, n_indexed = conn.execute(
            "SELECT COUNT(*), SUM(indexed::INT) FROM frames"
        ).fetchone()
        assert n_frames == N_PLANTED
        assert n_indexed == N_PLANTED
        # the planted lattice integrates real reflections that join to frames
        joined = conn.execute(
            "SELECT COUNT(*) FROM reflections r JOIN frames f USING (frame_id)"
        ).fetchone()[0]
        assert joined > 0
        assert joined == conn.execute("SELECT COUNT(*) FROM reflections").fetchone()[0]
    finally:
        conn.close()


@pytest.fixture(scope="module")
def two_files(tmp_path_factory, geom_path, pipeline_cell, planted_U):
    # two files of one run, the second twice as bright, each with one planted frame
    geom = read_geometry(geom_path).to_dict()
    root = tmp_path_factory.mktemp("files")
    paths = []
    for k in range(2):
        frame, _ = sim.simulate_indexable_frame(
            geom,
            pipeline_cell,
            planted_U,
            peak_intensity=PEAK_INTENSITY,
            psf_sigma=PSF_SIGMA,
            seed=k + 1,
        )
        noise = sim.simulate_noise_frames((DET, DET), N_NOISE, seed=100 + k)
        frames = (k + 1) * np.concatenate([noise, frame[None]])
        paths.append(sim.write_run(root / str(k), frames)[0])
    lst = root / "run.lst"
    lst.write_text("".join(f"{p}\n" for p in paths))
    return lst


def _by_file(lst_path, geom_path) -> Probixi:
    return Probixi(
        list_file=lst_path,
        geometry_file=geom_path,
        cell_file=CELL_FIXTURE,
        seed=SEED,
        refine=REFINE,
        warmup_frames=4,
        radial_noise=True,
        by_file=True,
    )


def test_by_file_fits_each_file_and_calibrates_on_the_first(
    two_files, geom_path, monkeypatch
):
    monkeypatch.setattr("probixi.probixi.MIN_FILE_FRAMES", 1)
    n = N_NOISE + 1
    px = _by_file(two_files, geom_path)
    assert px._file_spans() == [(0, n), (n, 2 * n)]
    px.calibrate(n_seed=N_NOISE, target_noise_peaks=5.0)
    first = px.noise.gain
    results = px.index_frame_stream(range(3, 2 * n)).collect()
    assert [r.frame_index for r in results] == list(range(3, 2 * n))
    assert {r.frame_index for r in results if r.crystals} == {n - 1, 2 * n - 1}
    # the second file has a fit of its own: doubled frames have a doubled gain
    assert px.noise.gain == pytest.approx(2 * first, rel=0.2)
    # a file's frames score alike whatever came before it
    again = px.index_frame_stream(range(n, 2 * n)).collect()
    for a, b in zip(again, results[-n:]):
        assert a.n_peaks == b.n_peaks

    calibrated = []
    monkeypatch.setattr(
        px,
        "_recalibrate",
        lambda *a: calibrated.append(a) or setattr(px, "_calibration_boundary", a[0]),
    )
    px.peak_stream(range(0, 2 * n), recalibrate_every=n).count()
    assert calibrated == [(n, (n, 2 * n))]


def test_by_file_adds_files_until_they_hold_the_seed_frames(
    two_files, geom_path, monkeypatch
):
    monkeypatch.setattr("probixi.probixi.MIN_FILE_FRAMES", 1)
    n = N_NOISE + 1
    px = _by_file(two_files, geom_path)
    px.calibrate(n_seed=n + 2, target_noise_peaks=5.0)
    assert px.n_seed_frames == n + 2 and px.noise_fit.n_frames == 2 * n
    px.calibrate(n_seed=N_NOISE, target_noise_peaks=5.0)
    assert px.noise_fit.n_frames == n


def test_by_file_takes_small_files_together(two_files, geom_path):
    assert _by_file(two_files, geom_path)._file_spans() == [(0, 2 * (N_NOISE + 1))]


@pytest.mark.parametrize("extra", [(), ("--random-read",)])
def test_cli_passes_the_reading_mode_to_every_worker(
    tmp_path, two_files, geom_path, monkeypatch, extra
):
    import probixi.tools.multigpu as multigpu

    seen = {}
    monkeypatch.setattr(multigpu, "run_data_parallel", lambda *a, **k: seen.update(k))
    result = _cli_run(
        tmp_path / "o.duckdb", two_files, geom_path, "--devices", "cpu,cpu", *extra
    )
    assert result.exit_code == 0, result.output
    assert seen["by_file"] is (not extra) and seen["radial_noise"] is True


def test_cli_peaks_only_writes_duckdb(tmp_path, run_files, geom_path):
    duckdb = pytest.importorskip("duckdb")
    lst_path, _, _ = run_files
    out = tmp_path / "peaks.duckdb"
    runner = CliRunner()
    result = runner.invoke(
        cli.main,
        [
            "-i",
            str(lst_path),
            "-g",
            str(geom_path),
            "-o",
            str(out),
            "--peaks-only",
            "--seed-frames",
            str(N_NOISE),
            "--warmup-frames",
            "4",
            "--start",
            str(N_NOISE),
            "--stop",
            str(N_NOISE + N_PLANTED),
        ],
    )
    assert result.exit_code == 0, result.output
    # a .db with --peaks-only writes peaks into the database, not a CXI directory
    assert out.is_file()
    conn = duckdb.connect(str(out), read_only=True)
    try:
        n_peaks = conn.execute("SELECT COUNT(*) FROM peaks").fetchone()[0]
        assert n_peaks > 0
        # peaks-only: nothing indexed, no reflections
        assert conn.execute("SELECT SUM(indexed::INT) FROM frames").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM reflections").fetchone()[0] == 0
        # every peak joins back to a frame row carrying its peak count
        assert (
            conn.execute(
                "SELECT COUNT(*) FROM peaks p JOIN frames f USING (frame_id)"
            ).fetchone()[0]
            == n_peaks
        )
    finally:
        conn.close()


def test_cli_missing_cell_without_peaks_only_fails(tmp_path, run_files, geom_path):
    lst_path, _, _ = run_files
    out = tmp_path / "fail.stream"
    runner = CliRunner()
    result = runner.invoke(
        cli.main,
        [
            "-i",
            str(lst_path),
            "-g",
            str(geom_path),
            "-o",
            str(out),
            "--seed-frames",
            str(N_NOISE),
        ],
    )
    assert result.exit_code != 0
    import click

    assert isinstance(result.exception, (click.UsageError, SystemExit))
    assert "unit cell" in result.output


def test_pipeline_resolves_a_concrete_device_by_default(run_files, geom_path):
    # .to(None) is a silent no-op, so device=None would leave the run on CPU
    from probixi.probixi import auto_device

    lst_path, _, _ = run_files
    px = _build_pipeline(lst_path, geom_path)
    assert px.device is not None
    assert px.device == auto_device()
    assert px.indexer is not None and px.indexer.device == px.device


def test_pipeline_normalises_a_string_device(run_files, geom_path):
    lst_path, _, _ = run_files
    px = Probixi(
        list_file=lst_path,
        geometry_file=geom_path,
        cell_file=CELL_FIXTURE,
        device="cpu",
    )
    assert px.device == torch.device("cpu")


def _run_with_diffraction(tmp_path, geom_path, pipeline_cell, planted_U, n_planted):
    # Calibration samples frames at random, so diffracting frames must outnumber blanks
    geom = read_geometry(geom_path).to_dict()
    frame, _ = sim.simulate_indexable_frame(
        geom,
        pipeline_cell,
        planted_U,
        peak_intensity=PEAK_INTENSITY,
        psf_sigma=PSF_SIGMA,
        seed=1,
    )
    noise = sim.simulate_noise_frames((DET, DET), N_NOISE, seed=100)
    frames = np.concatenate([noise, np.repeat(frame[None], n_planted, axis=0)], axis=0)
    _, lst = sim.write_run(tmp_path / "diffraction", frames)
    return lst


def test_calibrate_measures_the_integration_radii(
    tmp_path, geom_path, pipeline_cell, planted_U
):
    # measured on diffracting frames outside the seed set, in increasing order
    lst_path = _run_with_diffraction(
        tmp_path, geom_path, pipeline_cell, planted_U, n_planted=20
    )
    px = _build_pipeline(lst_path, geom_path)
    assert px.indexer._measured_radii is None
    px.calibrate(n_seed=N_NOISE, target_noise_peaks=5.0)
    radii = px.indexer._measured_radii
    assert radii is not None
    assert 0 < radii[0] < radii[1] < radii[2]
    # a few-pixel spot, not the whole detector
    assert 1.0 <= radii[0] <= 12.0


def test_too_few_diffraction_frames_leave_the_radii_unmeasured(tmp_path, geom_path):
    # blank frames give no profile, so integration keeps FALLBACK_RADII
    from probixi.indexer.indexer import FALLBACK_RADII

    noise = sim.simulate_noise_frames((DET, DET), N_NOISE + 8, seed=101)
    _, lst = sim.write_run(tmp_path / "blank", noise)
    px = _build_pipeline(lst, geom_path)
    px.calibrate(n_seed=N_NOISE, target_noise_peaks=5.0)
    assert px.indexer._measured_radii is None
    assert px.indexer._radii() == FALLBACK_RADII


def test_blank_screen_withholds_only_empty_frames(tmp_path, geom_path):
    rng = np.random.default_rng(7)
    frames = rng.poisson(0.7, size=(N_NOISE + 8, DET, DET)).astype(np.float32)
    frames[-1] = 0.0
    _, lst = sim.write_run(tmp_path / "sparse", frames)
    px = _build_pipeline(lst, geom_path)
    px.calibrate(n_seed=N_NOISE, target_noise_peaks=5.0)
    assert px.screened_frames == []
    for _ in px.peak_stream(px.frames()):
        pass
    assert px.screened_frames == [len(frames) - 1]


def test_zero_frames_are_dropped_from_the_seed_draw(tmp_path, geom_path, monkeypatch):
    import probixi.probixi as pipeline

    rng = np.random.default_rng(8)
    frames = rng.poisson(0.7, size=(N_NOISE + 8, DET, DET)).astype(np.float32)
    frames[:3] = 0.0
    _, lst = sim.write_run(tmp_path / "zeros", frames)
    px = _build_pipeline(lst, geom_path)
    draws, source = [], pipeline._FrameSource
    monkeypatch.setattr(
        pipeline,
        "_FrameSource",
        lambda p, idx: draws.append(list(idx)) or source(p, idx),
    )
    px.calibrate(n_seed=len(frames) - 3, target_noise_peaks=5.0)
    # the first source holds every candidate, the seed takes the frames it read
    assert sorted(draws[1]) == list(range(3, len(frames)))


def test_a_seed_subset_reads_only_the_frames_its_pool_did_not_keep():
    import probixi.probixi as pipeline

    reads = []

    class Reader:
        dtype = torch.float32

        def _frames_at(self, idx):
            reads.append(list(idx))
            yield from (torch.full((2, 2), float(i)) for i in idx)

    pool = pipeline._FrameSource(Reader(), [1, 3, 5, 7])
    pool._cache = {i: torch.full((2, 2), float(i)) for i in (1, 5)}
    seed = pool.subset([1, 5, 7])
    assert [float(f[0, 0]) for f in seed] == [1.0, 5.0, 7.0]
    assert reads == [[7]]
