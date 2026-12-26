from __future__ import annotations

import importlib

import pytest
import torch
from click.testing import CliRunner

import probixi.cli as cli

cli_main = importlib.import_module(
    "probixi.cli.main"
)  # the module; probixi.cli.main is the command


@pytest.fixture
def inputs(tmp_path):
    # the options check that these exist; the faked paths never read them
    paths = {}
    for name in ("run.lst", "det.geom", "x.cell"):
        (tmp_path / name).write_text("")
        paths[name] = str(tmp_path / name)
    return tmp_path, [
        "-i",
        paths["run.lst"],
        "-g",
        paths["det.geom"],
        "-p",
        paths["x.cell"],
    ]


@pytest.mark.parametrize(
    "extra",
    [["-o", "out.stream"], ["-o", "out.db", "--start", "5", "--stop", "9"],
     ["-o", "out.db", "--recalibrate-every", "100"]],
)  # fmt: skip
def test_every_indexing_option_reads_file_by_file(inputs, monkeypatch, extra):
    import probixi.batch as batch
    import probixi.tools.multigpu as multigpu

    seen = {}
    monkeypatch.setattr(batch, "run_parallel", lambda *a, **kw: seen.update(kw) or
                        dict(indexed=0, seconds=0.0, merge_s=0.0, workers=[]))  # fmt: skip
    monkeypatch.setattr(
        multigpu, "run_data_parallel", lambda *a, **kw: seen.update(random=1)
    )
    tmp, base = inputs
    extra = [str(tmp / a) if a.startswith("out.") else a for a in extra]
    args = base + extra + ["--devices", "cuda:0,cuda:1", "--quiet"]
    result = CliRunner().invoke(cli.main, args)
    assert result.exit_code == 0, result.output
    assert "random" not in seen
    if "--start" in extra:
        assert seen["frame_range"] == (5, 9)
    if "--recalibrate-every" in extra:
        assert seen["recalibrate_every"] == 100


def test_several_workers_refuse_peaks_only_file_by_file(inputs):
    tmp, base = inputs
    args = base + [
        "-o",
        str(tmp / "out.db"),
        "--peaks-only",
        "--devices",
        "cuda:0,cuda:1",
    ]
    result = CliRunner().invoke(cli.main, args)
    assert result.exit_code == 2 and "indexing path only" in result.output


def test_file_by_file_is_the_default_and_gives_each_worker_its_device(
    inputs, monkeypatch
):
    import probixi.batch as batch

    seen = {}

    def fake_run_parallel(
        output, workers, probixi_kwargs, budget=None, devices=None, **run
    ):
        seen.update(
            output=output,
            workers=workers,
            kwargs=probixi_kwargs,
            devices=devices,
            run=run,
        )
        return dict(indexed=0, seconds=0.0, merge_s=0.0, workers=[])

    monkeypatch.setattr(batch, "run_parallel", fake_run_parallel)
    tmp, base = inputs
    out = str(tmp / "out.duckdb")
    args = base + ["-o", out, "--no-radial-noise", "--quiet"]
    args += [
        "--devices",
        "cuda:0,cuda:1",
        "--workers-per-gpu",
        "2",
        "--seed-frames",
        "77",
    ]
    result = CliRunner().invoke(cli.main, args)
    assert result.exit_code == 0, result.output
    assert seen["workers"] == 4
    assert seen["devices"] == [torch.device("cuda", i) for i in (0, 0, 1, 1)]
    assert seen["kwargs"]["radial_noise"] is False
    assert "device" not in seen["kwargs"]
    assert seen["run"]["n_seed"] == 77
    assert seen["run"]["enrich_alpha"] is None


def test_random_read_takes_the_multi_gpu_path_without_the_cli_only_options(
    inputs, monkeypatch
):
    import probixi.tools.multigpu as multigpu

    seen = {}
    monkeypatch.setattr(multigpu, "run_data_parallel", lambda *a, **kw: seen.update(kw))
    tmp, base = inputs
    args = base + [
        "-o",
        str(tmp / "out.duckdb"),
        "--quiet",
        "--devices",
        "cuda:0,cuda:1",
    ]
    result = CliRunner().invoke(cli.main, args + ["--random-read"])
    assert result.exit_code == 0, result.output
    assert seen and "random_read" not in seen
    assert seen["radial_noise"] is True  # the default on both paths


def test_no_radial_noise_reaches_the_multi_gpu_path(inputs, monkeypatch):
    import probixi.tools.multigpu as multigpu

    seen = {}
    monkeypatch.setattr(multigpu, "run_data_parallel", lambda *a, **kw: seen.update(kw))
    tmp, base = inputs
    args = base + ["-o", str(tmp / "out.duckdb"), "--quiet", "--devices", "cpu,cpu"]
    result = CliRunner().invoke(cli.main, args + ["--no-radial-noise", "--random-read"])
    assert result.exit_code == 0, result.output
    assert seen["radial_noise"] is False
