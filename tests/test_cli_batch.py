from __future__ import annotations

import pytest
import torch
from click.testing import CliRunner

import probixi.cli as cli


@pytest.fixture
def inputs(tmp_path):
    # the options check that these exist; --batch refuses before reading them
    paths = {}
    for name in ("run.lst", "det.geom", "x.cell"):
        (tmp_path / name).write_text("")
        paths[name] = str(tmp_path / name)
    return tmp_path, ["-i", paths["run.lst"], "-g", paths["det.geom"], "-p", paths["x.cell"]]


@pytest.mark.parametrize(
    "extra, message",
    [
        (["-o", "out.stream"], "DuckDB database"),
        (["-o", "out.db", "--start", "0"], "whole files"),
        (["-o", "out.db", "--recalibrate-every", "100"], "--recalibrate-every"),
        (["-o", "out.db", "--peaks-only"], "indexing path only"),
    ],
)
def test_batch_rejects_what_it_cannot_do(inputs, extra, message):
    tmp, base = inputs
    extra = [str(tmp / a) if a.startswith("out.") else a for a in extra]
    result = CliRunner().invoke(cli.main, base + ["--batch", "--quiet"] + extra)
    assert result.exit_code == 2, result.output
    assert message in result.output


def test_batch_gives_each_worker_its_device(inputs, monkeypatch):
    import probixi.batch as batch

    seen = {}

    def fake_run_parallel(output, workers, probixi_kwargs, budget=None, devices=None, **run):
        seen.update(output=output, workers=workers, kwargs=probixi_kwargs, devices=devices, run=run)
        return dict(indexed=0, seconds=0.0, merge_s=0.0, workers=[])

    monkeypatch.setattr(batch, "run_parallel", fake_run_parallel)
    tmp, base = inputs
    out = str(tmp / "out.duckdb")
    args = base + ["-o", out, "--batch", "--no-radial-noise", "--quiet"]
    args += ["--devices", "cpu,cpu", "--workers-per-gpu", "2", "--seed-frames", "77"]
    result = CliRunner().invoke(cli.main, args)
    assert result.exit_code == 0, result.output
    assert seen["workers"] == 4
    assert seen["devices"] == [torch.device("cpu")] * 4
    assert seen["kwargs"]["radial_noise"] is False
    assert "device" not in seen["kwargs"]
    assert seen["run"]["n_seed"] == 77
    assert seen["run"]["enrich_alpha"] is None


def test_multi_gpu_path_does_not_receive_the_batch_options(inputs, monkeypatch):
    import probixi.tools.multigpu as multigpu

    seen = {}
    monkeypatch.setattr(multigpu, "run_data_parallel", lambda *a, **kw: seen.update(kw))
    tmp, base = inputs
    args = base + ["-o", str(tmp / "out.duckdb"), "--quiet", "--devices", "cpu,cpu"]
    result = CliRunner().invoke(cli.main, args)
    assert result.exit_code == 0, result.output
    assert seen and "batch" not in seen
    assert seen["radial_noise"] is False  # off without --batch unless asked


def test_radial_noise_reaches_the_multi_gpu_path(inputs, monkeypatch):
    import probixi.tools.multigpu as multigpu

    seen = {}
    monkeypatch.setattr(multigpu, "run_data_parallel", lambda *a, **kw: seen.update(kw))
    tmp, base = inputs
    args = base + ["-o", str(tmp / "out.duckdb"), "--quiet", "--devices", "cpu,cpu"]
    result = CliRunner().invoke(cli.main, args + ["--radial-noise"])
    assert result.exit_code == 0, result.output
    assert seen["radial_noise"] is True

