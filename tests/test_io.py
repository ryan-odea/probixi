from __future__ import annotations

import numpy as np
import pytest
import sim
import torch

from probixi.io.cell import CellParams
from probixi.io.frames import DataLoader, iter_frames
from probixi.io.geometry import Geometry
from probixi.io.metadata import H5Info, Metadata, scan_h5


def _frames(n: int, h: int, w: int, *, seed: int = 0) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    return rng.normal(100.0, 10.0, size=(n, h, w)).astype(np.float32)


def test_scan_h5_finds_3d_dataset_and_shape(tmp_path):
    h5_path, _ = sim.write_run(tmp_path, _frames(5, 8, 6))
    info = scan_h5(h5_path)
    assert isinstance(info, H5Info)
    assert info.filename == str(h5_path)
    # write_run defaults to this internal path
    assert info.dataset == "entry/data/data"
    assert info.n_frames == 5
    assert info.frame_shape == (8, 6)


def test_scan_h5_raises_when_no_3d_dataset(tmp_path):
    import h5py

    path = tmp_path / "flat.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("entry/data/data", data=np.zeros((4, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        scan_h5(path)


def test_loader_builds_metadata(tmp_path, geom_file, cell_file):
    h5_path, lst_path = sim.write_run(tmp_path, _frames(7, 8, 6))
    loader = DataLoader(lst_path, geom_file, cell_file)
    md = loader.metadata
    assert isinstance(md, Metadata)
    assert md.n_files == 1
    assert md.n_frames == 7
    assert md.frame_size == (8, 6)
    assert set(md.files) == {str(h5_path)}
    assert isinstance(md.files[str(h5_path)], H5Info)
    assert isinstance(md.geometry, Geometry)
    assert isinstance(md.cell, CellParams)
    assert len(loader) == 7
    assert loader.files is md.files


def test_loader_metadata_without_geom_and_cell(tmp_path):
    _, lst_path = sim.write_run(tmp_path, _frames(3, 8, 6))
    loader = DataLoader(lst_path)
    assert loader.metadata.geometry is None
    assert loader.metadata.cell is None
    assert loader.metadata.n_frames == 3


def test_loader_sums_frames_across_two_files(tmp_path):
    a_h5, _ = sim.write_run(tmp_path / "a", _frames(4, 8, 6, seed=1))
    b_h5, _ = sim.write_run(tmp_path / "b", _frames(6, 8, 6, seed=2))
    lst = tmp_path / "both.lst"
    lst.write_text(f"{a_h5}\n{b_h5}\n", encoding="utf-8")
    md = DataLoader(lst).metadata
    assert md.n_files == 2
    assert md.n_frames == 10
    assert md.frame_size == (8, 6)
    assert set(md.files) == {str(a_h5), str(b_h5)}


def test_inconsistent_frame_sizes_skip_with_warning(tmp_path):
    a_h5, _ = sim.write_run(tmp_path / "a", _frames(3, 8, 6))
    b_h5, _ = sim.write_run(tmp_path / "b", _frames(3, 10, 6))
    lst = tmp_path / "mixed.lst"
    lst.write_text(f"{a_h5}\n{b_h5}\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="frame size"):
        md = DataLoader(lst).metadata
    assert md.n_files == 1
    assert md.n_frames == 3
    assert md.frame_size == (8, 6)
    assert set(md.files) == {str(a_h5)}


def test_missing_list_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        DataLoader(tmp_path / "does_not_exist.lst")


def test_missing_geometry_file_raises(tmp_path):
    _, lst_path = sim.write_run(tmp_path, _frames(2, 8, 6))
    with pytest.raises(FileNotFoundError):
        DataLoader(lst_path, geometry_file=tmp_path / "nope.geom")


def test_missing_cell_file_raises(tmp_path):
    _, lst_path = sim.write_run(tmp_path, _frames(2, 8, 6))
    with pytest.raises(FileNotFoundError):
        DataLoader(lst_path, cell_file=tmp_path / "nope.cell")


def test_iter_frames_total_count_and_single_frame_shape(tmp_path):
    _, lst_path = sim.write_run(tmp_path, _frames(5, 8, 6))
    loader = DataLoader(lst_path)
    out = list(iter_frames(loader, batch_size=1))
    assert len(out) == 5
    for t in out:
        assert t.shape == (8, 6)


def test_iter_frames_batched_shape(tmp_path):
    _, lst_path = sim.write_run(tmp_path, _frames(7, 8, 6))
    loader = DataLoader(lst_path)
    out = list(iter_frames(loader, batch_size=3))
    # 7 frames in batches of 3 -> 3, 3, 1
    assert [t.shape[0] for t in out] == [3, 3, 1]
    for t in out:
        assert t.ndim == 3
        assert t.shape[1:] == (8, 6)
    assert sum(t.shape[0] for t in out) == 7


def test_iter_frames_recovers_exact_frame_values(tmp_path):
    frames = _frames(4, 8, 6, seed=11)
    _, lst_path = sim.write_run(tmp_path, frames)
    loader = DataLoader(lst_path)
    out = list(iter_frames(loader, batch_size=1, dtype=torch.float32))
    got = torch.stack(out)
    expected = torch.as_tensor(frames, dtype=torch.float32)
    assert torch.equal(got, expected)


def test_iter_frames_start_stop_slices_subset(tmp_path):
    frames = _frames(8, 8, 6, seed=5)
    _, lst_path = sim.write_run(tmp_path, frames)
    loader = DataLoader(lst_path)
    out = list(iter_frames(loader, start=2, stop=6, batch_size=1, dtype=torch.float32))
    assert len(out) == 4
    got = torch.stack(out)
    expected = torch.as_tensor(frames[2:6], dtype=torch.float32)
    assert torch.equal(got, expected)


def test_iter_frames_start_stop_across_two_files(tmp_path):
    fa = _frames(4, 8, 6, seed=1)
    fb = _frames(4, 8, 6, seed=2)
    a_h5, _ = sim.write_run(tmp_path / "a", fa)
    b_h5, _ = sim.write_run(tmp_path / "b", fb)
    lst = tmp_path / "both.lst"
    lst.write_text(f"{a_h5}\n{b_h5}\n", encoding="utf-8")
    loader = DataLoader(lst)
    # global [3, 6) spans last frame of a and first two of b
    out = list(iter_frames(loader, start=3, stop=6, batch_size=1, dtype=torch.float32))
    got = torch.stack(out)
    expected = torch.as_tensor(
        np.concatenate([fa[3:4], fb[0:2]], axis=0), dtype=torch.float32
    )
    assert torch.equal(got, expected)


def test_iter_frames_dtype_is_honored(tmp_path):
    _, lst_path = sim.write_run(tmp_path, _frames(3, 8, 6))
    loader = DataLoader(lst_path)
    for t in iter_frames(loader, dtype=torch.float32):
        assert t.dtype == torch.float32
    for t in iter_frames(loader, dtype=torch.float32):
        assert t.dtype == torch.float32


def test_iter_frames_terminates_without_full_consumption(tmp_path):
    # abandon the iterator early; the prefetch thread must not hang the gc/close
    _, lst_path = sim.write_run(tmp_path, _frames(20, 8, 6))
    loader = DataLoader(lst_path)
    it = iter_frames(loader, batch_size=1, prefetch=2)
    first = next(it)
    assert first.shape == (8, 6)
    it.close()  # triggers the finally: stop_event + worker.join


def test_iter_frames_full_consumption_joins_worker(tmp_path):
    import threading

    before = threading.active_count()
    _, lst_path = sim.write_run(tmp_path, _frames(6, 8, 6))
    loader = DataLoader(lst_path)
    out = list(iter_frames(loader, batch_size=2))
    assert sum(t.shape[0] for t in out) == 6
    # the daemon prefetch thread is joined on clean termination
    assert threading.active_count() == before


def test_event_list_preserves_order_and_physical_identity(tmp_path, geometry_dict):
    from probixi.io.writer import DataOffloader

    data = _frames(7, 8, 6)
    h5_path, lst = sim.write_run(tmp_path, data)
    selection = [4, 5, 1, 3]
    lst.write_text("".join(f"{h5_path} //{event}\n" for event in selection))
    loader = DataLoader(lst)
    actual = torch.stack(list(iter_frames(loader, start=1, stop=4)))
    np.testing.assert_array_equal(actual.numpy(), data[selection[1:]])
    assert len(loader) == 4
    assert len(loader.files) == 3
    writer = DataOffloader(
        tmp_path / "unused.stream", geometry_dict, files=loader.files
    )
    assert [writer._locate(i) for i in range(4)] == [
        (str(h5_path), e) for e in selection
    ]


def test_per_event_photon_energy_path_takes_a_unit(tmp_path):
    import h5py

    from probixi.io.geometry import EV_ANGSTROM
    from probixi.probixi import _frame_wavelengths

    h5_path = tmp_path / "run.h5"
    kev = (9.0, 9.01, 9.02)
    with h5py.File(h5_path, "w") as f:
        for name, frame, e in zip(("tag-1", "tag-2", "tag-3"), _frames(3, 8, 6), kev):
            f[f"{name}/data"] = frame
            f[f"{name}/photon_energy_kev"] = e
    geom = tmp_path / "kev.geom"
    geom.write_text(
        "clen = 0.05\nres = 20000\ndata = /%/data\n"
        "photon_energy = /%/photon_energy_kev keV\n"
        "p0/min_fs = 0\np0/max_fs = 5\np0/min_ss = 0\np0/max_ss = 7\n"
        "p0/corner_x = -3\np0/corner_y = -4\n"
    )
    lst = tmp_path / "run.lst"
    lst.write_text(f"{h5_path}\n")
    loader = DataLoader(lst, geom)
    assert loader.files[str(h5_path)].photon_energy_eV == pytest.approx(
        [1e3 * e for e in kev]
    )
    assert _frame_wavelengths(loader.metadata) == pytest.approx(
        [EV_ANGSTROM / (1e3 * e) for e in kev]
    )


def test_per_event_data_path_reads_groups_and_named_events(tmp_path, geometry_dict):
    from types import SimpleNamespace

    import duckdb
    import h5py

    from probixi.io.db import DuckDBOffloader
    from probixi.io.geometry import EV_ANGSTROM
    from probixi.io.writer import DataOffloader
    from probixi.probixi import Probixi, _frame_wavelengths

    data = _frames(3, 8, 6)
    h5_path = tmp_path / "run.h5"
    with h5py.File(h5_path, "w") as f:
        f.create_group("metadata")
        for name, frame, ev in zip(
            ("tag-10", "tag-9", "tag-100"), data, (9e3, 9.01e3, 9.02e3)
        ):
            f[f"{name}/data"] = frame
            f[f"{name}/photon_energy_ev"] = ev
    geom = tmp_path / "sacla.geom"
    geom.write_text(
        "clen = 0.05\nres = 20000\ndata = /%/data\n"
        "photon_energy = /%/photon_energy_ev\n"
        "p0/min_fs = 0\np0/max_fs = 5\np0/min_ss = 0\np0/max_ss = 7\n"
        "p0/corner_x = -3\np0/corner_y = -4\n"
    )
    lst = tmp_path / "run.lst"
    lst.write_text(f"{h5_path}\n")
    loader = DataLoader(lst, geom)
    assert loader.files[str(h5_path)].events == ["tag-9", "tag-10", "tag-100"]
    frames = torch.stack(list(iter_frames(loader))).numpy()
    np.testing.assert_array_equal(frames, data[[1, 0, 2]])
    assert loader.metadata.geometry.wavelength == pytest.approx(EV_ANGSTROM / 9.01e3)

    lst.write_text(f"{h5_path} tag-100//\n{h5_path} tag-9//\n{h5_path} tag-10//\n")
    loader = DataLoader(lst, geom)
    frames = torch.stack(list(iter_frames(loader))).numpy()
    np.testing.assert_array_equal(frames, data[[2, 1, 0]])
    writer = DataOffloader(tmp_path / "x.stream", geometry_dict, files=loader.files)
    assert [
        line
        for i in range(3)
        for line in writer._peak_search_lines(i, [], [], 0, "x")
        if line.startswith("Event:")
    ] == ["Event: tag-100//", "Event: tag-9//", "Event: tag-10//"]
    # chunks and lattice math use each event's own energy
    assert [
        line
        for i in range(3)
        for line in writer._peak_search_lines(i, [], [], 0, "x")
        if line.startswith("photon_energy_eV")
    ] == [f"photon_energy_eV = {e:.2f}" for e in (9.02e3, 9.01e3, 9e3)]
    assert _frame_wavelengths(loader.metadata) == pytest.approx(
        [EV_ANGSTROM / e for e in (9.02e3, 9.01e3, 9e3)]
    )
    with DuckDBOffloader(tmp_path / "x.duckdb", geometry_dict, files=loader.files):
        pass
    assert duckdb.connect(str(tmp_path / "x.duckdb")).execute(
        "SELECT event, photon_energy_eV FROM frames ORDER BY frame_index"
    ).fetchall() == [(2, 9.02e3), (0, 9.01e3), (1, 9e3)]
    probe = SimpleNamespace(metadata=loader.metadata)
    assert Probixi._resolve_frame_index(probe, f"{h5_path} tag-9//") == 1
    assert Probixi._resolve_frame_index(probe, f"{h5_path}//2") == 0

    lst.write_text(f"{h5_path} tag-1//\n")
    with pytest.raises(ValueError, match="tag-1//"):
        DataLoader(lst, geom)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(
    "compression, data",
    [
        ("gzip", (_frames(11, 8, 6) * 10).astype(np.int16)),
        ("lzf", np.tile(np.arange(6, dtype=np.int16), (11, 8, 1))),
        ("lzf", _frames(11, 8, 6)),  # incompressible: stored raw, filters skipped
    ],
)
def test_cpu_decoded_stack_reads_identically_on_gpu(tmp_path, compression, data):
    import h5py

    path = tmp_path / "gz.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset(
            "entry/data/data",
            data=data,
            chunks=(1, 8, 6),
            compression=compression,
            shuffle=True,
        )
    lst = tmp_path / "gz.lst"
    lst.write_text(f"{path}\n")
    frames = torch.cat(list(iter_frames(DataLoader(lst), device="cuda", batch_size=4)))
    np.testing.assert_array_equal(frames.cpu().numpy(), data)


def _two_file_list(tmp_path, data, **kwargs):
    import h5py

    paths = []
    for k, part in enumerate((data[:7], data[7:])):
        path = tmp_path / f"part{k}.h5"
        with h5py.File(path, "w") as f:
            f.create_dataset("entry/data/data", data=part, **kwargs)
        paths.append(str(path))
    lst = tmp_path / "parts.lst"
    lst.write_text("\n".join(paths) + "\n")
    return lst


def test_iter_frames_indices_reads_scattered_frames_in_order(tmp_path):
    data = _frames(12, 8, 6)
    lst = _two_file_list(tmp_path, data)
    indices = [1, 5, 6, 7, 11, 2]
    frames = torch.stack(list(iter_frames(DataLoader(lst), indices=indices)))
    np.testing.assert_array_equal(frames.numpy(), data[indices])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("codec", ["bitshuffle", "gzip", "lzf"])
def test_scattered_device_reads_match_the_stack(tmp_path, codec):
    import hdf5plugin

    data = (_frames(12, 8, 6) * 10).astype(np.int16)
    if codec == "bitshuffle":
        kwargs = dict(chunks=(1, 8, 6), **hdf5plugin.Bitshuffle(cname="lz4"))
    else:
        kwargs = dict(chunks=(1, 8, 6), compression=codec, shuffle=True)
    try:
        lst = _two_file_list(tmp_path, data, **kwargs)
    except ValueError as exc:  # an HDF5 build whose plugin cannot write
        pytest.skip(f"cannot write {codec}: {exc}")
    # Files are 7 frames long so frames share files and one run crosses a boundary
    indices = [0, 2, 3, 4, 5, 6, 7, 8, 11]
    frames = torch.stack(
        list(iter_frames(DataLoader(lst), device="cuda", indices=indices))
    )
    np.testing.assert_array_equal(frames.cpu().numpy(), data[indices])


def test_event_list_cxi_uses_original_event_axis(tmp_path):
    from types import SimpleNamespace

    import h5py

    from probixi.io.cxi import PeakOffloader

    data = _frames(7, 8, 6)
    h5_path, lst = sim.write_run(tmp_path, data)
    lst.write_text(f"{h5_path} //4\n{h5_path} //1\n")
    loader = DataLoader(lst)
    stats = SimpleNamespace(
        row_centroid=torch.tensor([2.0]),
        col_centroid=torch.tensor([3.0]),
        intensity_sum=torch.tensor([10.0]),
    )
    with PeakOffloader(tmp_path / "peaks", files=loader.files) as out:
        out.write(SimpleNamespace(frame_index=0, kept_stats=stats))
    with h5py.File(tmp_path / "peaks" / (h5_path.stem + ".cxi")) as f:
        assert f["/entry_1/result_1/nPeaks"].shape == (7,)
        assert f["/entry_1/result_1/nPeaks"][:].tolist() == [0, 0, 0, 0, 1, 0, 0]


def test_a_zero_bitshuffle_block_size_reads_as_the_default_block(tmp_path):
    import h5py

    hdf5plugin = pytest.importorskip("hdf5plugin")
    from probixi.io._compressed import Layout

    data = (_frames(2, 96, 80) * 50).astype(np.int32)
    path = tmp_path / "zero_block.h5"
    with h5py.File(path, "w") as f:
        d = f.create_dataset(
            "data", data=data, chunks=(1, 96, 80), **hdf5plugin.Bitshuffle(cname="lz4")
        )
        mask, raw = d.id.read_direct_chunk((0, 0, 0))
        zero = raw[:8] + bytes(4) + raw[12:]
        d.id.write_direct_chunk((1, 0, 0), zero, mask)
        layout = Layout.read(d)
        blocks, copies, shuffle, _ = layout.blocks(raw, mask)
        got = layout.blocks(zero, mask)
    np.testing.assert_array_equal(got[0], blocks)
    assert got[1:3] == (copies, shuffle)
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["data"][1], data[0])


def test_a_chunk_header_the_device_path_rejects_falls_back_to_h5py(
    tmp_path, monkeypatch
):
    import os
    from types import SimpleNamespace

    hdf5plugin = pytest.importorskip("hdf5plugin")
    from probixi.io import _compressed

    data = (_frames(12, 8, 6) * 10).astype(np.int16)
    lst = _two_file_list(
        tmp_path, data, chunks=(1, 8, 6), **hdf5plugin.Bitshuffle(cname="lz4")
    )

    def reject(self, raw, mask):
        raise ValueError("invalid HDF5 compressed size/block header")

    monkeypatch.setattr(_compressed.Layout, "blocks", reject)
    if not hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(
            os, "sched_getaffinity", lambda pid: range(os.cpu_count()), raising=False
        )
    files = DataLoader(lst).metadata.files
    with pytest.warns(UserWarning, match="h5py decodes it"):
        batches = list(
            _compressed._read_batches(
                files, list(files), [(0, 12)], False, lambda layout: SimpleNamespace()
            )
        )
    assert all(layout is None for layout, _ in batches)
    np.testing.assert_array_equal(np.concatenate([b for _, b in batches]), data)
    with pytest.raises(RuntimeError, match="size/block header"):
        list(_compressed._read_batches(files, list(files), [(0, 12)], True, None))


def test_the_device_reader_imports_without_the_deflate_package(monkeypatch):
    import importlib
    import sys

    monkeypatch.setitem(sys.modules, "deflate", None)
    monkeypatch.delitem(sys.modules, "probixi.io._compressed", raising=False)
    assert importlib.import_module("probixi.io._compressed").Layout


def test_frames_never_written_to_a_chunked_stack_are_left_out(tmp_path):
    import h5py

    from probixi.io.writer import _StreamWriter

    data = (_frames(10, 8, 6) * 10).astype(np.int32)
    written = [1, 2, 3, 6, 9]
    path = tmp_path / "hits.h5"
    with h5py.File(path, "w") as f:
        d = f.create_dataset(
            "entry/data/data", shape=data.shape, dtype=data.dtype, chunks=(1, 8, 6)
        )
        for i in written:
            d[i] = data[i]
    lst = tmp_path / "hits.lst"
    lst.write_text(f"{path}\n")
    with pytest.warns(UserWarning, match="left out 5 frames"):
        loader = DataLoader(lst)
    assert len(loader) == 5 and loader.metadata.n_files == 1
    runs = [(i.event_start, i.n_frames) for i in loader.files.values()]
    assert runs == [(1, 3), (6, 1), (9, 1)]
    frames = torch.stack(list(iter_frames(loader)))
    np.testing.assert_array_equal(frames.numpy(), data[written])
    writer = _StreamWriter(tmp_path / "out.stream", {"panels": {}}, files=loader.files)
    assert [writer._locate(k) for k in range(5)] == [(str(path), e) for e in written]


def test_frames_written_as_compressed_zeros_are_left_out(tmp_path):
    import h5py

    data = (_frames(6, 64, 64) * 10).astype(np.int32)
    path = tmp_path / "blank.h5"
    with h5py.File(path, "w") as f:
        d = f.create_dataset(
            "entry/data/data",
            shape=data.shape,
            dtype=data.dtype,
            chunks=(1, 64, 64),
            compression="gzip",
        )
        for i in [0, 1, 3, 4]:
            d[i] = data[i] if i in (1, 4) else 0
    lst = tmp_path / "blank.lst"
    lst.write_text(f"{path}\n")
    with pytest.warns(UserWarning, match="left out 4 frames"):
        loader = DataLoader(lst)
    runs = [(i.event_start, i.n_frames) for i in loader.files.values()]
    assert runs == [(1, 1), (4, 1)]
    frames = torch.stack(list(iter_frames(loader)))
    np.testing.assert_array_equal(frames.numpy(), data[[1, 4]])
