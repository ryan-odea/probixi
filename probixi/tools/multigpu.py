from __future__ import annotations

import json
import os
import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import torch
from torch.multiprocessing.spawn import spawn

from ..indexer import IntegrateConfig, RefineConfig, SeedConfig
from ..io import (
    CellParams,
    DataLoader,
    DataOffloader,
    DuckDBOffloader,
    is_duckdb_path,
)
from ..io.db import check_unique_frames
from ..probixi import Probixi, auto_device

PathLike = Union[str, Path]

_CHUNK_MARKER = "----- Begin chunk -----"
_SERIAL_PREFIX = "Image serial number:"
_STREAM_VERSION_PREFIX = "CrystFEL stream format"
_INT_RADIUS = "--int-radius="
_DB_DATA_TABLES = (
    "frames",
    "crystals",
    "reflections",
    "peaks",
    "null_boxes",
    "calibration",
)
_DB_META_TABLES = ("geometry", "panels", "cell", "integration")

__all__ = [
    "run_data_parallel",
    "run_block",
    "run_block_from_env",
    "merge_streams",
    "merge_dbs",
    "resolve_devices",
    "block_bounds",
    "BlockConfig",
]


def block_bounds(start: int, stop: int, rank: int, world_size: int) -> tuple[int, int]:
    # contiguous [lo, hi) of [start, stop) for rank; lower ranks take the remainder
    if not 0 <= rank < world_size:
        raise ValueError(f"rank {rank} out of range for world_size {world_size}")
    total = max(0, stop - start)
    base, rem = divmod(total, world_size)
    lo = start + rank * base + min(rank, rem)
    hi = lo + base + (1 if rank < rem else 0)
    return lo, hi


def resolve_devices(
    devices: Optional[Union[int, Sequence[Union[str, torch.device]]]] = None,
) -> list[torch.device]:
    # None: every CUDA device, else auto_device(); int: first N CUDA; list: as given
    if devices is None:
        if torch.cuda.is_available():
            return [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
        return [auto_device()]
    if isinstance(devices, int):
        if devices < 1:
            raise ValueError("device count must be >= 1")
        return [torch.device(f"cuda:{i}") for i in range(devices)]
    out = [torch.device(d) for d in devices]
    if not out:
        raise ValueError("devices must be non-empty")
    # a worker's set_device needs an index; 'cuda' means the current device
    if (
        any(d.type == "cuda" and d.index is None for d in out)
        and torch.cuda.is_available()
    ):
        current = torch.cuda.current_device()
        out = [
            torch.device("cuda", current) if d == torch.device("cuda") else d
            for d in out
        ]
    return out


def _validate_cuda_devices(dev_list: Sequence[torch.device]) -> None:
    # raise in the parent, before any worker spawns
    cuda = [d for d in dev_list if d.type == "cuda"]
    if not cuda:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA devices requested but CUDA is not available")
    count = torch.cuda.device_count()
    bad = sorted({str(d) for d in cuda if (d.index or 0) >= count})
    if bad:
        raise RuntimeError(
            f"requested CUDA device(s) not present: {', '.join(bad)} ({count} visible)"
        )


def _header_radii(part: PathLike) -> Optional[str]:
    part = Path(part)
    if not part.exists():
        return None
    with part.open("r") as fh:
        for line in fh:
            if line.startswith(_CHUNK_MARKER):
                return None
            if _INT_RADIUS in line:
                return line.split(_INT_RADIUS, 1)[1].split()[0]
    return None


def merge_streams(part_paths: Sequence[PathLike], output_path: PathLike) -> int:
    """Concatenate per-rank ``.stream`` files in order, renumbering image serials.

    The header comes from the first part that has one. Missing and empty parts
    are skipped. Parts that calibrated different integration radii raise a
    warning, and the header lists the radii of every part after the
    ``--int-radius`` line of the first.

    Returns
    -------
    int
        Number of chunks written.
    """
    serial = 0
    header_written = False
    radii = {str(p): _header_radii(p) for p in part_paths}
    radii = {k: v for k, v in radii.items() if v is not None}
    mixed = len(set(radii.values())) > 1
    if mixed:
        warnings.warn(
            "The parts calibrated different integration radii ("
            + "; ".join(f"{Path(k).name}: {v}" for k, v in radii.items())
            + "). A stream header holds one --int-radius, and the joined header "
            "keeps the radii of the first part. Merging programs that rebuild "
            "the noise from the header use the wrong disk for the other parts. "
            "Write a .db output, which stores the pixel count of each disk.",
            stacklevel=2,
        )
    with Path(output_path).open("w") as out:
        for p in part_paths:
            part = Path(p)
            if not part.exists() or part.stat().st_size == 0:
                continue  # a crashed or empty worker's part
            has_header = None
            in_chunks = False
            with part.open("r") as fh:
                for i, line in enumerate(fh):
                    if i == 0:
                        has_header = line.startswith(_STREAM_VERSION_PREFIX)
                    if line.startswith(_CHUNK_MARKER):
                        in_chunks = True
                    if not in_chunks:
                        if not header_written and has_header:
                            out.write(line)
                            if mixed and _INT_RADIUS in line:
                                for k, v in radii.items():
                                    out.write(
                                        f"probixi part radii {Path(k).name}: {v}\n"
                                    )
                        continue
                    if line.startswith(_SERIAL_PREFIX):
                        serial += 1
                        out.write(f"{_SERIAL_PREFIX} {serial}\n")
                    else:
                        out.write(line)
            if has_header:
                header_written = True
    return serial


def merge_dbs(
    part_paths: Sequence[PathLike],
    output_path: PathLike,
    random_seed: int = 1988,
) -> int:
    # union of the parts; metadata from the first readable one; returns frames indexed
    import duckdb

    from ..io import db as _db
    from ..io.errmodel import calibrate_error_model

    out = Path(output_path)
    out.unlink(missing_ok=True)
    conn = duckdb.connect(str(out))
    meta_done = False
    try:
        conn.execute(_db._SCHEMA)
        for i, p in enumerate(part_paths):
            part = Path(p)
            if not part.exists() or part.stat().st_size == 0:
                continue
            alias = f"part{i}"
            escaped = str(part).replace("'", "''")
            try:
                conn.execute(f"ATTACH '{escaped}' AS {alias} (READ_ONLY)")
            except duckdb.Error:
                continue  # a crashed or corrupt worker's part
            try:
                if not meta_done:
                    for tbl in _DB_META_TABLES:
                        conn.execute(f"INSERT INTO {tbl} SELECT * FROM {alias}.{tbl}")
                    meta_done = True
                for tbl in _DB_DATA_TABLES:
                    conn.execute(f"INSERT INTO {tbl} SELECT * FROM {alias}.{tbl}")
            finally:
                conn.execute(f"DETACH {alias}")
        _db.calibrate_model_variance(conn, seed=random_seed)
        calibrate_error_model(conn, seed=random_seed)
        conn.execute(_db._INDEXES)
        row = conn.execute("SELECT COUNT(*) FROM frames WHERE indexed").fetchone()
        n_indexed = row[0] if row else 0
    finally:
        conn.close()
    return int(n_indexed)


@dataclass
class BlockConfig:
    """Settings for one rank's block of a data-parallel run.

    ``start`` and ``stop`` span the whole run, and each rank indexes a
    contiguous, balanced block of it. ``calibration_file``, when set, holds a
    calibrated :class:`Probixi` saved with :func:`torch.save`, which every rank
    loads onto its device in place of calibrating. Otherwise
    ``calibration_seed`` seeds calibration on every rank, so all ranks
    calibrate identically. ``threads`` caps the CPU
    threads of each worker. ``db`` writes DuckDB parts instead of ``.stream``
    parts. The other fields take their meaning from :func:`run_data_parallel`.
    """

    list_file: str
    geometry_file: str
    cell_file: Optional[str]
    start: int
    stop: int
    mask_file: Optional[str] = None
    batch_size: int = 8
    seed: Optional[SeedConfig] = None
    integrate: Optional[IntegrateConfig] = None
    refine: Optional[RefineConfig] = None
    peak_size_max: int = 30
    recalibrate_every: Optional[int] = None
    calibration_seed: int = 0
    seed_frames: int = 32
    random_seed: int = 1988
    target_noise_peaks: Union[float, str, None] = 5.0
    noise_mode: str = "online"
    radial_noise: bool = False
    by_file: bool = False
    warmup_frames: int = 16
    noise_decay: float = 1.0
    flux_variance: Optional[bool] = None
    flux_var_floor: float = 0.15
    frame_screen_frac: float = 0.1
    panel: str = "0"
    enrich_gate: bool = False
    enrich_alpha: float = 1e-3
    cell_calibrate: bool = True
    cell_calibrate_after: int = 200
    accelerated_calibration: bool = True
    threads: Optional[int] = None
    quiet: bool = False
    db: bool = False
    calibration_file: Optional[str] = None


_WORKER_RESERVE = (
    1 << 30
)  # bytes per worker for its CUDA context and library workspaces
MIN_FRAMES_PER_WORKER = 2000  # frames auto gives each worker at least
WARM_FRAMES = 500  # frames before a block folded into its noise model
WARM_RUNS = 20  # contiguous runs the warm-up frames of a long prefix are read in
CELL_STEP = 32  # frames of each rank between two poolings of the lattices
CELL_FRAMES = 1500  # frames of each rank after which the pooling ends


def _warm_indices(start: int, lo: int) -> list[int]:
    # the whole prefix, else runs spread over it that end at each twentieth
    span = lo - start
    if span <= WARM_FRAMES:
        return list(range(start, lo))
    run = WARM_FRAMES // WARM_RUNS
    return [
        start + (j + 1) * span // WARM_RUNS - run + i
        for j in range(WARM_RUNS)
        for i in range(run)
    ]


def _warm_noise(p, lo: int, cfg) -> int:
    # a block starts from the noise model a single run would have: every frame before it
    if (
        lo <= cfg.start
        or cfg.noise_mode != "online"
        or cfg.radial_noise
        or cfg.by_file
        or cfg.recalibrate_every is not None
    ):
        return 0
    idx = _warm_indices(cfg.start, lo)
    nm = p.noise
    stats = (nm.pixel, nm.rotational, nm.panel)
    before = [int(s.n_) for s in stats]
    host = nm._n_host
    floor = p.blank_frame_floor
    for frame in p.frames(indices=idx):
        if floor is None or p._frame_level(frame) >= floor:
            p._update_noise(frame)
    w = (lo - cfg.start) / len(idx)
    if w > 1:
        # the sample stands for the whole prefix: its count scales, its variance stays
        for s, n0 in zip(stats, before):
            n1 = int(s.n_)
            n = n0 + round((n1 - n0) * w)
            if s.decay == 1.0 and n1 > 1:
                s.M2_.mul_((n - 1) / (n1 - 1))
            s.n_.fill_(n)
        nm._n_host = host + round((nm._n_host - host) * w)
    return len(idx)


def _workers_that_fit(
    dev: torch.device, n_devices: int, n_frames: int
) -> tuple[int, int, int, int]:
    # the smallest of the memory, two-cores-per-worker and frames-per-worker bounds
    by_cores = max(1, usable_cpus() // (2 * n_devices))
    by_frames = max(1, n_frames // (MIN_FRAMES_PER_WORKER * n_devices))
    if dev is None or dev.type != "cuda":
        return 1, 1, by_cores, by_frames
    free, _ = torch.cuda.mem_get_info(dev)
    need = 2 * torch.cuda.max_memory_reserved(dev) + _WORKER_RESERVE
    by_memory = max(1, free // need)
    return min(by_memory, by_cores, by_frames), by_memory, by_cores, by_frames


def _part_path(output: PathLike, rank: int) -> Path:
    return Path(f"{output}.rank{rank}")


def _remove_part(part: PathLike) -> None:
    Path(part).unlink(missing_ok=True)
    Path(f"{part}.stats.json").unlink(missing_ok=True)
    Path(f"{part}.wal").unlink(missing_ok=True)


def usable_cpus() -> int:
    # cores this process may use: the affinity mask (Slurm, taskset), else every core
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def cap_torch_threads(limit: Optional[int] = None) -> int:
    # torch starts one thread per core of the node, more than a shared node allocates
    n = min(torch.get_num_threads(), limit if limit and limit > 0 else usable_cpus())
    torch.set_num_threads(n)
    return n


def _calibrated(dev: torch.device, cfg: BlockConfig) -> Probixi:
    p = Probixi(
        list_file=cfg.list_file,
        geometry_file=cfg.geometry_file,
        cell_file=cfg.cell_file,
        mask_file=cfg.mask_file,
        noise_mode=cfg.noise_mode,  # type: ignore[arg-type]
        radial_noise=cfg.radial_noise,
        by_file=cfg.by_file,
        warmup_frames=cfg.warmup_frames,
        noise_decay=cfg.noise_decay,
        flux_variance=cfg.flux_variance,
        flux_var_floor=cfg.flux_var_floor,
        frame_screen_frac=cfg.frame_screen_frac,
        fit_batch=cfg.batch_size,
        device=dev,
        random_seed=cfg.random_seed,
        seed=cfg.seed,
        integrate=cfg.integrate,
        refine=cfg.refine,
        peak_size_max=cfg.peak_size_max,
        cell_calibrate=cfg.cell_calibrate,
        cell_calibrate_after=cfg.cell_calibrate_after,
        accelerated_calibration=cfg.accelerated_calibration,
    )
    if p.indexer is None:
        raise RuntimeError("multi-GPU indexing requires a cell_file")
    # one seed for every rank, so every rank calibrates identically
    with torch.random.fork_rng(devices=[dev.index or 0] if dev.type == "cuda" else []):
        torch.manual_seed(cfg.calibration_seed)
        p.calibrate(n_seed=cfg.seed_frames, target_noise_peaks=cfg.target_noise_peaks)
    return p


def run_block(
    rank: int,
    world_size: int,
    device: Union[str, torch.device],
    cfg: BlockConfig,
    part_path: PathLike,
    times: Optional[dict] = None,
) -> dict:
    times = dict(times or {}, start=time.time())
    # cap threads before any torch work, or co-resident workers oversubscribe the CPU
    if cfg.threads is not None and cfg.threads > 0:
        torch.set_num_threads(cfg.threads)
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    if cfg.calibration_file is None:
        p = _calibrated(dev, cfg)
    else:
        p = torch.load(cfg.calibration_file, map_location=dev, weights_only=False)
        p.device = p.indexer.device = dev
    times["loaded"] = time.time()

    lo, hi = block_bounds(cfg.start, cfg.stop, rank, world_size)
    if not cfg.quiet:
        print(
            f"[rank {rank}/{world_size}] device={dev} frames [{lo}, {hi})", flush=True
        )
    if cfg.calibration_file is not None and _warm_noise(p, lo, cfg):
        times["warmed"] = time.time()
    pool = (
        _CellPool(p, cfg.calibration_file, rank, world_size)
        if cfg.calibration_file is not None and world_size > 1
        else None
    )

    def timed(frames):
        for frame in frames:
            times.setdefault("frame", time.time())
            yield frame

    stream = p.index_frame_stream(
        range(lo, hi) if cfg.by_file else timed(p.frames(start=lo, stop=hi)),
        batch_size=cfg.batch_size,
        start_index=lo,
        recalibrate_every=cfg.recalibrate_every,
        enrich_alpha=cfg.enrich_alpha if cfg.enrich_gate else None,
    )

    n = 0
    offload_kwargs: dict[str, Any] = dict(
        geometry=p.geometry,
        cell=p.target_cell,
        geometry_file=cfg.geometry_file,
        files=p.metadata.files,
        panel=cfg.panel,
        integration=p.integration_recipe,
    )
    if cfg.db:
        offloader = DuckDBOffloader
        # each rank backfills only its own block's non-indexed frames
        offload_kwargs["frame_range"] = (lo, hi)
        offload_kwargs["calibration"] = lambda: p.calibration_summary
        offload_kwargs["rank"] = rank
        offload_kwargs["calibrate_model_var"] = False
    else:
        offloader = DataOffloader
    n_cellcal = len(p.cell_calibrations)
    try:
        with offloader(part_path, **offload_kwargs) as off:
            for result in stream:
                times.setdefault("result", time.time())
                off.write(result)
                n += bool(result.crystals)
                if pool is not None:
                    pool.add(result, stream.stats.frames)
                while n_cellcal < len(p.cell_calibrations):
                    if not cfg.quiet:
                        from ..cli import format_cell_calibration

                        print(
                            f"[rank {rank}/{world_size}] "
                            + format_cell_calibration(p.cell_calibrations[n_cellcal]),
                            flush=True,
                        )
                    n_cellcal += 1
    finally:
        if pool is not None:
            pool.close()
            times["pooled"] = pool.waited

    stats = {
        "rank": rank,
        "device": str(dev),
        "lo": lo,
        "hi": hi,
        "frames": stream.stats.frames,
        "hits": stream.stats.hits,
        "indexed": n,
        "crystals": stream.stats.crystals,
        "times": _startup(times, stream.stats.frames),
    }
    Path(f"{part_path}.stats.json").write_text(json.dumps(stats))
    if not cfg.quiet:
        print(
            f"[rank {rank}/{world_size}] done: {stats['frames']} frames, "
            f"{stats['hits']} hits, {n} indexed",
            flush=True,
        )
        print(
            f"[rank {rank}/{world_size}] start-up "
            + ", ".join(f"{k} {v:.1f} s" for k, v in stats["times"].items()),
            flush=True,
        )
    return stats


def _mps_running() -> bool:
    # the control pipe of a CUDA MPS daemon this process would connect to
    pipe = os.environ.get("CUDA_MPS_PIPE_DIRECTORY", "/tmp/nvidia-mps")
    return Path(pipe, "control").exists()


def _cell_path(calibration_file: str, rank: Optional[int] = None) -> Path:
    # the cell rank 0 decides on, or the lattices one later rank reports
    tail = "cell.json" if rank is None else f"cell.{rank}.json"
    return Path(f"{calibration_file}.{tail}")


def _drop_cell_files(calibration: Path) -> None:
    for f in calibration.parent.glob(f"{calibration.name}.cell*"):
        f.unlink(missing_ok=True)


def _put(path: Path, state: dict) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(state))
    partial.replace(path)


def _poll(look, path: Path, every: float = 0.01):
    # what look finds at path, asked again until it finds something
    deadline = time.time() + CALIBRATION_WAIT
    while time.time() < deadline:
        found = look()
        if found is not None:
            return found
        time.sleep(every)
    raise TimeoutError(f"nothing usable arrived at {path}")


def _take(path: Path, ready) -> dict:
    def look() -> Optional[dict]:
        try:
            state = json.loads(path.read_text())
        except FileNotFoundError:
            return None
        return state if ready(state) else None

    return _poll(look, path)


class _CellPool:
    # one re-centring fed by every rank; the ranks meet every CELL_STEP frames, so
    # which frames see which cell depends on frame counts alone, never on timing

    def __init__(self, p, calibration_file: str, rank: int, world_size: int):
        self.p, self.file, self.rank, self.world = p, calibration_file, rank, world_size
        self.left = p.cell_calibrate_rounds if p.cell_calibrate else 0
        p.cell_calibrate_rounds = 0
        self.k = self.applied = 0
        self.cells: list[list[float]] = []
        self.pending: list[CellParams] = []
        self.finished: set[int] = set()
        self.waited = 0.0

    def add(self, result, frames: int) -> None:
        if not self.left:
            return
        alpha = self.p.cell_calibrate_alpha
        self.cells.extend(
            [c.cell.a, c.cell.b, c.cell.c, c.cell.alpha, c.cell.beta, c.cell.gamma]
            for c in result.crystals
            if c.enrich_p is not None and c.enrich_p <= alpha
        )
        if frames % CELL_STEP == 0:
            began = time.time()
            self.k += 1
            if self.rank:
                self._report()
            else:
                self._decide(frames >= CELL_FRAMES)
            self.waited += time.time() - began

    def close(self) -> None:
        # a rank that ends early leaves the pool without holding the others up
        if not self.left:
            return
        self.left = 0
        if self.rank:
            _put(_cell_path(self.file, self.rank), {"cells": self.cells, "done": True})
        else:
            self._publish()

    def _report(self) -> None:
        cells, self.cells = self.cells, []
        _put(_cell_path(self.file, self.rank), {"k": self.k, "cells": cells})
        said = _take(
            _cell_path(self.file), lambda d: not d["rounds"] or d["k"] >= self.k
        )
        if said["applied"] > self.applied:
            if self.p._cell_origin is None:
                self.p._cell_origin = self.p.indexer.target_cell
            self.p.indexer.set_target_cell(CellParams(*said["cell"]))
        self.applied, self.left = said["applied"], said["rounds"]

    def _decide(self, last: bool) -> None:
        pooled, self.cells = self.cells, []
        for r in range(1, self.world):
            if r in self.finished:
                continue
            heard = _take(
                _cell_path(self.file, r),
                lambda d: d.get("done") or d["k"] == self.k,
            )
            pooled += heard["cells"]
            if heard.get("done"):
                self.finished.add(r)
        self.pending += [CellParams(*c) for c in pooled]
        if len(self.pending) >= self.p.cell_calibrate_after:
            self.p._recalibrate_cell(self.pending)
            self.applied += self.p.cell_calibrations[-1].applied
            self.pending = []
            self.left -= 1
        if last:
            self.left = 0
        self._publish()

    def _publish(self) -> None:
        c = self.p.indexer.target_cell
        _put(
            _cell_path(self.file),
            {
                "k": self.k,
                "cell": [c.a, c.b, c.c, c.alpha, c.beta, c.gamma],
                "applied": self.applied,
                "rounds": self.left,
            },
        )


def _startup(times: dict, frames: int) -> dict:
    # seconds spent in each step from the spawn to the first result, then the rest
    steps = (
        ("imports", "spawned", "entered"),
        ("cuda context", "entered", "context"),
        ("waiting for calibration", "context", "go"),
        ("calibration load", "start", "loaded"),
        ("noise warm-up", "loaded", "warmed"),
        ("first frame", "warmed" if "warmed" in times else "loaded", "frame"),
        ("first result", "frame" if "frame" in times else "loaded", "result"),
    )
    out = {k: times[b] - times[a] for k, a, b in steps if a in times and b in times}
    end = time.time()
    if "result" in times:
        out[f"remaining {frames} frames"] = end - times["result"]
    if times.get("pooled"):
        out["of which pooling the cell"] = times["pooled"]
    return out


def _slot_entry(
    slot: int,
    slots: list[torch.device],
    cfg: BlockConfig,
    output: str,
    go,
    plan,
    size,
    threads,
    spawned: float,
) -> None:
    # set up while the parent calibrates, then take a rank or stand down
    entered = time.time()
    dev = slots[slot]
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
        torch.zeros(1, device=dev)
    ready = time.time()
    go.wait()
    if plan[slot] < 0:
        return
    if threads.value > 0:
        cfg.threads = threads.value
    times = {
        "spawned": spawned,
        "entered": entered,
        "context": ready,
        "go": time.time(),
    }
    run_block(plan[slot], size.value, dev, cfg, _part_path(output, plan[slot]), times)


def run_data_parallel(
    list_file: PathLike,
    geometry_file: PathLike,
    cell_file: PathLike,
    output: PathLike,
    *,
    devices: Optional[Union[int, Sequence[Union[str, torch.device]]]] = None,
    mask_file: Optional[PathLike] = None,
    start: Optional[int] = None,
    stop: Optional[int] = None,
    batch_size: int = 8,
    seed: Optional[SeedConfig] = None,
    integrate: Optional[IntegrateConfig] = None,
    refine: Optional[RefineConfig] = None,
    peak_size_max: int = 30,
    recalibrate_every: Optional[int] = None,
    seed_frames: int = 32,
    random_seed: int = 1988,
    target_noise_peaks: Union[float, str, None] = 5.0,
    noise_mode: str = "online",
    radial_noise: bool = False,
    by_file: bool = False,
    warmup_frames: int = 16,
    noise_decay: float = 1.0,
    flux_variance: Optional[bool] = None,
    flux_var_floor: float = 0.15,
    frame_screen_frac: float = 0.1,
    panel: str = "0",
    enrich_gate: bool = False,
    enrich_alpha: float = 1e-3,
    cell_calibrate: bool = True,
    cell_calibrate_after: int = 200,
    accelerated_calibration: bool = True,
    threads_per_worker: Optional[int] = None,
    workers_per_gpu: Union[int, str] = 1,
    keep_parts: bool = False,
    quiet: bool = False,
) -> Path:
    """Index a run across several devices of one node and merge the outputs.

    Calibration runs once, in the calling process on the first device, and is
    saved beside the parts. Each worker updates the online noise model on the
    500 frames before its block, which a single run would have seen there, and
    so finds as many peaks at the start of its block. Each device runs
    in its own process, started before the calibration, whose imports and CUDA
    set-up overlap it. The process then loads the calibration and indexes a
    contiguous block of frames, and prints the time each start-up step took. A
    device may be listed more than once to run several workers on it. The
    parts are merged into ``output`` in frame order. A single device runs
    inline.
    Parameters not listed below take their meaning and default from
    :class:`Probixi`, :meth:`Probixi.calibrate`, and
    :meth:`Probixi.index_frame_stream`.

    Parameters
    ----------
    list_file, geometry_file, cell_file : str or Path
        As for :class:`Probixi`. A cell file is required.
    output : str or Path
        A ``.stream`` file, or a ``.db`` or ``.duckdb`` database. Parts are
        written beside it as ``<output>.rank<N>``.
    devices : int or sequence of str or torch.device, optional
        Every visible CUDA device by default, or :func:`auto_device` without
        CUDA. An int selects the first N CUDA devices; a sequence names them.
    start, stop : int, optional
        Frame range of the whole run, start inclusive and stop exclusive.
    seed_frames : int, default 32
        Seed frames for calibration, ``n_seed`` of :meth:`Probixi.calibrate`.
    target_noise_peaks : float, "auto" or None, default 5.0
        Noise budget of :meth:`Probixi.calibrate`. ``"auto"`` scales the budget
        with the valid pixels. None skips the threshold calibration and keeps
        ``mf_threshold``.
    panel : str, default "0"
        Panel name for peaks outside every geometry panel, as for
        :class:`DataOffloader`.
    enrich_gate : bool, default False
        Keep only lattices whose chance probability ``enrich_p`` is at most
        ``enrich_alpha``.
    enrich_alpha : float, default 1e-3
        Threshold of ``enrich_gate``; ignored without it.
    threads_per_worker : int, optional
        CPU threads per worker. With several devices the default divides the
        CPU count between them.
    workers_per_gpu : int or "auto", default 1
        Workers on each listed device. ``"auto"`` starts, on every CUDA device,
        as many as fit in the free memory left after calibration, taking twice
        the calibration's peak memory plus 1 GiB per worker, at most one worker
        per two CPU cores, and at most one worker per 2000 frames. A CPU or MPS
        device keeps one worker.
    keep_parts : bool, default False
        Keep the per-device parts after the merge.
    quiet : bool, default False
        Suppress the per-device progress lines.

    Returns
    -------
    Path
        ``output``.
    """
    dev_list = resolve_devices(devices)
    _validate_cuda_devices(dev_list)
    auto = workers_per_gpu == "auto"
    if not auto:
        dev_list = [d for d in dev_list for _ in range(int(workers_per_gpu))]
    world = len(dev_list)
    given_threads = threads_per_worker
    if threads_per_worker is None and (world > 1 or auto):
        threads_per_worker = max(1, usable_cpus() // world)

    # resolve the absolute frame range once (metadata-only scan)
    loader = DataLoader(list_file, geometry_file=geometry_file, cell_file=cell_file)
    if loader.metadata.cell is None:
        raise RuntimeError("multi-GPU indexing requires a cell_file")
    if is_duckdb_path(output):
        check_unique_frames(loader.metadata.files)
    n_frames = loader.metadata.n_frames
    lo = int(start) if start is not None else 0
    hi = int(stop) if stop is not None else n_frames
    hi = min(hi, n_frames)

    cfg = BlockConfig(
        list_file=str(list_file),
        geometry_file=str(geometry_file),
        cell_file=str(cell_file),
        start=lo,
        stop=hi,
        mask_file=str(mask_file) if mask_file is not None else None,
        batch_size=batch_size,
        seed=seed,
        integrate=integrate,
        refine=refine,
        peak_size_max=peak_size_max,
        recalibrate_every=recalibrate_every,
        seed_frames=seed_frames,
        random_seed=random_seed,
        calibration_seed=torch.initial_seed(),
        target_noise_peaks=target_noise_peaks,
        noise_mode=noise_mode,
        radial_noise=radial_noise,
        by_file=by_file,
        warmup_frames=warmup_frames,
        noise_decay=noise_decay,
        flux_variance=flux_variance,
        flux_var_floor=flux_var_floor,
        frame_screen_frac=frame_screen_frac,
        panel=panel,
        enrich_gate=enrich_gate,
        enrich_alpha=enrich_alpha,
        cell_calibrate=cell_calibrate,
        cell_calibrate_after=cell_calibrate_after,
        accelerated_calibration=accelerated_calibration,
        threads=threads_per_worker,
        quiet=quiet,
        db=is_duckdb_path(output),
    )

    calibration = Path(f"{output}.calibration.pt")
    calibration.unlink(missing_ok=True)
    _drop_cell_files(calibration)
    cuda = dev_list[0].type == "cuda"
    shared = world > 1 or auto
    # workers start now, so their imports and CUDA set-up overlap the calibration
    bounds = _workers_that_fit(None, world, hi - lo)[2:]
    slots = [d for d in dev_list for _ in range(min(bounds) if auto and cuda else 1)]
    early = shared and len(slots) > 1
    if early:
        ctx = torch.multiprocessing.get_context("spawn")
        go = ctx.Event()
        plan = ctx.Array("i", [-1] * len(slots), lock=False)
        size = ctx.Value("i", 0, lock=False)
        threads = ctx.Value("i", 0, lock=False)
        cfg.calibration_file = str(calibration)
        pool = spawn(
            _slot_entry,
            args=(slots, cfg, str(output), go, plan, size, threads, time.time()),
            nprocs=len(slots),
            join=False,
        )
    try:
        if shared:
            # the worker thread count keeps CPU reductions in the order a rank would use
            if cfg.threads is not None and cfg.threads > 0:
                torch.set_num_threads(cfg.threads)
            if cuda:
                torch.cuda.set_device(dev_list[0])
                torch.cuda.reset_peak_memory_stats(dev_list[0])
            p = _calibrated(dev_list[0], cfg)
            torch.save(p, calibration)
            del p
            if cuda:
                torch.cuda.empty_cache()
            cfg.calibration_file = str(calibration)
        if auto:
            n, by_memory, by_cores, by_frames = _workers_that_fit(
                dev_list[0], world, hi - lo
            )
            if not quiet:
                print(
                    f"{n} worker(s) per device: free memory fits {by_memory}, "
                    f"{usable_cpus()} cores fit {by_cores}, {hi - lo} frames fit "
                    f"{by_frames} at {MIN_FRAMES_PER_WORKER} each",
                    flush=True,
                )
            dev_list = [d for d in dev_list for _ in range(n)]
            world = len(dev_list)
            if given_threads is None:
                cfg.threads = max(1, usable_cpus() // world)

        if cuda and world > len(set(dev_list)) and not _mps_running():
            warnings.warn(
                f"{world} workers share {len(set(dev_list))} CUDA device(s) and no "
                "CUDA MPS daemon is running, so their kernels take turns on the GPU. "
                "Start nvidia-cuda-mps-control -d before the run; see 'Several "
                "workers on one GPU' in the getting-started guide.",
                stacklevel=2,
            )
        part_paths = [_part_path(output, r) for r in range(world)]
        for part in part_paths:  # drop stale parts from a previous run
            _remove_part(part)
        if early:
            # the first slots of each device take the ranks, the rest stand down
            seen: dict[str, int] = {}
            for i, d in enumerate(slots):
                k = seen.get(str(d), 0)
                if k < dev_list.count(d):
                    plan[i] = sum(1 for x in plan if x >= 0)
                seen[str(d)] = k + 1
            size.value, threads.value = world, cfg.threads or 0
            go.set()
            while not pool.join():
                pass
        else:
            # inline: no process overhead, and works for a single cpu/mps device
            run_block(0, 1, dev_list[0], cfg, part_paths[0])
    except BaseException:
        if early and not go.is_set():
            go.set()
            while not pool.join():
                pass
        raise

    if cfg.db:
        merge_dbs(part_paths, output, cfg.random_seed)
    else:
        merge_streams(part_paths, output)

    totals = {"frames": 0, "hits": 0, "indexed": 0, "crystals": 0}
    for part in part_paths:
        sidecar = Path(f"{part}.stats.json")
        if sidecar.exists():
            s = json.loads(sidecar.read_text())
            for k in totals:
                totals[k] += int(s.get(k, 0))
    if not quiet:
        print(
            f"Merged {world} block(s) -> {output}: {totals['frames']} frames, "
            f"{totals['hits']} hits, {totals['indexed']} indexed, {totals['crystals']} crystals",
            flush=True,
        )
    if not keep_parts:
        for part in part_paths:
            _remove_part(part)
        calibration.unlink(missing_ok=True)
        _drop_cell_files(calibration)
    return Path(output)


def _env_int(*names: str, default: Optional[int] = None) -> Optional[int]:
    for name in names:
        val = os.environ.get(name)
        if val is not None:
            try:
                return int(val)
            except ValueError as exc:
                raise ValueError(f"env var {name}={val!r} is not an integer") from exc
    return default


def run_block_from_env(cfg: BlockConfig, output: PathLike) -> dict:
    """Index this process's block, with its rank and world size from the environment.

    Reads ``RANK``, ``WORLD_SIZE``, and ``LOCAL_RANK`` (torchrun), or
    ``SLURM_PROCID``, ``SLURM_NTASKS``, and ``SLURM_LOCALID`` (srun). Each rank
    uses the GPU of its local rank, or the only one it sees, or the CPU without
    CUDA, and writes ``<output>.rank<N>``.

    Parameters
    ----------
    cfg : BlockConfig
        Settings shared by every rank; ``start`` and ``stop`` span the whole run.
    output : str or Path
        Path of the merged output; the parts are written beside it.

    Returns
    -------
    dict
        Block statistics: ``rank``, ``device``, ``lo``, ``hi``, ``frames``,
        ``hits``, ``indexed``, and ``crystals``.

    Notes
    -----
    Rank 0 calibrates once and saves the result beside the output as
    ``<output>.calibration.<run>.pt``, named by the Slurm job and step or the
    torchrun run ID. The other ranks wait for it, load it and warm their noise
    model on the frames before their block. They then wait for the cell rank 0
    re-centres during its first frames, saved as ``<calibration>.cell.json``.
    Without a run ID every rank calibrates on its own. No rank merges the parts. Once every part exists on a
    shared filesystem, merge them with :func:`merge_streams`, or with
    ``probixi.tools.multigpu.merge_dbs`` when ``cfg.db`` is set.
    """
    rank = _env_int("RANK", "SLURM_PROCID", default=0) or 0
    world = _env_int("WORLD_SIZE", "SLURM_NTASKS", default=1) or 1
    local = _env_int("LOCAL_RANK", "SLURM_LOCALID", default=rank) or 0
    device = torch.device("cpu")
    if torch.cuda.is_available():
        # srun --gpus-per-task shows each rank its own GPU only, as cuda:0
        device = torch.device("cuda", local % torch.cuda.device_count())
    times = None
    run = _run_id()
    if world > 1 and run is not None and cfg.calibration_file is None:
        shared = Path(f"{output}.calibration.{run}.pt")
        times = {"context": time.time()}
        if rank == 0:
            # the thread count keeps CPU reductions in the order every rank uses
            if cfg.threads is not None and cfg.threads > 0:
                torch.set_num_threads(cfg.threads)
            if device.type == "cuda":
                torch.cuda.set_device(device)
            partial = shared.with_name(shared.name + ".partial")
            torch.save(_calibrated(device, cfg), partial)
            partial.replace(shared)
        else:
            _poll(lambda: shared.exists() or None, shared, every=1.0)
        times["go"] = time.time()
        cfg = replace(cfg, calibration_file=str(shared))
    return run_block(rank, world, device, cfg, _part_path(output, rank), times)


CALIBRATION_WAIT = 3600  # seconds a rank waits for another rank's file


def _run_id() -> Optional[str]:
    # one name per launch, so a later launch never loads an earlier calibration
    job = os.environ.get("SLURM_JOB_ID")
    if job is not None:
        return f"{job}.{os.environ.get('SLURM_STEP_ID', '0')}"
    run = os.environ.get("TORCHELASTIC_RUN_ID")
    return None if run in (None, "", "none") else run
