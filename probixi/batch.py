from __future__ import annotations

import os
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Iterator, Optional

import torch

from .io.device_file import DeviceFile
from .io.fetch import FilePool
from .io.frames import _index_runs
from .kernels import select
from .peakfinding.noise.file_fit import DECODE_BATCH, BatchFit, fit_batch
from .peakfinding.noise.radial_frame import FrameRadialNoise
from .probixi import Probixi

__all__ = [
    "BatchProbixi",
    "calibrate_run",
    "file_of",
    "fit_batch",
    "run_batches",
    "run_parallel",
    "BatchFit",
]


class BatchProbixi(Probixi):
    """:class:`Probixi` that processes a run file by file (the ``probixi`` default).

    Each file is read into memory, decoded on the device, and indexed against a
    background model fitted to that file alone; run constants are calibrated
    once, on the first file (docs/overview/peakfinding.md, "Batch mode").

    Parameters
    ----------
    radial_noise : bool, default True
        As :class:`Probixi`, fitted to each file instead of the seed frames.
    *args, **kwargs
        As :class:`Probixi`.
    """

    _current: Optional[DeviceFile] = None
    _globals: list = []
    _local: dict = {}

    def __init__(self, *args, radial_noise: bool = True, **kwargs):
        super().__init__(*args, radial_noise=radial_noise, **kwargs)

    def use_file(self, source: DeviceFile, indices: list[int]) -> None:
        # serve frames from source, whose frame k is run frame indices[k]
        self._current, self._globals = source, list(indices)
        self._local = {g: k for k, g in enumerate(self._globals)}

    def _sample_frame_indices(self, k: int, exclude=(), span=None) -> list[int]:
        skip = set(exclude)
        pool = [g for g in self._globals if g not in skip]
        return sorted(random.Random(self.random_seed).sample(pool, min(k, len(pool))))

    def _frames_at(self, indices) -> Iterator[torch.Tensor]:
        try:
            idx = [self._local[int(i)] for i in indices]
        except KeyError:
            raise IndexError(
                "batch mode reads frames of the current file only"
            ) from None
        for s in range(0, len(idx), DECODE_BATCH):
            yield from self._prepared(
                *self._clean(self._current.decode(idx[s : s + DECODE_BATCH]))
            )

    def frames(self, start=None, stop=None, batch_size=1, prefetch=2, indices=None):
        # frames of the file in hand come from it, prepared; any other frame from disk
        want = list(indices) if indices is not None else None
        if want is None and start is not None and stop is not None:
            want = list(range(start, stop))
        if self._current is not None and want and all(i in self._local for i in want):
            return self._frames_at(want)
        return super().frames(start, stop, batch_size, prefetch, indices)

    def fit_noise(self, frames) -> "BatchProbixi":
        self.noise_fit = fit_batch(self.noise, self._current, self.dtype)
        return self

    def _stream_frames(self, frames):
        # file_frames already cleans and models each stack
        return frames

    def file_frames(
        self, lo: int = 0, hi: Optional[int] = None
    ) -> Iterator[torch.Tensor]:
        # frames lo:hi of the current file, decoded on the device
        hi = self._current.n_frames if hi is None else hi
        for s in range(lo, hi, DECODE_BATCH):
            yield from self._prepared(
                *self._clean(self._current.decode(range(s, min(s + DECODE_BATCH, hi))))
            )


def _runs(indices: list[int]) -> list[tuple[int, int, int]]:
    # (local start, local end, run start) of each stretch of consecutive run frames
    runs, lo = [], 0
    for a, b in _index_runs(indices):
        runs.append((lo, lo + b - a, a))
        lo += b - a
    return runs


@dataclass
class RunStats:
    files: list = field(default_factory=list)
    calibration_file: Optional[str] = None
    calibration_s: float = 0.0
    seconds: float = 0.0
    pool: dict = field(default_factory=dict)


def _run_entries(meta) -> dict:
    # filename -> [(entry, index of its first frame in the run)], in list order
    entries, offset = {}, 0
    for info in meta.files.values():
        entries.setdefault(info.filename, []).append((info, offset))
        offset += info.n_frames
    return entries


def _in_range(entries: dict, frame_range: Optional[tuple[int, int]]) -> dict:
    # filename -> run frames of that file inside [lo, hi), files with none dropped
    lo, hi = frame_range or (0, None)
    out = {}
    for path, items in entries.items():
        idx = [s + i for info, s in items for i in range(info.n_frames)]
        keep = [g for g in idx if g >= lo and (hi is None or g < hi)]
        if keep:
            out[path] = keep
    return out


def _segments(chosen: dict, every: Optional[int]) -> dict:
    # filename -> (boundary of the segment of its first frame, the segment's first file)
    first: dict = {}
    out = {}
    for path, idx in chosen.items():
        boundary = idx[0] // every * every if every else 0
        first.setdefault(boundary, path)
        out[path] = (boundary, first[boundary])
    return out


class _Reader:
    # files of a run read whole and decoded on the device, served to a BatchProbixi
    def __init__(self, probixi: BatchProbixi, entries: dict, budget: Optional[int]):
        self.probixi, self.entries, self.budget = probixi, entries, budget
        self.device = torch.device(probixi.device)
        cuda = self.device.type == "cuda"
        self.kernel = select("decode", cuda)
        self.decoders: dict = {}
        self.stream = torch.cuda.Stream(self.device) if cuda else None

    def open(self, image) -> tuple[DeviceFile, list[int]]:
        infos = [info for info, _ in self.entries[image.path]]
        indices = [
            s + i for info, s in self.entries[image.path] for i in range(info.n_frames)
        ]
        source = DeviceFile(
            image, infos, self.device, self.decoders, self.kernel, stream=self.stream
        )
        self.probixi.use_file(source, indices)
        return source, indices

    def calibrate(self, path: str, seed: int, **opts):
        # run constants from one file, with torch seeded so every worker agrees
        px, reference = self.probixi, None
        if px._noise is not None:
            # a recalibration starts from a fresh model, as with random reads
            reference = px._scale_ref
            px._noise = px._finder = None
            px._beamstop_qmin = None
            px.threshold_calibration = None
        pool = FilePool([path], budget=self.budget)
        try:
            for image in pool:
                source, _ = self.open(image)
                self.probixi._ensure_built(next(self.probixi.file_frames(0, 1)))
                devices = [self.device.index or 0] if self.device.type == "cuda" else []
                with torch.random.fork_rng(devices=devices):
                    torch.manual_seed(seed)
                    cal = self.probixi.calibrate(**opts)
                source.close()
        finally:
            pool.close()
        if reference is not None and not px.noise.per_frame:
            px._scale_ref = reference  # scales stay relative to the first background
        return cal

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)


def _writer(
    probixi, output, *, peaks_only, part, rank, geometry_file, panel, frame_range
):
    # the offloader of the output's kind and its write method
    from .io import DataOffloader, DuckDBOffloader, PeakOffloader, is_duckdb_path

    meta = probixi.metadata
    lo, hi = frame_range or (0, meta.n_frames)
    to_db = is_duckdb_path(output)
    if peaks_only and not to_db:
        off = PeakOffloader(output, geometry_file=geometry_file, files=meta.files)
        return off, off.write
    kw = dict(geometry=probixi.geometry, geometry_file=geometry_file, files=meta.files,
              panel=panel)  # fmt: skip
    if not peaks_only:
        kw.update(cell=probixi.target_cell, integration=probixi.integration_recipe)
    if not to_db:
        off = DataOffloader(output, **kw)
        return off, off.write
    kw.update(
        calibration=lambda: probixi.calibration_summary,
        frame_range=(0, 0) if part else (lo, hi),
        rank=rank,
    )
    if part:
        kw["calibrate_model_var"] = False
    off = DuckDBOffloader(output, **kw)
    return off, (off.write_peaks if peaks_only else off.write)


def run_batches(
    probixi: BatchProbixi,
    output: str,
    *,
    files: Optional[list[str]] = None,
    frame_range: Optional[tuple[int, int]] = None,
    recalibrate_every: Optional[int] = None,
    peaks_only: bool = False,
    panel: str = "0",
    calibration_file: Optional[str] = None,
    part: bool = False,
    rank: int = 0,
    geometry_file: Optional[str] = None,
    budget: Optional[int] = None,
    batch_size: int = 8,
    n_seed: int = 32,
    calibration_seed: int = 0,
    enrich_alpha: Optional[float] = None,
    target_noise_peaks="auto",
    calibration_state: Optional[str] = None,
    on_calibrated: Optional[Callable[[BatchProbixi], None]] = None,
    log=print,
) -> RunStats:
    """Process a run file by file into a DuckDB database, stream or peak files.

    Run constants are calibrated on the first file processed, with torch seeded
    by ``calibration_seed``, so every worker of a run calibrates identically.
    Each file is then fitted (its background model) and processed against that
    model, in the order the files arrive.

    Parameters
    ----------
    probixi : BatchProbixi
        Built from the run's list, geometry and cell.
    output : str
        A ``.db``/``.duckdb`` database, else a CrystFEL stream, or with
        ``peaks_only`` a directory of CXI peak files.
    files : list of str, optional
        The run's files this call processes; all of them by default.
    frame_range : (int, int), optional
        Run frames ``[start, stop)`` to process; files outside it are not read.
    recalibrate_every : int, optional
        Recalibrate the run constants for every segment of this many run frames,
        on the first file whose first frame falls in it. A file takes the
        constants of the segment its first frame falls in.
    peaks_only : bool
        Find peaks without indexing.
    panel : str
        Panel name for peaks outside every geometry panel.
    calibration_file : str, optional
        File the run constants are calibrated on; the first processed by default.
        Not with ``recalibrate_every``.
    part : bool
        Write a part for :func:`probixi.tools.multigpu.merge_dbs` or
        :func:`~probixi.tools.multigpu.merge_streams`: no model-variance or
        error-model fit, and no rows for frames this call does not process.
    rank : int
        Worker number written to the database.
    geometry_file : str, optional
        Geometry recorded in the output.
    budget : int, optional
        Bytes of RAM for files read ahead; a share of the node's by default.
    batch_size, n_seed, enrich_alpha, target_noise_peaks
        As the CLI's ``--batch-size``, ``--seed-frames``, ``--enrich-alpha`` (with
        ``--enrich-gate``) and ``--target-noise-peaks``.
    calibration_seed : int
        Torch seed of the first calibration; a recalibration is seeded by its
        segment's first frame, as with random reads.
    calibration_state : str, optional
        File of :func:`save_calibration` to take the first segment's run
        constants from instead of calibrating.
    on_calibrated : callable, optional
        Called with ``probixi`` once its first calibration is done, before the
        first file.
    log : callable
        Receives one line per calibration and one row per file.

    Returns
    -------
    RunStats
        Per-file counts and timings, calibration and total seconds.
    """
    t_run = time.perf_counter()
    meta = probixi.metadata
    entries = _run_entries(meta)
    if frame_range is not None:
        lo, hi = frame_range
        frame_range = (lo or 0, meta.n_frames if hi is None else min(hi, meta.n_frames))
    every = recalibrate_every or None
    if every and calibration_file is not None:
        raise ValueError("calibration_file and recalibrate_every exclude each other")
    # segments and their calibration files over the whole run, so every worker agrees
    chosen = _in_range(entries, frame_range)
    if not chosen:
        raise ValueError(f"no frames of the run in {frame_range}")
    segment = _segments(chosen, every)
    files = [f for f in (list(chosen) if files is None else files) if f in chosen]
    reader = _Reader(probixi, entries, budget)
    stats = RunStats(calibration_file=calibration_file or next(iter(chosen)))
    # the in-stream cell re-centring would make results depend on file order
    probixi.cell_calibrate_rounds = 0
    opts = dict(n_seed=n_seed, target_noise_peaks=target_noise_peaks)

    def calibrate(boundary: int, path: str, state: Optional[str] = None) -> None:
        t0 = time.perf_counter()
        if state is not None:
            load_calibration(probixi, state)
            cal = probixi.calibration
        else:
            seed = calibration_seed if boundary == 0 or not every else boundary
            cal = reader.calibrate(path, seed, **opts)
        seconds = time.perf_counter() - t0
        stats.calibration_s += seconds
        tc = probixi.threshold_calibration
        log(
            f"[{rank}] calibrated on {path} in {seconds:.1f} s: "
            f"kappa={cal.kappa:.2f} prior={cal.prior_peak:.4f} "
            f"bg_z_var={cal.background_var:.3f} var_scale={cal.var_scale:.3f} "
            f"threshold={tc.threshold if tc else probixi.mf_threshold:.2f} "
            f"flux_variance={probixi.flux_variance} radii={probixi.integration_radii}"
        )

    # every worker starts from the run's first segment, which rank 0 shares
    current, first = segment[next(iter(chosen))]
    calibrate(current, calibration_file or first, calibration_state)
    if on_calibrated is not None:
        on_calibrated(probixi)

    off, write = _writer(probixi, output, peaks_only=peaks_only, part=part, rank=rank,
                         geometry_file=geometry_file, panel=panel, frame_range=frame_range)  # fmt: skip
    pool = FilePool(files, budget=budget)
    with off:
        for image in pool:
            boundary, cal_path = segment[image.path]
            if boundary != current:
                calibrate(boundary, cal_path)
                current = boundary
            t0 = time.perf_counter()
            source, indices = reader.open(image)
            t_prep = time.perf_counter() - t0
            fit = fit_batch(probixi.noise, source, probixi.dtype, views=False)
            t1 = time.perf_counter()
            keep = set(chosen[image.path])
            local = [k for k, g in enumerate(indices) if g in keep]
            counts = dict(frames=0, hits=0, indexed=0, crystals=0)
            for lo, hi, start in _runs([indices[k] for k in local]):
                lo, hi = local[lo], local[hi - 1] + 1
                frames = probixi.file_frames(lo, hi)
                if peaks_only:
                    peaks = probixi.peak_stream(
                        frames,
                        start_index=start,
                        update_noise=False,
                        estimate_scale=False,
                    )
                    for result in peaks:
                        counts["frames"] += 1
                        if len(result):
                            counts["hits"] += 1
                            write(result)
                    continue
                stream = probixi.index_frame_stream(
                    frames,
                    batch_size=batch_size,
                    start_index=start,
                    update_noise=False,
                    enrich_alpha=enrich_alpha,
                )
                for result in stream:
                    write(result)
                for key in counts:
                    counts[key] += getattr(stream.stats, key)
            reader.synchronize()
            t2 = time.perf_counter()
            row = dict(
                rank=rank,
                file=image.path,
                **counts,
                blank=fit.n_blank,
                dark=len(fit.dark),
                read_s=round(image.seconds, 2),
                prep_s=round(t_prep, 2),
                pass1_s=round(t1 - t0 - t_prep, 2),
                pass2_s=round(t2 - t1, 2),
                mode=source.mode,
            )
            if fit.radial is not None:
                r = fit.radial
                row.update(
                    level_cv=round(r.level_cv, 3),
                    gain=round(r.gain, 3),
                    n_hot=r.n_hot,
                    rho=r.rho,
                    mf_scale=[
                        round(probixi.noise.mf_scale(k), 3)
                        for k in probixi.finder._mf_kernels
                    ],
                    sharing=round(r.sharing_factor, 3),
                    local_w=round(r.local_weight_median, 3),
                    local_w_above_half=round(r.local_weight_above_half, 3),
                    var_inflation=round(r.pixel_var_inflation, 3),
                )
            stats.files.append(row)
            log(row)
            source.close()
    pool.close()
    stats.seconds = time.perf_counter() - t_run
    stats.pool = pool.stats
    return stats


def calibrate_run(
    probixi: BatchProbixi,
    *,
    frame_range: Optional[tuple[int, int]] = None,
    calibration_seed: int = 0,
    budget: Optional[int] = None,
    **opts,
):
    """Calibrate the run constants on the first file in ``frame_range``, as
    :func:`run_batches` does, without processing the run.

    ``opts`` go to :meth:`~probixi.Probixi.calibrate` (``n_seed``,
    ``target_noise_peaks``). Returns its result.
    """
    entries = _run_entries(probixi.metadata)
    chosen = _in_range(entries, frame_range)
    if not chosen:
        raise ValueError(f"no frames of the run in {frame_range}")
    probixi.cell_calibrate_rounds = 0
    return _Reader(probixi, entries, budget).calibrate(
        next(iter(chosen)), calibration_seed, **opts
    )


@contextmanager
def file_of(
    probixi: BatchProbixi, index: int, budget: Optional[int] = None, fit: bool = True
):
    """Serve the file holding run frame ``index``, with its background fitted.

    For :meth:`~probixi.Probixi.show_frame` on a calibrated
    :class:`BatchProbixi`, or with ``fit=False`` for
    :meth:`~probixi.Probixi.noise_diagnostics` before calibration; the file is
    released on leaving the block.
    """
    entries = _run_entries(probixi.metadata)
    path = next(
        (p for p, items in entries.items()
         if any(s <= index < s + info.n_frames for info, s in items)),
        None,
    )  # fmt: skip
    if path is None:
        raise IndexError(f"frame {index} is not in the run")
    pool = FilePool([path], budget=budget)
    try:
        for image in pool:
            source, _ = _Reader(probixi, entries, budget).open(image)
            try:
                if fit:
                    fit_batch(probixi.noise, source, probixi.dtype, views=False)
                yield source
            finally:
                source.close()
                probixi._current = None
    finally:
        pool.close()


# Members of a calibrated BatchProbixi that belong to the file in hand, not the run
_FILE_STATE = ("_current", "_globals", "_local")


def save_calibration(probixi: BatchProbixi, path: str) -> None:
    # run constants for load_calibration in another process, without the frame caches
    noise = probixi._noise
    if isinstance(noise, FrameRadialNoise):
        noise._cache, noise._last = (), None
    if noise is not None:
        noise._cleaned = ()  # the masks of the frames cleaned at load
    if probixi._finder is not None:
        probixi._finder._mf_cache = probixi._finder._score_cache = ()
    for scale in (getattr(probixi, "_scale_ref", None),):
        if scale is not None:
            scale._pending = None
    state = {k: v for k, v in vars(probixi).items() if k not in _FILE_STATE}
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_calibration(probixi: BatchProbixi, path: str) -> None:
    # into a BatchProbixi built from the same arguments as the calibrated one
    state = torch.load(path, map_location=probixi.device, weights_only=False)
    vars(probixi).update(state)


def _worker(
    rank: int,
    workers: int,
    kwargs: dict,
    run: dict,
    parts: list,
    queue,
    calibrated,
    devices: Optional[list] = None,
) -> None:
    from .tools.multigpu import cap_torch_threads, usable_cpus

    cap_torch_threads(max(1, usable_cpus() // workers))
    if devices:
        device = torch.device(devices[rank % len(devices)])
        if device.type == "cuda":
            # only this worker's GPU is visible, as cuda:0, so shared state names one device
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            index = device.index or 0
            if visible:
                index = visible.split(",")[index]
            os.environ["CUDA_VISIBLE_DEVICES"] = str(index)
            device = torch.device("cuda", 0)
        kwargs = dict(kwargs, device=device)
    probixi = BatchProbixi(**kwargs)
    files = list(_in_range(_run_entries(probixi.metadata), run.get("frame_range")))
    files = files[rank::workers]
    # rank 0 calibrates; the others wait for its constants and take them
    state = parts[0] + ".calibration.pt"
    if rank == 0:

        def share(px):
            try:
                save_calibration(px, state)
            finally:
                calibrated.set()

        run = dict(run, on_calibrated=share)
    else:
        calibrated.wait()
        if not os.path.exists(state):
            raise RuntimeError("rank 0 did not share its calibration")
        run = dict(run, calibration_state=state)
    stats = run_batches(probixi, parts[rank], files=files, part=True, rank=rank, **run)
    queue.put((rank, stats.files, stats.calibration_s, stats.seconds, stats.pool))


def run_parallel(
    output: str,
    workers: int,
    probixi_kwargs: dict,
    budget: Optional[int] = None,
    devices: Optional[list] = None,
    **run,
) -> dict:
    """Run :func:`run_batches` in several processes and merge their parts.

    Indexing only, to a database or a stream; ``peaks_only`` takes one process.

    Rank 0 calibrates on the run's first file and the others take its run
    constants. Worker ``r`` processes every ``workers``-th file into a part;
    :func:`~probixi.tools.multigpu.merge_dbs` joins database parts and fits the
    model variance and error model on the whole run;
    :func:`~probixi.tools.multigpu.merge_streams` joins stream parts.

    Parameters
    ----------
    output : str
        DuckDB database or CrystFEL stream to write.
    workers : int
        Worker processes.
    probixi_kwargs : dict
        Arguments every worker builds its :class:`BatchProbixi` from.
    budget : int, optional
        Bytes of RAM for files read ahead, split between the workers.
    devices : list, optional
        Worker ``r`` runs on ``devices[r % len(devices)]``; without it every
        worker uses the device in ``probixi_kwargs``.
    **run
        Passed to :func:`run_batches`.

    Returns
    -------
    dict
        ``seconds``, ``merge_s``, ``indexed`` frames, and per-worker results.
    """
    import torch.multiprocessing as mp

    from .io import is_duckdb_path
    from .io.fetch import memory_budget
    from .tools.multigpu import merge_dbs, merge_streams

    t0 = time.perf_counter()
    budget = memory_budget() if budget is None else budget
    run = dict(run, budget=budget // workers)
    parts = [f"{output}.part{r}" for r in range(workers)]
    ctx = mp.get_context("spawn")
    queue = ctx.SimpleQueue()
    calibrated = ctx.Event()
    procs = [
        ctx.Process(
            target=_worker,
            args=(r, workers, probixi_kwargs, run, parts, queue, calibrated, devices),
        )
        for r in range(workers)
    ]
    for p in procs:
        p.start()
    results = []
    while len(results) < len(procs):
        if not queue.empty():
            results.append(queue.get())
            continue
        # a worker that dies never reports, and rank 0 dying leaves the rest waiting
        failed = [p.exitcode for p in procs if p.exitcode not in (None, 0)]
        if failed:
            for p in procs:
                p.terminate()
            raise RuntimeError(f"a batch worker exited with code {failed[0]}")
        time.sleep(0.2)
    for p in procs:
        p.join()
        if p.exitcode:
            raise RuntimeError(f"a batch worker exited with code {p.exitcode}")
    t_merge = time.perf_counter()
    if is_duckdb_path(output):
        n_indexed = merge_dbs(parts, output)
    else:
        merge_streams(parts, output)
        n_indexed = sum(f["indexed"] for _, rows, *_ in results for f in rows)
    leftovers = [p + s for p in parts for s in ("", ".wal")]
    for path in leftovers + [parts[0] + ".calibration.pt"]:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass
    return dict(
        seconds=time.perf_counter() - t0,
        merge_s=time.perf_counter() - t_merge,
        indexed=n_indexed,
        workers=sorted(results),
    )
