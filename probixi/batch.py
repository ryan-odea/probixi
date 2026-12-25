from __future__ import annotations

import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator, NamedTuple, Optional

import torch

from .io.device_file import DeviceFile
from .io.fetch import FilePool
from .io.frames import _index_runs
from .kernels import select
from .peakfinding.noise.model import ROBUST_K, NoiseModel, value_ok
from .peakfinding.noise.radial_frame import FrameRadialNoise, RadialFit, RadialScale
from .probixi import Probixi

__all__ = ["BatchProbixi", "fit_batch", "run_batches", "run_parallel", "BatchFit"]

# Frames spread over a file whose trimmed statistics give its reference and clip
REFERENCE_FRAMES = 64
# Share of each pixel's largest reference values left out (Bragg peaks)
REFERENCE_TRIM = 0.05
# Below this fraction of the reference level a frame is blank; below DARK_FRACTION, dark
BLANK_FRACTION, DARK_FRACTION = 0.1, 1e-3
# Frames decoded per GPU call
DECODE_BATCH = 16


@dataclass
class BatchFit:
    # what fit_batch used: frames folded in, blank and dark frames, the clip, the radial fit
    n_frames: int
    n_used: int
    n_blank: int
    level: float
    seconds: float
    ceiling: Optional[torch.Tensor] = None
    blank: list = field(default_factory=list)
    radial: Optional[RadialFit] = None
    dark: list = field(default_factory=list)


class Cleaned(NamedTuple):
    frames: torch.Tensor
    ok: torch.Tensor


def clean(
    noise: Optional[NoiseModel],
    frames: torch.Tensor,
    dtype: torch.dtype,
    fill: Optional[torch.Tensor] = None,
) -> Cleaned:
    # a value failing the geometry's flags or not finite is missing and takes `fill`
    if noise is None:
        frames = frames.to(dtype)
        return Cleaned(frames, torch.ones_like(frames, dtype=torch.bool))
    wide = (torch.int32, torch.int64, torch.uint32, torch.uint64, torch.float64)
    v = frames.to(torch.float64 if frames.dtype in wide else torch.float32)
    ok = torch.isfinite(v)
    if noise.value_regions:
        ok = ok & value_ok(v, noise.value_regions)
    x = frames.to(dtype)
    if fill is not None:
        x = torch.where(ok, x, fill.to(dtype))
    return Cleaned(x, ok)


def _levels(frames: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    # mean over valid pixels per frame; a mean stays continuous on integer counts
    m = mask.reshape(-1)
    return frames.reshape(frames.shape[0], -1)[:, m].mean(dim=1)


@torch.no_grad()
def fit_batch(
    noise: NoiseModel,
    source: DeviceFile,
    dtype: torch.dtype = torch.float32,
    views: bool = True,
) -> BatchFit:
    # pass 1: the trimmed reference, then the model; views also feeds the running views
    t0 = time.perf_counter()
    n = source.n_frames
    mask = noise.valid_mask
    k = min(REFERENCE_FRAMES, n)
    picks = sorted({int(round(i * (n - 1) / max(k - 1, 1))) for i in range(k)})
    cleaned = [
        clean(noise, source.decode(picks[s : s + DECODE_BATCH]), dtype)
        for s in range(0, len(picks), DECODE_BATCH)
    ]
    ref = torch.cat([c.frames for c in cleaned])
    ok = torch.cat([c.ok for c in cleaned])
    del cleaned
    drop = max(1, math.ceil(REFERENCE_TRIM * len(picks)))
    # missing values out: neither summed nor among each pixel's largest
    n_ok = ok.sum(0)
    kept = torch.where(ok, ref, 0.0)
    if len(picks) > 1:
        # each pixel's largest values out: a top-k is far cheaper than a sort
        top = (
            torch.where(ok, ref, -torch.inf)
            .topk(min(drop, len(picks) - 1), dim=0)
            .values
        )
        real = torch.isfinite(top)
        top = torch.where(real, top, 0.0)
        n_keep = n_ok - real.sum(0)
        total = kept.sum(0) - top.sum(0)
        squares = (kept * kept).sum(0) - (top * top).sum(0)
        del top, real
    else:
        n_keep = n_ok
        total, squares = kept.sum(0), (kept * kept).sum(0)
    keep = n_keep.to(dtype).clamp_min(1.0)
    centre = total / keep
    spread = torch.where(
        n_keep > 1,
        ((squares - keep * centre * centre) / (keep - 1.0).clamp_min(1.0))
        .clamp_min(0.0)
        .sqrt(),
        0.0,
    )
    ceiling = centre + ROBUST_K * torch.maximum(spread, centre.clamp_min(1.0).sqrt())
    level_ref = float(_levels(torch.where(ok, ref, centre), mask).median())
    del ref, ok, kept

    noise.reset()
    noise.frame_fill = centre
    robust, noise.robust_update = noise.robust_update, False
    views = views or not isinstance(noise, FrameRadialNoise)
    used, blank, dark = 0, [], []
    try:
        for s in range(0, n, DECODE_BATCH):
            cleaned = clean(
                noise, source.decode(range(s, min(s + DECODE_BATCH, n))), dtype, centre
            )
            frames = cleaned.frames
            levels = _levels(frames, mask).tolist()
            # the dark test over the values read: a missing value takes the reference level
            n_read = _levels(cleaned.ok.to(frames.dtype), mask).clamp_min(1e-12)
            dark_levels = (
                _levels(torch.where(cleaned.ok, frames, 0.0), mask) / n_read
            ).tolist()
            del cleaned
            clipped = torch.minimum(frames, ceiling) if views else frames
            for j, (frame, lv, dl) in enumerate(zip(clipped, levels, dark_levels)):
                if level_ref > 0 and lv < BLANK_FRACTION * level_ref:
                    blank.append(s + j)
                    if dl < DARK_FRACTION * level_ref:
                        dark.append(s + j)
                    continue
                if views:
                    noise.update(frame.contiguous())
                used += 1
    finally:
        noise.robust_update = robust
    fit = BatchFit(n, used, len(blank), level_ref, 0.0, ceiling, blank, dark=dark)
    if isinstance(noise, FrameRadialNoise):

        def cleaned_frames(idx):
            c = clean(noise, source.decode(idx), dtype, centre)
            return c.frames, c.ok

        fit.radial = noise.fit_radial(
            lambda idx: clean(noise, source.decode(idx), dtype, centre).frames,
            n,
            ceiling,
            centre,
            spread,
            skip=set(blank),
            dark=noise.dark_variance(cleaned_frames, dark),
        )
    fit.seconds = time.perf_counter() - t0
    return fit


class BatchProbixi(Probixi):
    """:class:`Probixi` that processes a run file by file (``probixi --batch``).

    Each file is read into memory, decoded on the device, and indexed against a
    background model fitted to that file alone; run constants are calibrated
    once, on the first file (docs/overview/peakfinding.md, "Batch mode").

    Parameters
    ----------
    radial_noise : bool, default True
        Model each frame's background as its own ring profile over the file's
        per-pixel response and noise, or keep the file's frozen per-pixel model.
    *args, **kwargs
        As :class:`Probixi`.
    """

    _current: Optional[DeviceFile] = None
    _globals: list = []
    _local: dict = {}
    radial_noise: bool = True

    def __init__(self, *args, radial_noise: bool = True, **kwargs):
        self.radial_noise = radial_noise
        super().__init__(*args, **kwargs)

    def _ensure_built(self, item: torch.Tensor) -> None:
        super()._ensure_built(item)
        if self.radial_noise and type(self._noise) is NoiseModel:
            # same state, per-frame radial prediction once fit_radial has run
            self._noise.__class__ = FrameRadialNoise

    def calibrate(self, *args, **kwargs):
        if self.radial_noise:
            # the per-frame model follows the level itself: no flux-variance mode
            self.flux_variance = False
        result = super().calibrate(*args, **kwargs)
        if isinstance(self._noise, FrameRadialNoise):
            self._scale_ref = RadialScale(self._noise)
        return result

    def use_file(self, source: DeviceFile, indices: list[int]) -> None:
        # serve frames from source, whose frame k is run frame indices[k]
        self._current, self._globals = source, list(indices)
        self._local = {g: k for k, g in enumerate(self._globals)}

    def _sample_frame_indices(self, k: int, exclude=()) -> list[int]:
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

    def fit_noise(self, frames) -> "BatchProbixi":
        self.batch_fit = fit_batch(self.noise, self._current, self.dtype)
        return self

    def file_frames(
        self, lo: int = 0, hi: Optional[int] = None
    ) -> Iterator[torch.Tensor]:
        # frames lo:hi of the current file, decoded on the device
        hi = self._current.n_frames if hi is None else hi
        for s in range(lo, hi, DECODE_BATCH):
            yield from self._prepared(
                *self._clean(self._current.decode(range(s, min(s + DECODE_BATCH, hi))))
            )

    def _clean(self, frames: torch.Tensor) -> Cleaned:
        # the data cleaning step at load, with the current file's fill
        noise = self._noise
        return clean(
            noise, frames, self.dtype, noise.frame_fill if noise is not None else None
        )

    def _prepared(self, frames: torch.Tensor, ok: Optional[torch.Tensor] = None):
        # fit the stack's frame models together; each frame keeps its mask from loading
        views = frames.unbind(0)
        if ok is not None and self._noise is not None:
            self._noise.remember_cleaned(views, ok.unbind(0))
        if isinstance(self._noise, FrameRadialNoise) and self._noise.per_frame:
            means, variances = self._noise.prepare(frames, views)
            if self._finder is not None:
                self._finder.prepare(frames, views, means, variances)
        return views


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


def run_batches(
    probixi: BatchProbixi,
    output: str,
    *,
    files: Optional[list[str]] = None,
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
    """Process a run file by file into a DuckDB database.

    Run constants are calibrated once, on ``calibration_file`` with torch seeded
    by ``calibration_seed``, so every worker of a run calibrates identically.
    Each file is then fitted (its background model) and processed against that
    model, in the order the files arrive.

    Parameters
    ----------
    probixi : BatchProbixi
        Built from the run's list, geometry and cell.
    output : str
        DuckDB database to write.
    files : list of str, optional
        The run's files this call processes; all of them by default.
    calibration_file : str, optional
        File the run constants are calibrated on; the run's first by default.
    part : bool
        Write a part for :func:`probixi.tools.multigpu.merge_dbs`: no model-variance
        or error-model fit, and no rows for frames this call does not process.
    rank : int
        Worker number written to the database.
    geometry_file : str, optional
        Geometry recorded in the database.
    budget : int, optional
        Bytes of RAM for files read ahead; a share of the node's by default.
    batch_size, n_seed, enrich_alpha, target_noise_peaks
        As the CLI's ``--batch-size``, ``--seed-frames``, ``--enrich-alpha`` (with
        ``--enrich-gate``) and ``--target-noise-peaks``.
    calibration_seed : int
        Torch seed of the calibration.
    calibration_state : str, optional
        File of :func:`save_calibration` to take the run constants from instead
        of calibrating.
    on_calibrated : callable, optional
        Called with ``probixi`` once it is calibrated, before the first file.
    log : callable
        Receives one line after calibration and one row per file.

    Returns
    -------
    RunStats
        Per-file counts and timings, calibration and total seconds.
    """
    from .io.db import DuckDBOffloader

    t_run = time.perf_counter()
    meta = probixi.metadata
    entries = _run_entries(meta)
    files = list(entries) if files is None else list(files)
    calibration_file = calibration_file or next(iter(entries))
    device = torch.device(probixi.device)
    kernel = select("decode", device.type == "cuda")
    decoders: dict = {}
    copy_stream = torch.cuda.Stream(device)
    stats = RunStats(calibration_file=calibration_file)
    # the in-stream cell re-centring would make results depend on file order
    probixi.cell_calibrate_rounds = 0

    def open_file(image):
        infos = [info for info, _ in entries[image.path]]
        indices = [
            s + i for info, s in entries[image.path] for i in range(info.n_frames)
        ]
        source = DeviceFile(image, infos, device, decoders, kernel, stream=copy_stream)
        probixi.use_file(source, indices)
        return source, indices

    # run constants, from the calibration file or another worker's calibration
    t0 = time.perf_counter()
    if calibration_state is not None:
        load_calibration(probixi, calibration_state)
        cal = probixi.calibration
    else:
        calibration_pool = FilePool([calibration_file], budget=budget)
        for image in calibration_pool:
            source, _ = open_file(image)
            probixi._ensure_built(next(probixi.file_frames(0, 1)))
            with torch.random.fork_rng(
                devices=[device.index or 0] if device.type == "cuda" else []
            ):
                torch.manual_seed(calibration_seed)
                cal = probixi.calibrate(
                    n_seed=n_seed, target_noise_peaks=target_noise_peaks
                )
            source.close()
        calibration_pool.close()
    if on_calibrated is not None:
        on_calibrated(probixi)
    stats.calibration_s = time.perf_counter() - t0
    tc = probixi.threshold_calibration
    log(
        f"[{rank}] calibrated on {calibration_file} in {stats.calibration_s:.1f} s: "
        f"kappa={cal.kappa:.2f} prior={cal.prior_peak:.4f} "
        f"bg_z_var={cal.background_var:.3f} var_scale={cal.var_scale:.3f} "
        f"threshold={tc.threshold if tc else probixi.mf_threshold:.2f} "
        f"flux_variance={probixi.flux_variance} radii={probixi.integration_radii}"
    )

    writer = dict(
        geometry=probixi.geometry,
        cell=probixi.target_cell,
        geometry_file=geometry_file,
        files=meta.files,
        integration=probixi.integration_recipe,
        calibration=lambda: probixi.calibration_summary,
        frame_range=(0, 0) if part else (0, meta.n_frames),
        rank=rank,
    )
    if part:
        writer["calibrate_model_var"] = False
    pool = FilePool(files, budget=budget)
    with DuckDBOffloader(output, **writer) as off:
        for image in pool:
            t0 = time.perf_counter()
            source, indices = open_file(image)
            t_prep = time.perf_counter() - t0
            fit = fit_batch(probixi.noise, source, probixi.dtype, views=False)
            t1 = time.perf_counter()
            counts = dict(frames=0, hits=0, indexed=0, crystals=0)
            for lo, hi, first in _runs(indices):
                stream = probixi.index_frame_stream(
                    probixi.file_frames(lo, hi),
                    batch_size=batch_size,
                    start_index=first,
                    update_noise=False,
                    enrich_alpha=enrich_alpha,
                )
                for result in stream:
                    off.write(result)
                for key in counts:
                    counts[key] += getattr(stream.stats, key)
            torch.cuda.synchronize(device)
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
    files = list(_run_entries(probixi.metadata))[rank::workers]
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

    Rank 0 calibrates on the run's first file and the others take its run
    constants. Worker ``r`` processes every ``workers``-th file into a part;
    :func:`~probixi.tools.multigpu.merge_dbs` joins the parts and fits the model
    variance and error model on the whole run.

    Parameters
    ----------
    output : str
        DuckDB database to write.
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

    from .io.fetch import memory_budget
    from .tools.multigpu import merge_dbs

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
    n_indexed = merge_dbs(parts, output)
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
