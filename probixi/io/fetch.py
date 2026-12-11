"""Pull whole files into RAM ahead of the GPU.

A run's files are read whole, in fixed-size pieces at offsets that are multiples
of the piece size, by a pool of reader threads that share one queue of pieces.
The pieces of the oldest unfinished file go first, so reads run in parallel
within a file and across files without knowing how the filesystem lays them out.
A power-of-two piece aligned to the file start is aligned to every power-of-two
stripe or block up to its own size.

The number of reads in flight starts small and doubles while the throughput it
buys keeps rising; it is probed again from time to time, since the load on a
shared filesystem changes. Finished files wait in a RAM buffer of pinned host
memory, bounded by a byte budget, until a consumer takes them, and the readers
pause while the buffer is full. Each piece is dropped from the page cache once
read: the page cache counts against a job's memory limit, and a deep buffer
would otherwise hold every file twice.
"""

from __future__ import annotations

import os
import queue
import threading
import time
import weakref
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional, Sequence

import torch

__all__ = ["FileImage", "FilePool", "memory_budget", "PIECE"]

#: bytes per read; a power of two, aligned to the file start
PIECE = 8 << 20
#: share of the job's free memory the RAM buffer may take by default
BUDGET_FRACTION = 0.5
#: throughput gain that keeps the reads in flight doubling
GROW_GAIN = 1.10
#: windows at the settled concurrency between two probes upward
PROBE_EVERY = 8


def memory_budget(fraction: float = BUDGET_FRACTION) -> int:
    """Bytes the RAM buffer may hold: a share of the job's free memory.

    The limit is the smallest ``memory.max`` on the path of this process's
    cgroup (v2), or the node's available memory when there is none.
    """
    limit, used = None, 0
    try:
        rel = Path("/proc/self/cgroup").read_text().splitlines()[0].split("::", 1)[1]
        path = Path("/sys/fs/cgroup") / rel.lstrip("/")
        while True:
            raw = (
                (path / "memory.max").read_text().strip()
                if (path / "memory.max").exists()
                else "max"
            )
            if raw != "max" and (limit is None or int(raw) < limit):
                limit = int(raw)
                used = int((path / "memory.current").read_text())
            if path == Path("/sys/fs/cgroup"):
                break
            path = path.parent
    except (OSError, IndexError, ValueError):
        pass
    if limit is None:
        try:
            meminfo = Path("/proc/meminfo").read_text()
            limit = next(
                int(line.split()[1]) * 1024
                for line in meminfo.splitlines()
                if line.startswith("MemAvailable:")
            )
        except (OSError, StopIteration):
            limit = 8 << 30
    return max(0, int(fraction * (limit - used)))


def _drop_cache(fd: int, offset: int, length: int) -> None:
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)


@dataclass
class FileImage:
    """One file's bytes in pinned host memory.

    ``data`` is a view of the first ``size`` bytes of ``buffer``, which the pool
    reuses once :meth:`release` is called.
    """

    index: int
    path: str
    size: int
    buffer: torch.Tensor
    seconds: float
    _pool: "FilePool" = field(repr=False)
    _released: bool = field(default=False, repr=False)

    @property
    def data(self) -> torch.Tensor:
        return self.buffer[: self.size]

    def view(self) -> memoryview:
        return memoryview(self.buffer.numpy())[: self.size]

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._pool._release(self.buffer)


@dataclass
class _Reading:
    index: int
    path: str
    size: int
    buffer: torch.Tensor
    fd: int
    pieces: deque
    remaining: int
    start: float = 0.0


class FilePool:
    """Read files whole into a bounded RAM buffer, yielding each when complete.

    Parameters
    ----------
    paths : sequence of str
        Files in processing order; each is read once.
    budget : int, optional
        Bytes of pinned host memory the buffer may hold, reading files included.
        :func:`memory_budget` by default. A file larger than the budget is still
        read, alone.
    piece : int
        Bytes per read.
    in_flight : int
        Reads in flight to start with.
    max_in_flight : int
        Upper bound on reads in flight, also the reader thread count.
    adapt : bool
        Tune the reads in flight by measured throughput; False keeps ``in_flight``.
    pin : bool
        Pinned host buffers, which let the copy to the GPU run asynchronously.

    Notes
    -----
    Files are yielded in the order they complete. ``stats`` records the bytes
    read, the wall time, each file's read time, the time the consumer waited for
    a file (a buffer that keeps running dry means the run is limited by I/O) and
    the concurrency at each adaptation window.
    """

    def __init__(
        self,
        paths: Sequence[str],
        budget: Optional[int] = None,
        piece: int = PIECE,
        in_flight: int = 4,
        max_in_flight: int = 64,
        adapt: bool = True,
        pin: bool = True,
    ):
        if piece <= 0 or piece & (piece - 1):
            raise ValueError("piece must be a power of two")
        self.paths = [str(p) for p in paths]
        self.sizes = [os.path.getsize(p) for p in self.paths]
        self.budget = memory_budget() if budget is None else int(budget)
        self.piece = int(piece)
        self.max_in_flight = max(1, int(max_in_flight))
        self.in_flight = max(1, min(int(in_flight), self.max_in_flight))
        self.adapt = bool(adapt)
        self.pin = bool(pin) and torch.cuda.is_available()
        self.stats: dict = dict(
            bytes=0, seconds=0.0, files=[], waits=[], concurrency=[]
        )
        self._cond = threading.Condition()
        self._free: list[torch.Tensor] = []
        self._pinned: dict[int, weakref.finalize] = {}
        self._reserved = self._allocated = 0
        self._ready: queue.Queue = queue.Queue()
        self._stop = threading.Event()

    # -- buffers ---------------------------------------------------------------

    # Buffers are pageable memory pinned in place with cudaHostRegister: torch's
    # pinned allocator rounds every allocation up to a power of two, which would
    # take 16 GB for an 8.8 GB file. Every buffer, in use or free, counts against
    # the budget; free buffers too small for the next file are given back. A
    # buffer is unregistered when dropped or, failing that, when collected: a
    # freed range the driver still holds registered fails a later registration at
    # that address, and the error surfaces at the next kernel launch.

    def _fit(self, size: int) -> Optional[torch.Tensor]:
        fits = [b for b in self._free if b.numel() >= size]
        return min(fits, key=torch.Tensor.numel) if fits else None

    def _can_start(self, size: int) -> bool:
        if self._fit(size) is not None or self._reserved == 0:
            return True
        cap = -(-size // self.piece) * self.piece
        return self._reserved + cap <= self.budget

    def _buffer(self, size: int) -> torch.Tensor:
        buf = self._fit(size)
        if buf is not None:
            # by identity: list.remove would compare tensors element by element
            del self._free[next(i for i, b in enumerate(self._free) if b is buf)]
            return buf
        cap = -(-size // self.piece) * self.piece
        while self._free and self._allocated + cap > self.budget:
            self._drop(self._free.pop())
        buf = torch.empty(cap, dtype=torch.uint8)
        if self.pin:
            ptr = buf.data_ptr()
            if int(torch.cuda.cudart().cudaHostRegister(ptr, cap, 0)) == 0:
                fin = weakref.finalize(buf, torch.cuda.cudart().cudaHostUnregister, ptr)
                fin.atexit = False
                self._pinned[ptr] = fin
        self._allocated += cap
        return buf

    def _drop(self, buf: torch.Tensor) -> None:
        fin = self._pinned.pop(buf.data_ptr(), None)
        if fin is not None:
            fin()
        self._allocated -= buf.numel()

    def _release(self, buffer: torch.Tensor) -> None:
        with self._cond:
            self._free.append(buffer)
            self._reserved -= buffer.numel()
            self._cond.notify_all()

    def close(self) -> None:
        """Give back the free buffers; buffers of unreleased images stay pinned."""
        with self._cond:
            while self._free:
                self._drop(self._free.pop())

    # -- reading ---------------------------------------------------------------

    def _read(self, job: _Reading, offset: int, length: int) -> None:
        view = memoryview(job.buffer.numpy())
        done = 0
        while done < length:
            n = os.preadv(
                job.fd, [view[offset + done : offset + length]], offset + done
            )
            if n <= 0:
                raise OSError(f"{job.path}: short read at byte {offset + done}")
            done += n
        _drop_cache(job.fd, offset, length)

    def _schedule(self) -> None:
        # Any failure reaches the consumer; a silent thread death would leave it waiting
        try:
            self._schedule_reads()
        except BaseException as exc:  # noqa: BLE001
            self._ready.put(exc)

    def _schedule_reads(self) -> None:
        pending: list[int] = list(range(len(self.paths)))
        active: list[_Reading] = []
        outstanding = 0
        errors: list[BaseException] = []
        window_bytes = window_start = 0.0
        blocked = False
        best, settled, since_probe = 0.0, None, 0
        window = max(1 << 30, 4 * self.max_in_flight * self.piece)

        def done(job: _Reading, length: int, future) -> None:
            nonlocal outstanding, window_bytes
            with self._cond:
                outstanding -= 1
                exc = future.exception()
                if exc is not None:
                    errors.append(exc)
                else:
                    window_bytes += length
                    self.stats["bytes"] += length
                    job.remaining -= length
                    if job.remaining == 0:
                        os.close(job.fd)
                        active.remove(job)
                        seconds = time.perf_counter() - job.start
                        self.stats["files"].append((job.path, job.size, seconds))
                        self._ready.put(
                            FileImage(
                                job.index, job.path, job.size, job.buffer, seconds, self
                            )
                        )
                self._cond.notify_all()

        t0 = time.perf_counter()
        window_start = t0
        with ThreadPoolExecutor(self.max_in_flight, thread_name_prefix="fetch") as pool:
            with self._cond:
                while not self._stop.is_set() and not errors and (pending or active):
                    # open the next files while the budget allows
                    while pending and self._can_start(self.sizes[pending[0]]):
                        i = pending.pop(0)
                        size = self.sizes[i]
                        buf = self._buffer(size)
                        self._reserved += buf.numel()
                        fd = os.open(self.paths[i], os.O_RDONLY)
                        _drop_cache(fd, 0, 0)
                        pieces = deque(
                            (o, min(self.piece, size - o))
                            for o in range(0, size, self.piece)
                        )
                        active.append(
                            _Reading(
                                i,
                                self.paths[i],
                                size,
                                buf,
                                fd,
                                pieces,
                                size,
                                time.perf_counter(),
                            )
                        )
                        if size == 0:
                            os.close(fd)
                            active.remove(active[-1])
                            self._ready.put(
                                FileImage(i, self.paths[i], 0, buf, 0.0, self)
                            )
                    blocked |= bool(pending) and not any(j.pieces for j in active)
                    # fill the reads in flight, oldest file first
                    # (a read that finishes at once runs its callback here, under the lock)
                    for job in list(active):
                        while job.pieces and outstanding < self.in_flight:
                            offset, length = job.pieces.popleft()
                            outstanding += 1
                            fut = pool.submit(self._read, job, offset, length)
                            fut.add_done_callback(
                                lambda f, j=job, n=length: done(j, n, f)
                            )
                    # adapt the concurrency once a window of bytes has landed
                    now = time.perf_counter()
                    if self.adapt and window_bytes >= window:
                        rate = window_bytes / (now - window_start)
                        self.stats["concurrency"].append(
                            (self.in_flight, rate, blocked)
                        )
                        if not blocked:
                            if settled is None:
                                if (
                                    rate > best * GROW_GAIN
                                    and self.in_flight < self.max_in_flight
                                ):
                                    best = rate
                                    self.in_flight = min(
                                        2 * self.in_flight, self.max_in_flight
                                    )
                                else:
                                    if rate <= best * GROW_GAIN and self.in_flight > 1:
                                        self.in_flight = max(1, self.in_flight // 2)
                                    settled, since_probe = self.in_flight, 0
                            else:
                                since_probe += 1
                                if (
                                    since_probe >= PROBE_EVERY
                                    and self.in_flight < self.max_in_flight
                                ):
                                    best, settled = rate, None
                                    self.in_flight = min(
                                        2 * self.in_flight, self.max_in_flight
                                    )
                        window_bytes, window_start, blocked = 0, now, False
                    self._cond.wait(timeout=0.5)
                # let reads in flight finish before the pool closes their files
                while outstanding:
                    self._cond.wait(timeout=0.5)
                for job in active:
                    os.close(job.fd)
        self.stats["seconds"] = time.perf_counter() - t0
        self._ready.put(errors[0] if errors else None)

    def __iter__(self) -> Iterator[FileImage]:
        thread = threading.Thread(
            target=self._schedule, name="fetch-scheduler", daemon=True
        )
        thread.start()
        try:
            while True:
                t = time.perf_counter()
                item = self._ready.get()
                self.stats["waits"].append(time.perf_counter() - t)
                if item is None:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            self._stop.set()
            with self._cond:
                self._cond.notify_all()
            thread.join()
