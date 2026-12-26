from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Optional, Sequence

import h5py
import hdf5plugin  # noqa: F401  (registers bitshuffle, LZ4, Zstd for the h5py path)
import numpy as np
import torch

from ._compressed import (
    Layout,
    Unsupported,
    _chunk_info,
    _chunk_tables,
    _inflate,
    _stored_raw,
)
from .assemble import assemble_batch
from .fetch import FileImage, memory_budget

__all__ = ["DeviceFile"]

# Bytes of the pinned buffer the realigned blocks go to the device through
EXTRAS_STAGE = 256 << 20


# Share of the free memory the decoded frames of one file may keep
KEEP_FRACTION = 0.25


def _keep_budget(device: torch.device) -> int:
    # bytes: free on the GPU, torch's own unused blocks included, else free in RAM
    if device.type != "cuda":
        return memory_budget(KEEP_FRACTION)
    free = torch.cuda.mem_get_info(device)[0]
    unused = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    return int(KEEP_FRACTION * (free + unused))


class _MemoryFile(io.RawIOBase):
    # Read-only file object over a memoryview, for h5py's fileobj driver
    def __init__(self, view: memoryview):
        self._view, self._pos = view, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = (0, self._pos, len(self._view))[whence]
        self._pos = base + offset
        return self._pos

    def readinto(self, b) -> int:
        n = max(0, min(len(b), len(self._view) - self._pos))
        memoryview(b).cast("B")[:n] = self._view[self._pos : self._pos + n]
        self._pos += n
        return n


def _torch_dtype(dtype: np.dtype) -> torch.dtype:
    return torch.from_numpy(np.empty(0, dtype=dtype)).dtype


class DeviceFile:
    # one file's frames from its bytes on the GPU; mode: device (nvCOMP), inflate or h5py
    def __init__(
        self,
        image: FileImage,
        infos,
        device: torch.device,
        decoders: dict,
        kernel,
        stream: Optional[torch.cuda.Stream] = None,
        threads: int = 8,
    ):
        self.image, self.device = image, torch.device(device)
        self.infos = list(infos) if isinstance(infos, (list, tuple)) else [infos]
        self.decoders, self.kernel, self.threads = decoders, kernel, threads
        # (entry, absolute event index) of each frame
        self.where = [
            (info, info.event_start + i)
            for info in self.infos
            for i in range(int(info.n_frames))
        ]
        self.n_frames = len(self.where)
        self.h5 = h5py.File(_MemoryFile(image.view()), "r")
        self.dev: Optional[torch.Tensor] = None
        self.ready: Optional[torch.cuda.Event] = None
        self._kept: dict[int, torch.Tensor] = {}
        self._keep: Optional[int] = None
        try:
            self._prepare(stream)
        except Unsupported as exc:
            self.mode, self.reason = "h5py", str(exc)

    def _decoder(self, layout: Layout):
        key = (layout.codec, layout.frame_bytes)
        if key not in self.decoders:
            if self.kernel is None or self.kernel.library() is None:
                raise Unsupported("no nvCOMP decoder on this device")
            self.decoders[key] = self.kernel.Decoder(
                layout.codec, layout.frame_bytes, self.device
            )
        return self.decoders[key]

    def _prepare(self, stream) -> None:
        if any(info.placements is not None for info in self.infos):
            raise Unsupported("detector assembly")
        sources, layouts = [], {}
        for info, j in self.where:
            if info.events is not None:
                # per-event files hold one dataset per frame, each one chunk
                d = self.h5[info.dataset.replace("%", info.events[j])]
                if d.chunks is None or d.id.get_num_chunks() != 1:
                    raise Unsupported("per-event dataset that is not one chunk")
                j = 0
            else:
                d = self.h5[info.dataset]
                if d.is_virtual:
                    raise Unsupported("virtual dataset")
            key = (d.dtype.str, d.shape, d.chunks, d.compression, d.compression_opts)
            if key not in layouts:
                layouts[key] = Layout.read(d)
            sources.append((d, j))
        tables = _chunk_tables(sources, min_frames=1)
        chunks = [_chunk_info(d, j, tables) for d, j in sources]
        if any(size == 0 for _, size, _ in chunks):
            raise Unsupported("unallocated fill chunk")
        if len(set(layouts.values())) != 1:
            raise Unsupported("mixed layouts in one file")
        layout = next(iter(layouts.values()))
        self.layout, self.chunks = layout, chunks
        self.storage_dtype = _torch_dtype(layout.dtype)
        if layout.codec in ("Deflate", "LZF"):
            if layout.codec == "LZF":
                raise Unsupported("LZF-compressed chunks are read by h5py")
            self._inflated = replace(layout, codec=None)
            # unshuffles on the device, so needs nvCOMP too
            self._decoder(self._inflated)
            self.mode = "inflate"
            self._raw = [_stored_raw(layout, size, mask) for _, size, mask in chunks]
            return
        self.mode = "device"
        decoder = self._decoder(layout)
        align = int(decoder.align.input)
        view = self.image.view()
        size = self.image.size
        pad = -(-size // max(align, 256)) * max(align, 256)
        frames, extras, position = [], [], pad
        for offset, length, mask in chunks:
            raw = view[offset : offset + length]
            blocks, plain, shuffle, checksum = layout.blocks(raw, mask)
            rows = np.asarray(blocks, dtype=np.int64).reshape(-1, 4) + (offset, 0, 0, 0)
            if (rows[:, 2] % decoder.align.output).any():
                raise Unsupported("unaligned decoded block")
            for k in np.flatnonzero(rows[:, 0] % align):
                src, n = int(rows[k, 0]), int(rows[k, 1])
                position = -(-position // align) * align
                extras.append((position, src, n))
                rows[k, 0] = position
                position += n
            copies = [(offset + s, dst, n) for s, dst, n in plain]
            frames.append((rows, copies, shuffle, checksum))
        self.frames = frames
        self.n_realigned = len(extras)
        dev = torch.empty(position, dtype=torch.uint8, device=self.device)
        stream = stream or torch.cuda.current_stream(self.device)
        with torch.cuda.stream(stream):
            dev[:size].copy_(self.image.data, non_blocking=True)
            if extras:
                self._stage_extras(dev, extras, view, pad, stream)
            self.ready = torch.cuda.Event()
            self.ready.record(stream)
        self.dev = dev

    def _stage_extras(self, dev, extras, view, pad, stream) -> None:
        # bounded pinned buffer: torch would round one for the whole file up and keep it
        stage = max(EXTRAS_STAGE, max(n for _, _, n in extras))
        span = extras[-1][0] + extras[-1][2] - pad
        host = torch.empty(min(stage, span), dtype=torch.uint8, pin_memory=True)
        hv = host.numpy()
        start = end = pad
        for dst, src, n in extras:
            if dst + n - start > len(hv):
                dev[start:end].copy_(host[: end - start], non_blocking=True)
                stream.synchronize()  # before the buffer is refilled
                start = dst
            hv[dst - start : dst - start + n] = np.frombuffer(
                view[src : src + n], dtype=np.uint8
            )
            end = dst + n
        dev[start:end].copy_(host[: end - start], non_blocking=True)
        self._extras_host = host

    def decode(self, indices: Sequence[int]) -> torch.Tensor:
        # frames `indices` (0-based over the entries) as (B, ss, fs) on the device
        indices = [int(i) for i in indices]
        if self.mode == "device":
            return self._decode_device(indices)
        # the CPU decompresses these: a file is read by several passes, so keep its frames
        new = [i for i in dict.fromkeys(indices) if i not in self._kept]
        if new:
            inflate = self.mode == "inflate"
            stack = self._decode_inflate(new) if inflate else self._decode_h5py(new)
            if self._keep is None:
                self._keep = _keep_budget(self.device) // max(1, stack[0].nbytes)
            room = max(0, self._keep - len(self._kept))
            if room < len(new):  # the rest of the file is decoded on every pass
                got = dict(zip(new, stack))
                self._kept.update((i, got[i].clone()) for i in new[:room])
                return torch.stack([got.get(i, self._kept.get(i)) for i in indices])
            self._kept.update(zip(new, stack))
        return torch.stack([self._kept[i] for i in indices])

    def _decode_device(self, indices: list[int]) -> torch.Tensor:
        torch.cuda.current_stream(self.device).wait_event(self.ready)
        decoder = self._decoder(self.layout)
        stride = decoder.stride
        rows, copies, shuffles, checksums = [], [], [], []
        for k, i in enumerate(indices):
            r, c, s, checksum = self.frames[i]
            rows.append(r + (0, 0, k * stride, 0))
            copies.extend((src, k * stride + dst, n) for src, dst, n in c)
            shuffles.append(s)
            checksums.append(checksum)
        metadata = (
            torch.from_numpy(np.concatenate(rows))
            if rows
            else torch.empty((0, 4), dtype=torch.int64)
        )
        return decoder.decode(
            self.dev,
            metadata,
            copies,
            shuffles,
            checksums,
            self.storage_dtype,
            self.layout.shape,
        )

    def _decode_inflate(self, indices: list[int]) -> torch.Tensor:
        layout = self._inflated
        decoder = self._decoder(layout)
        stride, size = decoder.stride, layout.frame_bytes
        shuffled = int(self.layout.filters[0][0] == 2)
        host = torch.empty((len(indices), stride), dtype=torch.uint8, pin_memory=True)
        out = host[:, :size].numpy()
        view = self.image.view()

        def inflate(k: int, i: int) -> None:
            offset, length, _ = self.chunks[i]
            raw = view[offset : offset + length]
            if self._raw[i]:
                out[k] = np.frombuffer(raw, dtype=np.uint8)
            else:
                _inflate(raw, out[k])

        with ThreadPoolExecutor(self.threads) as pool:
            list(pool.map(inflate, range(len(indices)), indices))
        shuffles = [(0, 0 if self._raw[i] else shuffled) for i in indices]
        copies = [(k * stride, k * stride, size) for k in range(len(indices))]
        empty = torch.empty((0, 4), dtype=torch.int64)
        return decoder.decode(
            host.view(-1),
            empty,
            copies,
            shuffles,
            [None] * len(indices),
            self.storage_dtype,
            layout.shape,
        )

    def _decode_h5py(self, indices: list[int]) -> torch.Tensor:
        f, frames = self.h5, []
        for i in indices:
            info, j = self.where[i]
            if info.events is not None:
                frames.append(np.asarray(f[info.dataset.replace("%", info.events[j])]))
            elif info.placements is not None:
                frames.append(
                    assemble_batch(f, j, j + 1, info.placements, info.frame_shape)[0]
                )
            else:
                frames.append(np.asarray(f[info.dataset][j]))
        arr = np.stack(frames)
        if not arr.dtype.isnative:
            arr = arr.astype(arr.dtype.newbyteorder("="))
        return torch.from_numpy(arr).to(self.device)

    def close(self, release: bool = True) -> None:
        # free the device copy and the h5py handle; release returns the image to its pool
        self.dev = None
        self.frames = None
        self._kept = {}
        try:
            self.h5.close()
        finally:
            if release:
                self.image.release()
