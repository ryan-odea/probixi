"""Decode a whole file's frames on the GPU from a copy of its bytes there.

A :class:`~probixi.io.fetch.FileImage` holds a file's bytes in pinned host
memory. :class:`DeviceFile` opens that image with h5py's file-object driver,
so the chunk index comes out of RAM rather than the filesystem, parses each
frame's compressed blocks once with :class:`~probixi.io._compressed.Layout`, and
copies the file to the GPU. Frames then decode in any order and any number of
times with nvCOMP (:class:`probixi.kernels.decode.Decoder`), reading the file's
bytes in place: the block table points at the chunk offsets in the device copy.
Blocks the decoder needs aligned and the file stores misaligned are copied once
more, aligned, after the file's bytes.

Two layouts take other paths. Deflate is inflated by CPU threads from the host
image, as the stream reader does; any layout the GPU decoder cannot take
(per-event datasets, assembled panels, virtual datasets, LZF, unchunked data)
is read by h5py from the host image. Neither touches the filesystem.
"""

from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Optional, Sequence

import h5py
import hdf5plugin  # noqa: F401  (registers bitshuffle, LZ4, Zstd for the h5py path)
import numpy as np
import torch

from ._compressed import Layout, Unsupported
from .assemble import assemble_batch
from .fetch import FileImage

__all__ = ["DeviceFile"]

#: bytes of the pinned buffer the realigned blocks go to the device through
EXTRAS_STAGE = 256 << 20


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
    """One file's frames, decodable on the GPU in any order.

    Parameters
    ----------
    image : FileImage
        The file's bytes in host memory; kept until :meth:`close`.
    infos : H5Info or list of H5Info
        The loader's entries for this file (dataset, event range, events,
        placements); a file listed event by event has one entry per event. Their
        frames are numbered 0, 1, ... in entry order.
    device : torch.device
        CUDA device.
    decoders : dict
        Cache of :class:`~probixi.kernels.decode.Decoder` keyed by codec and frame
        size, shared by the files one worker decodes.
    kernel : module
        ``probixi.kernels.decode`` (``select("decode", True)``).
    stream : torch.cuda.Stream, optional
        Stream for the host-to-device copy; the current stream by default.
    threads : int
        CPU threads that inflate Deflate chunks.

    Attributes
    ----------
    mode : {"device", "inflate", "h5py"}
        How the frames are decoded.
    n_frames : int
        Frames over all entries.
    """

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
        try:
            self._prepare(stream)
        except Unsupported as exc:
            self.mode, self.reason = "h5py", str(exc)

    # -- setup -----------------------------------------------------------------

    def _decoder(self, layout: Layout):
        key = (layout.codec, layout.frame_bytes)
        if key not in self.decoders:
            self.decoders[key] = self.kernel.Decoder(
                layout.codec, layout.frame_bytes, self.device
            )
        return self.decoders[key]

    def _chunk(self, info, j, tables):
        # Byte offset, size and filter mask of the one chunk holding frame j of info
        if info.events is not None:
            d = self.h5[info.dataset.replace("%", info.events[j])]
            if d.chunks is None or d.id.get_num_chunks() != 1:
                raise Unsupported("per-event dataset that is not one chunk")
            c = d.id.get_chunk_info(0)
            return d, (c.byte_offset, c.size, c.filter_mask)
        d = self.h5[info.dataset]
        key = d.id.id
        if key not in tables:
            if d.is_virtual:
                raise Unsupported("virtual dataset")
            table: dict[int, tuple[int, int, int]] = {}
            d.id.chunk_iter(
                lambda c: table.__setitem__(
                    c.chunk_offset[0], (c.byte_offset, c.size, c.filter_mask)
                )
            )
            tables[key] = table
        if j not in tables[key] or tables[key][j][1] == 0:
            raise Unsupported("unallocated fill chunk")
        return d, tables[key][j]

    def _prepare(self, stream) -> None:
        if any(info.placements is not None for info in self.infos):
            raise Unsupported("detector assembly")
        layouts, chunks, tables = {}, [], {}
        for info, j in self.where:
            d, chunk = self._chunk(info, j, tables)
            # per-event files hold one dataset per frame: read the layout of the first
            key = (d.dtype.str, d.shape, d.chunks, d.compression, d.compression_opts)
            if key not in layouts:
                layouts[key] = Layout.read(d)
            chunks.append(chunk)
        if len(set(layouts.values())) != 1:
            raise Unsupported("mixed layouts in one file")
        layout = next(iter(layouts.values()))
        self.layout, self.chunks = layout, chunks
        self.storage_dtype = _torch_dtype(layout.dtype)
        if layout.codec in ("Deflate", "LZF"):
            if layout.codec == "LZF":
                raise Unsupported("LZF-compressed chunks are read by h5py")
            self.mode = "inflate"
            self._inflated = replace(layout, codec=None)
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
        # The realigned blocks go up through a bounded pinned buffer: one for all
        # of them can be nearly the whole file, which torch's pinned allocator
        # rounds up to a power of two and keeps cached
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

    # -- decoding --------------------------------------------------------------

    def decode(self, indices: Sequence[int]) -> torch.Tensor:
        """Frames ``indices`` (0-based over the entries) as a ``(B, ss, fs)`` tensor
        on the device, in the stored dtype for ``device``/``inflate`` modes."""
        indices = [int(i) for i in indices]
        if self.mode == "device":
            return self._decode_device(indices)
        if self.mode == "inflate":
            return self._decode_inflate(indices)
        return self._decode_h5py(indices)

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
        skipped = (1 << len(self.layout.filters)) - 1
        shuffled = int(self.layout.filters[0][0] == 2)
        host = torch.empty((len(indices), stride), dtype=torch.uint8, pin_memory=True)
        out = host[:, :size].numpy()
        view = self.image.view()
        shuffles = []

        def inflate(k: int, i: int) -> None:
            offset, length, mask = self.chunks[i]
            raw = view[offset : offset + length]
            if mask == skipped and length == size:
                out[k] = np.frombuffer(raw, dtype=np.uint8)
            else:
                from deflate import zlib_decompress

                out[k] = np.frombuffer(
                    zlib_decompress(bytes(raw), size), dtype=np.uint8
                )

        for i in indices:
            offset, length, mask = self.chunks[i]
            shuffles.append(
                (0, 0 if (mask == skipped and length == size) else shuffled)
            )
        with ThreadPoolExecutor(self.threads) as pool:
            list(pool.map(inflate, range(len(indices)), indices))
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
        """Free the device copy and close the h5py handle; ``release`` also gives
        the host image back to its pool (False while another entry of the same
        file still reads it)."""
        self.dev = None
        self.frames = None
        try:
            self.h5.close()
        finally:
            if release:
                self.image.release()
