import os
import queue
import struct
import threading
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, replace
from itertools import groupby, islice
from pathlib import Path

import h5py
import numpy as np
import torch

from .assemble import assemble_batch
from .metadata import open_events


class Unsupported(ValueError):
    # A valid format the GPU decoder cannot handle; non-strict callers fall back to h5py
    ...


@dataclass(frozen=True)
class Layout:
    dtype: np.dtype
    shape: tuple
    filters: tuple
    codec: str | None

    @classmethod
    def read(cls, d):
        if d.ndim not in (2, 3) or d.chunks != (1,) * (d.ndim - 2) + d.shape[-2:]:
            raise Unsupported("requires one complete frame per chunk")
        dt = d.dtype
        if (
            dt.kind not in "uif"
            or dt.itemsize not in (1, 2, 4, 8)
            or dt.byteorder == ">"
        ):
            raise Unsupported("unsupported pixel datatype")
        p = d.id.get_create_plist()
        filters = tuple(
            (p.get_filter(i)[0], p.get_filter(i)[2]) for i in range(p.get_nfilters())
        )
        ids = [fid for fid, _ in filters]
        if not ids:
            raise Unsupported("uncompressed input uses the ordinary transfer path")
        if ids[0] == 2:  # HDF5 byte shuffle
            ids = ids[1:]
        # HDF5 filter IDs: 1 deflate, 32000 LZF, 32004 LZ4, 32008 bitshuffle, 32015 Zstd
        if len(ids) != 1 or ids[0] not in (1, 32000, 32004, 32008, 32015):
            raise Unsupported("unsupported HDF5 filter pipeline")
        fid, cd = filters[-1]
        if fid == 32008:
            # bitshuffle cd_values: [2] element size, [3] block size, [4] compressor
            if len(filters) != 1 or len(cd) < 3 or cd[2] != dt.itemsize:
                raise Unsupported("unsupported bitshuffle parameters")
            codec = {0: None, 2: "LZ4", 3: "Zstd"}.get(
                cd[4] if len(cd) > 4 else 0, "unknown"
            )
            if codec == "unknown":
                raise Unsupported("unsupported bitshuffle compressor")
        else:
            codec = {1: "Deflate", 32000: "LZF", 32004: "LZ4", 32015: "Zstd"}[fid]
        size = int(np.prod(d.shape[-2:])) * dt.itemsize
        if size >= 2**31:
            raise Unsupported("chunk exceeds supported decoder size")
        return cls(dt, tuple(d.shape[-2:]), filters, codec)

    @property
    def frame_bytes(self):
        return int(np.prod(self.shape)) * self.dtype.itemsize

    def blocks(self, raw, mask):
        # -> blocks, verbatim copies, (bitshuffle block, byte-shuffle flag), adler32
        size = self.frame_bytes
        # mask is the HDF5 chunk filter mask: bit i set means filter i was skipped
        active = [
            (fid, cd) for i, (fid, cd) in enumerate(self.filters) if not mask & (1 << i)
        ]
        if mask >> len(self.filters):
            raise ValueError("invalid HDF5 skipped-filter mask")
        byte_shuffle = bool(active and active[0][0] == 2)
        if byte_shuffle:
            active = active[1:]
        if not active:
            if len(raw) != size:
                raise ValueError("raw HDF5 chunk size mismatch")
            return [], [(0, 0, size)], (0, byte_shuffle), None
        fid, cd = active[0]
        if fid == 1:
            # RFC 1950: 2-byte header, raw deflate, big-endian Adler-32 trailer
            if (
                len(raw) < 6
                or raw[0] & 15 != 8
                or raw[0] >> 4 > 7
                or (raw[0] * 256 + raw[1]) % 31
            ):
                raise ValueError("invalid HDF5 zlib framing")
            if raw[1] & 32:
                raise Unsupported("zlib preset dictionary")
            return (
                [(2, len(raw) - 6, 0, size)],
                [],
                (0, byte_shuffle),
                struct.unpack(">I", raw[-4:])[0],
            )
        if fid == 32015:
            self._zstd(raw)
            return [(0, len(raw), 0, size)], [], (0, byte_shuffle), None
        if fid == 32008 and self.codec is None:
            block = (cd[3] if len(cd) > 3 else 0) or _bitshuffle_block(self.dtype)
            if len(raw) != size or block % 8:
                raise ValueError("invalid uncompressed bitshuffle block")
            return [], [(0, 0, size)], (block * self.dtype.itemsize, 0), None
        if len(raw) < 12:
            raise ValueError("truncated HDF5 compressed header")
        # Header: big-endian u64 decoded size, u32 block bytes; each block u32 length
        n, block = struct.unpack_from(">QI", raw)
        is_bit = fid == 32008
        if is_bit and block == 0:
            # bitshuffle decodes a zero block size as its default block
            block = _bitshuffle_block(self.dtype) * self.dtype.itemsize
        if n != size or block == 0:
            raise ValueError(
                f"invalid HDF5 compressed size/block header: {n} bytes in blocks "
                f"of {block} for a {size}-byte frame"
            )
        if is_bit and block % (8 * self.dtype.itemsize):
            raise ValueError("invalid bitshuffle block size")
        # bitshuffle stores the bytes past the last multiple of 8 elements verbatim
        shuffled = size - size % (8 * self.dtype.itemsize) if is_bit else size
        unpack = struct.Struct(">I").unpack_from
        zstd = self._zstd if self.codec == "Zstd" else None
        offset, headers, end = 12, [], len(raw)
        try:
            for _ in range((shuffled + block - 1) // block):
                headers.append(offset)
                length = unpack(raw, offset)[0]
                offset += 4 + length
                if length == 0 or offset > end:
                    raise ValueError("truncated compressed block")
                if zstd:
                    zstd(raw[offset - length : offset])
        except struct.error:
            raise ValueError("truncated compressed block header") from None
        headers = np.array(headers, dtype=np.int64)
        dest = np.arange(len(headers), dtype=np.int64) * block
        # rows: source offset, compressed length, output offset, output length
        blocks = np.stack(
            [
                headers + 4,
                np.diff(headers, append=offset) - 4,
                dest,
                np.minimum(block, shuffled - dest),
            ],
            axis=1,
        )
        copies = []
        if not is_bit:
            # H5Z-LZ4 stores a block raw when compression would not shrink it
            plain = blocks[:, 1] == blocks[:, 3]
            copies = [(s, d, n) for s, n, d, _ in blocks[plain].tolist()]
            blocks = blocks[~plain]
        if shuffled < size:
            copies.append((offset, shuffled, size - shuffled))
            offset += size - shuffled
        if offset != len(raw):
            raise ValueError("unexpected compressed chunk tail")
        return blocks, copies, (block if is_bit else 0, byte_shuffle), None

    @staticmethod
    def _zstd(raw):
        if len(raw) < 5 or raw[:4] != b"\x28\xb5\x2f\xfd":
            raise ValueError("invalid Zstd frame")
        # Frame header descriptor bits 0-1: dictionary ID, bit 2: content checksum
        if raw[4] & 7:
            raise Unsupported("Zstd dictionary/checksummed frame")


def _bitshuffle_block(dtype):
    # bitshuffle default block of 8192 bytes in elements rounded to 8 and at least 128
    return max(128, (8192 // dtype.itemsize) // 8 * 8)


def pack(chunks, parsed, decoder):
    # Pinned host bytes plus a block table for one batched decoder launch
    records, copies, shuffle, checksums, parts = [], [], [], [], []
    position = 0
    for frame, ((_, raw), (blocks, plain, shuf, checksum)) in enumerate(
        zip(chunks, parsed)
    ):
        base = frame * decoder.stride
        # Whole chunk once; blocks misaligned for the decoder are copied again aligned
        start = position
        parts.append((start, raw))
        position += len(raw)
        copies.extend((start + s, base + d, n) for s, d, n in plain)
        blocks = np.asarray(blocks, dtype=np.int64).reshape(-1, 4)
        rows = blocks + (start, 0, base, 0)
        if (rows[:, 2] % decoder.align.output).any():
            raise Unsupported("unaligned decoded block")
        for k in np.flatnonzero(rows[:, 0] % decoder.align.input):
            source, length = blocks[k, :2].tolist()
            ptr = (
                (position + decoder.align.input - 1)
                // decoder.align.input
                * decoder.align.input
            )
            parts.append((ptr, memoryview(raw)[source : source + length]))
            position = ptr + length
            rows[k, 0] = ptr
        records.append(rows)
        shuffle.append(shuf)
        checksums.append(checksum)
    host = torch.empty(position, dtype=torch.uint8, pin_memory=True)
    view = host.numpy()
    for offset, data in parts:
        view[offset : offset + len(data)] = np.frombuffer(data, dtype=np.uint8)
    metadata = torch.from_numpy(np.concatenate(records)).pin_memory()
    return host, metadata, copies, shuffle, checksums


def _frame_sources(d, lo, hi, open_dataset):
    if not d.is_virtual:
        return [(d, i) for i in range(lo, hi)]
    shape = tuple(d.shape[1:])
    result = {}
    for mapping in d.virtual_sources():
        filename = mapping.file_name
        if filename == ".":  # HDF5 VDS: source lives in the virtual dataset's own file
            filename = d.file.filename
        elif not Path(filename).is_absolute():
            filename = str(Path(d.file.filename).parent / filename)
        try:
            source = open_dataset(filename, mapping.dset_name)
        except (OSError, KeyError):
            raise Unsupported("VDS source missing; use HDF5 fill handling") from None
        if (
            source.is_virtual
            or source.ndim != 3
            or tuple(source.shape[1:]) != shape
            or source.dtype != d.dtype
        ):
            raise Unsupported("complex VDS source")
        selections = []
        for space, full_shape in [
            (mapping.vspace, d.shape),
            (mapping.src_space, source.shape),
        ]:
            if space.get_select_type() == h5py.h5s.SEL_ALL:
                blocks = [(np.zeros(3, dtype=int), np.array(full_shape) - 1)]
            elif space.get_select_type() == h5py.h5s.SEL_HYPERSLABS:
                blocks = space.get_select_hyper_blocklist()
            else:
                raise Unsupported("non-hyperslab VDS mapping")
            frames = []
            for first, last in blocks:
                if tuple(first[1:]) != (0, 0) or tuple(last[1:] + 1) != shape:
                    raise Unsupported("partial-frame VDS mapping")
                frames.extend(range(int(first[0]), int(last[0]) + 1))
            selections.append(frames)
        if len(selections[0]) != len(selections[1]):
            raise Unsupported("mismatched VDS selections")
        for virtual, physical in zip(*selections):
            if lo <= virtual < hi:
                if virtual in result:
                    raise Unsupported("overlapping VDS mappings")
                result[virtual] = (source, physical)
    if len(result) != hi - lo:
        raise Unsupported("VDS fill regions")
    return [result[i] for i in range(lo, hi)]


def _stage(d, start, end):
    # Pinned staging lets the copy run non_blocking; dtypes torch lacks stay numpy
    try:
        dtype = torch.from_numpy(np.empty(0, dtype=d.dtype)).dtype
    except (TypeError, ValueError):
        return np.asarray(d[start:end])
    staged = torch.zeros((end - start, *d.shape[1:]), dtype=dtype, pin_memory=True)
    d.read_direct(staged.numpy(), np.s_[start:end])
    return staged


def _chunk_tables(sources, min_frames=4):
    # Read the whole chunk index once for each dataset that many frames come from
    counts, by_key = {}, {}
    for source, _ in sources:
        if source.ndim == 3 and not source.is_virtual:
            key = (source.file.filename, source.name)
            counts[key] = counts.get(key, 0) + 1
            by_key[key] = source
    tables = {}
    for key, n in counts.items():
        if n < min_frames:
            continue
        source = by_key[key]
        table = {}
        try:
            source.id.chunk_iter(
                lambda c: table.__setitem__(
                    c.chunk_offset[0], (c.byte_offset, c.size, c.filter_mask)
                )
            )
        except (AttributeError, RuntimeError, ValueError):
            continue
        tables[key] = table
    return tables


def _chunk_info(source, i, tables):
    # Byte offset size and filter mask of the chunk that holds frame i
    table = tables.get((source.file.filename, source.name)) if tables else None
    if table is not None and i in table:
        return table[i]
    info = source.id.get_chunk_info_by_coord((i, 0, 0)[-source.ndim :])
    return info.byte_offset, info.size, info.filter_mask


def _cpu_chunks(sources, layouts, fds, tables=None):
    kinds = set(layouts.values())
    codecs = {k.codec for k in kinds}
    if "LZF" in codecs and len(kinds) > 1:
        raise Unsupported("mixed LZF layouts")
    if len(kinds) != 1 or not codecs <= {"Deflate", "LZF"}:
        return None
    layout = kinds.pop()
    # A mask with every filter bit set means HDF5 stored the chunk unfiltered
    skipped, shuffled = (1 << len(layout.filters)) - 1, int(layout.filters[0][0] == 2)
    chunks = []
    for source, i in sources:
        offset, size, mask = _chunk_info(source, i, tables)
        raw = mask == skipped and size == layout.frame_bytes
        if size == 0 or (mask and not raw):
            raise Unsupported("unallocated or partially filtered chunk")
        name = source.file.filename
        if name not in fds:
            fds[name] = os.open(name, os.O_RDONLY)
        codec = None if raw else layout.codec
        if codec == "LZF":
            raise Unsupported("LZF-compressed chunks are read by h5py")
        chunks.append((fds[name], offset, size, codec, (0, 0 if raw else shuffled)))
    return replace(layout, codec=None), chunks


def _load(fd, offset, size, codec, out):
    if codec is None:
        n = os.preadv(fd, [out], offset)
    else:
        from deflate import zlib_decompress

        out[:] = np.frombuffer(
            zlib_decompress(os.pread(fd, size, offset), len(out)), np.uint8
        )
        n = len(out)
    if n != len(out):
        raise ValueError(f"chunk at byte {offset} holds {n} of {len(out)} bytes")


def _raw_chunks(sources, layouts, fds, tables=None):
    # File descriptor offset size and filter mask of each stored chunk of one layout
    if len(set(layouts.values())) != 1:
        raise Unsupported("mixed layouts in one selection")
    chunks = []
    for source, i in sources:
        offset, size, mask = _chunk_info(source, i, tables)
        if size == 0:
            raise Unsupported("unallocated fill chunk")
        name = source.file.filename
        if name not in fds:
            fds[name] = os.open(name, os.O_RDONLY)
        chunks.append((fds[name], offset, size, mask))
    return chunks


def _pread(fd, offset, size):
    raw = os.pread(fd, size, offset)
    if len(raw) != size:
        raise ValueError(f"chunk at byte {offset} holds {len(raw)} of {size} bytes")
    return raw


class _Files(ExitStack):
    # The HDF5 handles and descriptors that the reads of one file use
    def __init__(self):
        super().__init__()
        self.files, self.datasets, self.fds = {}, {}, {}
        self.callback(lambda: [os.close(fd) for fd in self.fds.values()])

    def file(self, filename, opener=h5py.File):
        if filename not in self.files:
            self.files[filename] = self.enter_context(opener(filename))
        return self.files[filename]

    def dataset(self, filename, name):
        if (filename, name) not in self.datasets:
            self.datasets[filename, name] = self.file(filename)[name]
        return self.datasets[filename, name]


def _requested(entries, chosen, ranges):
    # The entry and event span of every file that each requested range covers
    for lo, hi in ranges:
        offset = 0
        for filename in chosen:
            info = entries[filename]
            first, last = max(0, lo - offset), min(info.n_frames, hi - offset)
            offset += info.n_frames
            if first < last:
                yield info, first + info.event_start, last + info.event_start
            if offset >= hi:
                break


def _h5py_batch(files, info, start, end):
    if info.events is not None:
        paths = [info.dataset.replace("%", n) for n in info.events[start:end]]
        return np.stack([np.asarray(files.dataset(info.filename, p)) for p in paths])
    if info.placements is not None:
        return assemble_batch(
            files.file(info.filename), start, end, info.placements, info.frame_shape
        )
    return _stage(files.dataset(info.filename, info.dataset), start, end)


def _frame_reads(entries, chosen, ranges, strict, stack):
    # One read per frame or per 8 h5py frames for each file followed by its close
    for _, group in groupby(
        _requested(entries, chosen, ranges), key=lambda s: s[0].filename
    ):
        group = list(group)
        files = stack.enter_context(_Files())
        try:
            sources = []
            for info, first, last in group:
                if info.events is not None:
                    if 2 * (last - first) > len(info.events):
                        files.file(info.filename, open_events)
                    sources += [
                        (files.dataset(info.filename, info.dataset.replace("%", n)), 0)
                        for n in info.events[first:last]
                    ]
                elif info.placements is not None:
                    raise Unsupported("detector assembly")
                else:
                    d = files.dataset(info.filename, info.dataset)
                    sources += _frame_sources(d, first, last, files.dataset)
            layouts = {}
            for s, _ in sources:
                key = s.name + "@" + s.file.filename
                if key not in layouts:
                    layouts[key] = Layout.read(s)
            tables = _chunk_tables(sources)
            inflated = _cpu_chunks(sources, layouts, files.fds, tables)
            raw = (
                None
                if inflated is not None
                else _raw_chunks(sources, layouts, files.fds, tables)
            )
        except Unsupported as exc:
            if strict:
                raise RuntimeError(str(exc)) from exc
            for info, first, last in group:
                for start in range(first, last, 8):
                    end = min(start + 8, last)
                    yield "h5py", None, (files, info, start, end)
        else:
            if inflated is not None:
                layout, chunks = inflated
                for chunk in chunks:
                    yield "inflate", layout, chunk
            else:
                layout = next(iter(layouts.values()))
                for source, chunk in zip(sources, raw):
                    yield "raw", layout, (source, chunk)
        yield "close", None, files


def _batched(reads, n=8):
    # Up to n consecutive reads of one kind and layout with the files they close
    batch, closing = [], []
    for kind, layout, read in reads:
        if kind == "close":
            closing.append(read)
            continue
        if batch and (
            len(batch) == n or kind == "h5py" or (kind, layout) != batch[0][:2]
        ):
            yield batch, closing
            batch, closing = [], []
        batch.append((kind, layout, read))
    if batch or closing:
        yield batch, closing


def _read_batches(entries, chosen, ranges, strict, decoder_for, ahead=3):
    # Producer thread that owns the HDF5 handles and pinned buffers and reads ahead
    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(len(os.sched_getaffinity(0))))

        def submit(batch):
            reads, closing = batch
            kind, layout = reads[0][:2] if reads else (None, None)
            host = None
            if kind == "raw":
                futures = [pool.submit(_pread, *c[:3]) for _, _, (_, c) in reads]
            elif kind == "inflate":
                stride = decoder_for(layout).stride
                host = torch.empty(
                    (len(reads), stride), dtype=torch.uint8, pin_memory=True
                )
                out = host[:, : layout.frame_bytes].numpy()
                futures = [
                    pool.submit(_load, *c[:4], out[k])
                    for k, (_, _, c) in enumerate(reads)
                ]
            else:
                futures = []
            return reads, closing, futures, host

        def finish(reads, futures, host):
            kind, layout = reads[0][:2]
            if kind == "h5py":
                return None, _h5py_batch(*reads[0][2])
            if kind == "inflate":
                for future in futures:
                    future.result()
                stride = decoder_for(layout).stride
                n = len(reads)
                copies = [
                    (k * stride, k * stride, layout.frame_bytes) for k in range(n)
                ]
                empty = torch.empty((0, 4), dtype=torch.int64)
                # Same payload that pack returns
                return layout, (
                    host.view(-1),
                    empty,
                    copies,
                    [c[4] for _, _, c in reads],
                    [None] * n,
                )
            raws = [(c[3], f.result()) for (_, _, (_, c)), f in zip(reads, futures)]
            try:
                parsed = [layout.blocks(r, mask) for mask, r in raws]
                return layout, pack(raws, parsed, decoder_for(layout))
            except (Unsupported, ValueError) as exc:
                if strict:
                    raise RuntimeError(str(exc)) from exc
                selected = [s for _, _, (s, _) in reads]
                if isinstance(exc, ValueError):
                    warnings.warn(
                        f"{selected[0][0].file.filename}: the device decoder cannot "
                        f"read this chunk ({exc}), so h5py decodes it",
                        stacklevel=2,
                    )
                return None, np.stack(
                    [np.asarray(s[i] if s.ndim == 3 else s[()]) for s, i in selected]
                )

        batches = _batched(_frame_reads(entries, chosen, ranges, strict, stack))
        pending = deque(submit(b) for b in islice(batches, ahead))
        while pending:
            reads, closing, futures, host = pending.popleft()
            pending.extend(submit(b) for b in islice(batches, 1))
            if reads:
                yield finish(reads, futures, host)
            for files in closing:
                files.close()


def iter_gpu_frames(
    loader,
    chosen,
    lo,
    hi,
    device,
    dtype,
    batch_size,
    prefetch,
    kernel,
    strict,
    ranges=None,
):
    q, stop = queue.Queue(max(1, prefetch)), threading.Event()
    sentinel = object()
    decoders = {}
    index = torch.cuda.current_device()

    def decoder_for(layout):
        key = (layout.codec, layout.frame_bytes)
        if key not in decoders:
            decoders[key] = kernel.Decoder(layout.codec, layout.frame_bytes, device)
        return decoders[key]

    def put(item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.1)
                return
            except queue.Full:
                pass

    def produce():
        try:
            torch.cuda.set_device(index)  # new threads default to device 0
            for item in _read_batches(
                loader.metadata.files,
                chosen,
                [(lo, hi)] if ranges is None else ranges,
                strict,
                decoder_for,
            ):
                if stop.is_set():
                    break
                put(item)
        except Exception as exc:  # noqa: BLE001 -- propagate worker failures
            put(exc)
        finally:
            put(sentinel)

    worker = threading.Thread(target=produce, daemon=True)
    worker.start()
    pending, copied = [], None
    try:
        while True:
            item = q.get()
            if item is sentinel:
                break
            if isinstance(item, Exception):
                raise item
            layout, data = item
            if layout is None:
                if not isinstance(data, torch.Tensor):
                    if not data.dtype.isnative:
                        data = data.astype(data.dtype.newbyteorder("="))
                    data = torch.from_numpy(data)
                frames = data.to(
                    device=device, dtype=dtype, non_blocking=data.dtype == dtype
                )
                if copied is not None:  # bound the pinned buffers held by copies
                    copied.synchronize()
                copied = torch.cuda.Event()
                copied.record()
            else:
                original_dtype = torch.from_numpy(np.empty(0, dtype=layout.dtype)).dtype
                decoder = decoder_for(layout)
                frames = decoder.decode(*data, original_dtype, layout.shape).to(dtype)
            for frame in frames.unbind(0):
                if batch_size == 1:
                    yield frame
                else:
                    pending.append(frame)
                    if len(pending) == batch_size:
                        yield torch.stack(pending)
                        pending.clear()
        if pending:
            yield torch.stack(pending)
    finally:
        stop.set()
        worker.join()
