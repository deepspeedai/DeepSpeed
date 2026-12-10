# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Read file ranges and the tensors of memory-mapped checkpoints with DeepNVMe O_DIRECT reads.

``FastFileReader.read_ranges`` and ``read_tensors`` return views of a page-locked buffer that the next read reuses, so
reading a large file moves its bytes once, without filling the page cache. ``FastFileReader.mapped_source`` is a ``source`` for
``FastFileWriter.save``: tensors that are views of a memory-mapped file (a checkpoint loaded with ``mmap=True``) are read
from that file window by window while the previous window is written, so re-saving a loaded checkpoint faults in none of
its pages. Such tensors must not have been modified in place.
"""

import os
import time

import numpy as np
import torch
from deepspeed.ops.op_builder import AsyncIOBuilder

BLOCK = 4096
_GAP = 1 << 20  # source ranges this close together are read as one


def _round_up(n, unit):
    return -(-n // unit) * unit


def _wait(handle, submitted):
    """Wait for the ``submitted`` reads of ``handle``, raising if not all of them completed."""
    completed = handle.wait()
    if completed != submitted:
        raise RuntimeError(f"DeepNVMe completed {completed} of {submitted} reads")


class FileMap:
    """Where ``path`` is memory-mapped in this process (any number of mappings), for finding the file offset of a
    tensor's memory."""

    def __init__(self, path):
        real, self.spans = os.path.realpath(path), []
        self.size = os.path.getsize(path)
        with open("/proc/self/maps") as f:
            for line in f:
                parts = line.split(maxsplit=5)
                if len(parts) == 6 and parts[5].rstrip("\n") == real:
                    start, end = (int(x, 16) for x in parts[0].split("-"))
                    self.spans.append((start, end, int(parts[2], 16)))

    def offset(self, ptr, nbytes):
        """File offset of ``[ptr, ptr + nbytes)``, or None if that memory is not one mapping of the file."""
        for start, end, off in self.spans:
            if start <= ptr and ptr + nbytes <= end:
                pos = ptr - start + off
                return pos if pos + nbytes <= self.size else None
        return None


class FastFileReader:
    """Per-process read handle and page-locked buffers (grown on demand, never shrunk). ``par`` is the handle's
    intra-op parallelism: reads are aligned to ``4096 * par`` bytes."""

    def __init__(self, par=4, block_size=1 << 20, queue_depth=128):
        self.par = par
        self.unit = BLOCK * par
        self.handles = [
            AsyncIOBuilder().load(verbose=False).aio_handle(block_size=block_size,
                                                            queue_depth=queue_depth,
                                                            single_submit=False,
                                                            overlap_events=True,
                                                            intra_op_parallelism=par) for _ in range(2)
        ]
        self.sbuf, self.snp, self.scap = [None, None], [None, None], [0, 0]  # one per slot of a source
        self.xbuf, self.xnp, self.xcap = None, None, 0  # read_ranges and read_tensors
        self.stat = dict(read=0.0, bytes=0)

    # -- buffers -------------------------------------------------------------------------------------------------------

    def _alloc(self, nbytes):
        """``MemoryError`` if the buffer cannot be locked (``ulimit -l``, memory)."""
        try:
            return self.handles[0].new_cpu_locked_tensor(nbytes, torch.empty(0, dtype=torch.uint8))
        except RuntimeError as e:
            raise MemoryError(f"cannot lock {nbytes} bytes of memory: {e}") from e

    def _free(self, t):
        if t is not None:
            self.handles[0].free_cpu_locked_tensor(t)

    def _ensure_sbuf(self, i, nbytes):
        if nbytes <= self.scap[i]:
            return
        self._free(self.sbuf[i])
        self.sbuf[i], self.snp[i], self.scap[i] = None, None, 0
        self.sbuf[i] = self._alloc(nbytes)
        self.snp[i], self.scap[i] = self.sbuf[i].numpy(), nbytes

    def _ensure_xbuf(self, nbytes):
        if nbytes <= self.xcap:
            return
        self._free(self.xbuf)
        self.xbuf, self.xnp, self.xcap = None, None, 0
        self.xbuf = self._alloc(nbytes)
        self.xnp, self.xcap = self.xbuf.numpy(), nbytes

    def close(self):
        """Free the page-locked buffers."""
        for t in self.sbuf + [self.xbuf]:
            self._free(t)
        self.sbuf, self.snp, self.scap = [None, None], [None, None], [0, 0]
        self.xbuf, self.xnp, self.xcap = None, None, 0

    # -- reads ---------------------------------------------------------------------------------------------------------

    def _submit(self, handle, buf, npbuf, ensure, jobs):
        """``jobs``: ``[(key, path, offset, nbytes)]``. Reads each job's bytes (ranges of one file that are close
        together share one aligned read) and returns ``({key: position in the buffer}, number of reads submitted)``.
        ``ensure(n)`` sizes the buffer before anything is submitted; ``buf()`` and ``npbuf()`` return it afterwards."""
        unit = self.unit
        groups = []  # [path, start, end, [(key, offset)]]
        for key, path, off, nbytes in sorted(jobs, key=lambda j: (j[1], j[2])):
            g = groups[-1] if groups else None
            if g is not None and g[0] == path and g[1] <= off <= g[2] + _GAP:
                g[2] = max(g[2], off + nbytes)
                g[3].append((key, off))
            else:
                groups.append([path, off, off + nbytes, [(key, off)]])
        plan, pos = [], 0
        for path, start, end, members in groups:
            a = start // BLOCK * BLOCK
            span = _round_up(end - a, unit)
            plan.append((path, a, end, span, pos, members))
            pos += span
        ensure(pos)
        out, submitted, sizes = {}, 0, {}

        def submit(nbytes, p, path, a):
            nonlocal submitted
            status = handle.async_pread(buf().narrow(0, p, nbytes), path, a)
            if status != 0:
                raise RuntimeError(f"DeepNVMe could not submit a read of {path} at byte {a}: status {status}")
            submitted += 1

        try:
            for path, a, end, span, p, members in plan:
                size = sizes.get(path)
                if size is None:
                    size = sizes[path] = os.path.getsize(path)
                if a + span > size:  # DeepNVMe rejects reads past the end of the file; read the sub-unit rest buffered
                    n_al = (size - a) // unit * unit
                    if n_al:
                        submit(n_al, p, path, a)
                    fd = os.open(path, os.O_RDONLY)
                    try:
                        rest = os.pread(fd, end - a - n_al, a + n_al) if end - a > n_al else b""
                    finally:
                        os.close(fd)
                    if len(rest) != end - a - n_al:
                        raise RuntimeError(f"{path} ends before byte {end}")
                    npbuf()[p + n_al:p + n_al + len(rest)] = np.frombuffer(rest, np.uint8)
                else:
                    submit(span, p, path, a)
                for key, off in members:
                    out[key] = p + off - a
        except BaseException:
            if submitted:  # the reads already queued write into the buffer: let them finish before it is reused
                try:
                    handle.wait()
                except Exception:
                    pass
            raise
        return out, submitted

    def read_jobs(self, jobs):
        """``jobs``: ``[(key, path, offset, nbytes)]``. Returns ``{key: position in the page-locked buffer}`` (``xnp``) after
        the reads complete; the buffer is reused by the next read."""
        place, submitted = self._submit(self.handles[0], lambda: self.xbuf, lambda: self.xnp, self._ensure_xbuf, jobs)
        if submitted:
            t = time.monotonic()
            _wait(self.handles[0], submitted)
            self.stat["read"] += time.monotonic() - t
        self.stat["bytes"] += sum(j[3] for j in jobs)
        return place

    def read_ranges(self, path, ranges):
        """``ranges``: ``[(offset, nbytes)]`` of ``path``. Returns one uint8 array per range, views of a page-locked
        buffer that the next read reuses."""
        place = self.read_jobs([(i, path, off, n) for i, (off, n) in enumerate(ranges)])
        return [self.xnp[place[i]:place[i] + n] for i, (_, n) in enumerate(ranges)]

    def read_tensors(self, tensors, src_path):
        """Copies of ``tensors`` (views of the memory-mapped ``src_path``) read with O_DIRECT, as views of a page-locked
        buffer that the next read reuses; None for any tensor that is not a contiguous view of the mapped file."""
        fmap = FileMap(src_path)
        jobs = []
        for i, t in enumerate(tensors):
            n = t.numel() * t.element_size()
            off = fmap.offset(t.data_ptr(), n) if t.is_contiguous() and n else None
            if off is not None:
                jobs.append((i, src_path, off, n))
        place = self.read_jobs(jobs)
        out = [None] * len(tensors)
        for i, _, _, n in jobs:
            t = tensors[i]
            out[i] = torch.from_numpy(self.xnp[place[i]:place[i] + n]).view(t.dtype).view(t.shape)
        return out

    # -- source for FastFileWriter.save ----------------------------------------------------------------------------------

    def mapped_source(self, src_path):
        """A ``source`` for ``FastFileWriter.save``: tensor records whose storage is a mapping of ``src_path`` are read
        from the file."""
        return _MappedSource(self, src_path)


class _MappedSource:
    """``bind(plan)``, then ``request(pieces)`` for a window (starts its reads) and ``collect(token)`` (waits for them),
    one window ahead: successive requests alternate between two buffers."""

    def __init__(self, reader, src_path):
        self.reader, self.src_path, self.slot = reader, src_path, 0
        self.src_bytes = 0

    def bind(self, plan):
        fmap = FileMap(self.src_path)
        self.src = {}
        for r in plan.records:
            if r.size:
                off = fmap.offset(r.storage.data_ptr(), r.size)
                if off is not None:
                    self.src[id(r)] = off
                    self.src_bytes += r.size

    def request(self, pieces):
        jobs = [(k, self.src_path, self.src[id(r)] + a, b - a) for k, (r, a, b) in enumerate(pieces)
                if id(r) in self.src]
        if not jobs:
            return pieces, {}, 0, False
        slot, self.slot = self.slot, self.slot ^ 1
        rd = self.reader
        place, submitted = rd._submit(rd.handles[slot], lambda: rd.sbuf[slot], lambda: rd.snp[slot],
                                      lambda m: rd._ensure_sbuf(slot, m), jobs)
        return pieces, place, slot, submitted

    def collect(self, token):
        """One array per requested piece: its bytes read from the file, or None for a piece to take from memory."""
        pieces, place, slot, submitted = token
        rd = self.reader
        if submitted:
            t = time.monotonic()
            _wait(rd.handles[slot], submitted)
            rd.stat["read"] += time.monotonic() - t
        out = [None] * len(pieces)
        for k, pos in place.items():
            _, a, b = pieces[k]
            out[k] = rd.snp[slot][pos:pos + b - a]
        return out
