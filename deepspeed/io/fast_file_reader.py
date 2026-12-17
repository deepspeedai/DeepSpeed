# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Read file ranges and the tensors of memory-mapped checkpoints with DeepNVMe O_DIRECT reads.

``FastFileReader.read_ranges`` and ``read_tensors`` return views of a page-locked buffer that the next read reuses, so
reading a large file moves its bytes once, without filling the page cache. ``FastFileReader.mapped_source`` is a ``source`` for
``FastFileWriter.save``: tensors that are views of a memory-mapped file (a checkpoint loaded with ``mmap=True``) are read
from that file window by window while the previous window is written, so re-saving a loaded checkpoint faults in none of
its pages. Such tensors must not have been modified in place.
"""

import ctypes
import errno
import functools
import os
import sys
import time
import zipfile

import numpy as np
import torch
from deepspeed.accelerator import get_accelerator
from deepspeed.ops.op_builder import AsyncIOBuilder
from deepspeed.utils.torch import required_torch_version

BLOCK = 4096
_GAP = 1 << 20  # source ranges this close together are read as one
LOAD_BUFFER_BYTES = 512 << 20  # page-locked bytes of FastFileReader.load
_MIN_COPY_THREADS = 4  # torch threads that copy into host memory, at least
_HUGE_PAGE = 2 << 20
_MADV_HUGEPAGE = 14  # Linux


def _round_up(n, unit):
    return -(-n // unit) * unit


@functools.lru_cache(maxsize=None)
def _madvise():
    madvise = ctypes.CDLL(None, use_errno=True).madvise
    madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    return madvise


def _advise_huge_pages(storage):
    """Asks for transparent huge pages for the 2 MiB-aligned part of a host storage that nothing has written yet. The
    first-touch faults of 4 KiB pages are what limits copies into fresh memory (25 GiB/s against 48 GiB/s with huge pages
    on an H200 node). Only a hint: the kernel can refuse it (huge pages disabled), and the result is the same."""
    start = _round_up(storage.data_ptr(), _HUGE_PAGE)
    end = (storage.data_ptr() + storage.nbytes()) // _HUGE_PAGE * _HUGE_PAGE
    if end > start:
        _madvise()(start, end - start, _MADV_HUGEPAGE)


def _load_device(map_location):
    """The one device that ``FastFileReader.load`` copies every storage to: None for the device each storage was saved
    from."""
    if map_location is None:
        return None
    if isinstance(map_location, (str, torch.device)):
        return torch.device(map_location)
    raise TypeError("FastFileReader.load needs map_location to be None, a device string or a torch.device, "
                    f"not {type(map_location).__name__}")


def _check_loadable(path):
    """Raises if ``FastFileReader.load`` cannot read the checkpoint ``path`` (a missing file raises as in ``open``)."""
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"FastFileReader.load needs a file name, not {type(path).__name__}")
    if not required_torch_version(min_version=2.9):
        raise RuntimeError(f"FastFileReader.load needs torch 2.9 or later, not {torch.__version__}")
    try:
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith("/byteorder") and n.count("/") == 1]
            order = z.read(names[0]).decode() if names else None
    except zipfile.BadZipFile as e:
        raise ValueError(f"{path} is not in the zipfile format (the legacy torch.save format is not supported)") from e
    if order is None:  # the byte order torch assumes for a checkpoint without a byteorder record
        default = torch.serialization.get_default_load_endianness()
        if default != torch.serialization.LoadEndianness.NATIVE:
            order = "big" if default == torch.serialization.LoadEndianness.BIG else "little"
    if order is not None and order != sys.byteorder:  # torch byteswaps the mapped bytes, not the file
        raise NotImplementedError(f"{path} has {order}-endian tensors, but this machine is {sys.byteorder}-endian")
    try:
        os.close(os.open(path, os.O_RDONLY | os.O_DIRECT))
    except OSError as e:
        if e.errno == errno.EINVAL:
            raise OSError(e.errno, f"the file system of {path} does not support O_DIRECT") from e
        raise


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
    """Per-process read handles and page-locked buffers. ``par`` is the handles' intra-op parallelism: reads are aligned
    to ``4096 * par`` bytes. The buffers of ``read_ranges``, ``read_tensors`` and ``mapped_source`` grow on demand and
    never shrink; ``load`` reads through ``load_buffer_bytes`` of page-locked memory (pinned by the accelerator runtime),
    allocated by the first ``load`` and never grown: two windows of half of it with ``double_buffer`` (reads overlap copies), one window otherwise (reads and
    copies take turns). Windows are rounded down to ``4096 * par`` bytes."""

    def __init__(self,
                 par=4,
                 block_size=1 << 20,
                 queue_depth=128,
                 load_buffer_bytes=LOAD_BUFFER_BYTES,
                 double_buffer=True):
        self.par = par
        self.unit = BLOCK * par
        self.lcount = 2 if double_buffer else 1
        self.lwin = load_buffer_bytes // self.lcount // self.unit * self.unit
        if self.lwin < 2 * self.unit:
            raise ValueError(
                f"load_buffer_bytes={load_buffer_bytes} makes load windows of {self.lwin} bytes; each needs "
                f"at least {2 * self.unit} (2 * 4096 * par)")
        self.handles = [  # one per slot of a source or window of load()
            AsyncIOBuilder().load(verbose=False).aio_handle(block_size=block_size,
                                                            queue_depth=queue_depth,
                                                            single_submit=False,
                                                            overlap_events=True,
                                                            intra_op_parallelism=par) for _ in range(2)
        ]
        self.sbuf, self.snp, self.scap = [None, None], [None, None], [0, 0]  # one per slot of a source
        self.xbuf, self.xnp, self.xcap = None, None, 0  # read_ranges and read_tensors
        self.lbuf, self.lnp, self.llocked = None, None, None  # windows of load()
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

    def _ensure_lbuf(self):
        """One allocation for the load windows, each page-aligned so that DeepNVMe reads into it directly. Pinned by the
        accelerator (torch or DeepSpeed native pinning), so that copies to a device are asynchronous, when the
        accelerator pins host memory (the CPU accelerator's ``pin_empty`` is ordinary memory); locked by DeepNVMe
        otherwise."""
        if self.lbuf is not None:
            return
        nbytes, base = self.lwin * self.lcount, None
        accelerator = get_accelerator()
        if accelerator.device_name() != "cpu":
            pinned = accelerator.pin_empty(nbytes, dtype=torch.uint8)
            if accelerator.is_pinned(pinned):
                if pinned.data_ptr() % BLOCK:  # pinned allocations need not be page-aligned
                    pinned = accelerator.pin_empty(nbytes + BLOCK, dtype=torch.uint8)
                base = pinned.narrow(0, -pinned.data_ptr() % BLOCK, nbytes)
        if base is None:
            base = self.llocked = self._alloc(nbytes)
        self.lbuf = [base.narrow(0, k * self.lwin, self.lwin) for k in range(self.lcount)]
        self.lnp = [b.numpy() for b in self.lbuf]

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
        """Free the page-locked buffers (a later read or ``load`` allocates them again)."""
        for t in self.sbuf + [self.xbuf, self.llocked]:
            self._free(t)
        self.sbuf, self.snp, self.scap = [None, None], [None, None], [0, 0]
        self.xbuf, self.xnp, self.xcap = None, None, 0
        self.lbuf, self.lnp, self.llocked = None, None, None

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

    # -- load ---------------------------------------------------------------------------------------------------------

    def load(self, path, map_location=None, pickle_module=None, *, weights_only=None, **pickle_load_args):
        """``torch.load(path, map_location, pickle_module, weights_only=weights_only, **pickle_load_args)`` with the
        tensor bytes read by DeepNVMe. ``path`` is the name of a file on Linux.

        ``torch.load`` runs with ``mmap=True``, so it builds the object and finds each storage in the file without
        reading its bytes. Its ``map_location`` hook hands every storage an uninitialized storage of the same size on the
        destination device, and records where in the file the data is (from the address of the mapped storage, as in
        ``read_tensors``). After ``torch.load`` returns, the bytes are read with O_DIRECT reads into the reader's
        page-locked windows, with ``double_buffer`` one window ahead of the copies into the destination storages (host
        memcpy, or an asynchronous copy to an accelerator, complete when ``load`` returns). Tensor data is therefore not valid while unpickling: with ``weights_only=False``,
        a ``__setstate__`` that reads tensor values sees uninitialized memory.

        Host copies use torch's intra-op threads, lowered during the load to the number of CPUs the process may run on
        less a core per DeepNVMe thread. With several processes on a node, give each its share of the cores
        (``deepspeed --bind_cores_to_rank``, or ``OMP_NUM_THREADS`` of about 12 for 8 processes); without it each
        process starts a thread per core and a host load is several times slower.

        ``map_location`` can be None (each storage returns to the device it was saved from), a device string, or a
        ``torch.device``. There is no fallback to ``torch.load``: ``load`` raises, before reading anything, for any other
        ``map_location``, a ``path`` that is not a file name, a legacy-format file, a file whose byte order is not this
        machine's, a file system without O_DIRECT, and torch older than 2.9. It also raises for tensors that torch
        cannot rebuild with a ``map_location`` hook (wrapper subclasses, numpy-backed device tensors), and for every
        error that ``torch.load`` or a DeepNVMe read raises."""
        device = _load_device(map_location)
        _check_loadable(path)
        kwargs = dict(pickle_load_args, weights_only=weights_only)
        if pickle_module is not None:
            kwargs["pickle_module"] = pickle_module
        items, fmap = [], []

        def place(storage, location):
            nbytes = storage.nbytes()
            out = torch.UntypedStorage(nbytes, device=device if device is not None else torch.device(location))
            if out.device.type == "cpu":
                _advise_huge_pages(out)
            if nbytes and out.device.type != "meta":
                if not fmap:
                    fmap.append(FileMap(path))
                off = fmap[0].offset(storage.data_ptr(), nbytes)
                if off is None:
                    raise RuntimeError(f"a storage of {path} is not a mapping of the file")
                items.append((off, nbytes, out))
            return out

        obj = torch.load(path, map_location=place, mmap=True, **kwargs)
        self._fill(path, items)
        return obj

    def _windows(self, items):
        """``items`` (``[(file offset, nbytes, destination storage)]``) as windows of pieces ``(file offset, nbytes,
        destination uint8 tensor, offset in it)`` whose reads, merged and aligned as ``_submit`` does, fit a window."""
        size, unit = self.lwin, self.unit
        windows, cur = [], []
        used = start = end = 0  # bytes of the window's earlier reads; [start, end) of its last read
        for off, nbytes, storage in sorted(items, key=lambda it: it[0]):
            dst = torch.empty(0, dtype=torch.uint8, device=storage.device)
            dst.set_(storage, 0, (nbytes, ))
            a = 0
            while a < nbytes:
                pos = off + a
                join = cur and pos <= end + _GAP
                before = used + _round_up(end - start, unit) if cur and not join else used
                first = start if join else pos // BLOCK * BLOCK
                n = min(nbytes - a, first + size - before - pos)  # the read [first, pos + n) ends within the window
                if n <= 0:
                    windows.append(cur)
                    cur, used = [], 0
                    continue
                used, start, end = before, first, max(end, pos + n) if join else pos + n
                cur.append((pos, n, dst, a))
                a += n
        if cur:
            windows.append(cur)
        return windows

    def _copy_threads(self, items):
        """The number of torch threads for the host copies of ``items``, or None to leave torch's setting. Torch's
        threads spin while they wait for each other, so one per allowed CPU starves the DeepNVMe threads and the
        submitting thread of this process, and every copy runs at the speed of its slowest chunk. That is what a CPU
        binding that sets ``OMP_NUM_THREADS`` to the number of its cores does (``deepspeed --bind_cores_to_rank``): a host
        load of a 50 GiB checkpoint bound to the 48 cores of one socket took 3.8 s with 48 threads and 1.7 s with 40. The
        cap leaves a core for each DeepNVMe thread, but at least ``_MIN_COPY_THREADS`` threads copy. ``_fill`` applies
        it for the duration of the load and restores torch's setting, which is process-wide."""
        if not any(storage.device.type == "cpu" for _, _, storage in items):
            return None
        cap = max(_MIN_COPY_THREADS, len(os.sched_getaffinity(0)) - len(self.handles) * self.par)
        return cap if torch.get_num_threads() > cap else None

    def _fill(self, path, items):
        """Reads ``items`` (``[(file offset, nbytes, destination storage)]``) into their storages."""
        windows = self._windows(items)
        if not windows:
            return
        threads = self._copy_threads(items)
        if threads is None:
            return self._fill_windows(path, windows)
        previous = torch.get_num_threads()
        torch.set_num_threads(threads)
        try:
            return self._fill_windows(path, windows)
        finally:
            torch.set_num_threads(previous)

    def _fill_windows(self, path, windows):
        self._ensure_lbuf()
        bufs, nps, count = self.lbuf, self.lnp, self.lcount

        def copy(w, place, slot):
            """Host copies complete here, one at a time: each is already spread over torch's intra-op threads, and
            concurrent copies were slower on an H200 node. Returns events for the asynchronous device copies."""
            streams = {}
            for k, (_, n, dst, a) in enumerate(w):
                src = bufs[slot][place[k]:place[k] + n]
                if dst.device.type == "cpu":
                    dst[a:a + n].copy_(src)
                else:
                    dst[a:a + n].copy_(src, non_blocking=True)
                    streams[dst.device] = torch.accelerator.current_stream(dst.device)
            return [s.record_event() for s in streams.values()]

        def release(events):
            for event in events or ():
                event.synchronize()

        reads = [None] * count  # (place, number of reads) of the window whose reads are queued in each slot
        pending = [None] * count  # the copies that still read each slot's buffer

        def ensure(nbytes):
            if nbytes > self.lwin:
                raise RuntimeError(f"internal error: a load window needs {nbytes} bytes, more than its {self.lwin}")

        def request(i):  # queue the reads of window i into its slot, once the copies from that slot are done
            slot = i % count
            release(pending[slot])
            pending[slot] = None
            jobs = [(k, path, off, n) for k, (off, n, _, _) in enumerate(windows[i])]
            reads[slot] = self._submit(self.handles[slot], lambda: bufs[slot], lambda: nps[slot], ensure, jobs)

        try:
            queued = 0
            for i, w in enumerate(windows):
                while queued < min(i + count, len(windows)):  # with two windows, also the reads of window i + 1
                    request(queued)
                    queued += 1
                slot = i % count
                (place, submitted), reads[slot] = reads[slot], None
                if submitted:
                    t = time.monotonic()
                    _wait(self.handles[slot], submitted)
                    self.stat["read"] += time.monotonic() - t
                self.stat["bytes"] += sum(n for _, n, _, _ in w)
                pending[slot] = copy(w, place, slot)
            for slot in range(count):
                release(pending[slot])
                pending[slot] = None
        except BaseException:
            for slot, r in enumerate(reads):  # reads already queued write into a buffer: let them finish
                if r is not None and r[1]:
                    try:
                        self.handles[slot].wait()
                    except Exception:
                        pass
            for p in pending:  # copies already queued read the buffers and write the destinations
                try:
                    release(p)
                except Exception:
                    pass
            raise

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
