# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""DeepNVMe (``aio_handle``) I/O for the universal checkpoint converter's two bulk-I/O stages.

* ``extract_fragments``: reads fragments of a ZeRO optimizer shard at known file offsets and writes each as a raw
  fragment file (see ``direct_io``). The shard is a ``torch.save`` zip loaded with ``mmap`` for its structure only; the
  fragment bytes come from ``async_pread`` into page-locked buffers, so no tensor page is ever faulted in.
* ``Zero12``: reads the raw fragments of one expert state into one page-locked buffer with parallel ``async_pread``,
  serializes the stacked tensor with ``torch.save`` into a second page-locked buffer, and writes it with ``async_pwrite``
  while the caller goes on to the next state.

All transfers are O_DIRECT. Every function raises on anything unexpected, and the callers fall back to the older paths.
The converter uses this module whenever the async_io op loads and has not failed in the process.
"""

import json
import os
import time

import numpy as np
import torch

from deepspeed.io import FastFileReader, FastFileWriter, FastFileWriterConfig

from . import direct_io, fast_zip

BLOCK = 4096
CHUNK = 256 * 1024 * 1024
NSLOT = 3
_MAX_PAR = 16
SAVE_THREADS = 8  # threads that copy and checksum tensors into a write buffer
SAVE_PAR = 4  # intra_op_parallelism of the handle that writes universal files
SAVE_WINDOW = 256 << 20  # bytes per write window of that handle
_available = None
_par_override = None
BLOCK_SIZE = 1 << 20  # default block_size of the handles
QUEUE_DEPTH = 128  # default queue_depth of the handles
_settings = dict(block_size=None, queue_depth=None, intra_op_parallelism=None)  # set by the caller; None: the default
_disabled = False


def _process_age():
    """Seconds since this process started (spawn, imports and handle creation included), from /proc."""
    try:
        with open("/proc/self/stat") as f:
            start_ticks = int(f.read().rsplit(")", 1)[1].split()[19])
        with open("/proc/uptime") as f:
            uptime = float(f.read().split()[0])
        return uptime - start_ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return float("nan")


class Unsupported(Exception):
    """The request cannot use the aio path; the caller takes the general path."""


def available():
    """True if the async_io op can be built and loaded here."""
    global _available
    if _available is None:
        try:
            from deepspeed.ops.op_builder import AsyncIOBuilder
            builder = AsyncIOBuilder()
            _available = bool(builder.is_compatible(False))
            if _available:
                builder.load()
        except Exception:
            _available = False
    return _available


def enabled():
    return not _disabled and available()


def disable(reason):
    """Stop using aio in this process after a failure; the converter continues on its older paths."""
    global _disabled
    if not _disabled:
        _disabled = True
        print(f"[universal checkpoint] DeepNVMe I/O disabled in process {os.getpid()}: {reason}", flush=True)


def configure(block_size=None, queue_depth=None, intra_op_parallelism=None):
    """Handle settings for this process; ``None`` keeps the tuned default. They depend on the machine the converter runs
    on, so the caller chooses them (``ds_to_universal --aio_block_size`` and so on). ``intra_op_parallelism`` is per
    handle and replaces the worker-count heuristic of ``default_par``."""
    for name, value in (("block_size", block_size), ("queue_depth", queue_depth), ("intra_op_parallelism",
                                                                                   intra_op_parallelism)):
        if value is not None and value < 1:
            raise ValueError(f"aio {name} must be positive, got {value}")
    _settings.update(block_size=block_size, queue_depth=queue_depth, intra_op_parallelism=intra_op_parallelism)


def settings():
    """The arguments of ``configure``, for a worker process that does not inherit them."""
    return dict(_settings)


def default_par(num_workers):
    """``intra_op_parallelism``: fewer threads per handle when many workers already keep the device busy."""
    if _settings["intra_op_parallelism"] is not None:
        return _settings["intra_op_parallelism"]
    if _par_override is not None:
        return _par_override
    return 4 if num_workers <= 8 else 2 if num_workers <= 16 else 1


def set_par(par):
    """Make ``default_par`` return ``par`` in this process (``None``: the heuristic); returns the previous value."""
    global _par_override
    previous, _par_override = _par_override, par
    return previous


def write_pointers(shard, items):
    """``items``: ``[(file_offset, nbytes, out_path)]``. Writes one pointer file per fragment (see ``direct_io``)."""
    print(
        f"[universal checkpoint] DeepNVMe extract (fused): {len(items)} fragment pointers into "
        f"{os.path.basename(shard)}, {sum(i[1] for i in items) / 1e9:.1f} GB left in place (pid {os.getpid()})",
        flush=True)
    for off, nbytes, path in items:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        direct_io.write_pointer(path, shard, off, nbytes // 4)


def _op():
    from deepspeed.ops.op_builder import AsyncIOBuilder
    return AsyncIOBuilder().load()


def block_size():
    return _settings["block_size"] or BLOCK_SIZE


def queue_depth():
    return _settings["queue_depth"] or QUEUE_DEPTH


def _handle(par):
    return _op().aio_handle(block_size=block_size(),
                            queue_depth=queue_depth(),
                            single_submit=False,
                            overlap_events=True,
                            intra_op_parallelism=par)


def _pinned(handle, nbytes):
    return handle.new_cpu_locked_tensor(nbytes, torch.empty(0, dtype=torch.uint8))


def _header(numel):
    head = direct_io.MAGIC + json.dumps({"dtype": "float32", "numel": numel}).encode()
    return head + b"\0" * (BLOCK - len(head))


# ---------------------------------------------------------------------------------------------------------------------
# Locating tensors in a mapped checkpoint file
# ---------------------------------------------------------------------------------------------------------------------


def mapping_base(path):
    """Address at which byte 0 of ``path`` is memory-mapped in this process, or None if it is not mapped."""
    path = os.path.realpath(path)
    bases = set()
    with open("/proc/self/maps") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 6 and parts[5] == path:
                bases.add(int(parts[0].split("-")[0], 16) - int(parts[2], 16))
    return bases.pop() if len(bases) == 1 else None


def tensor_file_offset(path, tensor, base, file_size):
    """File offset of the first element of a 1-D contiguous float32 ``tensor`` that is a view of the mapped ``path``,
    or None. The first and last block are read back through the file and must equal the tensor's memory, which
    catches a wrong base, a copy, or any other tensor that does not live at that place in the file."""
    if base is None or not torch.is_tensor(tensor) or tensor.dtype != torch.float32 or tensor.dim() != 1:
        return None
    if not tensor.is_contiguous() or tensor.numel() == 0:
        return None
    offset = tensor.data_ptr() - base
    if offset < 0 or offset + tensor.numel() * 4 > file_size:
        return None
    count = min(1024, tensor.numel())
    with open(path, "rb", buffering=0) as f:
        for pos in (0, tensor.numel() - count):
            f.seek(offset + pos * 4)
            raw = np.frombuffer(f.read(count * 4), dtype=np.float32)
            if raw.size != count or not np.array_equal(raw, tensor[pos:pos + count].detach().numpy()):
                return None
    return offset


# ---------------------------------------------------------------------------------------------------------------------
# Extract: shard fragments -> raw fragment files
# ---------------------------------------------------------------------------------------------------------------------


class _ExtractCtx:

    def __init__(self, par):
        self.par, self.unit = par, BLOCK * par
        self.read = _handle(par)
        self.write = [_handle(par) for _ in range(NSLOT)]
        self.rbuf = [_pinned(self.read, CHUNK + 2 * BLOCK * _MAX_PAR) for _ in range(NSLOT)]
        self.sbuf = [_pinned(self.read, CHUNK + BLOCK * _MAX_PAR) for _ in range(NSLOT)]
        self.rnp = [t.numpy() for t in self.rbuf]
        self.snp = [t.numpy() for t in self.sbuf]


_extract_ctx = {}


def extract_fragments(shard, items, par):
    """Write raw fragment files from a ZeRO optimizer shard.

    ``items``: ``[(file_offset, nbytes, out_path)]``, float32 data at ``file_offset`` in ``shard``. Each fragment is read
    in pieces of at most ``CHUNK`` bytes at its (generally unaligned) offset, from the enclosing aligned range. Reads of
    fragment i+1 and writes of fragments i and i-1 are in flight while fragment i is staged. A fragment is staged in an
    aligned buffer when its offset is not block-aligned; the sub-block tail of each file is written with buffered I/O.
    """
    ctx = _extract_ctx.get(par)
    if ctx is None:
        ctx = _extract_ctx[par] = _ExtractCtx(par)
    unit, read, writers = ctx.unit, ctx.read, ctx.write
    pc = time.perf_counter
    T = dict.fromkeys(("create", "first_read", "write_wait_pre_read", "read_submit", "write_wait_pre_stage",
                       "stage_copy", "tail_io", "write_submit", "read_wait", "final_write_wait"), 0.0)
    cpu0, wall0 = os.times(), pc()
    size = os.path.getsize(shard)
    pieces = []
    t = pc()
    for off, nbytes, path in sorted(items, key=lambda item: item[0]):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.pwrite(fd, _header(nbytes // 4), 0)
        finally:
            os.close(fd)
        for pos in range(0, nbytes, CHUNK):
            pieces.append((off + pos, min(CHUNK, nbytes - pos), path, BLOCK + pos))
    T["create"] = pc() - t
    if not pieces:
        return
    print(
        f"[universal checkpoint] DeepNVMe extract: {len(items)} fragments, {sum(i[1] for i in items) / 1e9:.1f} GB from "
        f"{os.path.basename(shard)} (par {par}, pid {os.getpid()})",
        flush=True)
    rfd = os.open(shard, os.O_RDONLY)
    n = len(pieces)
    spans = []
    for off, nbytes, _, _ in pieces:
        a = off // BLOCK * BLOCK
        spans.append((a, a + -(-(off + nbytes - a) // unit) * unit))
    pending = [False] * NSLOT

    def submit_read(i):
        a, b = spans[i]
        slot = i % NSLOT
        if b > size:  # DeepNVMe rejects reads past the end of the file; read the sub-unit rest with buffered I/O
            n_al = (size - a) // unit * unit
            if n_al:
                read.async_pread(ctx.rbuf[slot].narrow(0, 0, n_al), shard, a)
            rest = os.pread(rfd, size - a - n_al, a + n_al)
            ctx.rnp[slot][n_al:n_al + len(rest)] = np.frombuffer(rest, np.uint8)
            return n_al > 0
        read.async_pread(ctx.rbuf[slot].narrow(0, 0, b - a), shard, a)
        return True

    try:
        t = pc()
        waiting = submit_read(0)
        if waiting:
            read.wait()
        T["first_read"] = pc() - t
        for i in range(n):
            slot = i % NSLOT
            if i + 1 < n:
                nxt = (i + 1) % NSLOT
                if pending[nxt]:
                    t = pc()
                    writers[nxt].wait()
                    T["write_wait_pre_read"] += pc() - t
                    pending[nxt] = False
                t = pc()
                waiting = submit_read(i + 1)
                T["read_submit"] += pc() - t
            off, nbytes, path, out_off = pieces[i]
            shift = off - spans[i][0]
            body = nbytes // unit * unit
            if shift == 0:
                src, tail = ctx.rbuf[slot], ctx.rnp[slot][body:nbytes]
            else:
                if pending[slot]:
                    t = pc()
                    writers[slot].wait()
                    T["write_wait_pre_stage"] += pc() - t
                    pending[slot] = False
                t = pc()
                ctx.snp[slot][:nbytes] = ctx.rnp[slot][shift:shift + nbytes]
                T["stage_copy"] += pc() - t
                src, tail = ctx.sbuf[slot], ctx.snp[slot][body:nbytes]
            if nbytes > body:
                t = pc()
                fd = os.open(path, os.O_WRONLY)
                try:
                    os.pwrite(fd, tail.tobytes(), out_off + body)
                finally:
                    os.close(fd)
                T["tail_io"] += pc() - t
            if body:
                t = pc()
                writers[slot].async_pwrite(src.narrow(0, 0, body), path, out_off)
                T["write_submit"] += pc() - t
                pending[slot] = True
            if i + 1 < n and waiting:
                t = pc()
                read.wait()
                T["read_wait"] += pc() - t
        t = pc()
        for slot in range(NSLOT):
            if pending[slot]:
                writers[slot].wait()
                pending[slot] = False
        T["final_write_wait"] = pc() - t
        wall, cpu1 = pc() - wall0, os.times()
        gb = sum(item[1] for item in items) / 1e9
        parts = " ".join(f"{k}={v:.1f}" for k, v in T.items())
        print(
            f"[universal checkpoint] DeepNVMe extract timing pid {os.getpid()} {os.path.basename(shard)}: {gb:.1f} GB in "
            f"{wall:.1f}s ({gb / wall:.2f} GB/s each way) | {parts} | other={wall - sum(T.values()):.1f} | process cpu "
            f"user={cpu1.user - cpu0.user:.1f}s sys={cpu1.system - cpu0.system:.1f}s",
            flush=True)
    finally:
        os.close(rfd)
        # complete anything still in flight so the handles are reusable after an error
        for slot in range(NSLOT):
            if pending[slot]:
                try:
                    writers[slot].wait()
                except Exception:
                    pass


# ---------------------------------------------------------------------------------------------------------------------
# Stage 2.6: raw expert fragments -> one stacked, serialized tensor file
# ---------------------------------------------------------------------------------------------------------------------


class _Sink:
    """File-like target for ``torch.save`` that copies into a pre-allocated page-locked buffer."""

    def __init__(self, buf):
        self.buf, self.n = buf, 0

    def write(self, data):
        m = len(data)
        if self.n + m > len(self.buf):
            raise Unsupported("serialized state does not fit the output buffer")
        self.buf[self.n:self.n + m] = np.frombuffer(data, np.uint8)
        self.n += m
        return m

    def flush(self):
        pass


class Zero12:
    """Per-process page-locked buffers and handles for consolidating expert states."""

    def __init__(self, par):
        self.par, self.unit = par, BLOCK * par
        self.read = _handle(par)
        self.write = [_handle(par), _handle(par)]
        self.capacity = 0
        self.rbuf = self.bbuf = None
        self.xbuf, self.xcap = None, 0  # staging for fragments read from a shard at unaligned offsets
        self.pending = [False, False]
        self.slot = 0
        self.save_threads = SAVE_THREADS
        self.fast_ok = None  # None: not checked yet
        self.stat = dict(states=0, read=0.0, copy=0.0, write_wait=0.0, save=0.0)  # cumulative seconds, fused path

    def ensure_stage(self, nbytes):
        """Staging buffer of ``nbytes`` for ``read_pointer_rows`` (grown, never shrunk)."""
        if nbytes <= self.xcap:
            return
        if self.xbuf is not None:
            self.read.free_cpu_locked_tensor(self.xbuf)
        t0 = time.monotonic()
        self.xbuf = _pinned(self.read, nbytes)
        self.xnp, self.xcap = self.xbuf.numpy(), nbytes
        print(
            f"[universal checkpoint] DeepNVMe expert consolidation: pid {os.getpid()}, {nbytes / 1e9:.1f} GB "
            f"staging buffer (allocation {time.monotonic() - t0:.1f}s)",
            flush=True)

    def plan_pointer_rows(self, rows):
        """``rows``: ``[(shard, file_offset, byte_start_in_buffer, nbytes)]``: float32 data at an arbitrary offset of a
        shard. Returns ``(plan, staged_bytes)``: each row's enclosing aligned range and its place in the staging buffer."""
        unit, plan, pos = self.unit, [], 0
        for shard, off, dest, nbytes in rows:
            if nbytes <= 0:
                continue
            a = off // BLOCK * BLOCK
            span = -(-(off + nbytes - a) // unit) * unit
            plan.append((shard, a, off - a, dest, nbytes, pos, span))
            pos += span
        return plan, pos

    def read_planned(self, plan, staged_bytes):
        """Read every planned range into the staging buffer with parallel ``async_pread`` and one wait."""
        if not plan:
            return
        unit = self.unit
        self.ensure_stage(staged_bytes)
        sizes, submitted = {}, False
        for shard, a, shift, dest, nbytes, p, span in plan:
            if shard not in sizes:
                sizes[shard] = os.path.getsize(shard)
            size = sizes[shard]
            if a + span > size:  # DeepNVMe rejects reads past the end of the file; read the sub-unit rest with buffered I/O
                n_al = (size - a) // unit * unit
                if n_al:
                    self.read.async_pread(self.xbuf.narrow(0, p, n_al), shard, a)
                    submitted = True
                fd = os.open(shard, os.O_RDONLY)
                try:
                    rest = os.pread(fd, size - a - n_al, a + n_al)
                finally:
                    os.close(fd)
                self.xnp[p + n_al:p + n_al + len(rest)] = np.frombuffer(rest, np.uint8)
            else:
                self.read.async_pread(self.xbuf.narrow(0, p, span), shard, a)
                submitted = True
        if submitted:
            self.read.wait()

    def copy_planned(self, plan):
        """Copy each staged row into its place in the consolidated buffer."""
        for shard, a, shift, dest, nbytes, p, span in plan:
            self.rnp[dest:dest + nbytes] = self.xnp[p + shift:p + shift + nbytes]

    def read_pointer_rows(self, rows):
        """Read rows (see ``plan_pointer_rows``) from their shards and place them in the consolidated buffer."""
        plan, staged = self.plan_pointer_rows(rows)
        if not plan:
            return
        t0 = time.monotonic()
        self.read_planned(plan, staged)
        t1 = time.monotonic()
        self.copy_planned(plan)
        t2 = time.monotonic()
        s = self.stat
        s["states"] += 1
        s["read"] += t1 - t0
        s["copy"] += t2 - t1
        if s["states"] % 12 == 0:
            print(
                f"[universal checkpoint] fused consolidation pid {os.getpid()}: {s['states']} states, read wait "
                f"{s['read']:.1f}s, copy to stacked buffer {s['copy']:.1f}s, torch.save {s['save']:.1f}s, "
                f"write wait {s['write_wait']:.1f}s",
                flush=True)

    def ensure(self, nbytes):
        """Buffers for one stacked tensor of ``nbytes`` (grown, never shrunk)."""
        if nbytes <= self.capacity:
            return
        self.flush()
        for t in [self.rbuf] + (self.bbuf or []):
            if t is not None:
                self.read.free_cpu_locked_tensor(t)
        t0 = time.monotonic()
        self.rbuf = _pinned(self.read, nbytes + self.unit)
        self.bbuf = [_pinned(self.read, nbytes + (64 << 20)) for _ in range(2)]
        self.rnp, self.bnp = self.rbuf.numpy(), [t.numpy() for t in self.bbuf]
        self.capacity = nbytes
        print(
            f"[universal checkpoint] DeepNVMe expert consolidation: pid {os.getpid()}, par {self.par}, "
            f"{3 * nbytes / 1e9:.0f} GB of page-locked buffers (process age {_process_age() - (time.monotonic() - t0):.1f}s "
            f"when allocation began, allocation {time.monotonic() - t0:.1f}s)",
            flush=True)

    def read_rows(self, reads):
        """``reads``: ``[(path, byte_start_in_buffer, numel)]`` raw float32 fragments (data after the 4096-byte header)."""
        unit = self.unit
        if any(start % unit for _, start, _ in reads):  # checked before anything is submitted
            raise Unsupported("row start is not aligned for direct reads")
        submitted = False
        for path, start, numel in reads:
            nbytes = numel * 4
            n_al = nbytes // unit * unit
            if n_al:
                self.read.async_pread(self.rbuf.narrow(0, start, n_al), path, BLOCK)
                submitted = True
            if nbytes > n_al:
                fd = os.open(path, os.O_RDONLY)
                try:
                    rest = os.pread(fd, nbytes - n_al, BLOCK + n_al)
                finally:
                    os.close(fd)
                if len(rest) != nbytes - n_al:
                    raise OSError(f"short read of {path}")
                self.rnp[start + n_al:start + nbytes] = np.frombuffer(rest, np.uint8)
        if submitted:
            self.read.wait()

    def tensor(self, total_bytes, shape):
        # torch.save stores a view's whole storage, so the slack behind the data goes into the file: keep it zero
        # (the files are then reproducible rather than carrying whatever an earlier state left there)
        self.rnp[total_bytes:] = 0
        return self.rbuf.narrow(0, 0, total_bytes).view(torch.float32).view(*shape)

    def serialize(self, obj, slot):
        """``torch.save(obj)`` into output buffer ``slot``; returns the serialized size. The buffer must be idle.

        The bytes are those of ``torch.save``; ``fast_zip`` produces them with the tensor copied and checksummed by several
        threads once a self-check against ``torch.save`` has passed."""
        t0 = time.monotonic()
        n = None
        if self.fast_ok is None:
            self.serialize_check()
        if self.fast_ok:
            try:
                n = fast_zip.save(obj, self.bnp[slot], self.rnp, self.save_threads)
            except (ValueError, OverflowError) as e:
                print(f"[universal checkpoint] pid {os.getpid()}: fast zip writer not used ({e}); using torch.save",
                      flush=True)
                self.fast_ok = False
        if n is None:
            sink = _Sink(self.bnp[slot])
            torch.save(obj, sink)
            n = sink.n
        self.stat["save"] += time.monotonic() - t0
        return n

    def serialize_planned(self, obj, slot, plan):
        """``serialize`` of an object whose tensor is ``tensor()``, with the rows still in the staging buffer where
        ``read_planned`` put them: ``fast_zip`` gathers them straight into the output buffer, so the consolidated buffer is
        never filled. Falls back to ``copy_planned`` and ``serialize``. Returns ``(nbytes, copy_seconds)``."""
        if self.fast_ok is None:
            self.serialize_check()
        if self.fast_ok:
            t0 = time.monotonic()
            try:
                segments = [(dest, self.xnp[p + shift:p + shift + nbytes]) for _, _, shift, dest, nbytes, p, _ in plan]
                n = fast_zip.save(obj, self.bnp[slot], segments, self.save_threads, size=len(self.rnp))
                self.stat["save"] += time.monotonic() - t0
                return n, 0.0
            except (ValueError, OverflowError) as e:
                print(f"[universal checkpoint] pid {os.getpid()}: fast zip writer not used ({e}); using torch.save",
                      flush=True)
                self.fast_ok = False
        t0 = time.monotonic()
        self.copy_planned(plan)
        copy = time.monotonic() - t0
        return self.serialize(obj, slot), copy

    def serialize_check(self):
        self.fast_ok = fast_zip.selfcheck(min(4, self.save_threads))
        if not self.fast_ok:
            print(f"[universal checkpoint] pid {os.getpid()}: fast zip writer self-check failed; using torch.save",
                  flush=True)

    def submit_write(self, slot, nbytes, path):
        """Create ``path`` and start the asynchronous write of the first ``nbytes`` of output buffer ``slot``."""
        body = nbytes // self.unit * self.unit
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.ftruncate(fd,
                         nbytes)  # size it first: writes that extend a file are slower on XFS (12 vs 15 GB/s measured)
            if nbytes > body:
                os.pwrite(fd, self.bnp[slot][body:nbytes].tobytes(), body)
        finally:
            os.close(fd)
        if body:
            self.write[slot].async_pwrite(self.bbuf[slot].narrow(0, 0, body), path, 0)
            self.pending[slot] = True

    def save(self, obj, path):
        """``torch.save(obj, path)`` through the page-locked output buffer; the write completes in the background."""
        slot, self.slot = self.slot, self.slot ^ 1
        t0 = time.monotonic()
        if self.pending[slot]:
            self.pending[slot] = False
            self.write[slot].wait()
        self.stat["write_wait"] += time.monotonic() - t0
        self.submit_write(slot, self.serialize(obj, slot), path)

    def flush(self):
        """Wait for every write in flight."""
        error = None
        for slot in range(2):
            if self.pending[slot]:
                self.pending[slot] = False
                try:
                    self.write[slot].wait()
                except Exception as e:  # keep draining the other slot, then report
                    error = error or e
        if error:
            raise error


_zero12 = None


def zero12(par=None):
    global _zero12
    if _zero12 is None:
        _zero12 = Zero12(par if par is not None else default_par(16))
    return _zero12


def flush_zero12():
    if _zero12 is not None:
        _zero12.flush()


# ---------------------------------------------------------------------------------------------------------------------
# torch.save and reads of mapped checkpoints through FastFileWriter and FastFileReader
# ---------------------------------------------------------------------------------------------------------------------


class _Io:
    """Per-process DeepNVMe write handle, page-locked write window buffers and reader."""

    def __init__(self):
        par = _settings["intra_op_parallelism"] or SAVE_PAR
        unit = BLOCK * par
        window = max(unit, SAVE_WINDOW // unit * unit)
        self.threads = SAVE_THREADS
        self.handle = _handle(par)
        self.buffer = _pinned(self.handle, 2 * window)
        self.reader = FastFileReader(par, block_size=block_size(), queue_depth=queue_depth())


_io, _io_pid = None, None


def _io_for_process():
    global _io, _io_pid
    if _io is None or _io_pid != os.getpid():  # a forked child makes its own
        _io, _io_pid = _Io(), os.getpid()
    return _io


def save(obj, path, src_path=None):
    """``torch.save(obj, path)`` through ``FastFileWriter.save`` when enabled, complete when it returns. With
    ``src_path``, tensors that are views of that memory-mapped file are read from it with O_DIRECT."""
    if not enabled():
        torch.save(obj, path)
        return
    io = _io_for_process()
    try:
        writer = FastFileWriter(path,
                                FastFileWriterConfig(dnvme_handle=io.handle, pinned_tensor=io.buffer),
                                num_threads=io.threads)
    except OSError as e:  # e.g. a file system without O_DIRECT
        print(f"[universal checkpoint] pid {os.getpid()}: O_DIRECT open of {path} failed ({e}); using torch.save",
              flush=True)
        torch.save(obj, path)
        return
    try:
        writer.save(obj, source=io.reader.mapped_source(src_path) if src_path else None)
    finally:
        writer.close()


def read_tensors(tensors, src_path):
    """See ``FastFileReader.read_tensors``."""
    return _io_for_process().reader.read_tensors(tensors, src_path)


def read_fragments(paths):
    """float32 tensors of raw fragment or pointer files (see ``direct_io``), as views of a page-locked buffer that the
    next read reuses; None if any path is some other kind of file."""
    jobs, numels = [], []
    for i, path in enumerate(paths):
        info = direct_io.read_info(path)
        if info is None:
            return None
        if "shard" in info:
            jobs.append((i, info["shard"], info["offset"], info["numel"] * 4))
        else:
            jobs.append((i, path, BLOCK, info["numel"] * 4))
        numels.append(info["numel"])
    reader = _io_for_process().reader
    place = reader.read_jobs(jobs)
    return [torch.from_numpy(reader.xnp[place[i]:place[i] + 4 * n]).view(torch.float32) for i, n in enumerate(numels)]
