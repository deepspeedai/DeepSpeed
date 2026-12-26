# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""DeepNVMe (``aio_handle``) I/O for the universal checkpoint converter.

* Pointer files (``write_pointers``): the extraction stage leaves the fp32 and Adam fragments in the ZeRO optimizer
  shard and records where each one is, so it never copies them; the later stages read them from the shard with
  ``async_pread`` into page-locked buffers (``read_fragments``, ``Zero12``).
* ``Zero12``: reads the fragments of one expert state into one page-locked buffer with parallel ``async_pread``,
  serializes the stacked tensor with ``torch.save`` into a second page-locked buffer, and writes it with ``async_pwrite``
  while the caller goes on to the next state.
* ``save``: ``torch.save`` through ``FastFileWriter.save``, reading the tensors of a memory-mapped source file with
  ``FastFileReader``.

A conversion uses this module only if ``enable_if_usable`` finds that DeepNVMe works for its checkpoint and output
folders; otherwise every stage uses ``torch.save`` and ``torch.load``.
"""

import json
import os
import sys
import time

import numpy as np
import torch

from deepspeed.io import FastFileReader, FastFileWriter, FastFileWriterConfig

from . import fast_zip

BLOCK = 4096
POINTER_MAGIC = b"DSRAWPTR1\n"
SAVE_THREADS = 8  # threads that copy and checksum tensors into a write buffer
SAVE_PAR = 4  # intra_op_parallelism of the handle that writes universal files
SAVE_WINDOW = 256 << 20  # bytes per write window of that handle
_available = None
_par_override = None
BLOCK_SIZE = 1 << 20  # default block_size of the handles
QUEUE_DEPTH = 128  # default queue_depth of the handles
# Set by the caller; None: the default. ``enabled``: the conversion uses DeepNVMe (see ``enable_if_usable``).
_settings = dict(block_size=None, queue_depth=None, intra_op_parallelism=None, enabled=False)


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
    return _settings["enabled"]


def configure(block_size=None, queue_depth=None, intra_op_parallelism=None, enabled=False):
    """Handle settings for this process; ``None`` keeps the tuned default. They depend on the machine the converter runs
    on, so the caller chooses them (``ds_to_universal --aio_block_size`` and so on). ``intra_op_parallelism`` is per
    handle and replaces the worker-count heuristic of ``default_par``. ``enabled`` is the decision of
    ``enable_if_usable``, which a worker process receives through ``settings``."""
    options = dict(block_size=block_size, queue_depth=queue_depth, intra_op_parallelism=intra_op_parallelism)
    for name, value in options.items():
        if value is not None and value < 1:
            raise ValueError(f"aio {name} must be positive, got {value}")
    if block_size is not None and block_size % BLOCK != 0:
        raise ValueError(f"aio block_size must be a multiple of {BLOCK} bytes, got {block_size}")
    # Release the previous conversion's locked buffers before probing the new settings.
    if any(_settings[name] != value for name, value in options.items()):
        _reset_handles()
    _settings.update(options, enabled=enabled)


def settings():
    """The arguments of ``configure``, for a worker process that does not inherit them."""
    return dict(_settings)


def enable_if_usable(src_file, out_dir):
    """Decide whether this conversion uses DeepNVMe, before anything is written that only DeepNVMe reads (pointer
    files): it does if a DeepNVMe read of ``src_file``, a file of the checkpoint, and a write in ``out_dir`` work.
    Otherwise (no async_io op, no page-locked memory, a file system without O_DIRECT, not Linux) every stage uses
    ``torch.save`` and ``torch.load``. Returns the decision."""
    _settings["enabled"] = False
    reason = _unusable_reason(src_file, out_dir)
    if reason is not None:
        print(f"[universal checkpoint] DeepNVMe not used ({reason}); using torch.save and torch.load", flush=True)
        return False
    _settings["enabled"] = True
    return True


def _unusable_reason(src_file, out_dir):
    """Why DeepNVMe cannot read ``src_file`` or write a file in ``out_dir``, or None if it can."""
    if not sys.platform.startswith("linux"):  # O_DIRECT and /proc/self/maps
        return f"not supported on {sys.platform}"
    if not available():
        return "the async_io op cannot be built or loaded"
    if os.path.getsize(src_file) < BLOCK:
        return f"{src_file} is smaller than one block"
    probe_path = os.path.join(out_dir, f".deepnvme_probe.{os.getpid()}")
    handle = buf = None
    try:
        handle = _handle(1)
        buf = _pinned(handle, BLOCK)
        if handle.async_pread(buf, src_file, 0) != 0 or handle.wait() != 1:
            return f"DeepNVMe cannot read {src_file}"
        with open(src_file, "rb") as f:
            if f.read(BLOCK) != buf.numpy().tobytes():
                return f"DeepNVMe read wrong bytes from {src_file}"
        if handle.async_pwrite(buf, probe_path, 0) != 0 or handle.wait() != 1:
            return f"DeepNVMe cannot write in {out_dir}"
        with open(probe_path, "rb") as f:
            if f.read() != buf.numpy().tobytes():
                return f"DeepNVMe wrote wrong bytes in {out_dir}"
        # The write buffers that every process of the conversion locks; a lower ``ulimit -l`` takes the torch path
        # here, before any pointer file exists. Larger buffers sized to the checkpoint fall back where they are made.
        _io_for_process()
    except Exception as e:  # e.g. wait() raises the error of a failed transfer
        return f"{type(e).__name__}: {e}"
    finally:
        if buf is not None:
            handle.free_cpu_locked_tensor(buf)
        if os.path.exists(probe_path):
            os.remove(probe_path)
    return None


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
    """``items``: ``[(file_offset, nbytes, out_path)]``, float32 fragments at ``file_offset`` in ``shard``. Writes a
    pointer file at each ``out_path`` where a ``torch.save`` file of the fragment would otherwise be."""
    print(
        f"[universal checkpoint] DeepNVMe extract (fused): {len(items)} fragment pointers into "
        f"{os.path.basename(shard)}, {sum(i[1] for i in items) / 1e9:.1f} GB left in place (pid {os.getpid()})",
        flush=True)
    shard = os.path.realpath(shard)
    for off, nbytes, path in items:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(POINTER_MAGIC + json.dumps({"numel": nbytes // 4, "shard": shard, "offset": off}).encode())


def read_pointer(path):
    """``{"numel", "shard", "offset"}`` of a pointer file, or None if ``path`` is some other (``torch.save``) file."""
    with open(path, "rb") as f:
        if f.read(len(POINTER_MAGIC)) != POINTER_MAGIC:
            return None
        return json.loads(f.read())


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
    """A page-locked buffer of ``nbytes``; ``Unsupported`` if it cannot be locked (``ulimit -l``, memory)."""
    try:
        return handle.new_cpu_locked_tensor(nbytes, torch.empty(0, dtype=torch.uint8))
    except RuntimeError as e:
        raise Unsupported(f"cannot lock {nbytes} bytes of memory: {e}") from e


def _submitted(status, what):
    """``status`` of ``async_pread`` or ``async_pwrite``: nonzero when nothing was queued, e.g. when the file could not
    be opened."""
    if status != 0:
        raise RuntimeError(f"DeepNVMe could not submit {what}: status {status}")


def _completed(count, expected, what):
    """``count``: what ``wait()`` returned, the number of transfers that completed."""
    if count != expected:
        raise RuntimeError(f"DeepNVMe completed {count} of {expected} {what}")


def _drain(handle):
    """Wait for what ``handle`` still has in flight after an error, which the caller reports instead."""
    try:
        handle.wait()
    except Exception:
        pass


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
# Stage 2.6: expert fragments in the shards -> one stacked, serialized tensor file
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
        self.xbuf, self.xnp, self.xcap = None, None, 0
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
        sizes, submitted = {}, 0
        try:
            for shard, a, shift, dest, nbytes, p, span in plan:
                if shard not in sizes:
                    sizes[shard] = os.path.getsize(shard)
                size = sizes[shard]
                if a + span > size:  # DeepNVMe rejects reads past the end of the file; read the rest with buffered I/O
                    n_al = (size - a) // unit * unit
                    if n_al:
                        _submitted(self.read.async_pread(self.xbuf.narrow(0, p, n_al), shard, a), f"a read of {shard}")
                        submitted += 1
                    fd = os.open(shard, os.O_RDONLY)
                    try:
                        rest = os.pread(fd, size - a - n_al, a + n_al)
                    finally:
                        os.close(fd)
                    if n_al + len(rest) < shift + nbytes:
                        raise RuntimeError(f"{shard} ends before byte {a + shift + nbytes}")
                    self.xnp[p + n_al:p + n_al + len(rest)] = np.frombuffer(rest, np.uint8)
                else:
                    _submitted(self.read.async_pread(self.xbuf.narrow(0, p, span), shard, a), f"a read of {shard}")
                    submitted += 1
        except BaseException:
            if submitted:  # the reads already queued write into the staging buffer: let them finish before it is reused
                _drain(self.read)
            raise
        if submitted:
            _completed(self.read.wait(), submitted, "reads")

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

    def _free_buffers(self):
        self.flush()
        for t in [self.rbuf] + (self.bbuf or []):
            if t is not None:
                self.read.free_cpu_locked_tensor(t)
        self.rbuf = self.bbuf = self.rnp = self.bnp = None
        self.capacity = 0

    def close(self):
        self._free_buffers()
        if self.xbuf is not None:
            self.read.free_cpu_locked_tensor(self.xbuf)
            self.xbuf, self.xnp, self.xcap = None, None, 0

    def ensure(self, nbytes):
        """Buffers for one stacked tensor of ``nbytes`` (grown, never shrunk). Growing them waits for the writes in
        flight and discards what the output buffers hold. ``Unsupported`` if they cannot be locked."""
        if nbytes <= self.capacity:
            return
        self._free_buffers()
        t0 = time.monotonic()
        bufs = []
        try:
            for n in (nbytes + self.unit, nbytes + (64 << 20), nbytes + (64 << 20)):
                bufs.append(_pinned(self.read, n))
        except Unsupported:
            for t in bufs:
                self.read.free_cpu_locked_tensor(t)
            raise
        self.rbuf, self.bbuf = bufs[0], bufs[1:]
        self.rnp, self.bnp = self.rbuf.numpy(), [t.numpy() for t in self.bbuf]
        self.capacity = nbytes
        print(
            f"[universal checkpoint] DeepNVMe expert consolidation: pid {os.getpid()}, par {self.par}, "
            f"{3 * nbytes / 1e9:.0f} GB of page-locked buffers (process age {_process_age() - (time.monotonic() - t0):.1f}s "
            f"when allocation began, allocation {time.monotonic() - t0:.1f}s)",
            flush=True)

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
            if nbytes > body and os.pwrite(fd, self.bnp[slot][body:nbytes].tobytes(), body) != nbytes - body:
                raise RuntimeError(f"short write of {path}")
        finally:
            os.close(fd)
        if body:
            _submitted(self.write[slot].async_pwrite(self.bbuf[slot].narrow(0, 0, body), path, 0),
                       f"a write of {path}")
            self.pending[slot] = True

    def save(self, obj, path):
        """``torch.save(obj, path)`` through the page-locked output buffer; the write completes in the background."""
        slot, self.slot = self.slot, self.slot ^ 1
        t0 = time.monotonic()
        if self.pending[slot]:
            self.pending[slot] = False
            _completed(self.write[slot].wait(), 1, "writes")
        self.stat["write_wait"] += time.monotonic() - t0
        self.submit_write(slot, self.serialize(obj, slot), path)

    def flush(self):
        """Wait for every write in flight."""
        error = None
        for slot in range(2):
            if self.pending[slot]:
                self.pending[slot] = False
                try:
                    _completed(self.write[slot].wait(), 1, "writes")
                except Exception as e:  # keep draining the other slot, then report
                    error = error or e
        if error:
            raise error


_zero12 = None


def zero12(par=None):
    global _zero12
    if _io_pid != os.getpid():
        _reset_handles()
    par = par if par is not None else default_par(16)
    if _zero12 is not None and _zero12.par != par:
        _zero12.close()
        _zero12 = None
    if _zero12 is None:
        _zero12 = Zero12(par)
    return _zero12


def flush_zero12():
    if _zero12 is not None and _io_pid == os.getpid():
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


_io, _io_pid = None, os.getpid()
_unlocked_pid = None  # a process whose _Io could not lock its buffers, which does not try again
# What a forked child inherited: destroying a handle joins its I/O threads, which only the parent has, and hangs.
_inherited = []


def _reset_handles():
    global _io, _io_pid, _zero12, _unlocked_pid
    if _io_pid != os.getpid():
        _inherited.extend(io for io in (_io, _zero12) if io is not None)
    else:
        if _zero12 is not None:
            _zero12.close()
        if _io is not None:
            _io.reader.close()
            _io.handle.free_cpu_locked_tensor(_io.buffer)
    _io = _zero12 = _unlocked_pid = None
    _io_pid = os.getpid()


def _io_for_process():
    """This process's ``_Io``; ``Unsupported`` if it cannot lock its buffers."""
    global _io, _unlocked_pid
    if _io_pid != os.getpid():
        _reset_handles()
    if _io is None:
        if _unlocked_pid == os.getpid():
            raise Unsupported("this process cannot lock the DeepNVMe write buffers")
        try:
            _io = _Io()
        except Unsupported:
            _unlocked_pid = os.getpid()
            raise
    return _io


def save(obj, path, src_path=None):
    """``torch.save(obj, path)`` through ``FastFileWriter.save`` when enabled, complete when it returns. With
    ``src_path``, tensors that are views of that memory-mapped file are read from it with DeepNVMe."""
    if not enabled():
        torch.save(obj, path)
        return
    try:
        io = _io_for_process()
    except Unsupported:  # this process cannot lock the write buffers
        torch.save(obj, path)
        return
    writer = FastFileWriter(path,
                            FastFileWriterConfig(dnvme_handle=io.handle, pinned_tensor=io.buffer),
                            num_threads=io.threads)
    unlocked = False
    try:
        writer.save(obj, source=io.reader.mapped_source(src_path) if src_path else None)
    except MemoryError:  # the reader cannot lock a buffer for the source tensors
        unlocked = True
    finally:
        writer.close()
    if unlocked:
        torch.save(obj, path)


def read_tensors(tensors, src_path):
    """See ``FastFileReader.read_tensors``; None for every tensor when no page-locked buffer can be had for them."""
    try:
        return _io_for_process().reader.read_tensors(tensors, src_path)
    except (Unsupported, MemoryError):
        return [None] * len(tensors)


def _read_unlocked(info):
    """``read_fragments`` of one fragment with buffered I/O, into memory of its own."""
    out = np.empty(info["numel"], dtype=np.float32)
    with open(info["shard"], "rb") as f:
        f.seek(info["offset"])
        if f.readinto(memoryview(out).cast("B")) != out.nbytes:
            raise RuntimeError(f"{info['shard']} ends before byte {info['offset'] + out.nbytes}")
    return torch.from_numpy(out)


def read_fragments(pointers):
    """float32 tensors of fragments left in their shards (``read_pointer`` of their pointer files), read with DeepNVMe as
    views of a page-locked buffer that the next read reuses, or with buffered I/O when no such buffer can be had."""
    jobs = [(i, info["shard"], info["offset"], info["numel"] * 4) for i, info in enumerate(pointers)]
    try:
        reader = _io_for_process().reader
        place = reader.read_jobs(jobs)
    except (Unsupported, MemoryError):
        return [_read_unlocked(info) for info in pointers]
    return [
        torch.from_numpy(reader.xnp[place[i]:place[i] + 4 * info["numel"]]).view(torch.float32)
        for i, info in enumerate(pointers)
    ]
