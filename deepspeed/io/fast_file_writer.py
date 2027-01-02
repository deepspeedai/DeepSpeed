# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import os
import torch
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from deepspeed.accelerator import get_accelerator
from deepspeed.utils import logger
from .constants import *
from .base_file_writer import BaseFileWriter
from .single_io_buffer import Single_IO_Buffer
from .double_io_buffer import Double_IO_Buffer

from .utils import tensor_to_bytes, bytes_to_tensor
from .zip_plan import PIECE_BYTES, Plan, plan_selfcheck

_selfcheck = None


def _zip_plan_works():
    global _selfcheck
    if _selfcheck is None:
        _selfcheck = plan_selfcheck()
    return _selfcheck


DIRECT_BLOCK_BYTES = 512  # the unit of the handle's alignment
MAX_BLOCK_BYTES = 64 << 10  # a larger preferred I/O size (a striped or network filesystem) is not worth the alignment


def _round_up(n, unit):
    return -(-n // unit) * unit


def _default_num_threads():
    return min(8, os.cpu_count() or 1)


PAGE_BYTES = 4096  # what the address of an O_DIRECT buffer must be a multiple of, on any filesystem


def _new_owned_buffer(handle, nbytes):
    """A buffer of ``nbytes`` bytes, 4 KiB-aligned, for the windows of a writer that makes its own, and the function that
    frees it (``None`` when garbage collection does).

    It is pinned by the accelerator (torch or DeepSpeed native pinning), so that copies from a device into it are DMA
    transfers. DeepNVMe page-locks it instead (``MemoryError`` if it cannot: ``ulimit -l``, memory) when the accelerator
    does not pin host memory (the CPU accelerator with torch pinning), or fails to (a warning is logged), for example
    because the device runtime is not usable in this process."""
    accelerator = get_accelerator()
    try:
        # A tiny allocation tells whether the accelerator pins at all, so that nothing is allocated and thrown away.
        if accelerator.is_pinned(accelerator.pin_empty(1, dtype=torch.uint8)):
            # One more page, so that the buffer can start on a page boundary whatever the allocator returns.
            pinned = accelerator.pin_empty(nbytes + PAGE_BYTES, dtype=torch.uint8)
            return pinned.narrow(0, -pinned.data_ptr() % PAGE_BYTES, nbytes), None
    except RuntimeError as e:
        logger.warning(
            f"the accelerator could not pin {nbytes} bytes of host memory ({e}); locking them with DeepNVMe")
    try:
        buffer = handle.new_cpu_locked_tensor(nbytes, torch.empty(0, dtype=torch.uint8))
    except RuntimeError as e:
        raise MemoryError(f"cannot lock {nbytes} bytes of memory: {e}") from e
    return buffer, handle.free_cpu_locked_tensor


def _piece_bytes(window, num_threads):
    """Pieces small enough that the threads share a window out, whatever the buffer size."""
    return max(1 << 20, min(PIECE_BYTES, window // max(1, num_threads)))


FASTIO_STAT_KEYS = [
    AIO_WRITE_SEC_KEY,
    AIO_WRITE_BYTES_KEY,
    AIO_SPEED_KEY,
    SLOW_WRITE_BYTES_KEY,
    SLOW_WRITE_SEC_KEY,
    AIO_FILL_BUFFER_COUNT_KEY,
    AIO_FILL_BUFFER_SEC_KEY,
    AIO_FILL_BUFFER_SPEED_KEY,
    SAVE_STORAGE_KEY,
    SAVE_STORAGE_BYTES_KEY,
]


@dataclass
class FastFileWriterConfig:
    dnvme_handle: object
    pinned_tensor: torch.Tensor
    double_buffer: bool = True
    num_parallel_writers: int = 1
    writer_rank: int = 0
    global_rank: int = 0


class FastFileWriter(BaseFileWriter):

    def __init__(self, file_path, config, num_threads=None):
        super(FastFileWriter, self).__init__(file_path)
        # The writer owns the whole file: an earlier, longer file must not leave a tail after the new bytes.
        self._aio_fd = os.open(self._file_path, flags=os.O_DIRECT | os.O_CREAT | os.O_TRUNC | os.O_WRONLY)
        try:
            self._dnvme_handle = config.dnvme_handle
            self._file_offset = 0
            io_buffer_type = Double_IO_Buffer if config.double_buffer else Single_IO_Buffer
            self._io_buffer = io_buffer_type(config.pinned_tensor, self._dnvme_handle)
            self._pinned_tensor = config.pinned_tensor
            self._windows = 2 if config.double_buffer else 1
            # The handle aligns to 512 bytes per thread, the logical block of an O_DIRECT write; a filesystem's blocks
            # are bigger (4 KiB), and ``save`` aligns the shares of its writes to them.
            block = min(max(os.fstat(self._aio_fd).st_blksize, DIRECT_BLOCK_BYTES), MAX_BLOCK_BYTES)
            self._block_multiple = block // DIRECT_BLOCK_BYTES
            self._num_threads = num_threads if num_threads is not None else _default_num_threads()
            self._num_parallel_writers = config.num_parallel_writers
            self._writer_rank = config.writer_rank
            self._global_rank = config.global_rank

            for k in FASTIO_STAT_KEYS:
                self._stats[k] = 0
        except BaseException:
            self._construction_failed = True  # a writer that cannot be made must not leak its file
            os.close(self._aio_fd)
            raise

    def write(self, buffer):
        assert self._file_offset % self._dnvme_handle.get_alignment() == 0
        buffer_num_bytes = len(buffer)
        num_written_bytes = self._write_from_tensor(bytes_to_tensor(buffer))
        assert buffer_num_bytes == num_written_bytes
        return buffer_num_bytes

    def save(self, obj, use_zipfile=True, source=None):
        """Write ``torch.save(obj, stream)``'s bytes as this writer's whole file.

        On the fast path the file is completely written (not yet synced; ``close`` does that) when this returns. When
        it falls back to the stream path (``use_zipfile=False``, a GDS device buffer, a torch without ``skip_data``, or
        an object the plan cannot lay out), the file is complete only after ``close``, as with
        ``torch.save(obj, writer)``.

        ``source`` supplies the bytes of tensor records from somewhere other than memory (see
        ``FastFileReader.mapped_source``): ``bind(plan)`` is called once, then ``request(pieces)`` for a window one window
        ahead and ``collect(token)`` for the window being filled, which returns one array (or None, meaning take that
        piece from memory) per piece; after an error, ``collect`` is also called for a window already requested. It is
        ignored on the stream path."""
        if self._stats[WRITE_BYTES_KEY] != 0:
            raise RuntimeError(
                f'FastFileWriter.save needs an empty file; {self._stats[WRITE_BYTES_KEY]} bytes already written')
        if not use_zipfile or self._pinned_tensor.device.type != 'cpu':
            return super(FastFileWriter, self).save(obj, use_zipfile)
        plan = None
        if _zip_plan_works():
            try:
                plan = Plan(obj, piece=self._piece_bytes())
            except ValueError as e:
                logger.warning(f'[FastFileWriter] {self._file_path} is saved through the stream path, without the '
                               f'zip fast path: {e}')
        else:
            logger.warning(f'[FastFileWriter] the zip self-check failed for torch {torch.__version__}; saving through '
                           'the stream path, without the zip fast path')
        if plan is None:
            return super(FastFileWriter, self).save(obj, use_zipfile)
        self._save_plan(plan, source)

    def _window_bytes(self):
        """``(alignment, window)``: with ``double_buffer`` the pinned buffer is two windows, one filled while the other
        is written; without it the whole buffer is one window, filled and then written.

        DeepNVMe splits a write into one equal share per thread, and a share that does not start on a filesystem block
        is a read-modify-write that XFS serializes (5 GiB/s against 30). The handle's own alignment only makes the
        shares multiples of 512 bytes, so windows are multiples of one block per thread."""
        align = self._dnvme_handle.get_alignment()
        per_window = self._pinned_tensor.numel() // self._windows
        if per_window >= align * self._block_multiple:
            align *= self._block_multiple
        return align, per_window // align * align

    def _piece_bytes(self):
        _, window = self._window_bytes()
        return _piece_bytes(window, self._num_threads)

    def _save_plan(self, plan, source=None):
        st = time.time()
        align, cap = self._window_bytes()
        if cap == 0:
            raise ValueError(
                f'pinned buffer of {self._pinned_tensor.numel()} bytes is too small for alignment {align}')
        window = min(cap, _round_up(plan.n, align))
        bufs = [self._pinned_tensor.narrow(0, i * cap, cap) for i in range(self._windows)]
        arrays = [b.numpy() for b in bufs]
        windows = [(lo, min(plan.n, lo + window)) for lo in range(0, plan.n, window)]
        memory = {}
        pending = False
        token = None
        pool = ThreadPoolExecutor(self._num_threads) if self._num_threads > 1 else None
        tail_fd = os.open(self._file_path, os.O_WRONLY)  # the O_DIRECT fd cannot write an unaligned tail
        try:
            os.ftruncate(self._aio_fd, plan.n)  # drops what an earlier, longer file left and sizes the file up front
            if source is not None:
                source.bind(plan)
                token = source.request(plan.pieces(*windows[0])) if windows else None
            for i, (lo, hi) in enumerate(windows):
                slot = i % self._windows
                if pending and self._windows == 1:  # the one window is still being written, and is filled next
                    t = time.time()
                    pending = False
                    self._wait_for_write()
                    self._incr_stats(AIO_WRITE_SEC_KEY, time.time() - t)
                pieces = plan.pieces(lo, hi)
                fetched = [None] * len(pieces)
                if source is not None:
                    following = source.request(plan.pieces(*windows[i + 1])) if i + 1 < len(windows) else None
                    try:
                        fetched = source.collect(token)
                    finally:
                        token = following
                sources = []
                for (r, a, b), data in zip(pieces, fetched):
                    if data is None:
                        mem = memory.get(id(r))
                        if mem is None:
                            mem = memory[id(r)] = r.memory()
                        data = mem[a:b]
                    sources.append(data)
                t = time.time()
                plan.fill(lo, hi, arrays[slot][:hi - lo], sources, pool)  # overlaps the write of the previous window
                self._incr_stats(AIO_FILL_BUFFER_SEC_KEY, time.time() - t)
                self._incr_stats(AIO_FILL_BUFFER_COUNT_KEY)
                t = time.time()
                if pending:
                    pending = False
                    self._wait_for_write()
                # Only the last window is short. Its direct write is rounded down to the same unit as the full
                # windows (a filesystem block per thread), or its shares would start off a block and be
                # serialized too; the buffered tail is then less than one unit.
                body = (hi - lo) // align * align
                if hi - lo > body:
                    t1 = time.time()
                    self._pwrite_all(tail_fd, arrays[slot][body:hi - lo].tobytes(), lo + body)
                    self._incr_stats(SLOW_WRITE_SEC_KEY, time.time() - t1)
                    self._incr_stats(SLOW_WRITE_BYTES_KEY, hi - lo - body)
                if body:
                    status = self._dnvme_handle.async_pwrite(bufs[slot].narrow(0, 0, body), self._aio_fd, lo)
                    if status != 0:
                        raise RuntimeError(f'DeepNVMe could not submit a write to {self._file_path}: status {status}')
                    pending = True
                    self._incr_stats(AIO_WRITE_BYTES_KEY, body)
                self._incr_stats(AIO_WRITE_SEC_KEY, time.time() - t)
            if pending:
                t = time.time()
                pending = False
                self._wait_for_write()
                self._incr_stats(AIO_WRITE_SEC_KEY, time.time() - t)
        finally:
            # ``wait`` drains every write before it raises, and a ``wait`` with none in flight aborts the process, so
            # ``pending`` is cleared before each wait above.
            if pending:
                try:
                    self._wait_for_write()
                except Exception:  # noqa: BLE001 - the error that got us here matters more
                    pass
            if token is not None:  # the reads of a window that will not be filled are still in flight
                try:
                    source.collect(token)
                except Exception:  # noqa: BLE001 - the error that got us here matters more
                    pass
            os.close(tail_fd)
            if pool is not None:
                pool.shutdown()
        self._file_offset = plan.n
        sizes = [r.size for r in plan.records]
        self._incr_stats(SAVE_STORAGE_KEY, len(sizes))
        self._incr_stats(SAVE_STORAGE_BYTES_KEY, sum(sizes))
        self._update_write_stats(plan.n, time.time() - st)

    def _pwrite_all(self, fd, data, offset):
        """``os.pwrite`` may write less than asked (full device, quota) without raising."""
        view = memoryview(data)
        while len(view) > 0:
            written = os.pwrite(fd, view, offset)
            view = view[written:]
            offset += written

    def _wait_for_write(self):
        if self._dnvme_handle.wait() != 1:
            raise RuntimeError(f'DeepNVMe write to {self._file_path} did not complete')

    def close(self):
        self._fini()
        self._incr_stats(CLOSE_COUNT_KEY)

    def fileno(self):
        self._incr_stats(FILENO_COUNT_KEY)
        return INVALID_FD  # self._aio_fd

    def flush(self):
        self._incr_stats(FLUSH_COUNT_KEY)

    def __del__(self):
        if getattr(self, '_construction_failed', False):
            return  # the constructor closed the file, and there is nothing to drain
        self._fini()
        assert self._aio_fd == INVALID_FD
        assert self._io_buffer.get_offset() == 0, \
            f'__del__ assert: pinned_offset {self._io_buffer.get_offset()} != 0'
        assert self._file_offset == self._stats[WRITE_BYTES_KEY], \
            f'__del__ assert: file_offset != write_bytes - {self._file_offset} != {self._stats[WRITE_BYTES_KEY]}'

    def _fini(self):
        if not self._io_buffer_is_empty():
            self._force_drain()
        self._io_buffer.reset()
        fd = self._aio_fd
        self._aio_fd = INVALID_FD
        if fd != INVALID_FD:
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

    def _fill_io_buffer(self, src_tensor, src_offset):
        st = time.time()
        copy_bytes = self._io_buffer.fill(src_tensor, src_offset)
        self._incr_stats(AIO_FILL_BUFFER_SEC_KEY, time.time() - st)
        self._incr_stats(AIO_FILL_BUFFER_COUNT_KEY)
        return copy_bytes

    def _drain_io_buffer(self, num_bytes):
        st = time.time()
        self._io_buffer.drain(num_bytes, self._aio_fd, self._file_offset)
        self._incr_stats(AIO_WRITE_SEC_KEY, time.time() - st)
        self._incr_stats(AIO_WRITE_BYTES_KEY, num_bytes)
        self._file_offset += num_bytes

    def _io_buffer_is_full(self):
        return self._io_buffer.is_full()

    def _io_buffer_is_empty(self):
        return self._io_buffer.is_empty()

    def _force_drain(self):
        st = time.time()
        aligned_num_bytes = self._io_buffer.get_aligned_num_bytes()
        # Important to retrieve unaligned drain bytes and tensor before doing aligned drain because of the side effects.
        # TODO: Need to eliminate this dependency
        unaligned_num_bytes = self._io_buffer.get_unaligned_num_bytes()
        unaligned_tensor = torch.narrow(self._io_buffer.get_buffer(), 0, aligned_num_bytes, unaligned_num_bytes)

        if aligned_num_bytes > 0:
            self._drain_io_buffer(aligned_num_bytes)

        self._io_buffer.complete_ongoing_drain()
        self._incr_stats(AIO_WRITE_SEC_KEY, time.time() - st)

        if unaligned_num_bytes > 0:
            self._unaligned_drain(unaligned_tensor)
        self._incr_stats(WRITE_SEC_KEY, time.time() - st)

    def _unaligned_drain(self, unaligned_tensor):
        os.close(self._aio_fd)
        st = time.time()
        fp = open(self._file_path, 'ab')
        fp.write(tensor_to_bytes(unaligned_tensor.cpu()))
        fp.close()
        self._file_offset += unaligned_tensor.numel()
        self._incr_stats(SLOW_WRITE_SEC_KEY, time.time() - st)
        self._incr_stats(SLOW_WRITE_BYTES_KEY, unaligned_tensor.numel())
        self._aio_fd = os.open(self._file_path, flags=os.O_DIRECT | os.O_WRONLY | os.O_APPEND)

    def _dump_state(self):
        if self._stats[AIO_WRITE_SEC_KEY] > 0:
            self._stats[AIO_SPEED_KEY] = (self._stats[AIO_WRITE_BYTES_KEY] / self._stats[AIO_WRITE_SEC_KEY] /
                                          (1024**3))
        if self._stats[AIO_FILL_BUFFER_SEC_KEY] > 0:
            self._stats[AIO_FILL_BUFFER_SPEED_KEY] = (self._stats[AIO_WRITE_BYTES_KEY] /
                                                      self._stats[AIO_FILL_BUFFER_SEC_KEY] / (1024**3))
        super()._dump_state()

    def _update_write_stats(self, num_bytes, secs_latency):
        self._incr_stats(WRITE_COUNT_KEY)
        self._incr_stats(WRITE_BYTES_KEY, num_bytes)
        self._incr_stats(WRITE_SEC_KEY, secs_latency)

    def _write_from_tensor(self, buffer_tensor):
        st = time.time()
        buffer_offset = 0
        while (buffer_offset < buffer_tensor.numel()):
            num_copied_bytes = self._fill_io_buffer(buffer_tensor, buffer_offset)
            if self._io_buffer_is_full():
                self._drain_io_buffer(self._io_buffer.get_offset())
            buffer_offset += num_copied_bytes

        self._update_write_stats(buffer_offset, time.time() - st)

        return buffer_offset
