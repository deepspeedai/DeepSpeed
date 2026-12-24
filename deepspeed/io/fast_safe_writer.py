# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""A drop-in for ``safetensors.torch.save_file`` that writes the file with DeepNVMe."""

import os
import weakref

from deepspeed.ops.op_builder import AsyncIOBuilder

from .fast_file_writer import FastFileWriter, FastFileWriterConfig, _default_num_threads, _new_owned_buffer, _piece_bytes
from .safetensors_format import Plan, check_little_endian

WINDOW_BYTES = 512 << 20


class FastSafeWriter:
    """``safetensors.torch.save_file`` with the file written by DeepNVMe.

    ``FastSafeWriter(...).save(tensors, path, metadata)`` writes the file that ``save_file(tensors, path, metadata)``
    writes (with more than one metadata entry, ``save_file`` writes them in an order that changes from call to call;
    ``save`` writes them in the order of the dict). This is the safetensors face of ``FastFileWriter``, as
    ``FastTorchWriter`` is the torch one: each ``save`` writes its file with a new ``FastFileWriter``, which owns only the
    file, and threads copy the tensors into the page-locked buffer, one window while the previous one is written.
    ``FastSafeWriter`` exposes only ``save`` and ``close`` (it is also a context manager, which closes it), and one
    object saves any number of files, one at a time. It does not need the ``safetensors`` package.

    Args:
        config: A ``FastFileWriterConfig`` to write with: the DeepNVMe handle (``dnvme_handle``), the page-locked
            buffer (``pinned_tensor``, a multiple of two windows of ``dnvme_handle.get_alignment()`` bytes with
            ``double_buffer``) and ``double_buffer``. They stay the caller's: ``close`` frees nothing, and the buffer
            must outlive the saves. It can be shared with other writers, but not at the same time. Tensors on an
            accelerator are copied into the buffer at full speed only if the accelerator pinned it. Without it, this
            object makes a handle and a buffer from ``**kwargs``, and ``close`` (or garbage collection) frees the
            buffer. Keyword-only, and an error together with ``**kwargs``.
        num_threads: The threads that copy tensors into the buffer. Default: ``min(8, os.cpu_count() or 1)``.
            Keyword-only.
        **kwargs: The handle and buffer to make without ``config``:

            - ``par`` (int, default 4): intra-op parallelism of the DeepNVMe handle. Writes are aligned to
              ``512 * par`` bytes.
            - ``block_size`` (int, default 1 MiB): the size of each I/O request.
            - ``queue_depth`` (int, default 128): the requests in flight.
            - ``window_bytes`` (int, default 512 MiB): the page-locked memory that the file is written through. It is
              allocated by the first ``save`` (pinned by the accelerator, so that its tensors are copied into it at
              full speed, when the accelerator pins host memory; locked by DeepNVMe otherwise) and rounded down to
              whole windows of a multiple of ``512 * par`` bytes. It must hold two such windows (one with
              ``double_buffer=False``), or the constructor raises ``ValueError``.
            - ``double_buffer`` (bool, default True): split ``window_bytes`` into two windows, so that the next one is
              filled while the previous one is written. With False, fills and writes take turns.

    Raises:
        TypeError: ``config`` is given together with ``kwargs``, or a keyword is not one of ``kwargs``.
        ValueError: ``window_bytes`` is too small for ``par``."""

    def __init__(self, *, config=None, num_threads=None, **kwargs):
        if config is not None and kwargs:
            raise TypeError("FastSafeWriter takes either a config or the arguments of its handle and buffer, not both")
        self._num_threads = num_threads if num_threads is not None else _default_num_threads()
        self._shared = config
        self._handle = self._window = None
        self._buffer = self._free_buffer = None
        if config is None:
            self._make_handle(**kwargs)

    def _make_handle(self, par=4, block_size=1 << 20, queue_depth=128, window_bytes=WINDOW_BYTES, double_buffer=True):
        self._handle = AsyncIOBuilder().load(verbose=False).aio_handle(block_size=block_size,
                                                                       queue_depth=queue_depth,
                                                                       single_submit=False,
                                                                       overlap_events=False,
                                                                       intra_op_parallelism=par)
        self._double_buffer = double_buffer
        windows = 2 if double_buffer else 1
        align = self._handle.get_alignment()
        self._window = window_bytes // windows // align * align
        if self._window == 0:
            raise ValueError(
                f"window_bytes={window_bytes} cannot hold {windows} window(s) of {align} bytes (par={par})")

    def _config(self):
        if self._shared is not None:
            return self._shared
        if self._buffer is None:
            self._buffer, free = _new_owned_buffer(self._handle, self._window * (2 if self._double_buffer else 1))
            if free is not None:  # the handle's pinned-memory manager, not the tensor, owns the locked pages
                self._free_buffer = weakref.finalize(self, free, self._buffer)
        return FastFileWriterConfig(dnvme_handle=self._handle,
                                    pinned_tensor=self._buffer,
                                    double_buffer=self._double_buffer)

    def _piece(self, config):
        """The size of the parts of tensors that the threads copy, after checking the buffer of ``config``."""
        if config.pinned_tensor.device.type != "cpu":
            raise ValueError(f"FastSafeWriter.save needs a page-locked buffer in host memory, not on "
                             f"{config.pinned_tensor.device}")
        windows = 2 if config.double_buffer else 1
        align = config.dnvme_handle.get_alignment()
        numel = config.pinned_tensor.numel()
        window = numel // windows // align * align
        if window == 0:
            raise ValueError(f"the page-locked buffer of {numel} bytes cannot hold {windows} window(s) of {align} "
                             "bytes")
        if numel % (windows * align) != 0:  # FastFileWriter asserts this after it has truncated the file
            raise ValueError(f"the page-locked buffer of {numel} bytes must be a multiple of {windows * align} bytes "
                             f"({windows} window(s) of the handle's alignment of {align} bytes)")
        return _piece_bytes(window, self._num_threads)

    def save(self, tensors, path, metadata=None):
        """``safetensors.torch.save_file(tensors, path, metadata)`` with the file written by DeepNVMe.

        Args:
            tensors: A ``dict`` of names (``str``) to dense, contiguous tensors, on the host or an accelerator, of the
                dtypes that safetensors stores (all but ``F6_E2M3`` and ``F6_E3M2``, which torch does not have).
            path: The file to write (a ``str`` or ``os.PathLike``; not a file object), on a file system that supports
                O_DIRECT, on Linux. It is created, or truncated if it exists, once ``tensors`` are known to be
                writable.
            metadata: ``None`` or a ``dict`` of strings to strings, written in the header as ``__metadata__``.

        Raises:
            TypeError: ``path`` is not a ``str`` or ``os.PathLike``, a name is not a ``str``, or ``metadata`` is not a
                ``dict`` of strings to strings.
            ValueError: ``tensors`` is not a ``dict`` of tensors, or has sparse, non-contiguous or meta tensors, a dtype
                that safetensors cannot store, an ``F4`` tensor of no dimensions, or a tensor named ``__metadata__``;
                the header would be larger than the 100 MB that safetensors reads; or the page-locked buffer of
                ``config`` is on a device (a GDS buffer), smaller than the windows of the handle's alignment, or not a
                multiple of them (two windows, or one with ``double_buffer=False``).
            RuntimeError: tensors share memory (overlapping views of one storage, such as tied weights: keep one name
                of each, as ``safetensors.torch.save_model`` does), or a DeepNVMe write could not be submitted or did
                not complete.
            NotImplementedError: this machine is not little-endian.
            MemoryError: the buffer made from ``kwargs`` cannot be locked (``ulimit -l``, memory).
            OSError: the file cannot be created, written or synced, or its file system does not support O_DIRECT.

            There is no fallback to ``safetensors``. The exceptions that ``save_file`` raises for the same inputs are
            of the same types, but for a dtype that it cannot store (it raises ``KeyError``) and meta tensors
            (``NotImplementedError``). These errors are raised before ``path`` is touched, except for errors in
            opening, writing or syncing the file, after which the file is partly written, and closed.

        The file is written, synced and closed when this returns."""
        if not isinstance(path, (str, os.PathLike)):
            raise TypeError(f"FastSafeWriter.save needs a file name, not {type(path).__name__}")
        path = os.fsdecode(path)
        check_little_endian()
        plan = Plan(tensors, metadata)  # checks the tensors before the buffer is allocated
        config = self._config()
        plan.piece = self._piece(config)
        writer = FastFileWriter(file_path=path, config=config, num_threads=self._num_threads)
        try:
            writer._save_plan(plan)
        except BaseException:
            try:
                writer.close()
            except Exception:  # the error of save is the one to raise
                pass
            raise
        writer.close()

    def close(self):
        """Frees the page-locked buffer of a writer made from ``kwargs`` (a later ``save`` allocates it again); a
        shared ``config`` is left as it is."""
        if self._buffer is not None:
            self._buffer = None
            if self._free_buffer is not None:
                self._free_buffer()
                self._free_buffer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
