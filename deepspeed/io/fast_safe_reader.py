# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""A drop-in for ``safetensors.torch.load_file`` that reads the tensor bytes with DeepNVMe."""

import os

import torch

from .fast_file_reader import FastFileReader
from .safetensors_format import check_little_endian, read_header, torch_dtype_and_shape


class FastSafeReader:
    """``safetensors.torch.load_file`` with the tensor bytes read by DeepNVMe.

    ``FastSafeReader(...).load(path, device)`` returns what ``load_file(path, device)`` returns. This is the safetensors
    face of ``FastFileReader``, as ``FastTorchReader`` is the torch one: ``FastFileReader`` does the reading and owns the
    DeepNVMe handles and the page-locked buffers; ``FastSafeReader`` exposes only ``load`` and ``close`` (it is also a
    context manager, which closes it). It does not need the ``safetensors`` package.

    Args:
        reader: A ``FastFileReader`` to read with. It can be shared with other users, such as ``FastTorchReader``, but
            not at the same time: they share its handles. ``close`` leaves it open. Without it, this object makes a
            ``FastFileReader`` from ``**kwargs`` and ``close`` closes it. Keyword-only, and an error together with
            ``**kwargs``.
        **kwargs: The arguments of ``FastFileReader``:

            - ``par`` (int, default 4): intra-op parallelism of the DeepNVMe handles. Reads are aligned to
              ``4096 * par`` bytes.
            - ``block_size`` (int, default 1 MiB): the size of each I/O request.
            - ``queue_depth`` (int, default 128): the requests in flight per handle.
            - ``window_bytes`` (int, default 512 MiB): the page-locked memory (ordinary memory with the CPU
              accelerator) that the reads of tensors not read directly (those on an accelerator, and small host ones)
              go through. It is allocated by the first ``load`` and never grown, and rounded down to whole windows of
              a multiple of ``4096 * par`` bytes. It must hold two such windows of at least ``2 * 4096 * par`` bytes
              (one with ``double_buffer=False``), or the constructor raises ``ValueError``.
            - ``double_buffer`` (bool, default True): split ``window_bytes`` into two windows, so that the next one
              is read while the previous one is copied to its destinations. With False, reads and copies take turns.
            - ``direct_min_bytes`` (int, default 16 MiB): host tensors of at least this many bytes are read straight
              into their memory instead of through the windows. 0 turns this off. Their storages cannot be resized
              (``resize_`` raises).
            - ``direct_par`` (int, default 16): intra-op parallelism of the handles of those direct reads, which is
              how many threads fault in the memory at once.

    Raises:
        TypeError: ``reader`` is given together with ``kwargs``.
        ValueError: ``window_bytes`` is too small for ``par``."""

    def __init__(self, *, reader=None, **kwargs):
        if reader is not None and kwargs:
            raise TypeError("FastSafeReader takes either a reader or the arguments of FastFileReader, not both")
        self._owned = reader is None
        self._reader = FastFileReader(**kwargs) if reader is None else reader

    def load(self, path, device="cpu"):
        """``safetensors.torch.load_file(path, device)`` with the tensor bytes read by DeepNVMe.

        Args:
            path: The safetensors file, on Linux (a ``str`` or ``os.PathLike``), on a file system that supports
                O_DIRECT.
            device: Where to put every tensor: a device string or a ``torch.device``. Integers, which ``load_file``
                takes for a CUDA device, raise ``TypeError``.

        Returns:
            A ``dict`` of names to tensors on ``device``, in the order of their data in the file, as with
            ``load_file`` (which puts tensors of no bytes, which share an offset, in a random order; here they keep the
            order of the header). Each tensor has a storage of its own: unlike those of ``load_file`` to the host,
            which are views of one private mapping of the file, they share nothing, and the host ones of at least
            ``direct_min_bytes`` cannot be resized. The metadata of the file is not returned, as with ``load_file``.

        Raises:
            TypeError: ``path`` or ``device`` is of a type that ``load`` does not support.
            ValueError: the header is malformed, as safetensors finds it (too short or too large, not a JSON object of
                tensor entries and string metadata, an unknown dtype, or offsets that do not cover the data exactly),
                or a tensor has a dtype that torch does not have (``F6_E2M3``, ``F6_E3M2``), or is an ``F4`` tensor of
                odd last dimension, or ``device`` is ``meta``.
            NotImplementedError: this machine is not little-endian.
            OSError: the file system of ``path`` does not support O_DIRECT, or the file is missing
                (``FileNotFoundError``).
            RuntimeError: a DeepNVMe read failed.

            All of these except a failed read are raised before anything is read, and there is no fallback to
            ``safetensors``. After a failed read, ``load`` has waited for the reads and copies already queued.

        How it works: the header is parsed and checked, every tensor gets an uninitialized storage of its own on
        ``device``, and one ``FastFileReader.batch`` reads them all: host tensors of at least ``direct_min_bytes``
        straight into their memory, the others through the page-locked windows, and the copies to an accelerator have
        completed when ``load`` returns. The file must not be replaced or modified while it loads."""
        if not isinstance(device, (str, torch.device)):
            raise TypeError("FastSafeReader.load needs device to be a device string or a torch.device, "
                            f"not {type(device).__name__}")
        device = torch.device(device)
        if device.type == "meta":
            raise ValueError("FastSafeReader.load cannot read into meta tensors")
        if not isinstance(path, (str, os.PathLike)):
            raise TypeError(f"FastSafeReader.load needs a file name, not {type(path).__name__}")
        path = os.fsdecode(path)
        check_little_endian()
        start, entries, _ = read_header(path)
        layout = [(name, info["data_offsets"], *torch_dtype_and_shape(path, name, info)) for name, info in entries]
        batch = self._reader.batch(path)
        tensors = {}
        for name, (begin, end), dtype, shape in layout:
            storage = batch.add(start + begin, end - begin, device)
            tensors[name] = torch.empty(0, dtype=dtype, device=storage.device).set_(storage, 0, shape)
        batch.read()
        return tensors

    def close(self):
        """Frees the page-locked buffers of a reader that this object made (a later ``load`` allocates them again); a
        shared reader is left as it is."""
        if self._owned:
            self._reader.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
