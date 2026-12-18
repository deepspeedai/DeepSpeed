# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""A drop-in for ``torch.load`` that reads the tensor bytes with DeepNVMe."""

import os
import sys
import zipfile

import torch
from deepspeed.utils.torch import required_torch_version

from .fast_file_reader import FastFileReader, FileMap


def _load_device(map_location):
    """The one device that ``FastTorchReader.load`` puts every storage on: None for the device each storage was saved
    from."""
    if map_location is None:
        return None
    if isinstance(map_location, (str, torch.device)):
        return torch.device(map_location)
    raise TypeError("FastTorchReader.load needs map_location to be None, a device string or a torch.device, "
                    f"not {type(map_location).__name__}")


def _check_loadable(path):
    """Raises if ``FastTorchReader.load`` cannot read the checkpoint ``path`` (a missing file raises as in ``open``)."""
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"FastTorchReader.load needs a file name, not {type(path).__name__}")
    if not required_torch_version(min_version=2.9):
        raise RuntimeError(f"FastTorchReader.load needs torch 2.9 or later, not {torch.__version__}")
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


class FastTorchReader:
    """``torch.load`` with the tensor bytes read by DeepNVMe: ``FastTorchReader(...).load(path, ...)`` returns what
    ``torch.load(path, ...)`` returns. It is the torch-specific face of ``FastFileReader``, which does the reading and
    owns the DeepNVMe handles and page-locked buffers, and exposes nothing else of it.

    ``reader`` is a ``FastFileReader`` to read with, shared with other users of it (``FastFileWriter.save`` with
    ``mapped_source``, for example, but not at the same time: they share its handles), which ``close`` then leaves
    open; without it, a ``FastFileReader(**kwargs)`` made by this object and closed by ``close``. ``kwargs`` are the
    arguments of ``FastFileReader`` (``par``, ``window_bytes``, ``double_buffer``, ``direct_min_bytes``, ...); passing
    them together with ``reader`` is an error."""

    def __init__(self, *, reader=None, **kwargs):
        if reader is not None and kwargs:
            raise TypeError("FastTorchReader takes either a reader or the arguments of FastFileReader, not both")
        self._owned = reader is None
        self._reader = FastFileReader(**kwargs) if reader is None else reader

    def load(self, path, map_location=None, pickle_module=None, *, weights_only=None, **pickle_load_args):
        """``torch.load(path, map_location, pickle_module, weights_only=weights_only, **pickle_load_args)`` with the
        tensor bytes read by DeepNVMe. ``path`` is the name of a file on Linux (a ``str`` or ``os.PathLike``).

        ``torch.load`` runs with ``mmap=True``, so it builds the object and finds each storage in the file without
        reading its bytes. Its ``map_location`` hook hands every storage an uninitialized storage of the same size on
        the destination device, and records where in the file the data is (from the address of the mapped storage). After
        ``torch.load`` returns, the bytes are read with O_DIRECT reads (see ``FastFileReader.batch``): storages in
        host memory of at least ``direct_min_bytes`` straight into their memory, all others through the reader's
        page-locked windows, with ``double_buffer`` one window ahead of the copies into the destination storages (host
        memcpy, or an asynchronous copy to an accelerator, complete when ``load`` returns). Tensor data is therefore not
        valid while unpickling: with ``weights_only=False``, a ``__setstate__`` that reads tensor values sees
        uninitialized memory. Storages read directly cannot be resized (``resize_`` raises).

        ``map_location`` can be None (each storage returns to the device it was saved from), a device string, or a
        ``torch.device``. There is no fallback to ``torch.load``: ``load`` raises, before reading anything, for any other
        ``map_location``, a ``path`` that is not a file name, a legacy-format file, a file whose byte order is not this
        machine's, a file system without O_DIRECT, and torch older than 2.9. It also raises for tensors that torch
        cannot rebuild with a ``map_location`` hook (wrapper subclasses, numpy-backed device tensors), and for every
        error that ``torch.load`` or a DeepNVMe read raises."""
        device = _load_device(map_location)
        _check_loadable(path)
        path = os.fspath(path)
        kwargs = dict(pickle_load_args, weights_only=weights_only)
        if pickle_module is not None:
            kwargs["pickle_module"] = pickle_module
        batch = self._reader.batch(path)
        fmap = []

        def place(storage, location):
            nbytes = storage.nbytes()
            target = device if device is not None else torch.device(location)
            if not nbytes or target.type == "meta":
                return torch.UntypedStorage(nbytes, device=target)
            if not fmap:
                fmap.append(FileMap(path))
            offset = fmap[0].offset(storage.data_ptr(), nbytes)
            if offset is None:
                raise RuntimeError(f"a storage of {path} is not a mapping of the file")
            return batch.add(offset, nbytes, target)

        obj = torch.load(path, map_location=place, mmap=True, **kwargs)
        batch.read()
        return obj

    def close(self):
        """Frees the page-locked buffers of a reader that this object made (a later ``load`` allocates them again); a
        shared reader is left as it is."""
        if self._owned:
            self._reader.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
