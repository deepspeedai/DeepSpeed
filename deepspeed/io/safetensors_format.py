# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""The safetensors file format, for ``FastSafeWriter`` and ``FastSafeReader``.

A file is an 8-byte little-endian header length N, N bytes of JSON (padded with spaces to a multiple of 8) and the
tensor bytes. The header lists the tensors by descending dtype (in the order of safetensors' ``Dtype`` enum, which is by
alignment), then by name, with offsets relative to the end of the header, and starts with ``"__metadata__"`` when there
is metadata. ``Plan`` lays out the file that ``safetensors.torch.save_file`` writes, so that ``FastFileWriter`` can fill
it window by window, as it does the zip layout of ``zip_plan.Plan``; ``read_header`` parses and checks a header as
safetensors does.
"""

import bisect
import collections
import json
import os
import re
import struct
import sys

import numpy as np
import torch

from deepspeed.accelerator import get_accelerator

from .zip_plan import PIECE_BYTES, _copy

MAX_HEADER_BYTES = 100_000_000  # safetensors does not read a larger header
HEADER_ALIGN = 8  # the JSON is padded with spaces to a multiple of this, so that the tensor data is 8-byte aligned
METADATA_KEY = "__metadata__"

# safetensors' Dtype in declaration order, the order of increasing alignment; with the width of an element in bits.
DTYPE_BITS = {
    "BOOL": 8,
    "F4": 4,
    "F6_E2M3": 6,
    "F6_E3M2": 6,
    "U8": 8,
    "I8": 8,
    "F8_E5M2": 8,
    "F8_E4M3": 8,
    "F8_E8M0": 8,
    "F8_E4M3FNUZ": 8,
    "F8_E5M2FNUZ": 8,
    "I16": 16,
    "U16": 16,
    "F16": 16,
    "BF16": 16,
    "I32": 32,
    "U32": 32,
    "F32": 32,
    "C64": 64,
    "F64": 64,
    "I64": 64,
    "U64": 64,
}
_DTYPE_RANK = {name: i for i, name in enumerate(DTYPE_BITS)}
_TORCH_NAMES = {
    "BOOL": "bool",
    "F4": "float4_e2m1fn_x2",  # two 4-bit elements per byte: the header's last dimension is twice torch's
    "U8": "uint8",
    "I8": "int8",
    "F8_E5M2": "float8_e5m2",
    "F8_E4M3": "float8_e4m3fn",
    "F8_E8M0": "float8_e8m0fnu",
    "F8_E4M3FNUZ": "float8_e4m3fnuz",
    "F8_E5M2FNUZ": "float8_e5m2fnuz",
    "I16": "int16",
    "U16": "uint16",
    "F16": "float16",
    "BF16": "bfloat16",
    "I32": "int32",
    "U32": "uint32",
    "F32": "float32",
    "C64": "complex64",
    "F64": "float64",
    "I64": "int64",
    "U64": "uint64",
}
# The F6 dtypes have no torch dtype, and some of the others need a recent torch.
TORCH_DTYPES = {name: getattr(torch, attr) for name, attr in _TORCH_NAMES.items() if hasattr(torch, attr)}
DTYPE_NAMES = {dtype: name for name, dtype in TORCH_DTYPES.items()}


def check_little_endian():
    """safetensors files are little-endian; safetensors byteswaps on a big-endian machine, and DeepSpeed does not."""
    if sys.byteorder != "little":
        raise NotImplementedError(f"safetensors files are little-endian, but this machine is {sys.byteorder}-endian")


def _shared_memory(tensors):
    """Groups of names whose tensors share at least one byte of a storage, as ``safetensors.torch.save_file`` finds
    them: views of one storage that do not overlap, and empty tensors, share nothing. A tensor spans the bytes from its
    first element to the end of its last, so that a strided view (which ``check_tensors`` rejects as not contiguous
    only after this check, as ``save_file`` does) overlaps what lies between its elements."""
    storages = {}
    for name, t in tensors.items():
        s = t.untyped_storage()
        if t.numel() and s.data_ptr() and s.nbytes():
            nbytes = (1 + sum((n - 1) * stride for n, stride in zip(t.shape, t.stride()))) * t.element_size()
            storages.setdefault((t.device, s.data_ptr(), s.nbytes()), []).append((t.data_ptr(), nbytes, name))
    groups = []
    for spans in storages.values():
        stop = None
        for start, nbytes, name in sorted(spans):
            if stop is not None and start < stop:
                groups[-1].append(name)
                stop = max(stop, start + nbytes)
            else:
                groups.append([name])
                stop = start + nbytes
    return [g for g in groups if len(g) > 1]


def check_tensors(tensors, metadata):
    """Raises, without touching any file, for what ``safetensors.torch.save_file(tensors, path, metadata)`` cannot
    save, with the exception types that ``save_file`` raises where it raises at all."""
    if not isinstance(tensors, dict):
        raise ValueError(f"Expected a dict of [str, torch.Tensor] but received {type(tensors)}")
    for name, t in tensors.items():
        if not isinstance(name, str):
            raise TypeError(f"tensor names must be strings, not {type(name).__name__}")
        if not isinstance(t, torch.Tensor):
            raise ValueError(f"Key {name!r} is invalid, expected torch.Tensor but received {type(t)}")
    sparse = [name for name, t in tensors.items() if t.layout != torch.strided]
    if sparse:
        raise ValueError(f"You are trying to save sparse tensors: {sparse}, which safetensors does not support")
    for name, t in tensors.items():
        if t.device.type == "meta":
            raise ValueError(f"{name!r} is a meta tensor, which has no data to save")
        if t.dtype not in DTYPE_NAMES:
            raise ValueError(f"{name!r} has dtype {t.dtype}, which safetensors cannot store")
    shared = _shared_memory(tensors)
    if shared:
        raise RuntimeError(f"Some tensors share memory, which safetensors does not save: {shared}. Keep one name of "
                           "each group, as safetensors.torch.save_model does")
    for name, t in tensors.items():
        if not t.is_contiguous():
            raise ValueError(f"You are trying to save a non contiguous tensor: {name!r}; call .contiguous() first")
        if t.dtype == TORCH_DTYPES.get("F4") and t.dim() == 0:
            raise ValueError(f"{name!r}: safetensors cannot store an F4 tensor of no dimensions")
    if METADATA_KEY in tensors:
        raise ValueError(f"a tensor cannot be named {METADATA_KEY!r}: safetensors cannot load such a file")
    if metadata is not None:
        if not isinstance(metadata, dict):
            raise TypeError(f"metadata must be a dict of strings, not {type(metadata).__name__}")
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items()):
            raise TypeError("metadata must map strings to strings")


class Record:
    """One tensor: where its bytes go in the file."""

    def __init__(self, name, tensor, data):
        self.name, self.tensor, self.data = name, tensor, data
        self.size = tensor.numel() * tensor.element_size()

    def memory(self):
        """The tensor's bytes: a uint8 numpy array (no copy) for a host tensor, else a uint8 tensor on its device."""
        if self.size == 0:
            return np.empty(0, np.uint8)
        t = self.tensor
        view = torch.empty(0, dtype=torch.uint8, device=t.device).set_(t.untyped_storage(),
                                                                       t.storage_offset() * t.element_size(),
                                                                       (self.size, ))
        return view.numpy() if view.device.type == "cpu" else view


class Plan:
    """The file that ``safetensors.torch.save_file(tensors, path, metadata)`` writes, laid out for ``FastFileWriter``
    to write in windows of any size: ``head`` (the length and the padded JSON), then the bytes of each tensor of
    ``records``, in file order. ``pieces`` says which tensor bytes a window holds, in parts of at most ``piece`` bytes
    that threads can share out, and ``fill`` copies the header and those parts into the window.

    Raises what ``check_tensors`` raises, and ``ValueError`` for a header of more than 100 MB. Metadata is written in
    the order of its dict; ``save_file`` writes several entries in an order that changes from call to call. With empty
    metadata (``{}``) and no tensors the header is ``{"__metadata__":{}}``: ``save_file`` of the same writes
    ``{},"__metadata__":{}}``, which safetensors cannot read (safetensors/safetensors#1127)."""

    def __init__(self, tensors, metadata=None, piece=PIECE_BYTES):
        check_tensors(tensors, metadata)
        self.piece = piece
        entries = sorted(tensors.items(), key=lambda kv: (-_DTYPE_RANK[DTYPE_NAMES[kv[1].dtype]], kv[0]))
        header = {} if metadata is None else {METADATA_KEY: metadata}
        offset = 0
        for name, t in entries:
            dtype = DTYPE_NAMES[t.dtype]
            shape = list(t.shape)
            if dtype == "F4":
                shape[-1] *= 2
            nbytes = t.numel() * t.element_size()
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes]}
            offset += nbytes
        # serde_json's compact form: no spaces, UTF-8 rather than \u escapes, and the same escapes of control characters
        text = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        text += b" " * (-len(text) % HEADER_ALIGN)
        if len(text) > MAX_HEADER_BYTES:
            raise ValueError(f"the header of {len(text)} bytes is larger than safetensors reads ({MAX_HEADER_BYTES})")
        self.head = np.frombuffer(struct.pack("<Q", len(text)) + text, np.uint8)
        start = len(self.head)
        self.records = [Record(name, t, start + header[name]["data_offsets"][0]) for name, t in entries]
        self.starts = [r.data for r in self.records]
        self.n = start + offset

    def pieces(self, lo, hi):
        """``[(record, start, end)]``: the parts of tensors in file bytes ``[lo, hi)``, at most ``piece`` bytes each."""
        out = []
        i = max(0, bisect.bisect_right(self.starts, lo) - 1)
        while i < len(self.records) and self.records[i].data < hi:
            r = self.records[i]
            a, b = max(lo, r.data) - r.data, min(hi, r.data + r.size) - r.data
            for x in range(a, b, self.piece):
                out.append((r, x, min(b, x + self.piece)))
            i += 1
        return out

    def fill(self, lo, hi, out, arrays, pool=None):
        """Fill the numpy uint8 buffer ``out[:hi - lo]`` with file bytes ``[lo, hi)``. ``arrays[i]`` holds the bytes of
        ``pieces(lo, hi)[i]``, as a numpy array or a tensor (of any device)."""
        pieces = self.pieces(lo, hi)
        if len(arrays) != len(pieces):
            raise ValueError("one array per piece expected")
        end = min(hi, len(self.head))
        if lo < end:
            out[:end - lo] = self.head[lo:end]

        def one(job):
            (r, a, b), src = job
            _copy(out[r.data + a - lo:r.data + b - lo], src)

        jobs = list(zip(pieces, arrays))
        if pool is not None and len(jobs) > 1:
            # Pool threads copy on the default stream, but the producer of a device tensor may still be running on the
            # stream the caller is in.
            devices = {a.device for a in arrays if isinstance(a, torch.Tensor) and a.device.type != "cpu"}
            for device in devices:
                get_accelerator().current_stream(device.index).synchronize()
            list(pool.map(one, jobs))
        else:
            for job in jobs:
                one(job)


def _is_count(x):
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


class _Object(dict):
    """A JSON object (the last of the values of a repeated key, as in ``json``) that knows which keys it was given more
    than once, which safetensors rejects in the entry of a tensor and for ``__metadata__``."""

    def __init__(self, pairs):
        super().__init__(pairs)
        self.repeated = []
        if len(self) != len(pairs):
            self.repeated = [k for k, n in collections.Counter(k for k, _ in pairs).items() if n > 1]


# serde_json rejects a ``\ud800``-``\udfff`` escape that is not half of a pair, which ``json`` turns into a lone surrogate
_SURROGATE = re.compile("[\ud800-\udfff]")


def read_header(path):
    """``(file offset of the tensor data, [(name, info)] in the order of their data, metadata or None)`` of the
    safetensors file ``path``, where ``info`` is the header's ``{"dtype", "shape", "data_offsets"}``. Raises
    ``ValueError`` for what safetensors rejects: a short or oversized header, a header that is not a JSON object of
    tensor entries (and string metadata), a field given twice in a tensor entry or a second ``__metadata__``, a lone
    surrogate in a name or in the metadata, an unknown dtype, and offsets that do not cover the data exactly, or that
    do not match the dtype and shape. Like safetensors 0.7, it accepts a tensor name given twice (the last entry
    counts)."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        prefix = f.read(8)
        if len(prefix) < 8:
            raise ValueError(f"{path}: the file is too short for a safetensors header")
        n, = struct.unpack("<Q", prefix)
        if n > MAX_HEADER_BYTES:
            raise ValueError(f"{path}: a header of {n} bytes is larger than safetensors reads ({MAX_HEADER_BYTES})")
        if 8 + n > size:
            raise ValueError(f"{path}: a header of {n} bytes is longer than the file")
        text = f.read(n)
    try:
        header = json.loads(text.decode("utf-8"), object_pairs_hook=_Object)
    except ValueError as e:  # UnicodeDecodeError and json.JSONDecodeError
        raise ValueError(f"{path}: the header is not UTF-8 JSON: {e}") from e
    if not isinstance(header, dict):
        raise ValueError(f"{path}: the header is not a JSON object")
    if METADATA_KEY in header.repeated:
        raise ValueError(f"{path}: the header has {METADATA_KEY!r} twice")
    metadata = header.pop(METADATA_KEY, None)
    if metadata is not None and not (isinstance(metadata, dict)
                                     and all(isinstance(k, str) and isinstance(v, str) for k, v in metadata.items())):
        raise ValueError(f"{path}: the metadata is not a map of strings to strings")
    for text in [*header, *(metadata or ()), *(metadata or {}).values()]:
        if _SURROGATE.search(text):
            raise ValueError(f"{path}: {text!r} has a lone surrogate, which safetensors rejects")
    for name, info in header.items():
        if isinstance(info, _Object) and info.repeated:
            raise ValueError(f"{path}: {name!r} has {info.repeated} more than once")
        if not (isinstance(info, dict) and isinstance(info.get("dtype"), str) and isinstance(info.get("shape"), list)
                and all(_is_count(d) for d in info["shape"]) and isinstance(info.get("data_offsets"), list)
                and len(info["data_offsets"]) == 2 and all(_is_count(x) for x in info["data_offsets"])):
            raise ValueError(f"{path}: {name!r} is not a tensor entry of dtype, shape and data_offsets: {info}")
    entries = sorted(header.items(), key=lambda kv: tuple(kv[1]["data_offsets"]))
    end = 0
    for name, info in entries:
        begin, stop = info["data_offsets"]
        if begin != end or stop < begin:
            raise ValueError(f"{path}: {name!r} has invalid offsets {info['data_offsets']}")
        if info["dtype"] not in DTYPE_BITS:
            raise ValueError(f"{path}: {name!r} has unknown dtype {info['dtype']}")
        nbits = DTYPE_BITS[info["dtype"]]
        for d in info["shape"]:
            nbits *= d
        if nbits % 8 != 0 or stop - begin != nbits // 8:
            raise ValueError(f"{path}: {name!r} has {stop - begin} bytes, not those of its dtype and shape")
        end = stop
    if 8 + n + end != size:
        raise ValueError(f"{path}: the header describes {end} bytes of data, but the file has {size - 8 - n}")
    return 8 + n, entries, metadata


def torch_dtype_and_shape(path, name, info):
    """The torch dtype and shape of the header entry ``info``; ``ValueError`` if torch cannot hold it."""
    dtype = TORCH_DTYPES.get(info["dtype"])
    if dtype is None:
        raise ValueError(f"{path}: {name!r} has dtype {info['dtype']}, which has no torch dtype in torch "
                         f"{torch.__version__}")
    shape = list(info["shape"])
    if info["dtype"] == "F4":
        if not shape or shape[-1] % 2:
            raise ValueError(f"{path}: {name!r}: F4 needs an even last dimension in torch, not shape {shape}")
        shape[-1] //= 2
    return dtype, shape
