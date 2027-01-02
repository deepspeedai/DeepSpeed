# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""``FastSafeReader.load`` must return what ``safetensors.torch.load_file`` returns, with the tensor bytes read by
DeepNVMe through a ``FastFileReader.batch``; ``FastSafeReader`` exposes only ``load`` and ``close``. Files are written by
``save_file`` when the ``safetensors`` package is installed (and by ``FastSafeWriter`` otherwise); the comparisons with
``load_file`` skip without it."""
import errno
import io
import json
import math
import os
import pathlib
import struct
import sys

import pytest
import torch

import deepspeed
from deepspeed.accelerator import get_accelerator
from deepspeed.io import FastFileReader, FastSafeReader, FastSafeWriter, FastTorchReader
from deepspeed.io import fast_file_reader, safetensors_format
from deepspeed.ops.op_builder import AsyncIOBuilder
from deepspeed.utils.torch import required_torch_version

pytestmark = pytest.mark.sequential  # as the writer's tests: each reader holds thousands of AIO events


def _require_aio():
    if not deepspeed.ops.__compatible_ops__[AsyncIOBuilder.NAME]:
        pytest.skip("async_io op is not compatible on this system")
    if not sys.platform.startswith("linux"):
        pytest.skip("O_DIRECT is Linux-only")


class _Reader:
    """A ``FastFileReader`` whose ``load`` is that of a ``FastSafeReader`` reading with it: the tests check ``load``,
    and look at the state of the reader under it (``stat``, buffers, handles) through the same object."""

    def __init__(self, **kwargs):
        object.__setattr__(self, "file", FastFileReader(**kwargs))
        object.__setattr__(self, "safe", FastSafeReader(reader=self.file))

    def load(self, *args, **kwargs):
        return self.safe.load(*args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.file, name)

    def __setattr__(self, name, value):
        setattr(self.file, name, value)


@pytest.fixture(params=[1, 4], ids=["par1", "par4"])
def make_reader(request):
    """``make_reader(window_bytes, double_buffer)``: readers that the fixture closes."""
    _require_aio()
    readers = []

    def make(window_bytes=8 << 20, double_buffer=True, **kwargs):
        readers.append(_Reader(par=request.param, window_bytes=window_bytes, double_buffer=double_buffer, **kwargs))
        return readers[-1]

    yield make
    for r in readers:
        r.close()


@pytest.fixture
def reader(make_reader):
    return make_reader()


def _tensor(dtype, shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    if dtype == torch.bool:
        return torch.randint(0, 2, shape, generator=g).bool()
    nbytes = math.prod(shape) * torch.empty(0, dtype=dtype).element_size()
    return torch.randint(0, 256, (nbytes, ), dtype=torch.uint8, generator=g).view(dtype).view(shape)


def _stored(dtype):
    """Whether the installed safetensors stores ``dtype``, which older releases do not for some float8 types."""
    try:
        from safetensors.torch import _SIZE
    except ImportError:
        return True
    return dtype in _SIZE


def _tensors():
    """Every dtype that safetensors stores and torch has, in several shapes; one tensor large enough to be read
    directly with the default ``direct_min_bytes``."""
    out = {}
    for i, (name, dtype) in enumerate(safetensors_format.TORCH_DTYPES.items()):
        if not _stored(dtype):
            continue
        out[name.lower()] = _tensor(dtype, (3, 5 + 2 * i), seed=i)
        out[f"{name.lower()}.empty"] = _tensor(dtype, (3, 0, 5))
        if name != "F4":
            out[f"{name.lower()}.scalar"] = _tensor(dtype, (), seed=100 + i)
    out["é 日本語 \"\n"] = _tensor(torch.float16, (9, ), seed=200)
    out["odd"] = _tensor(torch.uint8, (100_003, ), seed=300)
    out["big"] = _tensor(torch.float32, ((17 << 20) // 4 + 5, ), seed=301)
    out["mid"] = _tensor(torch.bfloat16, (300, 1001), seed=302)
    return out


def _save(tmp_path, tensors, name="model.safetensors", metadata=None):
    path = str(tmp_path / name)
    try:
        from safetensors.torch import save_file
    except ImportError:
        with FastSafeWriter(par=1, window_bytes=4 << 20) as writer:
            writer.save(tensors, path, metadata)
    else:
        save_file(tensors, path, metadata=metadata)
    return path


def _nbytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors.values())


def _same(expected, got, device="cpu"):
    assert list(got) == list(expected)
    device = torch.device(device)
    for k, a in expected.items():
        b = got[k]
        assert a.dtype == b.dtype and a.shape == b.shape and b.device.type == device.type, k
        assert device.index is None or b.device.index == device.index, k
        assert b.is_contiguous()
        assert torch.equal(a.reshape(-1).view(torch.uint8).cpu(), b.reshape(-1).view(torch.uint8).cpu()), k


def _in_file_order(tensors):
    """``tensors`` in the order of their data in the file that ``save_file`` writes."""
    rank = {name: i for i, name in enumerate(safetensors_format.DTYPE_BITS)}
    return dict(sorted(tensors.items(), key=lambda kv: (-rank[safetensors_format.DTYPE_NAMES[kv[1].dtype]], kv[0])))


def _same_as_load_file(path, got, device="cpu"):
    try:
        from safetensors.torch import load_file
    except ImportError:
        return
    expected = load_file(path, device=str(device))
    assert got.keys() == expected.keys()
    # tensors of no bytes share an offset, and ``load_file`` returns them in a random order: compare by name
    _same(dict(sorted(expected.items())), dict(sorted(got.items())), device)


def _have_gpu():
    return get_accelerator().device_name() == "cuda" and get_accelerator().is_available()


def _devices():
    return ["cpu"] + (["cuda"] if _have_gpu() else [])


@pytest.mark.parametrize("window_bytes", [128 << 10, 2 << 20, fast_file_reader.WINDOW_BYTES])
def test_load_equals_load_file_and_reads_with_deepnvme(make_reader, tmp_path, window_bytes):
    reader = make_reader(window_bytes)
    tensors = _tensors()
    path = _save(tmp_path, tensors, metadata={"format": "pt"})
    got = reader.load(path)
    _same(_in_file_order(tensors), got)
    assert got.keys() == tensors.keys()
    _same_as_load_file(path, got)
    assert reader.stat["bytes"] == _nbytes(tensors) > 0


@pytest.mark.parametrize("direct_min_bytes", [0, 1, fast_file_reader.DIRECT_MIN_BYTES], ids=["off", "all", "default"])
def test_direct_reads(make_reader, tmp_path, direct_min_bytes):
    reader = make_reader(direct_min_bytes=direct_min_bytes)
    tensors = _tensors()
    path = _save(tmp_path, tensors)
    got = reader.load(path)
    _same(_in_file_order(tensors), got)
    _same_as_load_file(path, got)
    assert reader.stat["bytes"] == _nbytes(tensors)
    assert (reader.dhandles is None) == (direct_min_bytes == 0)
    _same(got, reader.load(path))  # and again


@pytest.mark.parametrize("double_buffer", [True, False])
@pytest.mark.parametrize("device", _devices())
def test_single_and_double_buffering_give_the_same_result(make_reader, tmp_path, device, double_buffer):
    reader = make_reader(128 << 10, double_buffer)
    tensors = _tensors()
    path = _save(tmp_path, tensors)
    got = reader.load(path, device=device)
    _same(_in_file_order(tensors), got, device)
    _same_as_load_file(path, got, device)
    assert len(reader.lbuf) == (2 if double_buffer else 1) and reader.stat["bytes"] == _nbytes(tensors)


def test_tiny_windows_hold_many_small_tensors(make_reader, tmp_path):
    reader = make_reader(2 * 4 * 16384)  # windows of 4 units of par 4
    tensors = {f"t{k}": torch.randn(k * 37 + 1) for k in range(300)}
    tensors["big"] = torch.randn(70_001)
    path = _save(tmp_path, tensors)
    _same(_in_file_order(tensors), reader.load(path))
    buffers = [b.data_ptr() for b in reader.lbuf]
    _same(_in_file_order(tensors), reader.load(path))
    assert [b.data_ptr() for b in reader.lbuf] == buffers
    assert reader.stat["bytes"] == 2 * _nbytes(tensors)


def test_each_tensor_has_a_storage_of_its_own(make_reader, tmp_path):
    reader = make_reader(direct_min_bytes=1 << 20)
    tensors = {"a": torch.randn(1001), "b": torch.randn(1 << 20), "c": torch.arange(3, dtype=torch.int16)}
    got = reader.load(_save(tmp_path, tensors))
    assert len({t.untyped_storage().data_ptr() for t in got.values()}) == len(got)
    for k, v in tensors.items():
        assert got[k].untyped_storage().nbytes() == v.numel() * v.element_size()
        assert got[k].storage_offset() == 0
    got["a"].add_(1)  # the loaded tensors are ordinary tensors
    assert torch.equal(got["a"], tensors["a"] + 1)
    assert torch.equal(got["b"].clone(), tensors["b"])


def test_f4_tensors_load_with_half_the_last_dimension_of_the_header(reader, tmp_path):
    if not hasattr(torch, "float4_e2m1fn_x2"):
        pytest.skip("torch has no float4_e2m1fn_x2")
    tensors = {"f4": _tensor(torch.float4_e2m1fn_x2, (4, 6)), "x": torch.randn(3)}
    path = _save(tmp_path, tensors)
    _, entries, _ = safetensors_format.read_header(path)
    assert dict(entries)["f4"]["shape"] == [4, 12]
    got = reader.load(path)
    _same(_in_file_order(tensors), got)
    _same_as_load_file(path, got)


def test_metadata_and_files_without_tensors(reader, tmp_path):
    tensors = {"x": torch.randn(10)}
    got = reader.load(_save(tmp_path, tensors, "md.safetensors", {"a": "b", "c": "d"}))
    _same(tensors, got)
    assert reader.load(_save(tmp_path, {}, "empty.safetensors")) == {}
    assert reader.load(_save(tmp_path, {}, "empty_md.safetensors", {"a": "b"})) == {}
    # `save_file` writes a header that safetensors cannot read for empty metadata and no tensors; FastSafeWriter does not
    path = str(tmp_path / "empty_empty_md.safetensors")
    with FastSafeWriter(par=1, window_bytes=4 << 20) as writer:
        writer.save({}, path, {})
    assert safetensors_format.read_header(path)[1:] == ([], {})
    assert reader.load(path) == {}


class _BytesPath:
    """An ``os.PathLike`` whose ``__fspath__`` returns ``bytes``."""

    def __init__(self, path):
        self._path = os.fsencode(path)

    def __fspath__(self):
        return self._path


def test_path_like_names_load_as_their_file(reader, tmp_path):
    tensors = {"x": torch.randn(1000), "y": torch.arange(10)}
    path = _save(tmp_path, tensors)
    for name in (pathlib.Path(path), _BytesPath(path)):
        _same(_in_file_order(tensors), reader.load(name))


def test_load_after_close_allocates_the_buffers_again(make_reader, tmp_path):
    reader = make_reader(128 << 10)
    tensors = {"x": torch.randn(100_000)}
    path = _save(tmp_path, tensors)
    _same(tensors, reader.load(path))
    reader.close()
    assert reader.lbuf is None
    _same(tensors, reader.load(path))
    assert len(reader.lbuf) == 2


def _fail_read(reader, monkeypatch, call):
    """The ``call``-th window's read fails while the reads queued before it are in flight."""
    real, calls = reader._submit, []

    def submit(*args, **kwargs):
        calls.append(1)
        if len(calls) == call:
            raise RuntimeError("injected read failure")
        return real(*args, **kwargs)

    monkeypatch.setattr(reader, "_submit", submit)


@pytest.mark.parametrize("double_buffer, call", [(True, 2), (True, 3), (False, 2)])
@pytest.mark.parametrize("device", _devices())
def test_a_failed_read_raises_and_the_reader_still_works(make_reader, tmp_path, monkeypatch, device, double_buffer,
                                                         call):
    reader = make_reader(128 << 10, double_buffer)
    tensors = {"x": torch.randn(200_000), "y": torch.randn(70_000)}
    path = _save(tmp_path, tensors)
    _fail_read(reader, monkeypatch, call)
    with pytest.raises(RuntimeError, match="injected read failure"):
        reader.load(path, device=device)
    monkeypatch.undo()
    _same(_in_file_order(tensors), reader.load(path, device=device), device)


def test_one_reader_is_shared_with_fast_torch_reader(tmp_path):
    _require_aio()
    if not required_torch_version(min_version=2.9):
        pytest.skip("FastTorchReader.load needs torch 2.9")
    tensors = {"x": torch.randn(100_000), "y": torch.arange(77)}
    safe_path, torch_path = _save(tmp_path, tensors), str(tmp_path / "model.pt")
    torch.save(tensors, torch_path)
    shared = FastFileReader(par=2, window_bytes=1 << 20)
    try:
        with FastSafeReader(reader=shared) as safe, FastTorchReader(reader=shared) as fast_torch:
            for _ in range(2):
                _same(_in_file_order(tensors), safe.load(safe_path))
                loaded = fast_torch.load(torch_path)
                assert all(torch.equal(loaded[k], v) for k, v in tensors.items())
        assert shared.lbuf is not None  # not closed by either
    finally:
        shared.close()


# -- what load cannot read raises, before it reads anything ------------------------------------------------------------


def _raises_early(reader, match, exception, *args, **kwargs):
    with pytest.raises(exception, match=match):
        reader.load(*args, **kwargs)
    assert reader.stat["bytes"] == 0


def _file(tmp_path, header, data, n=None):
    """A safetensors file of the JSON ``header`` (or raw bytes), padded to 8 bytes, of header length ``n``, and
    ``data``."""
    text = header if isinstance(header, bytes) else json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    path = tmp_path / "malformed.safetensors"
    path.write_bytes(struct.pack("<Q", len(text) if n is None else n) + text + data)
    return str(path)


def _entry(dtype, shape, begin, end):
    return {"dtype": dtype, "shape": shape, "data_offsets": [begin, end]}


_OK = {"a": _entry("F32", [2], 0, 8)}

# (header, data, header length or None, message)
MALFORMED = {
    "too short": (None, b"\x01\x02", None, "too short"),
    "a header too large": (b"{}", b"", 100_000_001, "larger than safetensors reads"),
    "a header past the end": (_OK, bytes(8), 10_000, "longer than the file"),
    "not JSON": (b'{"a":', bytes(8), None, "not UTF-8 JSON"),
    "not UTF-8": (b'{"\xff":1}', bytes(8), None, "not UTF-8 JSON"),
    "not an object": ([1, 2], b"", None, "not a JSON object"),
    "metadata not strings": ({
        "__metadata__": {
            "k": 1
        },
        **_OK
    }, bytes(8), None, "metadata"),
    "metadata not a map": ({
        "__metadata__": ["k"],
        **_OK
    }, bytes(8), None, "metadata"),
    "an entry without offsets": ({
        "a": {
            "dtype": "F32",
            "shape": [2]
        }
    }, bytes(8), None, "not a tensor entry"),
    "a negative dimension": ({
        "a": _entry("F32", [-2], 0, 8)
    }, bytes(8), None, "not a tensor entry"),
    "a bool dimension": ({
        "a": _entry("U8", [True], 0, 1)
    }, bytes(1), None, "not a tensor entry"),
    "a float dimension": ({
        "a": _entry("U8", [1.0], 0, 1)
    }, bytes(1), None, "not a tensor entry"),
    "three offsets": ({
        "a": {
            "dtype": "F32",
            "shape": [2],
            "data_offsets": [0, 8, 8]
        }
    }, bytes(8), None, "entry"),
    "an unknown dtype": ({
        "a": _entry("F128", [2], 0, 8)
    }, bytes(8), None, "unknown dtype"),
    "a gap": ({
        "a": _entry("F32", [2], 4, 12)
    }, bytes(12), None, "invalid offsets"),
    "an overlap": ({
        **_OK, "b": _entry("F32", [2], 4, 12)
    }, bytes(12), None, "invalid offsets"),
    "an end before the start": ({
        "a": _entry("U8", [0], 8, 0)
    }, bytes(8), None, "invalid offsets"),
    "a size that is not the shape's": ({
        "a": _entry("F32", [3], 0, 8)
    }, bytes(8), None, "not those of its dtype"),
    "F4 of 12 bits": ({
        "a": _entry("F4", [3], 0, 2)
    }, bytes(2), None, "not those of its dtype"),
    "trailing data": (_OK, bytes(12), None, "describes 8 bytes of data"),
    "missing data": (_OK, bytes(4), None, "describes 8 bytes of data"),
    "a field of an entry twice":
    (b'{"a":{"dtype":"F32","dtype":"F32","shape":[2],"data_offsets":[0,8]}}', bytes(8), None, "more than once"),
    "data_offsets of an entry twice":
    (b'{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8],"data_offsets":[0,8]}}', bytes(8), None, "more than once"),
    "metadata twice": (b'{"__metadata__":{},"__metadata__":{},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}',
                       bytes(8), None, "twice"),
    "a lone surrogate in a name":
    (b'{"\\ud800":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}', bytes(8), None, "lone surrogate"),
    "a lone surrogate in the metadata":
    (b'{"__metadata__":{"k":"\\udc00"},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}', bytes(8), None,
     "lone surrogate"),
    "an F6 dtype": ({
        "a": _entry("F6_E2M3", [4], 0, 3)
    }, bytes(3), None, "no torch dtype"),
    "F4 of odd last dimension": ({
        "a": _entry("F4", [2, 3], 0, 3)
    }, bytes(3), None, "even last dimension"),
}


@pytest.mark.parametrize("case", list(MALFORMED))
def test_a_malformed_header_raises_as_in_load_file(reader, tmp_path, case):
    header, data, n, match = MALFORMED[case]
    if header is None:
        path = str(tmp_path / "short.safetensors")
        pathlib.Path(path).write_bytes(data)
    else:
        path = _file(tmp_path, header, data, n)
    _raises_early(reader, match, ValueError, path)
    try:
        from safetensors.torch import load_file
    except ImportError:
        return
    with pytest.raises(Exception):
        load_file(path)


@pytest.mark.parametrize("case",
                         ["unpadded", "null metadata", "an extra key", "leading whitespace", "a tensor name twice"])
def test_headers_that_load_file_accepts_load(reader, tmp_path, case):
    data = struct.pack("<2f", 1.5, -2.0)
    if case == "unpadded":
        text = json.dumps(_OK, separators=(",", ":")).encode()
        path = tmp_path / "x.safetensors"
        path.write_bytes(struct.pack("<Q", len(text)) + text + data)
        path = str(path)
    elif case == "null metadata":
        path = _file(tmp_path, {"__metadata__": None, **_OK}, data)
    elif case == "an extra key":
        path = _file(tmp_path, {"a": dict(_OK["a"], x=1)}, data)
    elif case == "a tensor name twice":  # the last entry counts, as in load_file
        path = _file(tmp_path, b'{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},' + json.dumps(_OK)[1:].encode(),
                     data)
    else:
        path = _file(tmp_path, b' {"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}', data)
    got = reader.load(path)
    assert torch.equal(got["a"], torch.tensor([1.5, -2.0]))
    _same_as_load_file(path, got)


@pytest.mark.parametrize("device", [0, {"cpu": "cpu"}, lambda storage, location: storage, None])
def test_other_devices_raise(reader, tmp_path, device):
    path = _save(tmp_path, {"x": torch.randn(10)})
    _raises_early(reader, "device", TypeError, path, device=device)


def test_meta_raises(reader, tmp_path):
    path = _save(tmp_path, {"x": torch.randn(10)})
    _raises_early(reader, "meta", ValueError, path, device="meta")


def test_a_file_object_raises(reader, tmp_path):
    path = _save(tmp_path, {"x": torch.randn(10)})
    _raises_early(reader, "file name", TypeError, io.BytesIO(pathlib.Path(path).read_bytes()))


def test_a_missing_file_raises(reader, tmp_path):
    _raises_early(reader, "missing", FileNotFoundError, str(tmp_path / "missing.safetensors"))


def test_a_big_endian_machine_raises(reader, tmp_path, monkeypatch):
    path = _save(tmp_path, {"x": torch.randn(10)})
    monkeypatch.setattr(sys, "byteorder", "big")
    _raises_early(reader, "endian", NotImplementedError, path)


def test_a_file_system_without_o_direct_raises(reader, tmp_path, monkeypatch):
    path = _save(tmp_path, {"x": torch.randn(10)})
    real_open = os.open

    def no_o_direct(file, flags, *args, **kwargs):
        if flags & os.O_DIRECT:
            raise OSError(errno.EINVAL, "Invalid argument")
        return real_open(file, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", no_o_direct)
    _raises_early(reader, "O_DIRECT", OSError, path)


# -- FastSafeReader and its FastFileReader -----------------------------------------------------------------------------

API_KWARGS = dict(par=2, window_bytes=4 << 20, direct_min_bytes=64 << 10)


def test_an_owned_reader_is_closed_and_a_shared_one_is_not(tmp_path, monkeypatch):
    _require_aio()
    tensors = {"base": torch.arange(100_000, dtype=torch.float32), "small": torch.randn(33)}
    path = _save(tmp_path, tensors)
    closed = []
    real_close = FastFileReader.close
    monkeypatch.setattr(FastFileReader, "close", lambda self: closed.append(self) or real_close(self))
    with FastSafeReader(**API_KWARGS) as reader:
        _same(tensors, reader.load(path))
    assert len(closed) == 1
    shared = FastFileReader(**API_KWARGS)
    with FastSafeReader(reader=shared) as reader:
        _same(tensors, reader.load(path))
    assert len(closed) == 1 and shared.stat["bytes"] > 0
    shared.close()


def test_a_reader_and_arguments_together_raise():
    _require_aio()
    shared = FastFileReader(**API_KWARGS)
    try:
        with pytest.raises(TypeError, match="not both"):
            FastSafeReader(reader=shared, par=4)
        with pytest.raises(TypeError):
            FastSafeReader(shared)  # reader is keyword-only
        with pytest.raises(TypeError):
            FastSafeReader(window_size=1 << 20)
    finally:
        shared.close()


@pytest.mark.parametrize("kwargs", [dict(window_bytes=3 * 4 * 4096), dict(window_bytes=7 * 4096, double_buffer=False)])
def test_too_small_load_buffers_raise(kwargs):
    _require_aio()
    with pytest.raises(ValueError, match="window_bytes"):
        FastSafeReader(par=4, **kwargs)


# -- accelerators ------------------------------------------------------------------------------------------------------

needs_gpu = pytest.mark.skipif(not _have_gpu(), reason="needs a GPU")


def _same_on_another_stream(expected, got, device):
    """Compare on a stream other than the one the copies ran on: ``load`` must have completed them."""
    with get_accelerator().stream(get_accelerator().Stream()):
        _same(expected, got, device)


@needs_gpu
@pytest.mark.parametrize("device", ["cuda", torch.device("cuda:0"), "cuda:1"])
def test_load_to_the_gpu(make_reader, tmp_path, device):
    if device == "cuda:1" and get_accelerator().device_count() < 2:
        pytest.skip("needs two GPUs")
    reader = make_reader(128 << 10)
    tensors = _tensors()
    path = _save(tmp_path, tensors)
    got = reader.load(path, device=device)
    _same_on_another_stream(_in_file_order(tensors), got, device)
    _same_as_load_file(path, got, device)
    assert reader.stat["bytes"] == _nbytes(tensors) and reader.dhandles is None


@needs_gpu
def test_one_reader_loads_to_the_host_and_the_gpu(make_reader, tmp_path):
    reader = make_reader(256 << 10)
    tensors = {"x": torch.randn(300_000), "y": torch.arange(1000)}
    path = _save(tmp_path, tensors)
    for device in ["cpu", "cuda:0", "cpu", "cuda:0"]:
        _same_on_another_stream(_in_file_order(tensors), reader.load(path, device=device), device)
    assert reader.llocked is None  # pinned by the accelerator
