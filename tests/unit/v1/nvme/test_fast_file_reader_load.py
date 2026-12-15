# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""``FastFileReader.load`` must return what ``torch.load`` returns, with the tensor bytes read by DeepNVMe."""
import errno
import io
import os
import pickle
import sys
import zipfile

import pytest
import torch

import deepspeed
from deepspeed.io import FastFileReader
from deepspeed.io import fast_file_reader
from deepspeed.ops.op_builder import AsyncIOBuilder


def _require_aio():
    if not deepspeed.ops.__compatible_ops__[AsyncIOBuilder.NAME]:
        pytest.skip("async_io op is not compatible on this system")
    if not sys.platform.startswith("linux"):
        pytest.skip("O_DIRECT and /proc/self/maps are Linux-only")


@pytest.fixture(params=[1, 4], ids=["par1", "par4"])
def reader(request):
    _require_aio()
    r = FastFileReader(par=request.param)
    yield r
    r.close()


@pytest.fixture
def fallbacks(monkeypatch):
    """The warnings of ``load`` that it fell back to ``torch.load``."""
    logged = []
    monkeypatch.setattr(fast_file_reader.logger, "warning", logged.append)
    return logged


def _object():
    base = torch.arange(50_000, dtype=torch.float32)
    return {
        "base": base,
        "view": base[100:2100],  # shares the storage of ``base``
        "t": base.view(250, 200).t(),  # non-contiguous
        "bf16": torch.randn(3001).to(torch.bfloat16),
        "i64": torch.arange(70_000, dtype=torch.int64),
        "bool": torch.rand(999) > 0.5,
        "empty": torch.empty(0),
        "scalar": torch.tensor(3.5),
        "nested": [{
            "a": torch.randn(17, 5)
        }, (torch.ones(4096, dtype=torch.uint8), 7, "text")],
        "n": 42,
    }


def _same(a, b):
    assert type(a) is type(b)
    if torch.is_tensor(a):
        assert a.dtype == b.dtype and a.shape == b.shape and a.stride() == b.stride() and a.device == b.device
        assert a.storage_offset() == b.storage_offset()
        if a.device.type != "meta":  # bitwise, as byteswapped values can be NaN
            assert torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8))
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            _same(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _same(x, y)
    else:
        assert a == b


def _unique_storage_tensors(obj):
    seen, out = set(), []

    def walk(x):
        if torch.is_tensor(x):
            ptr = x.untyped_storage().data_ptr()
            if x.untyped_storage().nbytes() and ptr not in seen:
                seen.add(ptr)
                out.append(x)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)

    walk(obj)
    return out


def _nbytes(obj):
    return sum(t.untyped_storage().nbytes() for t in _unique_storage_tensors(obj))


def _save(tmp_path, obj, name="ckpt.pt", **kwargs):
    path = str(tmp_path / name)
    torch.save(obj, path, **kwargs)
    return path


@pytest.mark.parametrize("window_bytes", [64 << 10, 1 << 20, 256 << 20])
def test_load_equals_torch_load_and_reads_with_deepnvme(reader, tmp_path, fallbacks, window_bytes):
    path = _save(tmp_path, _object())
    expected = torch.load(path)
    got = reader.load(path, window_bytes=window_bytes)
    _same(expected, got)
    # shared storages stay shared
    assert got["base"].untyped_storage().data_ptr() == got["view"].untyped_storage().data_ptr()
    assert got["base"].untyped_storage().data_ptr() == got["t"].untyped_storage().data_ptr()
    assert got["i64"].untyped_storage().data_ptr() != got["base"].untyped_storage().data_ptr()
    # the bytes went through DeepNVMe, not through torch.load's own fallback
    assert reader.stat["bytes"] == _nbytes(got) > 0
    assert fallbacks == []


def test_a_tensor_larger_than_the_window_is_read_in_pieces(reader, tmp_path):
    obj = {"x": torch.randn(300_000), "y": torch.randn(10_001)}
    path = _save(tmp_path, obj, "big.pt")
    _same(obj, reader.load(path, window_bytes=64 << 10))
    assert reader.stat["bytes"] == _nbytes(obj)


def test_one_reader_loads_again_with_larger_windows(reader, tmp_path):
    small, large = {"x": torch.randn(20_000)}, {"y": torch.randn(600_000), "z": torch.randn(3)}
    _same(small, reader.load(_save(tmp_path, small, "small.pt"), window_bytes=64 << 10))
    _same(large, reader.load(_save(tmp_path, large, "large.pt"), window_bytes=4 << 20))
    assert reader.stat["bytes"] == _nbytes(small) + _nbytes(large)


def test_a_module_loaded_without_weights_only(reader, tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.ReLU(), torch.nn.Linear(128, 10))
    path = _save(tmp_path, model, "module.pt")
    got = reader.load(path, weights_only=False)
    for a, b in zip(model.parameters(), got.parameters()):
        assert torch.equal(a, b)
    x = torch.randn(3, 64)
    assert torch.equal(model(x), got(x))
    assert reader.stat["bytes"] > 0


def test_weights_only_defaults_as_in_torch_load(reader, tmp_path, monkeypatch):
    model = torch.nn.Linear(8, 8)
    path = _save(tmp_path, model, "module.pt")
    with pytest.raises(pickle.UnpicklingError):
        reader.load(path)
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    assert torch.equal(reader.load(path).weight, model.weight)


def test_pickle_load_args_are_passed_to_torch_load(reader, tmp_path):
    path = _save(tmp_path, _object())
    _same(torch.load(path), reader.load(path, pickle_module=pickle, weights_only=False, encoding="latin1"))
    assert reader.stat["bytes"] > 0


def test_a_state_dict_is_loaded_with_weights_only(reader, tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.LayerNorm(32))
    path = _save(tmp_path, model.state_dict(), "sd.pt")
    _same(model.state_dict(), reader.load(path, map_location="cpu"))


def test_meta_tensors_are_not_read(reader, tmp_path, fallbacks):
    path = _save(tmp_path, _object())
    _same(torch.load(path, map_location="meta"), reader.load(path, map_location="meta"))
    assert reader.stat["bytes"] == 0 and fallbacks == []


# -- torch.load loads what load cannot ------------------------------------------------------------------------------


@pytest.mark.parametrize("map_location", [{"cpu": "cpu"}, lambda storage, location: storage])
def test_other_map_locations_use_torch_load(reader, tmp_path, fallbacks, map_location):
    path = _save(tmp_path, _object())
    _same(torch.load(path), reader.load(path, map_location=map_location))
    assert reader.stat["bytes"] == 0 and fallbacks == []


def test_the_legacy_format_is_loaded_by_torch_load(reader, tmp_path, fallbacks):
    path = _save(tmp_path, _object(), "legacy.pt", _use_new_zipfile_serialization=False)
    _same(torch.load(path), reader.load(path))
    assert reader.stat["bytes"] == 0 and len(fallbacks) == 1


def test_a_file_object_is_loaded_by_torch_load(reader, tmp_path):
    path = _save(tmp_path, _object())
    with open(path, "rb") as f:
        data = io.BytesIO(f.read())
    _same(torch.load(path), reader.load(data))
    assert reader.stat["bytes"] == 0


def test_another_byte_order_is_loaded_by_torch_load(reader, tmp_path, fallbacks, monkeypatch):
    obj = _object()
    path = _save(tmp_path, obj)
    monkeypatch.setattr(sys, "byteorder", "big" if sys.byteorder == "little" else "little")
    expected = torch.load(path)
    assert not torch.equal(expected["i64"], obj["i64"])  # torch byteswapped the tensors
    _same(expected, reader.load(path))
    assert reader.stat["bytes"] == 0 and len(fallbacks) == 1


def _without_byteorder_record(path, out):
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as dst:
        for info in src.infolist():
            if not info.filename.endswith("/byteorder"):
                dst.writestr(info.filename, src.read(info))
    return out


def test_the_default_byte_order_of_a_file_without_a_byteorder_record(reader, tmp_path, fallbacks):
    path = _without_byteorder_record(_save(tmp_path, _object()), str(tmp_path / "no_byteorder.pt"))
    other = torch.serialization.LoadEndianness.BIG if sys.byteorder == "little" else \
        torch.serialization.LoadEndianness.LITTLE
    previous = torch.serialization.get_default_load_endianness()
    torch.serialization.set_default_load_endianness(other)
    try:
        _same(torch.load(path), reader.load(path))
        assert reader.stat["bytes"] == 0 and len(fallbacks) == 1
        torch.serialization.set_default_load_endianness(torch.serialization.LoadEndianness.NATIVE)
        _same(torch.load(path), reader.load(path))
        assert reader.stat["bytes"] > 0 and len(fallbacks) == 1
    finally:
        torch.serialization.set_default_load_endianness(previous)


def test_a_file_system_without_o_direct_uses_torch_load(reader, tmp_path, fallbacks, monkeypatch):
    path = _save(tmp_path, _object())
    real_open = os.open

    def no_o_direct(file, flags, *args, **kwargs):
        if flags & os.O_DIRECT:
            raise OSError(errno.EINVAL, "O_DIRECT is not supported")
        return real_open(file, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", no_o_direct)
    _same(torch.load(path), reader.load(path))
    assert reader.stat["bytes"] == 0 and len(fallbacks) == 1


def test_a_storage_that_is_not_a_mapping_of_the_file_uses_torch_load(reader, tmp_path, fallbacks, monkeypatch):
    path = _save(tmp_path, _object())
    monkeypatch.setattr(fast_file_reader.FileMap, "offset", lambda self, ptr, nbytes: None)
    _same(torch.load(path), reader.load(path))
    assert reader.stat["bytes"] == 0 and len(fallbacks) == 1


# -- errors raise ---------------------------------------------------------------------------------------------------


def test_a_missing_file_raises_the_torch_load_error(reader, tmp_path, fallbacks):
    with pytest.raises(FileNotFoundError):
        reader.load(str(tmp_path / "missing.pt"))
    assert fallbacks == []


class _Unsafe:
    pass


def test_weights_only_rejects_an_unsafe_global_without_falling_back(reader, tmp_path, fallbacks):
    path = _save(tmp_path, {"x": torch.ones(3), "obj": _Unsafe()})
    with pytest.raises(pickle.UnpicklingError):
        reader.load(path, weights_only=True)
    assert fallbacks == []


@pytest.mark.parametrize("error", [MemoryError, torch.OutOfMemoryError])
def test_running_out_of_memory_is_not_retried(reader, tmp_path, fallbacks, monkeypatch, error):
    path = _save(tmp_path, _object())

    def offset(self, ptr, nbytes):
        raise error("out of memory")

    monkeypatch.setattr(fast_file_reader.FileMap, "offset", offset)
    with pytest.raises(error):
        reader.load(path)
    assert fallbacks == []


def _fail_third_read(reader, monkeypatch):
    """The third window's read fails while the first window's copies may still run."""
    real, calls = reader._submit, []

    def submit(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("injected read failure")
        return real(*args, **kwargs)

    monkeypatch.setattr(reader, "_submit", submit)


def _devices():
    return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _devices())
def test_a_failed_read_raises_and_the_reader_still_works(reader, tmp_path, monkeypatch, device):
    obj = {"x": torch.randn(200_000), "y": torch.randn(70_000)}
    path = _save(tmp_path, obj)
    _fail_third_read(reader, monkeypatch)
    with pytest.raises(RuntimeError, match="injected read failure"):
        reader.load(path, map_location=device, window_bytes=64 << 10)
    monkeypatch.undo()
    _same(torch.load(path, map_location=device), reader.load(path, map_location=device, window_bytes=64 << 10))


# -- accelerators ---------------------------------------------------------------------------------------------------

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _same_on_another_stream(expected, got):
    """Compare on a stream other than the one the copies ran on: ``load`` must have completed them."""
    with torch.cuda.stream(torch.cuda.Stream()):
        _same(expected, got)


@needs_gpu
@pytest.mark.parametrize("map_location", ["cuda", torch.device("cuda:0"), "cuda:1", None])
def test_load_to_the_gpu(reader, tmp_path, fallbacks, map_location):
    if map_location == "cuda:1" and torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    obj = _object()
    if map_location is None:  # saved from the GPU, loaded back to it
        obj = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in obj.items() if k != "nested"}
    path = _save(tmp_path, obj, "gpu.pt")
    expected = torch.load(path, map_location=map_location)
    torch.cuda.synchronize()
    got = reader.load(path, map_location=map_location, window_bytes=64 << 10)
    _same_on_another_stream(expected, got)
    assert reader.stat["bytes"] > 0 and fallbacks == []


@needs_gpu
def test_storages_saved_from_the_host_and_the_gpu_load_back_to_each(reader, tmp_path, fallbacks):
    obj = {"cpu": torch.randn(40_000), "gpu": torch.randn(50_000, device="cuda"), "cpu2": torch.arange(30_000)}
    path = _save(tmp_path, obj, "mixed.pt")
    got = reader.load(path, window_bytes=256 << 10)  # windows hold host and GPU storages together
    _same_on_another_stream(obj, got)
    assert reader.stat["bytes"] == _nbytes(obj) and fallbacks == []


@needs_gpu
def test_one_reader_loads_to_the_host_and_the_gpu(reader, tmp_path):
    obj = {"x": torch.randn(300_000)}
    path = _save(tmp_path, obj)
    for device in ["cpu", "cuda", "cpu", "cuda"]:
        _same_on_another_stream(torch.load(path, map_location=device),
                                reader.load(path, map_location=device, window_bytes=128 << 10))
