# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""``FastFileReader.load`` must return what ``torch.load`` returns, with the tensor bytes read by DeepNVMe."""
import sys

import pytest
import torch

import deepspeed
from deepspeed.io import FastFileReader
from deepspeed.ops.op_builder import AsyncIOBuilder


def _require_aio():
    if not deepspeed.ops.__compatible_ops__[AsyncIOBuilder.NAME]:
        pytest.skip("async_io op is not compatible on this system")
    if not sys.platform.startswith("linux"):
        pytest.skip("O_DIRECT and /proc/self/maps are Linux-only")


@pytest.fixture
def reader():
    _require_aio()
    r = FastFileReader(par=1)
    yield r
    r.close()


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
        assert torch.equal(a, b)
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


@pytest.mark.parametrize("window_bytes", [64 << 10, 1 << 20, 256 << 20])
def test_load_equals_torch_load_and_reads_with_deepnvme(reader, tmp_path, window_bytes):
    path = str(tmp_path / "ckpt.pt")
    torch.save(_object(), path)
    expected = torch.load(path)
    got = reader.load(path, window_bytes=window_bytes)
    _same(expected, got)
    # shared storages stay shared
    assert got["base"].untyped_storage().data_ptr() == got["view"].untyped_storage().data_ptr()
    assert got["base"].untyped_storage().data_ptr() == got["t"].untyped_storage().data_ptr()
    assert got["i64"].untyped_storage().data_ptr() != got["base"].untyped_storage().data_ptr()
    # the bytes went through DeepNVMe, not through torch.load's own fallback
    nbytes = sum(s.untyped_storage().nbytes() for s in _unique_storage_tensors(got))
    assert reader.stat["bytes"] == nbytes > 0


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


def test_a_tensor_larger_than_the_window_is_read_in_pieces(reader, tmp_path):
    path = str(tmp_path / "big.pt")
    obj = {"x": torch.randn(300_000), "y": torch.randn(10_001)}
    torch.save(obj, path)
    got = reader.load(path, window_bytes=64 << 10)
    _same(obj, got)
    assert reader.stat["bytes"] == sum(t.untyped_storage().nbytes() for t in obj.values())


def test_a_module_loaded_without_weights_only(reader, tmp_path):
    path = str(tmp_path / "module.pt")
    model = torch.nn.Sequential(torch.nn.Linear(64, 128), torch.nn.ReLU(), torch.nn.Linear(128, 10))
    torch.save(model, path)
    got = reader.load(path, weights_only=False)
    for a, b in zip(model.parameters(), got.parameters()):
        assert torch.equal(a, b)
    x = torch.randn(3, 64)
    assert torch.equal(model(x), got(x))
    assert reader.stat["bytes"] > 0


def test_a_state_dict_is_loaded_with_weights_only(reader, tmp_path):
    path = str(tmp_path / "sd.pt")
    model = torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.LayerNorm(32))
    torch.save(model.state_dict(), path)
    _same(model.state_dict(), reader.load(path, map_location="cpu"))


@pytest.mark.parametrize("map_location", [{"cpu": "cpu"}, lambda storage, location: storage])
def test_other_map_locations_use_torch_load(reader, tmp_path, map_location):
    path = str(tmp_path / "ckpt.pt")
    torch.save(_object(), path)
    _same(torch.load(path), reader.load(path, map_location=map_location))
    assert reader.stat["bytes"] == 0


def test_the_legacy_format_is_loaded_by_torch_load(reader, tmp_path):
    path = str(tmp_path / "legacy.pt")
    torch.save(_object(), path, _use_new_zipfile_serialization=False)
    _same(torch.load(path), reader.load(path))
    assert reader.stat["bytes"] == 0


def test_a_missing_file_raises_the_torch_load_error(reader, tmp_path):
    with pytest.raises(FileNotFoundError):
        reader.load(str(tmp_path / "missing.pt"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("map_location", ["cuda", torch.device("cuda:0"), None])
def test_load_to_the_gpu(reader, tmp_path, map_location):
    path = str(tmp_path / "gpu.pt")
    obj = _object()
    if map_location is None:  # saved from the GPU, loaded back to it
        obj = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in obj.items() if k != "nested"}
    torch.save(obj, path)
    expected = torch.load(path, map_location=map_location)
    got = reader.load(path, map_location=map_location, window_bytes=64 << 10)
    torch.cuda.synchronize()
    _same(expected, got)
    assert reader.stat["bytes"] > 0
