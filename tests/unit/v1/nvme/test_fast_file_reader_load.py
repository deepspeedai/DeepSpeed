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
from deepspeed.accelerator import get_accelerator
from deepspeed.io import FastFileReader
from deepspeed.io import fast_file_reader
from deepspeed.ops.op_builder import AsyncIOBuilder


def _require_aio():
    if not deepspeed.ops.__compatible_ops__[AsyncIOBuilder.NAME]:
        pytest.skip("async_io op is not compatible on this system")
    if not sys.platform.startswith("linux"):
        pytest.skip("O_DIRECT and /proc/self/maps are Linux-only")


@pytest.fixture(params=[1, 4], ids=["par1", "par4"])
def make_reader(request):
    """``make_reader(load_buffer_bytes, double_buffer)``: readers that the fixture closes."""
    _require_aio()
    readers = []

    def make(load_buffer_bytes=8 << 20, double_buffer=True):
        readers.append(
            FastFileReader(par=request.param, load_buffer_bytes=load_buffer_bytes, double_buffer=double_buffer))
        return readers[-1]

    yield make
    for r in readers:
        r.close()


@pytest.fixture
def reader(make_reader):
    return make_reader()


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


def _have_gpu():
    return get_accelerator().device_name() == "cuda" and get_accelerator().is_available()


def _devices():
    return ["cpu"] + (["cuda"] if _have_gpu() else [])


@pytest.mark.parametrize("load_buffer_bytes", [128 << 10, 2 << 20, fast_file_reader.LOAD_BUFFER_BYTES])
def test_load_equals_torch_load_and_reads_with_deepnvme(make_reader, tmp_path, load_buffer_bytes):
    reader = make_reader(load_buffer_bytes)
    path = _save(tmp_path, _object())
    expected = torch.load(path)
    got = reader.load(path)
    _same(expected, got)
    # shared storages stay shared
    assert got["base"].untyped_storage().data_ptr() == got["view"].untyped_storage().data_ptr()
    assert got["base"].untyped_storage().data_ptr() == got["t"].untyped_storage().data_ptr()
    assert got["i64"].untyped_storage().data_ptr() != got["base"].untyped_storage().data_ptr()
    # the bytes went through DeepNVMe
    assert reader.stat["bytes"] == _nbytes(got) > 0


def _buffer_sizes(reader, monkeypatch):
    """The buffer size that each read of a window asks for."""
    real, sizes = reader._submit, []

    def submit(handle, buf, npbuf, ensure, jobs):

        def record(nbytes):
            sizes.append(nbytes)
            ensure(nbytes)

        return real(handle, buf, npbuf, record, jobs)

    monkeypatch.setattr(reader, "_submit", submit)
    return sizes


def _buffers(reader):
    return [b.data_ptr() for b in reader.lbuf]


def test_a_tensor_larger_than_the_window_is_read_in_pieces(make_reader, tmp_path, monkeypatch):
    reader = make_reader(128 << 10)
    sizes = _buffer_sizes(reader, monkeypatch)
    obj = {"x": torch.randn(300_000), "y": torch.randn(10_001)}
    path = _save(tmp_path, obj, "big.pt")
    _same(obj, reader.load(path))
    assert reader.stat["bytes"] == _nbytes(obj)
    assert len(sizes) > _nbytes(obj) // reader.lwin and max(sizes) <= reader.lwin


def test_one_reader_loads_again_into_the_same_buffers(make_reader, tmp_path):
    reader = make_reader(128 << 10)
    small, large = {"x": torch.randn(20_000)}, {"y": torch.randn(600_000), "z": torch.randn(3)}
    _same(small, reader.load(_save(tmp_path, small, "small.pt")))
    buffers = _buffers(reader)
    assert all(p % 4096 == 0 for p in buffers)  # DeepNVMe reads into page-aligned buffers directly
    _same(large, reader.load(_save(tmp_path, large, "large.pt")))
    assert _buffers(reader) == buffers
    assert reader.stat["bytes"] == _nbytes(small) + _nbytes(large)


@pytest.mark.parametrize("double_buffer", [True, False])
@pytest.mark.parametrize("device", _devices())
def test_single_and_double_buffering_give_the_same_result(make_reader, tmp_path, device, double_buffer):
    reader = make_reader(128 << 10, double_buffer)
    obj = dict(_object(), big=torch.randn(150_000))
    path = _save(tmp_path, obj)
    _same(torch.load(path, map_location=device), reader.load(path, map_location=device))
    assert len(reader.lbuf) == (2 if double_buffer else 1) and reader.stat["bytes"] == _nbytes(obj)


def test_tiny_windows_hold_many_small_tensors_without_growing(make_reader, tmp_path, monkeypatch):
    reader = make_reader(2 * 4 * 16384)  # windows of 4 units of par 4
    sizes = _buffer_sizes(reader, monkeypatch)
    obj = {f"t{k}": torch.randn(k * 37 + 1) for k in range(300)}
    obj["big"] = torch.randn(70_001)
    path = _save(tmp_path, obj)
    _same(torch.load(path), reader.load(path))
    buffers = _buffers(reader)
    _same(torch.load(path), reader.load(path))
    assert _buffers(reader) == buffers
    assert max(sizes) <= reader.lwin and reader.stat["bytes"] == 2 * _nbytes(obj)


def _raw(tmp_path, nbytes):
    data = torch.randint(0, 256, (nbytes, ), dtype=torch.uint8)
    path = str(tmp_path / "raw.bin")
    data.numpy().tofile(path)
    return path, data


def _fill(reader, path, data, ranges):
    """``ranges`` of the file ``path`` (holding ``data``) read by ``load``'s windows into storages of their own."""
    items = [(off, n, torch.UntypedStorage(n)) for off, n in ranges]
    reader._fill(path, items)
    for off, n, storage in items:
        assert torch.equal(torch.empty(0, dtype=torch.uint8).set_(storage, 0, (n, )), data[off:off + n])
    assert reader.stat["bytes"] == sum(n for _, n in ranges)


def test_ranges_close_together_and_far_apart_fit_tiny_windows(make_reader, tmp_path, monkeypatch):
    reader = make_reader(2 * 4 * 16384)
    sizes = _buffer_sizes(reader, monkeypatch)
    size = (6 << 20) + 1234
    path, data = _raw(tmp_path, size)
    ranges = [(100 + 1000 * k, 700) for k in range(50)]  # unaligned and merged into shared reads
    ranges += [((3 << 20) - 5, 3 * 4096 + 11), ((3 << 20) + (600 << 10), 200_000)]  # far from those, close together
    ranges += [((5 << 20) + 4095, 1), ((5 << 20) + (2 << 10), 300)]  # within one block
    _fill(reader, path, data, ranges)
    assert len(sizes) > 1 and max(sizes) <= reader.lwin


@pytest.mark.parametrize("nbytes", [70_001, 4096 * 4 - 3, 5])
def test_an_unaligned_range_that_ends_at_the_end_of_the_file(make_reader, tmp_path, nbytes):
    reader = make_reader(2 * 4 * 16384)
    size = (1 << 20) + 1234
    path, data = _raw(tmp_path, size)
    _fill(reader, path, data, [(4097, 3000), (size - nbytes, nbytes)])


@pytest.mark.parametrize("kwargs",
                         [dict(load_buffer_bytes=3 * 4 * 4096),
                          dict(load_buffer_bytes=7 * 4096, double_buffer=False)])
def test_too_small_load_buffers_raise(kwargs):
    with pytest.raises(ValueError, match="load_buffer_bytes"):
        FastFileReader(par=4, **kwargs)


def test_load_after_close_allocates_the_buffers_again(make_reader, tmp_path):
    reader = make_reader(128 << 10)
    path = _save(tmp_path, _object())
    _same(torch.load(path), reader.load(path))
    reader.close()
    assert reader.lbuf is None
    _same(torch.load(path), reader.load(path))
    assert len(reader.lbuf) == 2


def _thp_eligible(address):
    """THPeligible of the mapping that holds ``address``; None if the kernel does not report it."""
    in_mapping = False
    with open("/proc/self/smaps") as f:
        for line in f:
            first = line.split()[0]
            if first.endswith(":"):
                if in_mapping and first == "THPeligible:":
                    return int(line.split()[1])
            else:
                low, high = (int(x, 16) for x in first.split("-"))
                in_mapping = low <= address < high
    return None


def test_large_host_tensors_are_loaded_into_huge_page_memory(make_reader, tmp_path):
    """First-touch faults of 4 KiB pages limit host loads, so the destinations must be eligible for huge pages."""
    with open("/sys/kernel/mm/transparent_hugepage/enabled") as f:
        if "[never]" in f.read():
            pytest.skip("transparent huge pages are disabled")
    reader = make_reader()
    path = _save(tmp_path, {"x": torch.randn(16 << 20)})
    x = reader.load(path)["x"]
    eligible = _thp_eligible(x.data_ptr() + x.nbytes // 2)
    if eligible is None:
        pytest.skip("the kernel does not report THPeligible")
    assert eligible == 1


@pytest.fixture
def torch_threads():
    """Sets torch's thread count to 8 for a test, and records every later ``set_num_threads`` call."""
    original, calls, real = torch.get_num_threads(), [], torch.set_num_threads
    torch.set_num_threads(8)

    def record(n):
        calls.append(n)
        real(n)

    torch.set_num_threads = record
    yield calls
    torch.set_num_threads = real
    real(original)


@pytest.mark.parametrize("cpus", [100, 16, 12, 10, 2])
def test_host_copies_leave_a_core_for_each_deepnvme_thread(make_reader, tmp_path, monkeypatch, torch_threads, cpus):
    """With 8 torch threads, 2 * par DeepNVMe threads and ``cpus`` allowed CPUs, the copies use
    ``max(4, cpus - 2 * par)`` threads when that is fewer than 8, and torch's setting is restored after the load."""
    reader = make_reader()
    path = _save(tmp_path, _object())
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(cpus)))
    cap = max(fast_file_reader._MIN_COPY_THREADS, cpus - len(reader.handles) * reader.par)
    _same(torch.load(path), reader.load(path))
    assert torch_threads == ([cap, 8] if cap < 8 else [])
    assert torch.get_num_threads() == 8


def test_a_failed_host_load_restores_the_torch_threads(make_reader, tmp_path, monkeypatch, torch_threads):
    reader = make_reader()
    path = _save(tmp_path, _object())
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(6)))  # a cap of 4 for par 1 and par 4

    def fail(*args, **kwargs):
        raise RuntimeError("injected")

    monkeypatch.setattr(reader, "_submit", fail)
    with pytest.raises(RuntimeError, match="injected"):
        reader.load(path)
    assert torch_threads[-1] == 8 and torch.get_num_threads() == 8


@pytest.mark.skipif(not _have_gpu(), reason="needs an accelerator")
def test_device_copies_do_not_change_the_torch_threads(make_reader, tmp_path, monkeypatch, torch_threads):
    reader = make_reader()
    path = _save(tmp_path, _object())
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(6)))
    reader.load(path, map_location=get_accelerator().device_name())
    assert torch_threads == []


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


def test_meta_tensors_are_not_read(reader, tmp_path):
    path = _save(tmp_path, _object())
    _same(torch.load(path, map_location="meta"), reader.load(path, map_location="meta"))
    assert reader.stat["bytes"] == 0


# -- what load cannot read raises, before it reads anything ------------------------------------------------------------


def _raises_early(reader, match, exception, *args, **kwargs):
    with pytest.raises(exception, match=match):
        reader.load(*args, **kwargs)
    assert reader.stat["bytes"] == 0


@pytest.mark.parametrize("map_location", [{"cpu": "cpu"}, lambda storage, location: storage, 3])
def test_other_map_locations_raise(reader, tmp_path, map_location):
    path = _save(tmp_path, _object())
    _raises_early(reader, "map_location", TypeError, path, map_location=map_location)


def test_the_legacy_format_raises(reader, tmp_path):
    path = _save(tmp_path, _object(), "legacy.pt", _use_new_zipfile_serialization=False)
    _raises_early(reader, "zipfile format", ValueError, path)


def test_a_file_object_raises(reader, tmp_path):
    path = _save(tmp_path, _object())
    with open(path, "rb") as f:
        data = io.BytesIO(f.read())
    _raises_early(reader, "file name", TypeError, data)


def test_another_byte_order_raises(reader, tmp_path, monkeypatch):
    path = _save(tmp_path, _object())
    monkeypatch.setattr(sys, "byteorder", "big" if sys.byteorder == "little" else "little")
    _raises_early(reader, "endian", NotImplementedError, path)


def _without_byteorder_record(path, out):
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as dst:
        for info in src.infolist():
            if not info.filename.endswith("/byteorder"):
                dst.writestr(info.filename, src.read(info))
    return out


def test_the_default_byte_order_of_a_file_without_a_byteorder_record(reader, tmp_path):
    path = _without_byteorder_record(_save(tmp_path, _object()), str(tmp_path / "no_byteorder.pt"))
    other = torch.serialization.LoadEndianness.BIG if sys.byteorder == "little" else \
        torch.serialization.LoadEndianness.LITTLE
    previous = torch.serialization.get_default_load_endianness()
    torch.serialization.set_default_load_endianness(other)
    try:
        _raises_early(reader, "endian", NotImplementedError, path)
        torch.serialization.set_default_load_endianness(torch.serialization.LoadEndianness.NATIVE)
        _same(torch.load(path), reader.load(path))
        assert reader.stat["bytes"] > 0
    finally:
        torch.serialization.set_default_load_endianness(previous)


def test_a_file_system_without_o_direct_raises(reader, tmp_path, monkeypatch):
    path = _save(tmp_path, _object())
    real_open = os.open

    def no_o_direct(file, flags, *args, **kwargs):
        if flags & os.O_DIRECT:
            raise OSError(errno.EINVAL, "Invalid argument")
        return real_open(file, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", no_o_direct)
    _raises_early(reader, "O_DIRECT", OSError, path)


def test_torch_older_than_2_9_raises(reader, tmp_path, monkeypatch):
    path = _save(tmp_path, _object())
    monkeypatch.setattr(fast_file_reader, "required_torch_version", lambda **kwargs: False)
    _raises_early(reader, "torch 2.9", RuntimeError, path)


def test_a_storage_that_is_not_a_mapping_of_the_file_raises(reader, tmp_path, monkeypatch):
    path = _save(tmp_path, _object())
    monkeypatch.setattr(fast_file_reader.FileMap, "offset", lambda self, ptr, nbytes: None)
    _raises_early(reader, "not a mapping", RuntimeError, path)


def test_a_tensor_torch_cannot_rebuild_with_a_map_location_hook_raises(reader, tmp_path, monkeypatch):
    path = _save(tmp_path, _object())

    def unsupported(*args, **kwargs):
        raise RuntimeError("Callable map_location not supported with _rebuild_wrapper_subclass")

    monkeypatch.setattr(torch, "load", unsupported)
    _raises_early(reader, "Callable map_location", RuntimeError, path)


# -- errors raise ---------------------------------------------------------------------------------------------------


def test_a_missing_file_raises(reader, tmp_path):
    _raises_early(reader, "missing.pt", FileNotFoundError, str(tmp_path / "missing.pt"))


class _Unsafe:
    pass


def test_weights_only_rejects_an_unsafe_global(reader, tmp_path):
    path = _save(tmp_path, {"x": torch.ones(3), "obj": _Unsafe()})
    with pytest.raises(pickle.UnpicklingError):
        reader.load(path, weights_only=True)


@pytest.mark.parametrize("error", [MemoryError, torch.OutOfMemoryError])
def test_running_out_of_memory_raises(reader, tmp_path, monkeypatch, error):
    path = _save(tmp_path, _object())

    def offset(self, ptr, nbytes):
        raise error("out of memory")

    monkeypatch.setattr(fast_file_reader.FileMap, "offset", offset)
    with pytest.raises(error):
        reader.load(path)


def _fail_read(reader, monkeypatch, call):
    """The ``call``-th window's read fails while the reads queued before it are in flight."""
    real, calls = reader._submit, []

    def submit(*args, **kwargs):
        calls.append(1)
        if len(calls) == call:
            raise RuntimeError("injected read failure")
        return real(*args, **kwargs)

    monkeypatch.setattr(reader, "_submit", submit)


@pytest.mark.parametrize("double_buffer, call", [(True, 2), (True, 3), (True, 6), (False, 2), (False, 4)])
@pytest.mark.parametrize("device", _devices())
def test_a_failed_read_raises_and_the_reader_still_works(make_reader, tmp_path, monkeypatch, device, double_buffer,
                                                         call):
    reader = make_reader(128 << 10, double_buffer)
    obj = {"x": torch.randn(200_000), "y": torch.randn(70_000)}
    path = _save(tmp_path, obj)
    _fail_read(reader, monkeypatch, call)
    with pytest.raises(RuntimeError, match="injected read failure"):
        reader.load(path, map_location=device)
    monkeypatch.undo()
    _same(torch.load(path, map_location=device), reader.load(path, map_location=device))


# -- accelerators ---------------------------------------------------------------------------------------------------

needs_gpu = pytest.mark.skipif(not _have_gpu(), reason="needs a GPU")


def _same_on_another_stream(expected, got):
    """Compare on a stream other than the one the copies ran on: ``load`` must have completed them."""
    with get_accelerator().stream(get_accelerator().Stream()):
        _same(expected, got)


@needs_gpu
@pytest.mark.parametrize("map_location", ["cuda", torch.device("cuda:0"), "cuda:1", None])
def test_load_to_the_gpu(make_reader, tmp_path, map_location):
    if map_location == "cuda:1" and get_accelerator().device_count() < 2:
        pytest.skip("needs two GPUs")
    reader = make_reader(128 << 10)
    obj = _object()
    if map_location is None:  # saved from the GPU, loaded back to it
        obj = {
            k: (v.to(get_accelerator().device_name()) if torch.is_tensor(v) else v)
            for k, v in obj.items() if k != "nested"
        }
    path = _save(tmp_path, obj, "gpu.pt")
    expected = torch.load(path, map_location=map_location)
    get_accelerator().synchronize()
    got = reader.load(path, map_location=map_location)
    _same_on_another_stream(expected, got)
    assert reader.stat["bytes"] > 0


@needs_gpu
@pytest.mark.parametrize("double_buffer", [True, False])
def test_storages_saved_from_the_host_and_the_gpu_load_back_to_each(make_reader, tmp_path, double_buffer):
    reader = make_reader(512 << 10, double_buffer)  # windows hold host and GPU storages together
    obj = {"cpu": torch.randn(40_000), "gpu": torch.randn(50_000, device="cuda"), "cpu2": torch.arange(30_000)}
    path = _save(tmp_path, obj, "mixed.pt")
    _same_on_another_stream(obj, reader.load(path))
    assert reader.stat["bytes"] == _nbytes(obj)


@needs_gpu
def test_one_reader_loads_to_the_host_and_the_gpu(make_reader, tmp_path):
    reader = make_reader(256 << 10)
    obj = {"x": torch.randn(300_000)}
    path = _save(tmp_path, obj)
    for device in ["cpu", "cuda", "cpu", "cuda"]:
        _same_on_another_stream(torch.load(path, map_location=device), reader.load(path, map_location=device))
    assert reader.llocked is None  # pinned by the accelerator
    assert all(b.is_pinned() and b.data_ptr() % 4096 == 0 for b in reader.lbuf)
