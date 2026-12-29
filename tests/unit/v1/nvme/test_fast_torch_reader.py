# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""``FastTorchReader.load`` must return what ``torch.load`` returns, with the tensor bytes read by DeepNVMe through a
``FastFileReader``; ``FastTorchReader`` exposes only ``load`` and ``close``."""
import errno
import io
import os
import pathlib
import pickle
import resource
import sys
import zipfile

import pytest
import torch

import deepspeed
from deepspeed.accelerator import get_accelerator
from deepspeed.io import FastFileReader, FastTorchReader
from deepspeed.io import fast_file_reader, fast_torch_reader
from deepspeed.ops.op_builder import AsyncIOBuilder
from deepspeed.utils.torch import required_torch_version

_HAVE_LOAD = required_torch_version(min_version=2.9)
needs_load = pytest.mark.skipif(not _HAVE_LOAD, reason="FastTorchReader.load needs torch 2.9")


def _require_aio():
    if not deepspeed.ops.__compatible_ops__[AsyncIOBuilder.NAME]:
        pytest.skip("async_io op is not compatible on this system")
    if not sys.platform.startswith("linux"):
        pytest.skip("O_DIRECT and /proc/self/maps are Linux-only")


class _Reader:
    """A ``FastFileReader`` whose ``load`` is that of a ``FastTorchReader`` reading with it: the tests check ``load``,
    and look at the state of the reader under it (``stat``, buffers, handles) through the same object."""

    def __init__(self, **kwargs):
        object.__setattr__(self, "file", FastFileReader(**kwargs))
        object.__setattr__(self, "torch", FastTorchReader(reader=self.file))

    def load(self, *args, **kwargs):
        if not _HAVE_LOAD:
            pytest.skip("FastTorchReader.load needs torch 2.9")
        return self.torch.load(*args, **kwargs)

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


@pytest.mark.parametrize("window_bytes", [128 << 10, 2 << 20, fast_file_reader.WINDOW_BYTES])
def test_load_equals_torch_load_and_reads_with_deepnvme(make_reader, tmp_path, window_bytes):
    reader = make_reader(window_bytes)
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


class _BytesPath:
    """An ``os.PathLike`` whose ``__fspath__`` returns ``bytes``, which ``torch.load`` takes as a file name."""

    def __init__(self, path):
        self._path = os.fsencode(path)

    def __fspath__(self):
        return self._path


def test_path_like_names_load_as_their_file(reader, tmp_path):
    path = _save(tmp_path, _object())
    expected = torch.load(path)
    for name in (pathlib.Path(path), _BytesPath(path)):
        _same(expected, reader.load(name))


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
    """``ranges`` of the file ``path`` (holding ``data``) read by a batch into host storages of their own, through the
    windows (none of the ranges is as large as ``direct_min_bytes``)."""
    assert all(n < reader.direct_min_bytes for _, n in ranges)
    batch = reader.batch(path)
    items = [(off, n, batch.add(off, n, "cpu")) for off, n in ranges]
    batch.read()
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


def test_overlapping_ranges_fit_tiny_windows(make_reader, tmp_path, monkeypatch):
    """``load`` never asks for overlapping ranges, but ``batch`` takes ranges of any file."""
    reader = make_reader(2 * 4 * 16384)
    sizes = _buffer_sizes(reader, monkeypatch)
    path, data = _raw(tmp_path, 1 << 20)
    _fill(reader, path, data, [(0, 200_000), (1000, 100), (150_000, 70_000)])
    assert max(sizes) <= reader.lwin


@pytest.mark.parametrize("nbytes", [70_001, 4096 * 4 - 3, 5])
def test_an_unaligned_range_that_ends_at_the_end_of_the_file(make_reader, tmp_path, nbytes):
    reader = make_reader(2 * 4 * 16384)
    size = (1 << 20) + 1234
    path, data = _raw(tmp_path, size)
    _fill(reader, path, data, [(4097, 3000), (size - nbytes, nbytes)])


@pytest.mark.parametrize("kwargs", [dict(window_bytes=3 * 4 * 4096), dict(window_bytes=7 * 4096, double_buffer=False)])
def test_too_small_load_buffers_raise(kwargs):
    with pytest.raises(ValueError, match="window_bytes"):
        FastFileReader(par=4, **kwargs)


def test_load_after_close_allocates_the_buffers_again(make_reader, tmp_path):
    reader = make_reader(128 << 10)
    path = _save(tmp_path, _object())
    _same(torch.load(path), reader.load(path))
    reader.close()
    assert reader.lbuf is None
    _same(torch.load(path), reader.load(path))
    assert len(reader.lbuf) == 2


# -- host storages that are read straight into their memory ------------------------------------------------------------


@pytest.mark.parametrize("direct_par", [1, 3, 16])
def test_direct_reads_equal_torch_load(make_reader, tmp_path, direct_par):
    """Every host storage is read directly (``direct_min_bytes=1``): odd sizes, shared storages, and tensors at the end
    of the file, where the read is rounded up past it."""
    reader = make_reader(direct_min_bytes=1, direct_par=direct_par)
    obj = dict(_object(), big=torch.randn(150_001), tail=torch.arange(5, dtype=torch.uint8))
    path = _save(tmp_path, obj)
    got = reader.load(path)
    _same(torch.load(path), got)
    assert got["base"].untyped_storage().data_ptr() == got["view"].untyped_storage().data_ptr()
    assert reader.stat["bytes"] == _nbytes(got) > 0
    assert reader.dhandles is not None
    _same(got, reader.load(path))  # and again


@pytest.mark.parametrize("direct_par,depth", [(1, 128), (16, 32), (64, 8)])
def test_direct_handles_ask_for_the_events_they_use(make_reader, tmp_path, direct_par, depth):
    """Each thread of a handle has an AIO context of ``queue_depth`` events, counted against ``fs.aio-max-nr`` for the
    whole machine. The handles of direct reads need their share of a batch (512 MiB / threads / block size) per thread,
    not the 128 of the others: 16 threads of 128 events each made eight ranks with two readers run out.

    The test reads the depth back from the handles because that is what a handle asks the kernel for; the events in use
    are machine-wide (``/proc/sys/fs/aio-nr``), shared with every other test and process, so they cannot be asserted."""
    reader = make_reader(direct_min_bytes=1, direct_par=direct_par)
    path = _save(tmp_path, dict(big=torch.randn(150_001)))
    _same(torch.load(path), reader.load(path))
    assert [h.get_queue_depth() for h in reader.dhandles] == [depth, depth]
    assert [h.get_queue_depth() for h in reader.handles] == [reader.queue_depth] * 2


def test_direct_reads_give_storages_of_exactly_their_size(make_reader, tmp_path):
    reader = make_reader(direct_min_bytes=1)
    obj = {"a": torch.randn(1001), "b": torch.randn(70_001), "c": torch.arange(3, dtype=torch.int16)}
    got = reader.load(_save(tmp_path, obj))
    for k, v in obj.items():
        assert got[k].untyped_storage().nbytes() == v.untyped_storage().nbytes()
    # the loaded tensors are ordinary tensors: they can be modified, copied, saved and loaded again
    got["a"].add_(1)
    assert torch.equal(got["a"], obj["a"] + 1)
    copy = got["b"].clone()
    assert torch.equal(copy, obj["b"])
    resaved = _save(tmp_path, got, "resaved.pt")
    _same(got, torch.load(resaved))
    if _have_gpu():
        assert torch.equal(got["b"].pin_memory().cpu(), obj["b"])
    del got  # frees the mappings


def test_only_large_host_storages_are_read_directly(make_reader, tmp_path):
    reader = make_reader(direct_min_bytes=200_000)
    obj = {"small": torch.randn(1000), "large": torch.randn(100_000)}
    path = _save(tmp_path, obj)
    _same(obj, reader.load(path))
    assert reader.stat["bytes"] == _nbytes(obj)
    reader = make_reader(direct_min_bytes=0)  # none
    _same(obj, reader.load(path))
    assert reader.dhandles is None


@pytest.mark.skipif(not _have_gpu(), reason="needs an accelerator")
def test_device_storages_are_not_read_directly(make_reader, tmp_path):
    reader = make_reader(direct_min_bytes=1)
    path = _save(tmp_path, _object())
    _same(torch.load(path, map_location=get_accelerator().device_name()),
          reader.load(path, map_location=get_accelerator().device_name()))
    assert reader.dhandles is None


def test_a_failed_direct_read_raises_and_the_reader_still_works(make_reader, tmp_path):
    reader = make_reader(direct_min_bytes=1)
    path = _save(tmp_path, _object())
    _same(torch.load(path), reader.load(path))

    class Failing:

        def async_pread(self, *args):
            return 1

        def wait(self):
            return 0

    real, reader.dhandles = reader.dhandles, [Failing(), Failing()]
    with pytest.raises(RuntimeError, match="could not submit"):
        reader.load(path)
    reader.dhandles = real
    _same(torch.load(path), reader.load(path))


def test_a_direct_read_that_fails_on_completion_raises_and_the_reader_still_works(make_reader, tmp_path):
    reader = make_reader(direct_min_bytes=1)
    path = _save(tmp_path, _object())
    _same(torch.load(path), reader.load(path))

    class FailingWait:
        """Completes the reads, then raises: what a handle's ``wait`` does when a read failed."""

        def __init__(self, handle):
            self.handle = handle

        def async_pread(self, *args):
            return self.handle.async_pread(*args)

        def wait(self):
            self.handle.wait()
            raise RuntimeError("injected failed read")

    real = reader.dhandles
    reader.dhandles = [FailingWait(h) for h in real]
    with pytest.raises(RuntimeError, match="injected failed read"):
        reader.load(path)
    reader.dhandles = real
    _same(torch.load(path), reader.load(path))


def test_a_direct_read_of_a_large_tensor_in_many_batches(make_reader, tmp_path, monkeypatch):
    monkeypatch.setattr(fast_file_reader, "_DIRECT_BATCH_OPS", 2)
    reader = make_reader(direct_min_bytes=1)
    obj = {f"t{k}": torch.randn(3000 + 7 * k) for k in range(25)}
    _same(obj, reader.load(_save(tmp_path, obj)))
    assert reader.stat["bytes"] == _nbytes(obj)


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
    try:
        with open("/sys/kernel/mm/transparent_hugepage/enabled") as f:
            enabled = f.read()
    except FileNotFoundError:
        pytest.skip("the kernel has no transparent huge pages")
    if "[never]" in enabled:
        pytest.skip("transparent huge pages are disabled")
    reader = make_reader()
    path = _save(tmp_path, {"x": torch.randn(16 << 20)})
    x = reader.load(path)["x"]
    eligible = _thp_eligible(x.data_ptr() + x.nbytes // 2)
    if eligible is None:
        pytest.skip("the kernel does not report THPeligible")
    assert eligible == 1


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


def test_a_checkpoint_saved_without_crcs_loads(reader, tmp_path):
    previous = torch.serialization.get_crc32_options()
    torch.serialization.set_crc32_options(False)
    try:
        path = _save(tmp_path, _object())
    finally:
        torch.serialization.set_crc32_options(previous)
    _same(torch.load(path), reader.load(path))
    assert reader.stat["bytes"] > 0


def _sparse():
    dense = torch.randn(64, 64) * (torch.rand(64, 64) > 0.9)
    return {"sparse": dense.to_sparse(), "csr": dense.to_sparse_csr(), "dense": dense}


@pytest.mark.parametrize("direct_min_bytes", [1, fast_file_reader.DIRECT_MIN_BYTES])
def test_sparse_tensors_load(make_reader, tmp_path, direct_min_bytes):
    reader = make_reader(direct_min_bytes=direct_min_bytes)
    obj = _sparse()
    got = reader.load(_save(tmp_path, obj))
    for k, v in obj.items():
        assert got[k].layout == v.layout and torch.equal(got[k].to_dense(), v.to_dense())


def test_sparse_invariant_checking_raises(reader, tmp_path):
    """torch would check the sparse tensors before their bytes are read."""
    path = _save(tmp_path, _sparse())
    with torch.sparse.check_sparse_tensor_invariants():
        _raises_early(reader, "sparse", NotImplementedError, path)


@pytest.mark.skipif(get_accelerator().device_name() != "cpu", reason="an accelerator pins the windows")
def test_the_cpu_accelerator_locks_no_memory(make_reader, tmp_path):
    reader = make_reader(fast_file_reader.WINDOW_BYTES)
    path = _save(tmp_path, _object())
    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    resource.setrlimit(resource.RLIMIT_MEMLOCK, (0, hard))
    try:
        _same(torch.load(path), reader.load(path))
    finally:
        resource.setrlimit(resource.RLIMIT_MEMLOCK, (soft, hard))
    assert reader.llocked is None and reader.stat["bytes"] > 0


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
    monkeypatch.setattr(fast_torch_reader, "required_torch_version", lambda **kwargs: False)
    with pytest.raises(RuntimeError, match="torch 2.9"):
        reader.torch.load(path)  # not reader.load, which skips on older torch
    assert reader.stat["bytes"] == 0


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


# -- FastTorchReader and FastFileReader.batch ------------------------------------------------------------------------

API_KWARGS = dict(par=2, window_bytes=4 << 20, direct_min_bytes=64 << 10)


def _api_object(tmp_path):
    base = torch.arange(100_000, dtype=torch.float32)  # large enough to be read directly
    obj = {"base": base, "view": base[10:500], "small": torch.randn(33), "n": 3}
    path = tmp_path / "api.pt"
    torch.save(obj, path)
    return path, obj


@needs_load
def test_a_path_object_loads(tmp_path):
    """``load`` takes an ``os.PathLike`` as ``torch.load`` does, and DeepNVMe gets its name."""
    _require_aio()
    path, obj = _api_object(tmp_path)
    with FastTorchReader(**API_KWARGS) as reader:
        _same(torch.load(path), reader.load(path))


@needs_load
def test_an_owned_reader_is_closed_and_a_shared_one_is_not(tmp_path, monkeypatch):
    _require_aio()
    path, obj = _api_object(tmp_path)
    closed = []
    real_close = FastFileReader.close
    monkeypatch.setattr(FastFileReader, "close", lambda self: closed.append(self) or real_close(self))
    with FastTorchReader(**API_KWARGS) as reader:
        _same(obj, reader.load(path))
    assert len(closed) == 1
    shared = FastFileReader(**API_KWARGS)
    with FastTorchReader(reader=shared) as reader:
        _same(obj, reader.load(path))
    assert len(closed) == 1 and shared.stat["bytes"] > 0
    shared.close()


def test_a_reader_and_arguments_together_raise():
    _require_aio()
    shared = FastFileReader(**API_KWARGS)
    try:
        with pytest.raises(TypeError, match="not both"):
            FastTorchReader(reader=shared, par=4)
        with pytest.raises(TypeError):
            FastTorchReader(shared)  # reader is keyword-only
    finally:
        shared.close()


@pytest.mark.parametrize("device", _devices())
def test_a_batch_reads_ranges_of_any_file_into_new_storages(tmp_path, device):
    """``FastFileReader.batch`` knows nothing of torch's file format: it reads byte ranges of any file."""
    _require_aio()
    path, data = _raw(tmp_path, 3 << 20)
    reader = FastFileReader(par=2, window_bytes=1 << 20, direct_min_bytes=1 << 20)
    try:
        batch = reader.batch(tmp_path / "raw.bin")
        ranges = [(0, 100), (4097, 5000), (1 << 20, 2 << 20), ((3 << 20) - 10, 10), (5, 0)]
        storages = [batch.add(off, n, device) for off, n in ranges]
        batch.read()
        for (off, n), s in zip(ranges, storages):
            assert s.nbytes() == n and s.device.type == device
            got = torch.empty(0, dtype=torch.uint8, device=device).set_(s, 0, (n, ))
            assert torch.equal(got.cpu(), data[off:off + n])
        assert reader.stat["bytes"] == sum(n for _, n in ranges)
    finally:
        reader.close()


def test_a_batch_rejects_bad_ranges_before_reading(tmp_path):
    _require_aio()
    path, _ = _raw(tmp_path, 10_000)
    reader = FastFileReader(par=2, window_bytes=1 << 20)
    try:
        batch = reader.batch(path)
        for offset, nbytes in [(-1, 10), (9_000, 1_001), (10_001, 0), (0, -1)]:
            with pytest.raises(ValueError, match="not within"):
                batch.add(offset, nbytes, "cpu")
        with pytest.raises(ValueError, match="meta"):
            batch.add(0, 10, "meta")
        batch.add(9_000, 1_000, "cpu")
        batch.read()
        assert reader.stat["bytes"] == 1_000
    finally:
        reader.close()


def test_a_batch_is_read_once(tmp_path, monkeypatch):
    """A batch whose read failed must not be read again: its storages would be returned without their bytes."""
    _require_aio()
    path, _ = _raw(tmp_path, 1 << 20)
    reader = FastFileReader(par=2, window_bytes=1 << 20)
    try:
        batch = reader.batch(path)
        batch.add(0, 4096, "cpu")
        batch.read()
        with pytest.raises(RuntimeError, match="has been read"):
            batch.read()
        with pytest.raises(RuntimeError, match="has been read"):
            batch.add(0, 10, "cpu")

        def fail(*args, **kwargs):
            raise RuntimeError("injected")

        batch = reader.batch(path)
        batch.add(0, 4096, "cpu")
        monkeypatch.setattr(reader, "_fill", fail)
        with pytest.raises(RuntimeError, match="injected"):
            batch.read()
        with pytest.raises(RuntimeError, match="has been read"):
            batch.read()
    finally:
        reader.close()


def test_a_batch_of_a_missing_file_raises(tmp_path):
    _require_aio()
    reader = FastFileReader(par=2, window_bytes=1 << 20)
    try:
        with pytest.raises(FileNotFoundError):
            reader.batch(tmp_path / "missing.bin")
    finally:
        reader.close()
