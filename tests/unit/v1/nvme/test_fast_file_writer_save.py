# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""``FastFileWriter.save`` must write exactly the bytes of ``torch.save`` to a stream, whatever the window size."""
import io
import os
import sys
import zlib

import numpy as np
import pytest
import torch

import deepspeed
from deepspeed.accelerator import get_accelerator
from deepspeed.io import FastFileReader, FastFileWriter, FastFileWriterConfig, fast_file_writer
from deepspeed.io import zip_plan as zp
from deepspeed.io.zip_plan import Plan, crc32_combine, plan_selfcheck
from deepspeed.ops.op_builder import AsyncIOBuilder, GDSBuilder
from deepspeed.utils.torch import required_torch_version
from unit.common import DistributedTest, preferred_dtype
from unit.simple_model import SimpleModel, random_dataloader

BLOCK_SIZE = 1024 * 1024
QUEUE_DEPTH = 8


def _require_aio():
    # Only the tests that read or write files need DeepNVMe; the zip-plan tests below run wherever torch does.
    if not deepspeed.ops.__compatible_ops__[AsyncIOBuilder.NAME]:
        pytest.skip("async_io op is not compatible on this system")
    if not sys.platform.startswith("linux"):
        pytest.skip("O_DIRECT and /proc/self/fd are Linux-only")


def _handle(parallelism=1):
    _require_aio()
    return AsyncIOBuilder().load(verbose=False).aio_handle(block_size=BLOCK_SIZE,
                                                           queue_depth=QUEUE_DEPTH,
                                                           single_submit=False,
                                                           overlap_events=False,
                                                           intra_op_parallelism=parallelism)


def _writer(path, aio, pinned_bytes, num_threads=4, **config):
    pinned = aio.new_cpu_locked_tensor(pinned_bytes, torch.empty(0, dtype=torch.uint8))
    cfg = FastFileWriterConfig(dnvme_handle=aio, pinned_tensor=pinned, **config)
    return FastFileWriter(file_path=str(path), config=cfg, num_threads=num_threads), pinned


def _reference(obj, zip_serialization=True):
    stream = io.BytesIO()
    torch.save(obj, stream, _use_new_zipfile_serialization=zip_serialization)
    return stream.getvalue()


def _from_torch_save(data):
    return _PickledByTorchSave(torch.load(io.BytesIO(data)))


class _PickledByTorchSave:
    """Pickles as the output of a nested ``torch.save``, as some objects' ``__reduce__`` does."""

    def __init__(self, tensor):
        self.tensor = tensor

    def __reduce__(self):
        stream = io.BytesIO()
        torch.save(self.tensor, stream)
        return _from_torch_save, (stream.getvalue(), )


# Names only: building the objects at collection time would start torch's OpenMP thread pool in the xdist worker, and
# GNU OpenMP deadlocks in the children that ``pytest --forked`` forks from it.
OBJECT_NAMES = ["one_tensor", "dict", "many_small", "no_tensor", "nested_save", "quantized"]


def _objects():
    base = torch.arange(300001, dtype=torch.float32)
    return {
        "one_tensor": torch.arange(1000, dtype=torch.float32),
        "dict": {
            "a": base[100:40000],
            "b": base,
            "c": torch.arange(777, dtype=torch.bfloat16),
            "d": torch.empty(0, dtype=torch.int64),
            "e": [1, "x", {
                "f": torch.ones(3, 5, dtype=torch.float16)
            }],
        },
        "many_small": {
            f"t{i}": torch.full((i + 1, ), float(i))
            for i in range(200)
        },
        "no_tensor": {
            "step": 3,
            "name": "x"
        },
        "nested_save": {
            "n": _PickledByTorchSave(torch.arange(1000, dtype=torch.float32)),
            "t": torch.ones(10)
        },
        "quantized": {
            "q": torch.quantize_per_tensor(torch.arange(100, dtype=torch.float32) / 10, 0.1, 3, torch.qint8)
        },
    }


def test_object_names_list_every_object():
    assert OBJECT_NAMES == list(_objects())


def _check_plan_in_windows(obj, window, piece):
    plan = Plan(obj, piece=piece)
    out = np.full(plan.n, 0xCD, np.uint8)
    for lo in range(0, plan.n, window):
        hi = min(plan.n, lo + window)
        sources = [r.memory()[a:b] for r, a, b in plan.pieces(lo, hi)]
        plan.fill(lo, hi, out[lo:hi], sources)
    assert bytes(out) == _reference(obj)


# Plan needs torch.serialization.skip_data and a torch.save that installs its persistent_id on a subclass of
# pickle_module.Pickler, as torch 2.6 and later do, so the self-check must pass there. Where it fails, save takes the
# stream path, which test_save_without_the_zip_plan_is_byte_identical covers, and the tests of the plan are skipped.
expects_zip_plan = pytest.mark.skipif(not required_torch_version(min_version=2.6), reason="needs torch 2.6 or later")


@pytest.fixture
def zip_plan():
    # Checked when the test runs: the self-check saves tensors, which must not happen at collection time.
    if not fast_file_writer._zip_plan_works():
        pytest.skip("the zip plan does not work with this torch")


needs_zip_plan = pytest.mark.usefixtures("zip_plan")


@expects_zip_plan
def test_selfcheck():
    assert plan_selfcheck()


@pytest.mark.parametrize("a_len,b_len", [(0, 5), (7, 0), (1, 1), (4096, 12345), (1 << 20, 3)])
def test_crc32_combine(a_len, b_len):
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, a_len, dtype=np.uint8).tobytes()
    b = rng.integers(0, 256, b_len, dtype=np.uint8).tobytes()
    assert crc32_combine(zlib.crc32(a), zlib.crc32(b), len(b)) == zlib.crc32(a + b)


@needs_zip_plan
@pytest.mark.parametrize("piece", [1 << 26, 1000])
@pytest.mark.parametrize("window", [97, 4096, 12345, 1 << 30])
@pytest.mark.parametrize("name", OBJECT_NAMES)
def test_plan_matches_torch_save(name, window, piece):
    _check_plan_in_windows(_objects()[name], window, piece)


@pytest.fixture
def fast_crc():
    """The aio module with the PCLMULQDQ checksum, or a skip where it does not run."""
    _require_aio()
    fast = zp._fast_crc()
    if fast is None:
        pytest.skip("the fast crc32 needs an x86-64 CPU with PCLMULQDQ")
    return fast


CRC_SIZES = [0, 1, 15, 16, 17, 63, 64, 65, 100, 127, 128, 4095, 4096, 4097, (1 << 20) + 13]


@pytest.mark.parametrize("size", CRC_SIZES)
@pytest.mark.parametrize("seed", [0, 0xDEADBEEF])
def test_fast_crc32_matches_zlib(fast_crc, size, seed):
    data = np.random.default_rng(size).integers(0, 256, size, dtype=np.uint8)
    assert fast_crc.crc32(torch.from_numpy(data), seed) == zlib.crc32(data, seed)


@pytest.mark.parametrize("nt", [False, True])
@pytest.mark.parametrize("dst_offset", [0, 1, 7, 16])
@pytest.mark.parametrize("size", CRC_SIZES)
def test_fast_copy_crc32_copies_and_matches_zlib(fast_crc, size, dst_offset, nt):
    data = np.random.default_rng(size).integers(0, 256, size, dtype=np.uint8)
    out = np.full(size + 64, 0xAB, np.uint8)  # the guard bytes show a write outside dst
    dst = out[dst_offset:dst_offset + size]
    assert fast_crc.copy_crc32(torch.from_numpy(dst), torch.from_numpy(data), 5, nt) == zlib.crc32(data, 5)
    assert np.array_equal(dst, data)
    assert (out[:dst_offset] == 0xAB).all() and (out[dst_offset + size:] == 0xAB).all()


def test_fast_crc32_rejects_what_it_cannot_checksum(fast_crc):
    with pytest.raises(RuntimeError, match="uint8"):
        fast_crc.crc32(torch.zeros(4, dtype=torch.float32), 0)
    with pytest.raises(RuntimeError, match="equal size"):
        fast_crc.copy_crc32(torch.zeros(4, dtype=torch.uint8), torch.zeros(5, dtype=torch.uint8), 0, False)


@needs_zip_plan
@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("window", [4097, 1 << 30])
@pytest.mark.parametrize("name", OBJECT_NAMES)
def test_plan_with_and_without_fast_crc_matches_torch_save(request, monkeypatch, name, window, fast):
    """zlib is the fallback where the extension is missing or the CPU lacks PCLMULQDQ, and it must be the same bytes."""
    if fast:
        request.getfixturevalue("fast_crc")
    else:
        monkeypatch.setattr(zp, "_fast_crc", lambda: None)
    _check_plan_in_windows(_objects()[name], window, 1 << 20)


class _RecordingHandle:
    """A DeepNVMe handle that notes the offset and size of every write it is given."""

    def __init__(self, aio):
        self.aio, self.writes = aio, []

    def __getattr__(self, name):
        return getattr(self.aio, name)

    def async_pwrite(self, buffer, fd, offset):
        self.writes.append((offset, buffer.numel()))
        return self.aio.async_pwrite(buffer, fd, offset)


@pytest.mark.sequential
@needs_zip_plan
@pytest.mark.parametrize("extra_units", [0, 2])
def test_windows_are_written_in_whole_filesystem_blocks_per_thread(tmp_path, extra_units):
    """DeepNVMe gives each of its threads an equal share of a write; a share off a filesystem block is serialized.
    With ``extra_units``, a window the size of half the buffer would not be a whole number of blocks per thread."""
    aio = _handle(parallelism=2)
    recorder = _RecordingHandle(aio)
    block = min(max(os.stat(tmp_path).st_blksize, 512), fast_file_writer.MAX_BLOCK_BYTES)
    unit = aio.get_alignment() * (block // 512)
    obj = {"t": torch.arange(1 << 20, dtype=torch.float32), "u": torch.arange(12345, dtype=torch.int16)}
    nbytes = 2 * 8 * unit + extra_units * aio.get_alignment()
    pinned = aio.new_cpu_locked_tensor(nbytes, torch.empty(0, dtype=torch.uint8))
    writer = FastFileWriter(file_path=str(tmp_path / "ckpt.pt"),
                            config=FastFileWriterConfig(dnvme_handle=recorder, pinned_tensor=pinned),
                            num_threads=4)
    writer.save(obj)
    writer.close()
    aio.free_cpu_locked_tensor(pinned)
    assert len(recorder.writes) > 2
    *full, (last_offset, last_length) = recorder.writes
    assert all(offset % unit == 0 and length % unit == 0 for offset, length in full), recorder.writes
    assert last_offset % unit == 0 and last_length % unit == 0, recorder.writes
    assert (tmp_path / "ckpt.pt").read_bytes() == _reference(obj)


@pytest.mark.sequential
@pytest.mark.parametrize("name", OBJECT_NAMES)
def test_save_without_the_zip_plan_is_byte_identical(tmp_path, monkeypatch, name):
    """What a torch without ``skip_data`` does: the self-check fails and ``save`` takes the stream path."""
    monkeypatch.setattr(fast_file_writer, "_zip_plan_works", lambda: False)
    obj = _objects()[name]
    aio = _handle()
    writer, pinned = _writer(tmp_path / "ckpt.pt", aio, 8 * aio.get_alignment())
    writer.save(obj)
    writer.close()
    assert (tmp_path / "ckpt.pt").read_bytes() == _reference(obj)
    del pinned


@pytest.mark.sequential
@pytest.mark.parametrize("parallelism", [1, 2])
@pytest.mark.parametrize("pinned_units", [2, 6, 64])
@pytest.mark.parametrize("name", OBJECT_NAMES)
def test_save_is_byte_identical(tmp_path, name, pinned_units, parallelism):
    obj = _objects()[name]
    aio = _handle(parallelism)
    unit = aio.get_alignment()
    writer, pinned = _writer(tmp_path / "ckpt.pt", aio, 2 * pinned_units * unit)
    writer.save(obj)
    writer.close()
    with open(tmp_path / "ckpt.pt", "rb") as f:
        assert f.read() == _reference(obj)
    loaded = torch.load(tmp_path / "ckpt.pt", weights_only=False)
    assert set(loaded) == set(obj) if isinstance(obj, dict) else True
    del pinned


@pytest.mark.sequential
@pytest.mark.parametrize("pinned_units", [1, 2, 6, 64])
@pytest.mark.parametrize("name", OBJECT_NAMES)
def test_single_buffer_save_is_byte_identical(tmp_path, name, pinned_units):
    """``double_buffer=False`` uses the whole pinned buffer as one window, so a buffer of one alignment is enough."""
    obj = _objects()[name]
    aio = _handle()
    writer, pinned = _writer(tmp_path / "ckpt.pt", aio, pinned_units * aio.get_alignment(), double_buffer=False)
    writer.save(obj)
    writer.close()
    assert (tmp_path / "ckpt.pt").read_bytes() == _reference(obj)
    del pinned


@pytest.mark.sequential
def test_save_truncates_a_longer_file(tmp_path):
    path = tmp_path / "ckpt.pt"
    path.write_bytes(b"x" * (1 << 20))
    obj = {"t": torch.arange(100)}
    aio = _handle()
    writer, _ = _writer(path, aio, 4 * aio.get_alignment())
    writer.save(obj)
    writer.close()
    assert path.read_bytes() == _reference(obj)


@pytest.mark.sequential
def test_stream_path_still_works(tmp_path):
    obj = {"t": torch.arange(10000, dtype=torch.float32)}
    aio = _handle()
    writer, _ = _writer(tmp_path / "ckpt.pt", aio, 8 * aio.get_alignment())
    torch.save(obj=obj, f=writer)
    writer.close()
    assert (tmp_path / "ckpt.pt").read_bytes() == _reference(obj)


@pytest.mark.sequential
def test_save_after_stream_writes_raises(tmp_path):
    aio = _handle()
    writer, _ = _writer(tmp_path / "ckpt.pt", aio, 8 * aio.get_alignment())
    writer.write(b"x" * aio.get_alignment())
    with pytest.raises(RuntimeError):
        writer.save({"t": torch.arange(10)})
    writer.close()


@pytest.mark.sequential
def test_no_fd_leak(tmp_path):
    aio = _handle()
    before = len(os.listdir("/proc/self/fd"))
    for i in range(5):
        writer, _ = _writer(tmp_path / f"ckpt{i}.pt", aio, 8 * aio.get_alignment())
        writer.save({"t": torch.arange(100000)})
        writer.close()
    assert len(os.listdir("/proc/self/fd")) <= before + 2  # the pinned buffers' own handles, if any


@pytest.mark.sequential
@pytest.mark.skipif(not deepspeed.ops.__compatible_ops__[GDSBuilder.NAME], reason="needs the gds op")
def test_save_with_gds_buffer(tmp_path):
    # A GDS (device) buffer is written through the stream path, as checkpoints with use_gds were before save existed.
    gds = GDSBuilder().load().gds_handle(BLOCK_SIZE, QUEUE_DEPTH, False, False, 1)
    buffer = torch.zeros(8 * gds.get_alignment(), dtype=torch.uint8, device=get_accelerator().current_device_name())
    gds.pin_device_tensor(buffer)
    obj = {"t": torch.arange(100000, dtype=torch.float32)}
    writer = FastFileWriter(file_path=str(tmp_path / "ckpt.pt"),
                            config=FastFileWriterConfig(dnvme_handle=gds, pinned_tensor=buffer))
    writer.save(obj)
    writer.close()
    gds.unpin_device_tensor(buffer)
    assert (tmp_path / "ckpt.pt").read_bytes() == _reference(obj)


class _FailingWrites:
    """A DeepNVMe handle whose writes fail. As with the real handle, ``wait`` raises once every write in flight has
    finished; a ``wait`` with none in flight, on which the real handle aborts the process, is counted."""

    def __init__(self, alignment, status=0):
        self._alignment = alignment
        self._status = status
        self.in_flight = 0
        self.idle_waits = 0
        self.writes = 0

    def get_alignment(self):
        return self._alignment

    def async_pwrite(self, buffer, fd, offset):
        self.fd = fd
        self.writes += 1
        if self._status:
            return self._status
        self.in_flight += 1
        return 0

    def wait(self):
        if self.in_flight == 0:
            self.idle_waits += 1
            return 0
        self.in_flight = 0
        raise RuntimeError("write failed: No space left on device")


@pytest.mark.sequential
@needs_zip_plan
def test_save_raises_when_a_write_fails(tmp_path):
    aio = _handle()
    pinned = aio.new_cpu_locked_tensor(8 * aio.get_alignment(), torch.empty(0, dtype=torch.uint8))
    failing = _FailingWrites(aio.get_alignment())
    writer = FastFileWriter(file_path=str(tmp_path / "ckpt.pt"),
                            config=FastFileWriterConfig(dnvme_handle=failing, pinned_tensor=pinned))
    with pytest.raises(RuntimeError, match="No space left on device"):
        writer.save({"t": torch.arange(100000, dtype=torch.float32)})
    assert failing.idle_waits == 0
    writer.close()


@pytest.mark.parametrize(
    "double_buffer, size, status",
    [
        (False, 2048, 0),
        (True, 2048, 0),  # Failure during write.
        (False, 513, 0),
        (True, 513, 0),  # Close must discard the unaligned tail.
        (True, 1024, 0),  # Close only needs to wait for the first window.
        (False, 2048, -1),
        (True, 2048, -1),  # Rejected submission: nothing to wait for.
    ])
def test_failed_stream_write_is_not_retried(tmp_path, monkeypatch, double_buffer, size, status):
    # The handle simulates completion errors without issuing any direct I/O.
    monkeypatch.setattr(os, "O_DIRECT", 0, raising=False)
    failing = _FailingWrites(512, status)
    pinned = torch.empty(2048, dtype=torch.uint8)
    config = FastFileWriterConfig(dnvme_handle=failing, pinned_tensor=pinned, double_buffer=double_buffer)
    writer = FastFileWriter(str(tmp_path / "ckpt.pt"), config)

    with pytest.raises(RuntimeError, match="could not submit" if status else "No space left on device"):
        writer.write(bytes(size))
        writer.close()
    writer.close()
    writer.close()
    assert failing.writes == 1
    assert failing.idle_waits == 0
    assert (tmp_path / "ckpt.pt").stat().st_size == 0
    with pytest.raises(OSError):
        os.fstat(failing.fd)


@pytest.mark.sequential
def test_each_parallel_writer_writes_a_complete_zip(tmp_path):
    obj = {"t": torch.arange(50000, dtype=torch.float32)}
    aio = _handle()
    for rank in range(2):
        writer, _ = _writer(tmp_path / f"ckpt.pt-{rank}.2",
                            aio,
                            8 * aio.get_alignment(),
                            num_parallel_writers=2,
                            writer_rank=rank)
        writer.save(obj)
        writer.close()
        assert (tmp_path / f"ckpt.pt-{rank}.2").read_bytes() == _reference(obj)


@pytest.mark.skipif(get_accelerator().device_name() != "cuda", reason="needs a GPU")
def test_save_from_device_memory(tmp_path):
    base = torch.arange(300001, dtype=torch.float32, device="cuda")
    obj = {
        "a": base[10:5000],
        "b": base,
        "c": torch.ones(33, dtype=torch.bfloat16, device="cuda"),
        "d": torch.arange(5)
    }
    aio = _handle()
    writer, _ = _writer(tmp_path / "ckpt.pt", aio, 16 * aio.get_alignment())
    writer.save(obj)
    writer.close()
    assert (tmp_path / "ckpt.pt").read_bytes() == _reference(obj)


@pytest.mark.skipif(get_accelerator().device_name() != "cuda", reason="needs a GPU")
def test_save_waits_for_the_callers_stream(tmp_path):
    # The whole file fits one window, so its two records are copied by pool threads, which run on the default stream,
    # while a side stream is still writing them: the file must hold the values the side stream wrote, as torch.save
    # does.
    aio = _handle()
    writer, _ = _writer(tmp_path / "ckpt.pt", aio, 8 << 20, num_threads=4)
    obj = {name: torch.zeros(200_000, device="cuda") for name in "ab"}
    busy = torch.randn(8192, 8192, device="cuda")
    get_accelerator().synchronize()
    side = get_accelerator().Stream()
    with get_accelerator().stream(side):
        for _ in range(50):  # keeps the side stream busy so the writes below are not done when save starts
            busy = busy @ busy / 8192
        for t in obj.values():
            t.fill_(7.0)
        assert not side.query()
        writer.save(obj)
    writer.close()
    side.synchronize()
    assert (tmp_path / "ckpt.pt").read_bytes() == _reference(obj)


class _DataParallel:
    rank, world_size, global_rank = 0, 1, 0


def _factory(monkeypatch, aio, pinned_bytes, writer_type="FAST"):
    from deepspeed.runtime.model_checkpointing import CheckpointWriterFactory

    def setup(self, aio_config):
        self._io_buffer = aio.new_cpu_locked_tensor(pinned_bytes, torch.empty(0, dtype=torch.uint8))
        self._dnvme_handle = aio

    monkeypatch.setattr(CheckpointWriterFactory, "_setup_for_aio", setup)
    writer_config = {
        "type": writer_type,
        "io_buffer_size": pinned_bytes,
        "io_buffer_double": True,
        "io_multiplier": 1,
        "show_statistics": False
    }
    return CheckpointWriterFactory(writer_config=writer_config,
                                   aio_config={"use_gds": False},
                                   dp_writer_config=_DataParallel())


@pytest.mark.sequential
@pytest.mark.parametrize("writer_type,zip_serialization", [("FAST", True), ("FAST", False), ("PYTHON", True),
                                                           ("MOCK", True)])
def test_factory_writers_save(tmp_path, monkeypatch, writer_type, zip_serialization):
    aio = _handle()
    factory = _factory(monkeypatch, aio, 8 * aio.get_alignment(), writer_type)
    obj = {"t": torch.arange(50000, dtype=torch.float32)}
    path = tmp_path / "ckpt.pt"
    writer = factory.create_writer(str(path), optimize_dp_state=False)
    assert isinstance(writer, FastFileWriter) == (writer_type == "FAST")
    writer.save(obj, use_zipfile=zip_serialization)
    factory.release_writer()
    if writer_type != "MOCK":
        assert torch.equal(torch.load(path)["t"], obj["t"])
    if writer_type == "FAST":
        assert path.read_bytes() == _reference(obj, zip_serialization)


@needs_zip_plan  # without the zip plan ``save`` takes the stream path, which ignores ``source``
@pytest.mark.sequential
@pytest.mark.parametrize("pinned_units", [2, 6])
def test_save_reads_tensors_of_a_mapped_file_from_the_file(tmp_path, pinned_units):
    base = torch.arange(300001, dtype=torch.float32)
    original = {
        "a": base[10:5000],
        "b": base,
        "c": torch.arange(777, dtype=torch.bfloat16),
        "d": torch.empty(0),
        "n": 3
    }
    src = tmp_path / "src" / "ckpt.pt"
    src.parent.mkdir()
    torch.save(original, src)
    loaded = torch.load(src, mmap=True, weights_only=False)
    aio = _handle()
    reader = FastFileReader(par=1)
    source = reader.mapped_source(str(src))
    writer, _ = _writer(tmp_path / "out.pt", aio, 2 * pinned_units * aio.get_alignment())
    writer.save(loaded, source=source)
    writer.close()
    assert source.src_bytes > 0
    assert reader.stat["read"] > 0
    assert (tmp_path / "out.pt").read_bytes() == _reference(original)
    reader.close()


@pytest.mark.sequential
def test_reader_read_ranges_and_tensors(tmp_path):
    _require_aio()
    data = torch.arange(100000, dtype=torch.int32)
    path = tmp_path / "t.pt"
    torch.save({"x": data}, path)
    raw = path.read_bytes()
    reader = FastFileReader(par=2)
    ranges = [(5, 100), (4096, 4096), (len(raw) - 50, 50), (1000, 20000)]
    for (off, n), got in zip(ranges, reader.read_ranges(str(path), ranges)):
        assert bytes(got) == raw[off:off + n]
    loaded = torch.load(path, mmap=True, weights_only=False)
    (copy, ) = reader.read_tensors([loaded["x"]], str(path))
    assert torch.equal(copy, data)
    assert reader.read_tensors([torch.arange(5)], str(path)) == [None]
    reader.close()


@pytest.mark.skipif(get_accelerator().device_name() != "cuda", reason="FastFileWriter needs CUDA pinned memory")
@pytest.mark.skipif(not AsyncIOBuilder().is_compatible(), reason="needs the async_io op")
@pytest.mark.parametrize("zero_stage", [0, 2])
class TestFastCheckpointWriter(DistributedTest):
    world_size = 1

    def test_model_states_saved_by_the_fast_writer_load_with_torch_load(self, tmpdir, zero_stage):
        # The deepspeed launcher sets these; the writer reads them to place the rank on a machine.
        os.environ.setdefault("CROSS_SIZE", "1")
        os.environ.setdefault("CROSS_RANK", "0")
        hidden_dim = 10
        config_dict = {
            "train_batch_size": 2,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 0.00015
                }
            },
            "zero_optimization": {
                "stage": zero_stage
            },
            "checkpoint": {
                "writer": {
                    "type": "FAST",
                    "data_parallel": "replica"
                }
            },
        }
        if get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}
        else:
            config_dict["fp16"] = {"enabled": True}
        model = SimpleModel(hidden_dim=hidden_dim)
        engine, _, _, _ = deepspeed.initialize(config=config_dict, model=model, model_parameters=model.parameters())
        data = random_dataloader(model=engine,
                                 total_samples=4,
                                 hidden_dim=hidden_dim,
                                 device=engine.device,
                                 dtype=preferred_dtype())
        for batch in data:
            loss = engine(batch[0], batch[1])
            engine.backward(loss)
            engine.step()

        engine.save_checkpoint(str(tmpdir), tag="fast")

        # The writer names its file after the writer rank and count. It is an ordinary zip checkpoint: plain
        # torch.load reads back the weights the engine holds.
        path = os.path.join(tmpdir, "fast", "mp_rank_00_model_states.pt-0.1")
        saved = torch.load(path, map_location="cpu", weights_only=False)["module"]
        for name, param in engine.module.state_dict().items():
            assert torch.equal(saved[name], param.cpu()), name
