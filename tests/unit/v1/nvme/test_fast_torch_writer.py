# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""``FastTorchWriter.save(obj, path)`` writes the file that ``torch.save`` writes, through a ``FastFileWriter`` per
save. The bytes themselves are covered by test_fast_file_writer_save.py; these tests cover what the facade adds."""
import gc
import io
import os
import pickle
import sys

import pytest
import torch

import deepspeed
from deepspeed.io import FastFileReader, FastFileWriterConfig, FastTorchWriter, fast_file_writer, fast_torch_writer
from deepspeed.ops.op_builder import AsyncIOBuilder

pytestmark = [pytest.mark.sequential, pytest.mark.usefixtures("zip_plan")]  # there is no fallback to torch.save

PINNED_BYTES = 4 << 20


def _require_aio():
    if not deepspeed.ops.__compatible_ops__[AsyncIOBuilder.NAME]:
        pytest.skip("async_io op is not compatible on this system")
    if not sys.platform.startswith("linux"):
        pytest.skip("O_DIRECT and /proc/self/fd are Linux-only")


@pytest.fixture
def config():
    _require_aio()
    handle = AsyncIOBuilder().load(verbose=False).aio_handle(block_size=1 << 20,
                                                             queue_depth=8,
                                                             single_submit=False,
                                                             overlap_events=False,
                                                             intra_op_parallelism=1)
    pinned = handle.new_cpu_locked_tensor(PINNED_BYTES, torch.empty(0, dtype=torch.uint8))
    yield FastFileWriterConfig(dnvme_handle=handle, pinned_tensor=pinned)
    handle.free_cpu_locked_tensor(pinned)


@pytest.fixture
def zip_plan():
    if not fast_file_writer._zip_plan_works():
        pytest.skip("the zip plan does not work with this torch")


def _object():
    base = torch.arange(300_001, dtype=torch.float32)
    return {"base": base, "view": base[100:2100], "small": torch.randn(33), "bf16": torch.randn(77).bfloat16(), "n": 3}


def _reference(obj):
    stream = io.BytesIO()
    torch.save(obj, stream)
    return stream.getvalue()


def _fds_on(path):
    real = os.path.realpath(path)
    return [fd for fd in os.listdir("/proc/self/fd") if os.path.realpath(f"/proc/self/fd/{fd}") == real]


def test_save_writes_the_bytes_of_torch_save(config, tmp_path):
    obj, path = _object(), tmp_path / "ckpt.pt"
    with FastTorchWriter(config=config, num_threads=2) as writer:
        writer.save(obj, path)
        assert not _fds_on(path)
    assert path.read_bytes() == _reference(obj)


class _NoTorchSave:
    """Fails the test if the writer falls back to ``torch.save``."""

    def __init__(self, monkeypatch):
        monkeypatch.setattr(torch, "save", self)

    def __call__(self, *args, **kwargs):
        pytest.fail("save fell back to torch.save")


def test_save_raises_before_touching_the_file_where_it_cannot_write_the_zip_format(config, tmp_path, monkeypatch):
    path = tmp_path / "ckpt.pt"
    path.write_bytes(b"kept")
    _NoTorchSave(monkeypatch)
    writer = FastTorchWriter(config=config)
    with pytest.raises(TypeError, match="file name"):
        writer.save(_object(), io.BytesIO())
    monkeypatch.setattr(fast_torch_writer, "_zip_plan_works", lambda: False)  # a torch without skip_data
    with pytest.raises(RuntimeError, match="zip self-check"):
        writer.save(_object(), path)
    monkeypatch.undo()
    _NoTorchSave(monkeypatch)
    on_meta = FastFileWriterConfig(dnvme_handle=config.dnvme_handle,
                                   pinned_tensor=torch.empty(PINNED_BYTES, dtype=torch.uint8, device="meta"))
    with pytest.raises(ValueError, match="host memory"):
        FastTorchWriter(config=on_meta).save(_object(), path)
    too_small = FastFileWriterConfig(dnvme_handle=config.dnvme_handle,
                                     pinned_tensor=config.pinned_tensor[:config.dnvme_handle.get_alignment()])
    with pytest.raises(ValueError, match="cannot hold 2 window"):
        FastTorchWriter(config=too_small).save(_object(), path)
    align = config.dnvme_handle.get_alignment()
    ragged = FastFileWriterConfig(dnvme_handle=config.dnvme_handle, pinned_tensor=config.pinned_tensor[:3 * align])
    with pytest.raises(ValueError, match="must be a multiple of"):  # not whole windows: FastFileWriter would assert
        FastTorchWriter(config=ragged).save(_object(), path)
    assert path.read_bytes() == b"kept"
    assert not _fds_on(path)


def test_a_file_writer_that_cannot_be_made_does_not_leak_its_file(config, tmp_path):
    align = config.dnvme_handle.get_alignment()
    ragged = FastFileWriterConfig(dnvme_handle=config.dnvme_handle, pinned_tensor=config.pinned_tensor[:3 * align])
    path = tmp_path / "ckpt.pt"
    with pytest.raises(AssertionError):
        fast_file_writer.FastFileWriter(file_path=str(path), config=ragged)
    assert not _fds_on(path)


def test_an_object_that_cannot_be_written_leaves_the_file_as_it_was(config, tmp_path, monkeypatch):
    path = tmp_path / "ckpt.pt"
    path.write_bytes(b"kept")
    writer = FastTorchWriter(config=config)
    with pytest.raises((pickle.PicklingError, AttributeError, TypeError)):
        writer.save({"t": torch.arange(1000), "f": lambda: 0}, path)

    def cannot_plan(*args, **kwargs):
        raise ValueError("unexpected zip layout")

    monkeypatch.setattr(fast_torch_writer, "Plan", cannot_plan)
    _NoTorchSave(monkeypatch)
    with pytest.raises(ValueError, match="cannot be planned: unexpected zip layout"):
        writer.save(_object(), path)
    assert path.read_bytes() == b"kept"
    assert not _fds_on(path)


def test_one_writer_saves_many_files(tmp_path):
    _require_aio()
    longer = tmp_path / "ckpt1.pt"
    longer.write_bytes(b"x" * (8 << 20))
    with FastTorchWriter(par=1, window_bytes=PINNED_BYTES) as writer:
        for i in range(3):
            obj = {"t": torch.arange(1000 * (i + 1)), "n": i}
            writer.save(obj, str(tmp_path / f"ckpt{i}.pt"))
            assert (tmp_path / f"ckpt{i}.pt").read_bytes() == _reference(obj)


class _FailingSource:
    """A ``source`` (see ``FastFileReader.mapped_source``) whose reads fail."""

    def bind(self, plan):
        pass

    def request(self, pieces):
        return pieces

    def collect(self, token):
        raise OSError("the source cannot be read")


def test_a_failed_save_closes_its_file(config, tmp_path):
    path = tmp_path / "ckpt.pt"
    writer = FastTorchWriter(config=config)
    with pytest.raises(OSError, match="cannot be read"):
        writer.save(_object(), path, source=_FailingSource())
    assert not _fds_on(path)
    obj = _object()
    writer.save(obj, path)
    assert path.read_bytes() == _reference(obj)


def test_config_or_kwargs():
    _require_aio()
    with pytest.raises(TypeError, match="not both"):
        FastTorchWriter(config=object(), par=1)
    with pytest.raises(TypeError):
        FastTorchWriter(window_size=1 << 20)
    with pytest.raises(ValueError, match="window_bytes"):
        FastTorchWriter(par=4, window_bytes=2048)


class _CountingHandle:
    """A DeepNVMe handle that counts the page-locked buffers it has handed out and not had back."""

    def __init__(self, handle):
        self.handle, self.locked = handle, 0

    def __getattr__(self, name):
        return getattr(self.handle, name)

    def new_cpu_locked_tensor(self, *args):
        self.locked += 1
        return self.handle.new_cpu_locked_tensor(*args)

    def free_cpu_locked_tensor(self, tensor):
        self.locked -= 1
        return self.handle.free_cpu_locked_tensor(tensor)


class _CountingBuilder:
    """``AsyncIOBuilder`` whose handles are ``_CountingHandle``s."""
    handles = []

    def load(self, verbose=True):
        return self

    def aio_handle(self, **kwargs):
        handle = _CountingHandle(AsyncIOBuilder().load(verbose=False).aio_handle(**kwargs))
        self.handles.append(handle)
        return handle


def test_close_frees_only_an_owned_buffer(config, tmp_path, monkeypatch):
    monkeypatch.setattr(fast_torch_writer, "AsyncIOBuilder", _CountingBuilder)
    _CountingBuilder.handles.clear()
    obj = {"t": torch.arange(1000)}
    owned = FastTorchWriter(par=1, window_bytes=PINNED_BYTES)
    handle, = _CountingBuilder.handles
    owned.save(obj, tmp_path / "a.pt")
    assert handle.locked == 1
    owned.close()
    assert handle.locked == 0
    owned.save(obj, tmp_path / "b.pt")  # allocates it again
    assert handle.locked == 1
    del owned  # without close, as a drop-in for torch.save would be used
    gc.collect()
    assert handle.locked == 0
    with FastTorchWriter(config=config) as shared:
        shared.save(obj, tmp_path / "c.pt")
    FastTorchWriter(config=config).save(obj, tmp_path / "d.pt")  # the config's buffer is still usable
    for name in "abcd":
        assert (tmp_path / f"{name}.pt").read_bytes() == _reference(obj)


def test_a_memory_mapped_checkpoint_is_resaved_through_a_source(config, tmp_path):
    obj, src, dst = _object(), tmp_path / "src.pt", tmp_path / "dst.pt"
    torch.save(obj, src)
    mapped = torch.load(src, mmap=True, weights_only=False)
    reader = FastFileReader(par=1)
    source = reader.mapped_source(str(src))
    try:
        FastTorchWriter(config=config).save(mapped, dst, source=source)
        assert source.src_bytes > 0 and reader.stat["read"] > 0
    finally:
        reader.close()
    assert dst.read_bytes() == _reference(obj)
