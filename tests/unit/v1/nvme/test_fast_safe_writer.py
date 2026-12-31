# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""``FastSafeWriter.save(tensors, path, metadata)`` writes the file that ``safetensors.torch.save_file`` writes, through
a ``FastFileWriter`` per save. The comparisons with ``save_file`` skip without the ``safetensors`` package."""
import gc
import io
import json
import math
import os
import pathlib
import random
import struct
import sys
import threading

import pytest
import torch

import deepspeed
from deepspeed.accelerator import get_accelerator
from deepspeed.io import FastFileWriterConfig, FastSafeWriter, fast_safe_writer, safetensors_format
from deepspeed.ops.op_builder import AsyncIOBuilder

pytestmark = pytest.mark.sequential

PINNED_BYTES = 4 << 20


def _require_aio():
    if not deepspeed.ops.__compatible_ops__[AsyncIOBuilder.NAME]:
        pytest.skip("async_io op is not compatible on this system")
    if not sys.platform.startswith("linux"):
        pytest.skip("O_DIRECT and /proc/self/fd are Linux-only")


def _safetensors():
    return pytest.importorskip("safetensors.torch")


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


def _have_gpu():
    return get_accelerator().device_name() == "cuda" and get_accelerator().is_available()


needs_gpu = pytest.mark.skipif(not _have_gpu(), reason="needs a GPU")


def _tensor(dtype, shape, seed=0):
    """Random bits of ``dtype`` (NaNs included: files are compared byte for byte); 0 or 1 for ``bool``."""
    g = torch.Generator().manual_seed(seed)
    if dtype == torch.bool:
        return torch.randint(0, 2, shape, generator=g).bool()
    nbytes = math.prod(shape) * torch.empty(0, dtype=dtype).element_size()
    return torch.randint(0, 256, (nbytes, ), dtype=torch.uint8, generator=g).view(dtype).view(shape)


NAMES = ["é", "日本語", "emoji 🙂", 'quote"', "back\\slash", "tab\tnl\nret\r", "ctl\x01\x1f\b\f", "del\x7f", "a/b.c"]


def _stored(dtype):
    """Whether the installed safetensors stores ``dtype``, which older releases do not for some float8 types."""
    try:
        from safetensors.torch import _SIZE
    except ImportError:
        return True
    return dtype in _SIZE


def _tensors(big=True):
    """Every dtype that safetensors stores and torch has, in several shapes, with unicode and escaped names."""
    out = {}
    for i, (name, dtype) in enumerate(safetensors_format.TORCH_DTYPES.items()):
        if not _stored(dtype):
            continue
        out[name.lower()] = _tensor(dtype, (3, 5 + 2 * i), seed=i)
        out[f"{name.lower()}.empty"] = _tensor(dtype, (3, 0, 5))
        if name != "F4":
            out[f"{name.lower()}.scalar"] = _tensor(dtype, (), seed=100 + i)
    for i, name in enumerate(NAMES):
        out[name] = _tensor(torch.float16, (7 + i, ), seed=200 + i)
    out["odd"] = _tensor(torch.uint8, (100_003, ), seed=300)
    if big:
        out["big"] = _tensor(torch.float32, ((3 << 20) // 4 + 13, ), seed=301)
        out["big.bf16"] = _tensor(torch.bfloat16, (1027, 1029), seed=302)
    return out


def _header_and_data(path):
    data = pathlib.Path(path).read_bytes()
    n, = struct.unpack("<Q", data[:8])
    return data[:8 + n], data[8 + n:]


def _assert_same_as_save_file(tensors, path, metadata=None):
    """The file ``path`` is the one ``save_file`` writes: byte for byte, or, with more than one metadata entry (which
    ``save_file`` writes in an order that changes from call to call), but for that order."""
    st = _safetensors()
    ref = str(path) + ".ref"
    st.save_file(tensors, ref, metadata=metadata)
    if metadata is None or len(metadata) < 2:
        assert pathlib.Path(path).read_bytes() == pathlib.Path(ref).read_bytes()
        return
    (head, data), (ref_head, ref_data) = _header_and_data(path), _header_and_data(ref)
    assert len(head) == len(ref_head) and data == ref_data
    assert json.loads(head[8:]) == json.loads(ref_head[8:])
    assert list(json.loads(head[8:])[safetensors_format.METADATA_KEY]) == list(metadata)  # the order of the dict


def _fds_on(path):
    real = os.path.realpath(path)
    return [fd for fd in os.listdir("/proc/self/fd") if os.path.realpath(f"/proc/self/fd/{fd}") == real]


# -- the bytes of save_file --------------------------------------------------------------------------------------------


def test_every_dtype_of_safetensors_that_torch_has():
    st = _safetensors()
    storable = {dtype for dtype in st._SIZE if dtype is not None}
    assert storable <= set(safetensors_format.DTYPE_NAMES)
    missing = set(safetensors_format.DTYPE_BITS) - set(safetensors_format.TORCH_DTYPES)
    assert missing <= {"F6_E2M3", "F6_E3M2", "F4", "F8_E8M0"}
    if all(hasattr(torch, name) for name in safetensors_format._TORCH_NAMES.values()):
        assert set(safetensors_format.DTYPE_BITS) - set(safetensors_format.TORCH_DTYPES) == {"F6_E2M3", "F6_E3M2"}


@pytest.mark.parametrize("metadata", [None, {}, {
    "format": "pt"
}, {
    "b": "1",
    "a": "é",
    "c": "x\ny"
}],
                         ids=["none", "empty", "one", "many"])
def test_save_writes_the_bytes_of_save_file(config, tmp_path, metadata):
    tensors, path = _tensors(), tmp_path / "model.safetensors"
    with FastSafeWriter(config=config, num_threads=4) as writer:
        writer.save(tensors, path, metadata=metadata)
        assert not _fds_on(path)
    _assert_same_as_save_file(tensors, path, metadata)


@pytest.mark.parametrize("par, window_bytes, double_buffer, num_threads", [
    (1, 4096, False, 1),
    (1, 8192, True, 1),
    (1, 8192, True, 4),
    (1, 3 << 20, False, 3),
    (4, 1 << 20, True, 4),
    (4, 1 << 20, False, 1),
    (4, 8 << 20, True, 8),
])
def test_windows_of_any_size_write_the_same_bytes(tmp_path, par, window_bytes, double_buffer, num_threads):
    """Windows smaller than the header, than a tensor and than a piece, with one and two buffers and threads."""
    _require_aio()
    tensors, path = _tensors(big=window_bytes > 4096), tmp_path / "model.safetensors"
    with FastSafeWriter(par=par, window_bytes=window_bytes, double_buffer=double_buffer,
                        num_threads=num_threads) as writer:
        writer.save(tensors, path, {"format": "pt"})
    _assert_same_as_save_file(tensors, path, {"format": "pt"})


def test_nothing_to_save(config, tmp_path):
    for metadata in (None, {"k": "v"}):
        FastSafeWriter(config=config).save({}, tmp_path / "empty.safetensors", metadata)
        _assert_same_as_save_file({}, tmp_path / "empty.safetensors", metadata)


def test_empty_metadata_and_nothing_to_save_is_a_header_that_safetensors_reads(config, tmp_path):
    """Not the bytes of ``save_file``, which writes ``{},"__metadata__":{}}`` there (safetensors/safetensors#1127)."""
    path = tmp_path / "empty.safetensors"
    FastSafeWriter(config=config).save({}, path, {})
    text = b'{"__metadata__":{}}'
    assert path.read_bytes() == struct.pack("<Q", 24) + text + b" " * 5
    assert safetensors_format.read_header(str(path))[1:] == ([], {})
    try:
        from safetensors.torch import load_file
    except ImportError:
        return
    assert load_file(str(path)) == {}


def test_views_and_parameters_save_their_own_bytes(config, tmp_path):
    base = torch.arange(10_000, dtype=torch.float32)
    tensors = {
        "head": base[:100],
        "tail": base[9_000:],
        "row": base.view(100, 100)[7],
        "param": torch.nn.Parameter(torch.randn(33, 17)),
        "reinterpreted": base[200:300].view(torch.int32),
    }
    FastSafeWriter(config=config).save(tensors, tmp_path / "views.safetensors")
    _assert_same_as_save_file(tensors, tmp_path / "views.safetensors")


def test_a_saved_file_loads_with_load_file(config, tmp_path):
    st = _safetensors()
    tensors = _tensors()
    FastSafeWriter(config=config).save(tensors, tmp_path / "model.safetensors")
    loaded = st.load_file(tmp_path / "model.safetensors")
    assert loaded.keys() == tensors.keys()
    for k, v in tensors.items():
        assert loaded[k].dtype == v.dtype and loaded[k].shape == v.shape
        assert torch.equal(loaded[k].reshape(-1).view(torch.uint8), v.reshape(-1).view(torch.uint8))


def test_tensors_are_copied_by_several_threads(tmp_path, monkeypatch):
    """The threads that copy are the only trace of ``num_threads``, so the test watches ``_copy``; the bytes are what
    the test of the writer's contract is, and it checks them."""
    _require_aio()
    threads, real_copy = set(), safetensors_format._copy

    def copy(dst, src):
        threads.add(threading.get_ident())
        real_copy(dst, src)

    monkeypatch.setattr(safetensors_format, "_copy", copy)
    tensors = {"x": _tensor(torch.float32, (4 << 20, )), "y": _tensor(torch.int8, (77, ))}
    with FastSafeWriter(par=1, window_bytes=16 << 20, num_threads=4) as writer:  # pieces of 2 MiB
        writer.save(tensors, tmp_path / "x.safetensors")
    assert len(threads) > 1
    _assert_same_as_save_file(tensors, tmp_path / "x.safetensors")


# -- negative controls: the comparisons above see a wrong header -------------------------------------------------------


def test_a_header_padded_wrongly_is_not_the_bytes_of_save_file(config, tmp_path, monkeypatch):
    _safetensors()
    tensors = {"x": torch.randn(5), "yy": torch.arange(3, dtype=torch.int8)}
    monkeypatch.setattr(safetensors_format, "HEADER_ALIGN", 1)
    FastSafeWriter(config=config).save(tensors, tmp_path / "x.safetensors")
    head, _ = _header_and_data(tmp_path / "x.safetensors")
    assert len(head) % 8 != 0  # the control works on an unaligned header
    with pytest.raises(AssertionError):
        _assert_same_as_save_file(tensors, tmp_path / "x.safetensors")


def test_tensors_in_name_order_are_not_the_bytes_of_save_file(config, tmp_path, monkeypatch):
    _safetensors()
    tensors = {"a": torch.arange(3, dtype=torch.int8), "b": torch.randn(5)}
    monkeypatch.setattr(safetensors_format, "_DTYPE_RANK", {k: 0 for k in safetensors_format.DTYPE_BITS})
    FastSafeWriter(config=config).save(tensors, tmp_path / "x.safetensors")
    with pytest.raises(AssertionError):
        _assert_same_as_save_file(tensors, tmp_path / "x.safetensors")


# -- what save cannot write raises, before it touches the file ---------------------------------------------------------


def _sparse():
    return torch.eye(4).to_sparse()


_meta = torch.empty(3, device="meta")
_base = torch.arange(100, dtype=torch.float32)

# (tensors, metadata, exception, match, whether save_file raises the same exception type)
REJECTED = {
    "not a dict": ([torch.ones(2)], None, ValueError, "Expected a dict", True),
    "not a tensor": ({
        "a": 1
    }, None, ValueError, "expected torch.Tensor", True),
    "sparse": ({
        "a": _sparse()
    }, None, ValueError, "sparse", True),
    "non-contiguous": ({
        "a": torch.ones(2, 3).t()
    }, None, ValueError, "non contiguous", True),
    "overlapping views": ({
        "a": _base[:10],
        "b": _base[5:15]
    }, None, RuntimeError, "share memory", True),
    "one tensor twice": ({
        "a": _base,
        "b": _base
    }, None, RuntimeError, "share memory", True),
    "a name that is not a str": ({
        1: torch.ones(2)
    }, None, TypeError, "names must be strings", True),
    "a metadata value that is not a str": ({
        "a": torch.ones(2)
    }, {
        "k": 1
    }, TypeError, "strings to strings", True),
    "a metadata key that is not a str": ({
        "a": torch.ones(2)
    }, {
        1: "v"
    }, TypeError, "strings to strings", True),
    "metadata that is not a dict": ({
        "a": torch.ones(2)
    }, ["k"], TypeError, "metadata must be a dict", False),
    "an unstorable dtype": ({
        "a": torch.ones(2, dtype=torch.complex128)
    }, None, ValueError, "cannot store", False),
    "a meta tensor": ({
        "a": _meta
    }, None, ValueError, "meta tensor", False),
    "a tensor named __metadata__": ({
        "__metadata__": torch.ones(2)
    }, None, ValueError, "__metadata__", False),
}
if hasattr(torch, "float4_e2m1fn_x2"):
    REJECTED["an F4 tensor of no dimensions"] = ({
        "a": torch.zeros((), dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    }, None, ValueError, "no dimensions", False)


@pytest.mark.parametrize("case", list(REJECTED))
def test_what_cannot_be_saved_raises_and_leaves_the_file_as_it_was(config, tmp_path, case):
    tensors, metadata, exception, match, as_save_file = REJECTED[case]
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"kept")
    with pytest.raises(exception, match=match):
        FastSafeWriter(config=config).save(tensors, path, metadata)
    assert path.read_bytes() == b"kept"
    assert not _fds_on(path)
    if as_save_file:
        try:
            from safetensors.torch import save_file
        except ImportError:
            return
        with pytest.raises(exception):
            save_file(tensors, str(tmp_path / "ref.safetensors"), metadata=metadata)


def test_a_bad_path_or_buffer_raises_and_leaves_the_file_as_it_was(config, tmp_path, monkeypatch):
    path, tensors = tmp_path / "model.safetensors", {"a": torch.ones(100)}
    path.write_bytes(b"kept")
    with pytest.raises(TypeError, match="file name"):
        FastSafeWriter(config=config).save(tensors, io.BytesIO())
    on_meta = FastFileWriterConfig(dnvme_handle=config.dnvme_handle,
                                   pinned_tensor=torch.empty(PINNED_BYTES, dtype=torch.uint8, device="meta"))
    with pytest.raises(ValueError, match="host memory"):
        FastSafeWriter(config=on_meta).save(tensors, path)
    too_small = FastFileWriterConfig(dnvme_handle=config.dnvme_handle,
                                     pinned_tensor=config.pinned_tensor[:config.dnvme_handle.get_alignment()])
    with pytest.raises(ValueError, match="cannot hold 2 window"):
        FastSafeWriter(config=too_small).save(tensors, path)
    align = config.dnvme_handle.get_alignment()
    ragged = FastFileWriterConfig(dnvme_handle=config.dnvme_handle, pinned_tensor=config.pinned_tensor[:3 * align])
    with pytest.raises(ValueError, match="must be a multiple of"):
        FastSafeWriter(config=ragged).save(tensors, path)
    monkeypatch.setattr(safetensors_format, "MAX_HEADER_BYTES", 64)
    with pytest.raises(ValueError, match="larger than safetensors reads"):
        FastSafeWriter(config=config).save({f"tensor{i}": torch.ones(1) for i in range(10)}, path)
    monkeypatch.undo()
    monkeypatch.setattr(sys, "byteorder", "big")
    with pytest.raises(NotImplementedError, match="little-endian"):
        FastSafeWriter(config=config).save(tensors, path)
    assert path.read_bytes() == b"kept"
    assert not _fds_on(path)


# -- tensors that share memory -----------------------------------------------------------------------------------------

SHARING = {
    "disjoint views": (lambda b: {
        "a": b[:10],
        "b": b[10:20]
    }, False),
    "views of the two ends": (lambda b: {
        "a": b[:50],
        "b": b[50:]
    }, False),
    "0-d views": (lambda b: {
        "a": b[3],
        "b": b[4]
    }, False),
    "a disjoint view of another dtype": (lambda b: {
        "a": b[:10],
        "b": b[10:20].view(torch.int32)
    }, False),
    "an empty view within another": (lambda b: {
        "a": b,
        "e": b[5:5]
    }, False),
    "two empty tensors": (lambda b: {
        "a": torch.empty(0),
        "b": torch.empty(0)
    }, False),
    "different storages": (lambda b: {
        "a": b,
        "b": b.clone()
    }, False),
    "a strided view over another": (lambda b: {
        "a": b.as_strided((5, ), (3, )),
        "b": b[5:10]
    }, True),
    "overlapping views": (lambda b: {
        "a": b[:10],
        "b": b[9:20]
    }, True),
    "a view within another": (lambda b: {
        "a": b,
        "b": b[10:20]
    }, True),
    "a view and a disjoint one within another": (lambda b: {
        "a": b,
        "b": b[10:20],
        "c": b[30:40]
    }, True),
    "one tensor twice": (lambda b: {
        "a": b,
        "b": b
    }, True),
    "a view of another dtype that overlaps": (lambda b: {
        "a": b[:10],
        "b": b[8:20].view(torch.int16)
    }, True),
}


@pytest.mark.parametrize("case", list(SHARING))
def test_tensors_that_share_memory_raise_as_in_save_file(config, tmp_path, case):
    make, shares = SHARING[case]
    tensors = make(torch.arange(100, dtype=torch.float32))
    path = tmp_path / "shared.safetensors"
    if shares:
        with pytest.raises(RuntimeError, match="share memory"):
            FastSafeWriter(config=config).save(tensors, path)
        assert not path.exists()
    else:
        FastSafeWriter(config=config).save(tensors, path)
    try:
        from safetensors.torch import save_file
    except ImportError:
        return
    if shares:
        with pytest.raises(RuntimeError):
            save_file(tensors, str(tmp_path / "ref.safetensors"))
    else:
        _assert_same_as_save_file(tensors, path)


@pytest.mark.parametrize("make, exception", [
    (lambda b: {
        "a": b.as_strided((5, ), (3, )),
        "b": b[5:10]
    }, RuntimeError),
    (lambda b: {
        "a": b.as_strided((5, ), (3, )),
        "b": b[50:60]
    }, ValueError),
    (lambda b: {
        "a": b.view(10, 10).t(),
        "b": b[3:6]
    }, RuntimeError),
],
                         ids=["overlaps", "alone", "transposed"])
def test_a_strided_tensor_raises_the_error_of_save_file(config, tmp_path, make, exception):
    """A strided tensor is not contiguous, but ``save_file`` checks for shared memory first, with the span of the
    tensor from its first element to the end of its last."""
    tensors = make(torch.arange(100, dtype=torch.float32))
    with pytest.raises(exception):
        FastSafeWriter(config=config).save(tensors, tmp_path / "strided.safetensors")
    assert not (tmp_path / "strided.safetensors").exists()
    with pytest.raises(exception):
        _safetensors().save_file(tensors, str(tmp_path / "ref.safetensors"))


def test_random_views_share_memory_as_safetensors_finds_it():
    st = _safetensors()
    rng = random.Random(0)
    storages = [torch.arange(64, dtype=torch.float32), torch.arange(64, dtype=torch.float32)]
    for _ in range(2000):
        tensors = {}
        for k in range(rng.randint(1, 5)):
            s = storages[rng.randint(0, 1)]
            start = rng.randint(0, 64)
            if rng.random() < 0.3:  # strided: elements `step` apart
                step = rng.randint(1, 4)
                tensors[f"t{k}"] = s[start::step][:rng.randint(0, 6)]
            else:
                tensors[f"t{k}"] = s[start:start + rng.randint(0, 64 - start)]
        expected = any(len(names) > 1 for names in st._find_shared_tensors(tensors))
        assert bool(safetensors_format._shared_memory(tensors)) == expected, tensors


# -- FastFileWriter under the writer -----------------------------------------------------------------------------------


def test_a_failed_save_closes_its_file(config, tmp_path, monkeypatch):
    path, tensors = tmp_path / "model.safetensors", {"x": torch.randn(3 << 20)}  # several windows of the 4 MiB buffer
    real_fill, calls = safetensors_format.Plan.fill, []

    def fill(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("injected fill failure")
        return real_fill(self, *args, **kwargs)

    monkeypatch.setattr(safetensors_format.Plan, "fill", fill)
    writer = FastSafeWriter(config=config)
    with pytest.raises(OSError, match="injected fill failure"):
        writer.save(tensors, path)
    assert not _fds_on(path)
    monkeypatch.undo()
    writer.save(tensors, path)
    assert not _fds_on(path)
    _assert_same_as_save_file(tensors, path)


def test_one_writer_saves_many_files(tmp_path):
    _require_aio()
    longer = tmp_path / "m1.safetensors"
    longer.write_bytes(b"x" * (8 << 20))  # truncated by the save
    with FastSafeWriter(par=1, window_bytes=PINNED_BYTES) as writer:
        for i in range(3):
            tensors = {"t": torch.arange(1000 * (i + 1)), "n": torch.tensor(i)}
            writer.save(tensors, str(tmp_path / f"m{i}.safetensors"))
            _assert_same_as_save_file(tensors, tmp_path / f"m{i}.safetensors")


class _BytesPath:
    """An ``os.PathLike`` whose ``__fspath__`` returns ``bytes``."""

    def __init__(self, path):
        self._path = os.fsencode(path)

    def __fspath__(self):
        return self._path


def test_path_like_names_are_written(config, tmp_path):
    tensors = {"x": torch.randn(1000)}
    for path in (tmp_path / "a.safetensors", _BytesPath(tmp_path / "b.safetensors"), str(tmp_path / "c.safetensors")):
        FastSafeWriter(config=config).save(tensors, path)
        _assert_same_as_save_file(tensors, os.fsdecode(path))


def test_config_or_kwargs():
    _require_aio()
    with pytest.raises(TypeError, match="not both"):
        FastSafeWriter(config=object(), par=1)
    with pytest.raises(TypeError):
        FastSafeWriter(window_size=1 << 20)
    with pytest.raises(TypeError):
        FastSafeWriter(object())  # config is keyword-only
    with pytest.raises(ValueError, match="window_bytes"):
        FastSafeWriter(par=4, window_bytes=2048)
    with pytest.raises(ValueError, match="window_bytes"):
        FastSafeWriter(par=4, window_bytes=2047, double_buffer=False)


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


def _accelerator_pins_host_memory():
    accelerator = get_accelerator()
    return accelerator.is_pinned(accelerator.pin_empty(1, dtype=torch.uint8))


def test_close_frees_only_an_owned_buffer(config, tmp_path, monkeypatch):
    if _accelerator_pins_host_memory():
        pytest.skip("the accelerator pins the buffer, and DeepNVMe locks none")
    monkeypatch.setattr(fast_safe_writer, "AsyncIOBuilder", _CountingBuilder)
    _CountingBuilder.handles.clear()
    tensors = {"t": torch.arange(1000)}
    owned = FastSafeWriter(par=1, window_bytes=PINNED_BYTES)
    handle, = _CountingBuilder.handles
    owned.save(tensors, tmp_path / "a.safetensors")
    assert handle.locked == 1
    owned.close()
    assert handle.locked == 0
    owned.close()  # twice is fine
    owned.save(tensors, tmp_path / "b.safetensors")  # allocates it again
    assert handle.locked == 1
    del owned  # without close, as a drop-in for save_file would be used
    gc.collect()
    assert handle.locked == 0
    with FastSafeWriter(config=config) as shared:
        shared.save(tensors, tmp_path / "c.safetensors")
    FastSafeWriter(config=config).save(tensors, tmp_path / "d.safetensors")  # the config's buffer is still usable
    for name in "abcd":
        _assert_same_as_save_file(tensors, tmp_path / f"{name}.safetensors")


def test_tensors_are_checked_before_the_buffer_is_allocated(tmp_path, monkeypatch):
    _require_aio()
    monkeypatch.setattr(fast_safe_writer, "AsyncIOBuilder", _CountingBuilder)
    _CountingBuilder.handles.clear()
    writer = FastSafeWriter(par=1, window_bytes=PINNED_BYTES)
    with pytest.raises(ValueError):
        writer.save({"a": torch.ones(2, 3).t()}, tmp_path / "unused.safetensors")
    assert writer._buffer is None and _CountingBuilder.handles[0].locked == 0


# -- accelerators ------------------------------------------------------------------------------------------------------


@needs_gpu
@pytest.mark.parametrize("double_buffer", [True, False])
def test_gpu_tensors_write_the_bytes_of_save_file(tmp_path, double_buffer):
    _require_aio()
    tensors = {k: v.to(get_accelerator().device_name()) for k, v in _tensors().items()}
    tensors["host"] = torch.randn(70_001)
    with FastSafeWriter(par=1, window_bytes=1 << 20, double_buffer=double_buffer, num_threads=4) as writer:
        writer.save(tensors, tmp_path / "gpu.safetensors")
    _assert_same_as_save_file(tensors, tmp_path / "gpu.safetensors")


@needs_gpu
def test_an_owned_buffer_is_pinned_by_the_accelerator(tmp_path, monkeypatch):
    _require_aio()
    monkeypatch.setattr(fast_safe_writer, "AsyncIOBuilder", _CountingBuilder)
    _CountingBuilder.handles.clear()
    with FastSafeWriter(par=1, window_bytes=PINNED_BYTES) as writer:
        writer.save({"x": torch.randn(1000, device="cuda")}, tmp_path / "x.safetensors")
        assert writer._buffer.is_pinned() and writer._buffer.data_ptr() % 4096 == 0
        assert _CountingBuilder.handles[0].locked == 0
    assert writer._buffer is None


@needs_gpu
def test_gpu_tensors_made_on_another_stream_are_written_complete(tmp_path):
    _require_aio()
    stream = get_accelerator().Stream()
    with get_accelerator().stream(stream):
        x = torch.randn(4 << 20, device="cuda")
        tensors = {"x": x * 2, "y": x.sum().reshape(1)}
        with FastSafeWriter(par=1, window_bytes=8 << 20, num_threads=4) as writer:
            writer.save(tensors, tmp_path / "x.safetensors")
    _assert_same_as_save_file(tensors, tmp_path / "x.safetensors")
