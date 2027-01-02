# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import os
import resource
import subprocess
import sys
from collections import OrderedDict
from concurrent.futures.process import BrokenProcessPool
from types import SimpleNamespace

import pytest
import torch

import deepspeed
from deepspeed.checkpoint import aio_io
from deepspeed.checkpoint.constants import (AUTOEP_LAYERS_KEY, BASE_OPTIMIZER_STATE, CHECKPOINT_PARALLEL_DIMS,
                                            CHECKPOINT_PP_DEGREE, CHECKPOINT_TP_DEGREE, GROUP_PADDINGS,
                                            OPTIMIZER_STATE_DICT, PARAM, PARAM_GROUP_PARAM_NAMES, PARAM_SHAPES,
                                            PARAM_SLICE_MAPPINGS, PARTITION_COUNT, SINGLE_PARTITION_OF_FP32_GROUPS,
                                            UNIVERSAL_CHECKPOINT_INFO, UNIVERSAL_CHECKPOINT_VERSION_KEY,
                                            UNIVERSAL_CHECKPOINT_VERSION_VALUE, ZERO_STAGE)
from deepspeed.checkpoint.autoep_universal import (_load_zero12_fragment, consolidate_autoep_zero12_expert_states,
                                                   get_autoep_zero12_expert_param_info, prestart_zero12_pool)
from deepspeed.checkpoint.ds_to_universal import _load_fragments
from deepspeed.checkpoint.ds_to_universal import main as convert_to_universal
from deepspeed.io import FastFileReader, FastFileWriter, FastFileWriterConfig
from deepspeed.ops.op_builder import AsyncIOBuilder
from deepspeed.utils.tensor_fragment import fragment_address

# A torch without ``skip_data`` makes ``FastFileWriter.save`` take the stream path, which ignores ``source``.
needs_skip_data = pytest.mark.skipif(not hasattr(torch.serialization, "skip_data"),
                                     reason="needs torch.serialization.skip_data")
needs_aio = pytest.mark.skipif(not deepspeed.ops.__compatible_ops__[AsyncIOBuilder.NAME] or sys.platform != "linux",
                               reason="needs the async_io op on Linux")


class TestLocatingTensorsInAShard:
    """ZeRO's optimizer shards hold the fp32 partitions as slices of parameters, saved with ``requires_grad=True``."""

    def test_a_partition_saved_with_requires_grad_is_located_in_the_file(self, tmp_path):
        partition = torch.nn.Parameter(torch.arange(4096, dtype=torch.float32))
        path = str(tmp_path / "shard.pt")
        torch.save({"fp32": partition[:4000]}, path)

        shard = torch.load(path, mmap=True, weights_only=False)
        tensor = shard["fp32"]
        assert tensor.requires_grad
        base = aio_io.mapping_base(path)
        offset = aio_io.tensor_file_offset(path, tensor, base, tmp_path.joinpath("shard.pt").stat().st_size)

        assert offset is not None
        with open(path, "rb") as f:
            f.seek(offset)
            assert f.read(16) == tensor[:4].detach().numpy().tobytes()


class _Handle:
    """An ``aio_handle`` (see csrc/aio/py_lib/py_ds_aio.cpp): ``async_pread`` and ``async_pwrite`` return 0 once the
    transfer is queued and nonzero when it is not, as when the file cannot be opened with O_DIRECT; ``wait()`` returns
    the number of transfers that completed. ``status`` is returned by every submission without queueing it; ``lost``
    transfers are left out of what ``wait()`` returns. Without ``locks``, ``new_cpu_locked_tensor`` raises, as it does
    when mlock fails (csrc/pin_memory/deepspeed_pin_tensor.cpp)."""

    def __init__(self, handle, status=0, lost=0, locks=True):
        self._handle, self._status, self._lost, self._locks = handle, status, lost, locks

    def __getattr__(self, name):
        return getattr(self._handle, name)

    def new_cpu_locked_tensor(self, num_elem, example_tensor):
        if not self._locks:
            raise RuntimeError(f"could not allocate {num_elem} bytes of page-locked memory (see ulimit -l)")
        return self._handle.new_cpu_locked_tensor(num_elem, example_tensor)

    def async_pread(self, buffer, filename, file_offset=0):
        if self._status:
            return self._status
        return self._handle.async_pread(buffer, filename, file_offset)

    def async_pwrite(self, buffer, filename, file_offset=0):
        if self._status:
            return self._status
        return self._handle.async_pwrite(buffer, filename, file_offset)

    def wait(self):
        return self._handle.wait() - self._lost


def _patch_async_io(monkeypatch, **behaviour):
    real_load = AsyncIOBuilder.load

    class Op:

        def __init__(self, op):
            self._op = op

        def aio_handle(self, **kwargs):
            return _Handle(self._op.aio_handle(**kwargs), **behaviour)

    monkeypatch.setattr(AsyncIOBuilder, "load", lambda self, verbose=True: Op(real_load(self, verbose=verbose)))


# A transfer that DeepNVMe did not queue, and one that it did not complete: both must raise rather than leave whatever
# the buffer held before, as if it were the file's bytes.
FAILURES = pytest.mark.parametrize("failure,error", [(dict(status=-1), "could not submit"),
                                                     (dict(lost=1), "completed 0 of 1")],
                                   ids=["not_queued", "not_completed"])


@needs_aio
class TestFailedTransfersRaise:

    @staticmethod
    def _file(tmp_path, nbytes=64 << 10):
        path = tmp_path / "data.bin"
        path.write_bytes(bytes(range(256)) * (nbytes // 256))
        return str(path)

    @FAILURES
    def test_reader_read_ranges(self, tmp_path, monkeypatch, failure, error):
        path = self._file(tmp_path)
        _patch_async_io(monkeypatch, **failure)
        reader = FastFileReader(par=1)
        with pytest.raises(RuntimeError, match=error):
            reader.read_ranges(path, [(4096, 8192)])
        reader.close()

    @needs_skip_data
    @FAILURES
    def test_reader_source_of_a_save(self, tmp_path, monkeypatch, failure, error):
        src = str(tmp_path / "src.pt")
        torch.save({"t": torch.arange(64 << 10, dtype=torch.float32)}, src)
        loaded = torch.load(src, mmap=True, weights_only=False)
        handle = AsyncIOBuilder().load(verbose=False).aio_handle(block_size=1 << 20,
                                                                 queue_depth=8,
                                                                 single_submit=False,
                                                                 overlap_events=False,
                                                                 intra_op_parallelism=1)
        pinned = handle.new_cpu_locked_tensor(2 * 4096, torch.empty(0, dtype=torch.uint8))
        writer = FastFileWriter(str(tmp_path / "out.pt"),
                                FastFileWriterConfig(dnvme_handle=handle, pinned_tensor=pinned))
        _patch_async_io(monkeypatch, **failure)
        reader = FastFileReader(par=1)
        with pytest.raises(RuntimeError, match=error):
            writer.save(loaded, source=reader.mapped_source(src))
        writer.close()
        reader.close()

    @FAILURES
    def test_zero12_read_of_fragments_in_a_shard(self, tmp_path, monkeypatch, failure, error):
        path = self._file(tmp_path)
        _patch_async_io(monkeypatch, **failure)
        z12 = aio_io.Zero12(1)
        z12.ensure(8192)
        with pytest.raises(RuntimeError, match=error):
            z12.read_pointer_rows([(path, 4100, 0, 8192)])

    @FAILURES
    def test_zero12_write_of_a_stacked_state(self, tmp_path, monkeypatch, failure, error):
        _patch_async_io(monkeypatch, **failure)
        z12 = aio_io.Zero12(1)
        z12.ensure(64 << 10)
        with pytest.raises(RuntimeError, match=error):
            z12.save({"t": z12.tensor(64 << 10, (16 << 10, ))}, str(tmp_path / "state.pt"))
            z12.flush()

    def test_zero12_read_of_a_fragment_beyond_the_end_of_the_shard(self, tmp_path):
        """The shard is shorter than its pointer files say, e.g. truncated by a copy."""
        path = self._file(tmp_path, 16 << 10)
        z12 = aio_io.Zero12(1)
        z12.ensure(8192)
        with pytest.raises(RuntimeError, match="ends before"):
            z12.read_pointer_rows([(path, 12288, 0, 8192)])


@pytest.fixture(autouse=True)
def _reset_aio_settings():
    yield
    aio_io.configure()


# An AutoEP ZeRO-2 checkpoint, as DeepSpeedEngine.save_checkpoint lays it out, with 4 DP ranks and 2 EP ranks: group 0
# holds a dense weight partitioned over all DP ranks, group 1 the local experts of the rank's EP rank, partitioned over
# its 2 expert-DP ranks (DP ranks r and r + 2 for EP rank r).
DP, EP, EXPERTS, LOCAL_EXPERTS = 4, 2, 4, 2
DENSE_SHAPE, EXPERT_SHAPE = (8, 64), (16, 32)
WEIGHTS = ("w1", "w2", "w3")
STATES = ("fp32", "exp_avg", "exp_avg_sq")
AUTOEP_LAYERS = [{
    "moe_layer_id": 0,
    "module_path": "layer",
    "expert_key_prefix": "layer.experts",
    "num_experts": EXPERTS,
    "num_local_experts": LOCAL_EXPERTS,
    "ep_size": EP,
}]


def _source_tensors(expert_shapes=None):
    expert_shapes = expert_shapes or dict.fromkeys(WEIGHTS, EXPERT_SHAPE)
    g = torch.Generator().manual_seed(0)
    dense = {state: torch.randn(DENSE_SHAPE, generator=g) for state in STATES}
    experts = {(w, state): torch.randn((EXPERTS, *expert_shapes[w]), generator=g) for w in WEIGHTS for state in STATES}
    return dense, experts


def _write_autoep_zero2_checkpoint(ckpt_dir, expert_shapes=None, expert_group_padding=0):
    """``expert_shapes``: the shape of one expert of each weight. ``expert_group_padding``: extra elements in the
    padded expert group before partitioning among expert-DP ranks."""
    expert_shapes = expert_shapes or dict.fromkeys(WEIGHTS, EXPERT_SHAPE)
    os.makedirs(ckpt_dir)
    dense, experts = _source_tensors(expert_shapes)
    dense_part = dense["fp32"].numel() // DP
    expert_numels = [LOCAL_EXPERTS * torch.Size(expert_shapes[w]).numel() for w in WEIGHTS]
    expert_part = (sum(expert_numels) + expert_group_padding) // (DP // EP)
    for dp_rank in range(DP):
        ep_rank, edp_rank = dp_rank % EP, dp_rank // EP
        local = slice(ep_rank * LOCAL_EXPERTS, (ep_rank + 1) * LOCAL_EXPERTS)
        flat = {
            state: [
                dense[state].flatten()[dp_rank * dense_part:(dp_rank + 1) * dense_part].clone(),
                torch.cat([experts[(w, state)][local].flatten()
                           for w in WEIGHTS])[edp_rank * expert_part:(edp_rank + 1) * expert_part].clone(),
            ]
            for state in STATES
        }
        padding = max(0, (edp_rank + 1) * expert_part - sum(expert_numels))
        if padding:
            for state in STATES:
                flat[state][1] = torch.cat([flat[state][1], torch.full((padding, ), -9876.0)])
        expert_slices = OrderedDict()
        for i, w in enumerate(WEIGHTS):
            start = sum(expert_numels[:i])
            lo = max(start, edp_rank * expert_part)
            hi = min(start + expert_numels[i], (edp_rank + 1) * expert_part)
            if hi > lo:
                expert_slices[f"layer.experts.{w}"] = fragment_address(numel=hi - lo,
                                                                       start=lo - edp_rank * expert_part)
        torch.save(
            {
                OPTIMIZER_STATE_DICT: {
                    ZERO_STAGE:
                    2,
                    PARTITION_COUNT: [DP, DP // EP],
                    GROUP_PADDINGS: [0, padding],
                    BASE_OPTIMIZER_STATE: {
                        "state": {
                            group: {
                                "step": torch.tensor(5.0),
                                "exp_avg": flat["exp_avg"][group],
                                "exp_avg_sq": flat["exp_avg_sq"][group]
                            }
                            for group in range(2)
                        },
                        "param_groups": [{
                            "lr": 0.1,
                            "params": [group]
                        } for group in range(2)],
                    },
                    SINGLE_PARTITION_OF_FP32_GROUPS:
                    flat["fp32"],
                    PARAM_SLICE_MAPPINGS:
                    [OrderedDict({"dense.weight": fragment_address(numel=dense_part, start=0)}), expert_slices],
                }
            }, os.path.join(ckpt_dir, f"bf16_zero_pp_rank_{dp_rank}_mp_rank_00_optim_states.pt"))
    module = {"dense.weight": dense["fp32"].bfloat16()}
    module.update({f"layer.experts.{w}": experts[(w, "fp32")][:LOCAL_EXPERTS].bfloat16() for w in WEIGHTS})
    torch.save(
        {
            "module":
            module,
            PARAM_SHAPES: [
                OrderedDict({"dense.weight": torch.Size(DENSE_SHAPE)}),
                OrderedDict({f"layer.experts.{w}": torch.Size((LOCAL_EXPERTS, *expert_shapes[w]))
                             for w in WEIGHTS}),
            ],
            "ds_config": {
                "use_data_before_expert_parallelism": False
            },
            AUTOEP_LAYERS_KEY:
            AUTOEP_LAYERS,
            UNIVERSAL_CHECKPOINT_INFO: {
                UNIVERSAL_CHECKPOINT_VERSION_KEY: UNIVERSAL_CHECKPOINT_VERSION_VALUE
            },
            CHECKPOINT_PARALLEL_DIMS: {
                CHECKPOINT_PP_DEGREE: 1,
                CHECKPOINT_TP_DEGREE: 1
            },
            "iteration":
            5,
        }, os.path.join(ckpt_dir, "mp_rank_00_model_states.pt"))
    for expert in range(EXPERTS):
        torch.save({f"layer.experts.{w}.{expert}": experts[(w, "fp32")][expert].bfloat16()
                    for w in WEIGHTS}, os.path.join(ckpt_dir, f"layer_0_expert_{expert}_mp_rank_00_model_states.pt"))


@pytest.mark.skipif(sys.platform != "linux", reason="requires a Linux file mapping")
@pytest.mark.parametrize("fallback", [None, "mapping", "write", "legacy"])
def test_extract_padded_group_fragments(tmp_path, monkeypatch, fallback):
    from deepspeed.checkpoint.deepspeed_checkpoint import DeepSpeedCheckpoint
    from deepspeed.checkpoint.ds_to_universal import extract_zero_shards

    source = tmp_path / "source"
    _write_autoep_zero2_checkpoint(str(source), expert_group_padding=8)
    rank = DP - 1
    shard_path = source / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt"
    shard = torch.load(shard_path, weights_only=False)
    assert shard[OPTIMIZER_STATE_DICT][GROUP_PADDINGS][1] == 8
    if fallback == "legacy":
        torch.save(shard, shard_path, _use_new_zipfile_serialization=False)
    del shard

    checkpoint = DeepSpeedCheckpoint(str(source))
    reference, extracted = tmp_path / "reference", tmp_path / "extracted"
    if fallback == "mapping":
        monkeypatch.setattr(aio_io, "mapping_base", lambda _: None)
    elif fallback == "write":

        def failed_write(*args):
            raise OSError("pointer write failed")

        monkeypatch.setattr(aio_io, "write_pointers", failed_write)
    # A rank is extracted once during a conversion. Test the pointer path before loading the reference.
    extract_zero_shards(str(extracted), checkpoint, (0, 0, rank), pointers=True)
    extract_zero_shards(str(reference), checkpoint, (0, 0, rank))

    # Ordinary consumers still get compact, padding-free Adam states.
    ordinary = checkpoint.get_zero_checkpoint_state(0, 0, rank)[OPTIMIZER_STATE_DICT]
    assert ordinary[GROUP_PADDINGS] == [0, 0]
    for state in ("exp_avg", "exp_avg_sq"):
        tensor = ordinary[BASE_OPTIMIZER_STATE]["state"][1][state]
        assert tensor.untyped_storage().nbytes() == tensor.numel() * tensor.element_size()

    fragments = list(reference.rglob("fp32.*")) + list(reference.rglob("exp_avg.*")) + list(
        reference.rglob("exp_avg_sq.*"))
    assert any("layer.experts" in str(path) and path.name.startswith("exp_avg.") for path in fragments)
    for ref_path in fragments:
        expected = torch.load(ref_path, weights_only=False)
        path = extracted / ref_path.relative_to(reference)
        pointer = aio_io.read_pointer(path)
        if fallback is None:
            assert pointer is not None, str(path.relative_to(extracted))
            assert pointer["numel"] == expected.numel()
            assert pointer["shard"] == str(shard_path.resolve())
            with open(pointer["shard"], "rb") as source_file:
                source_file.seek(pointer["offset"])
                assert source_file.read(pointer["numel"] * 4) == expected.numpy().tobytes()
        else:
            assert pointer is None
            actual = torch.load(path, weights_only=False)
            assert torch.equal(actual, expected)
            assert actual.untyped_storage().nbytes() == expected.numel() * expected.element_size()


def _convert(ckpt_dir, out_dir, num_workers=1):
    convert_to_universal(
        SimpleNamespace(input_folder=ckpt_dir,
                        output_folder=out_dir,
                        num_extract_workers=num_workers,
                        num_merge_workers=num_workers,
                        keep_temp_folder=False,
                        strict=True,
                        inject_missing_state=False))


def _contents(out_dir):
    """Every file of a universal checkpoint, loaded, with tensors as (dtype, shape, bytes): files written by DeepNVMe
    and by torch.save to a path differ in the names of their zip records, so the bytes of the files are not compared."""

    def canonical(value):
        if torch.is_tensor(value):
            return (value.dtype, tuple(value.shape),
                    value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        if isinstance(value, dict):
            return {k: canonical(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(canonical(v) for v in value)
        return value

    contents = {}
    for root, _, files in os.walk(out_dir):
        for name in files:
            path = os.path.join(root, name)
            contents[os.path.relpath(path, out_dir)] = canonical(torch.load(path, weights_only=False))
    return contents


@pytest.fixture(scope="module")
def autoep_checkpoint(tmp_path_factory):
    ckpt_dir = str(tmp_path_factory.mktemp("autoep") / "ckpt")
    _write_autoep_zero2_checkpoint(ckpt_dir)
    return ckpt_dir


@pytest.fixture(scope="module")
def deepnvme_conversion(autoep_checkpoint, tmp_path_factory):
    out_dir = str(tmp_path_factory.mktemp("deepnvme") / "universal")
    _convert(autoep_checkpoint, out_dir)
    assert aio_io.enabled()
    aio_io.configure()
    return _contents(out_dir)


def _assert_rebuilds_every_state(contents, expert_shapes=None):
    dense, experts = _source_tensors(expert_shapes)
    for state in STATES:
        assert contents[f"zero/dense.weight/{state}.pt"][PARAM][2] == dense[state].numpy().tobytes()
        for w in WEIGHTS:
            saved = contents[f"zero/layer.experts.{w}/{state}.pt"][PARAM]
            assert saved[:2] == (torch.float32, tuple(experts[(w, state)].shape))
            assert saved[2] == experts[(w, state)].numpy().tobytes()


@needs_aio
def test_deepnvme_conversion_of_an_autoep_checkpoint_rebuilds_every_state(deepnvme_conversion):
    _assert_rebuilds_every_state(deepnvme_conversion)


@needs_aio
@pytest.mark.parametrize("legacy_rank", [None, DP - 1], ids=["mapped", "unmappable"])
def test_padded_expert_checkpoint_uses_phased_consolidation(tmp_path, legacy_rank):
    from deepspeed.checkpoint.autoep_universal import _zero12_state_reads

    source, target = tmp_path / "source", tmp_path / "target"
    _write_autoep_zero2_checkpoint(str(source), expert_group_padding=8)
    if legacy_rank is not None:
        shard = source / f"bf16_zero_pp_rank_{legacy_rank}_mp_rank_00_optim_states.pt"
        torch.save(torch.load(shard, weights_only=False), shard, _use_new_zipfile_serialization=False)

    # Use a fresh converter process, without mappings, pools or AIO handles inherited from other tests.
    # Retain its own fragments so we can verify what the real phased planner actually received.
    repo = os.path.dirname(os.path.dirname(deepspeed.__file__))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([repo, os.environ.get("PYTHONPATH", "")]))
    command = [sys.executable, "-m", "deepspeed.checkpoint.ds_to_universal", "--input_folder", str(source)]
    command += [
        "--output_folder",
        str(target), "--num_extract_workers", "2", "--num_merge_workers", "2", "--keep_temp_folder"
    ]
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stdout + result.stderr
    phase_log = "\n".join(line for line in result.stdout.splitlines()
                          if "phased" in line or "fragment pointers" in line)

    temp = target / "tmp"
    local_shape = (LOCAL_EXPERTS, *EXPERT_SHAPE)
    expert_info = get_autoep_zero12_expert_param_info(AUTOEP_LAYERS)
    num_fragments = 0
    for name, metadata in expert_info.items():
        for state in STATES:
            fragments = list((temp / name / "0").glob(state + ".*"))
            num_fragments += len(fragments)
            for fragment in fragments:
                rank = int(fragment.suffix[1:])
                pointer = aio_io.read_pointer(fragment)
                assert (pointer is None) == (rank == legacy_rank), (str(fragment), phase_log)
                if pointer is not None:
                    shard = source / f"bf16_zero_pp_rank_{rank}_mp_rank_00_optim_states.pt"
                    assert pointer["shard"] == str(shard.resolve())
            # Existing planner must see all the logical elements and only pointers from each expert rank.
            layout = _zero12_state_reads(name, state, metadata, local_shape, str(temp), DP, False)
            if legacy_rank is None or name.endswith(".w1"):
                assert layout is not None, (name, state)
                assert layout[1] == EXPERTS * torch.Size(EXPERT_SHAPE).numel()
            else:
                assert layout is None, (name, state)
    assert num_fragments == 24
    _assert_rebuilds_every_state({f"zero/{name}": obj for name, obj in _contents(target / "zero").items()})
    if legacy_rank is None:
        assert "phased consolidation pid" in result.stdout and "redoing it without phases" not in result.stdout, phase_log
    else:
        assert "redoing it without phases" in result.stdout, phase_log


def test_autoep_conversion_preserves_groups_before_the_first_dense_step(tmp_path):
    # Only the expert group has taken a step. Enumerating Adam states would drop one of the two groups.
    source, target = tmp_path / "source", tmp_path / "target"
    _write_autoep_zero2_checkpoint(source)
    for shard in source.glob("*_optim_states.pt"):
        checkpoint = torch.load(shard, weights_only=False)
        del checkpoint[OPTIMIZER_STATE_DICT][BASE_OPTIMIZER_STATE]["state"][0]
        torch.save(checkpoint, shard)

    _convert(str(source), str(target))
    contents = _contents(target)
    dense, experts = _source_tensors()
    assert contents["zero/optimizer_state.pt"][PARAM_GROUP_PARAM_NAMES] == [["dense.weight"],
                                                                            [f"layer.experts.{w}" for w in WEIGHTS]]
    assert contents["zero/dense.weight/fp32.pt"][PARAM][2] == dense["fp32"].numpy().tobytes()
    for state in ("exp_avg", "exp_avg_sq", "step"):
        assert f"zero/dense.weight/{state}.pt" not in contents
    for w in WEIGHTS:
        for state in STATES:
            assert contents[f"zero/layer.experts.{w}/{state}.pt"][PARAM][2] == experts[(w, state)].numpy().tobytes()


@needs_aio
def test_forked_workers_of_a_process_that_already_converted_a_checkpoint_do_not_hang(
        autoep_checkpoint, deepnvme_conversion, tmp_path):
    """The conversion in ``deepnvme_conversion`` left this process with DeepNVMe handles, which the forked merge workers
    inherit; one of them that replaced its inherited handle hung joining I/O threads that only exist in the parent."""
    out_dir = str(tmp_path / "universal")
    _convert(autoep_checkpoint, out_dir, num_workers=2)
    assert _contents(out_dir) == deepnvme_conversion


@needs_aio
def test_phased_consolidation_after_a_pool_left_by_another_conversion(autoep_checkpoint, tmp_path, capfd):
    """Worker 0 of 2 consolidates w1, then w3, which is larger. Its buffers were sized for the experts of the conversion
    that left the pool, and growing them in the loop discarded w1's last state, serialized but not yet written."""
    shapes = {"w1": EXPERT_SHAPE, "w2": EXPERT_SHAPE, "w3": (4 * EXPERT_SHAPE[0], EXPERT_SHAPE[1])}
    ckpt_dir = str(tmp_path / "ckpt")
    _write_autoep_zero2_checkpoint(ckpt_dir, shapes)
    os.makedirs(tmp_path / "left")
    assert aio_io.enable_if_usable(os.path.join(autoep_checkpoint, "mp_rank_00_model_states.pt"),
                                   str(tmp_path / "left"))
    prestart_zero12_pool(get_autoep_zero12_expert_param_info(AUTOEP_LAYERS),
                         {f"layer.experts.{w}": (LOCAL_EXPERTS, *EXPERT_SHAPE)
                          for w in WEIGHTS}, DP, 2)
    out_dir = str(tmp_path / "universal")

    _convert(ckpt_dir, out_dir, num_workers=2)

    _assert_rebuilds_every_state(_contents(out_dir), shapes)
    output = capfd.readouterr().out
    assert "phased consolidation pid" in output and "redoing it without phases" not in output


def _no_o_direct_platform(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delattr(os, "O_DIRECT")


# Each is a reason the conversion cannot use DeepNVMe, and must then write with torch.save what DeepNVMe would have
# written: a file system that rejects O_DIRECT (DeepNVMe cannot queue any transfer), no async_io op, or a platform
# without O_DIRECT, which must not reach code that uses os.O_DIRECT.
@needs_aio
@pytest.mark.parametrize("unusable", [
    lambda monkeypatch: _patch_async_io(monkeypatch, status=-1),
    lambda monkeypatch: monkeypatch.setattr(AsyncIOBuilder, "load", lambda self, verbose=True: 1 / 0),
    _no_o_direct_platform,
],
                         ids=["file_system_without_o_direct", "no_async_io_op", "platform_without_o_direct"])
def test_conversion_without_deepnvme_writes_the_same_universal_checkpoint(autoep_checkpoint, deepnvme_conversion,
                                                                          tmp_path, monkeypatch, unusable):
    unusable(monkeypatch)
    out_dir = str(tmp_path / "universal")

    _convert(autoep_checkpoint, out_dir)

    assert not aio_io.enabled()
    assert _contents(out_dir) == deepnvme_conversion


def _ignores_locked_memory_limit():
    """mlock ignores RLIMIT_MEMLOCK in a process with CAP_IPC_LOCK."""
    try:
        with open("/proc/self/status") as f:
            return any(line.startswith("CapEff:") and int(line.split()[1], 16) >> 14 & 1 for line in f)
    except OSError:
        return False


@needs_aio
@pytest.mark.skipif(_ignores_locked_memory_limit(), reason="mlock ignores RLIMIT_MEMLOCK with CAP_IPC_LOCK")
def test_conversion_under_a_low_locked_memory_limit_writes_the_same_universal_checkpoint(
        autoep_checkpoint, deepnvme_conversion, tmp_path):
    """Under ``ulimit -l`` of 1 MiB the probe can lock its block but not the write buffers of a process, so the
    conversion uses torch.save. A failed lock aborts the process unless it raises, hence a separate process."""
    out_dir = str(tmp_path / "universal")
    limit = 1 << 20
    command = [sys.executable, "-m", "deepspeed.checkpoint.ds_to_universal", "--input_folder", autoep_checkpoint]
    command += ["--output_folder", out_dir, "--num_extract_workers", "1", "--num_merge_workers", "1"]
    repo = os.path.dirname(os.path.dirname(deepspeed.__file__))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([repo, os.environ.get("PYTHONPATH", "")]))
    result = subprocess.run(command,
                            preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_MEMLOCK, (limit, limit)),
                            env=env,
                            capture_output=True,
                            text=True,
                            timeout=900)

    assert result.returncode == 0, result.stdout[-2000:] + result.stderr[-2000:]
    assert "DeepNVMe not used (Unsupported: cannot lock" in result.stdout
    assert _contents(out_dir) == deepnvme_conversion


@needs_aio
def test_conversion_that_cannot_lock_buffers_after_the_probe_writes_the_same_universal_checkpoint(
        autoep_checkpoint, deepnvme_conversion, tmp_path, monkeypatch):
    """Buffers sized to the checkpoint are locked after the probe, in every stage. A stage that cannot lock them reads
    the pointer files and writes its files without them."""
    monkeypatch.setattr(aio_io, "_zero12", None)
    monkeypatch.setattr(aio_io, "_unlocked_pid", None)
    enable_if_usable = aio_io.enable_if_usable

    def probe_then_fail_to_lock(*args):
        decision = enable_if_usable(*args)
        monkeypatch.setattr(aio_io, "_io", None)
        _patch_async_io(monkeypatch, locks=False)
        return decision

    monkeypatch.setattr(aio_io, "enable_if_usable", probe_then_fail_to_lock)
    out_dir = str(tmp_path / "universal")

    _convert(autoep_checkpoint, out_dir)

    assert aio_io.enabled()
    assert _contents(out_dir) == deepnvme_conversion


def test_expert_consolidation_raises_when_its_workers_die(tmp_path, monkeypatch):
    """Here every worker's initializer raises; a worker can also be killed, e.g. for memory. multiprocessing.Pool
    started a new worker for each one that died and waited forever for the tasks lost with them."""
    bad_settings = dict(aio_io.settings(), block_size=0)
    monkeypatch.setattr(aio_io, "settings", lambda: bad_settings)
    info = get_autoep_zero12_expert_param_info(AUTOEP_LAYERS)
    slice_shapes = {name: (LOCAL_EXPERTS, *EXPERT_SHAPE) for name in info}

    with pytest.raises(BrokenProcessPool):
        consolidate_autoep_zero12_expert_states(str(tmp_path),
                                                str(tmp_path),
                                                info,
                                                slice_shapes,
                                                DP,
                                                1,
                                                False,
                                                num_workers=2)


def test_torch_path_does_not_read_a_pointer_file_through_deepnvme(tmp_path, monkeypatch):
    """A pointer file left in the temp folder by a conversion that used DeepNVMe is not read with DeepNVMe by a
    conversion that uses torch.save: it is an error, as any file that is not a torch.save file is."""
    pointer = str(tmp_path / "exp_avg.00")
    aio_io.write_pointers(str(tmp_path / "shard.pt"), [(0, 4096, pointer)])
    monkeypatch.setitem(aio_io._settings, "enabled", False)
    monkeypatch.setattr(aio_io, "read_fragments",
                        lambda pointers: pytest.fail("a pointer file was read with DeepNVMe"))
    with pytest.raises(Exception):
        _load_fragments([pointer])
    with pytest.raises(Exception):
        _load_zero12_fragment(pointer)
