# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import errno
import os
import shutil
from types import SimpleNamespace

import pytest
import torch

from deepspeed.checkpoint import DeepSpeedCheckpoint, ZeROCheckpoint, get_model_3d_descriptor, model_3d_desc
from deepspeed.checkpoint import utils as checkpoint_utils
from deepspeed.checkpoint.constants import (AUTOEP_LAYERS_KEY, CHECKPOINT_PARALLEL_DIMS, CHECKPOINT_PP_DEGREE,
                                            CHECKPOINT_TP_DEGREE, PARAM_SHAPES, UNIVERSAL_CHECKPOINT_INFO,
                                            UNIVERSAL_CHECKPOINT_VERSION_KEY, UNIVERSAL_CHECKPOINT_VERSION_VALUE)
from deepspeed.checkpoint import aio_io, ds_to_universal
from deepspeed.checkpoint.ds_to_universal import _aggregate_autoep_zero12_metadata, _skip_expert_fp32
from deepspeed.runtime.base_optimizer import _universal_checkpoint_tp_info
from deepspeed.runtime.config import DeepSpeedConfig
from deepspeed.runtime.engine import _checkpoint_parallel_metadata, _default_universal_checkpoint_info

PP2_TP1 = {CHECKPOINT_PP_DEGREE: 2, CHECKPOINT_TP_DEGREE: 1}
PP1_TP2 = {CHECKPOINT_PP_DEGREE: 1, CHECKPOINT_TP_DEGREE: 2}
PP1_TP1 = {CHECKPOINT_PP_DEGREE: 1, CHECKPOINT_TP_DEGREE: 1}

# Mirrors deepspeed.runtime.sequence_parallel.parallel_state_sp, whose model-parallel accessors report
# the Ulysses sequence-parallel group.
ULYSSES_SP2_MPU = SimpleNamespace(initialize_sequence_parallel=lambda size: None,
                                  get_model_parallel_world_size=lambda: 2,
                                  get_model_parallel_rank=lambda: 1)
TP2_MPU = SimpleNamespace(get_tensor_model_parallel_world_size=lambda: 2, get_tensor_model_parallel_rank=lambda: 1)


def _write_checkpoint_layout(tmpdir, parallel_dimensions, autoep_metadata=None, mp_world_size=None, ds_configs=None):
    for mp_rank, dimensions in enumerate(parallel_dimensions):
        ds_config = ds_configs[mp_rank] if ds_configs is not None else {}
        state = {PARAM_SHAPES: [{}], UNIVERSAL_CHECKPOINT_INFO: {"source": "writer"}, "ds_config": ds_config}
        if mp_world_size is not None:
            state["mp_world_size"] = mp_world_size
        if autoep_metadata is not None:
            state[AUTOEP_LAYERS_KEY] = autoep_metadata
        if dimensions is not None:
            state[CHECKPOINT_PARALLEL_DIMS] = dimensions
        torch.save(state, os.path.join(str(tmpdir), f"mp_rank_{mp_rank:02d}_model_states.pt"))
        for dp_rank in range(2):
            torch.save({},
                       os.path.join(str(tmpdir), f"bf16_zero_pp_rank_{dp_rank}_mp_rank_{mp_rank:02d}_optim_states.pt"))


def _do_reshape(src_3d, tgt_3d):
    assert src_3d.can_reshape(tgt_3d)
    new_3d_map = src_3d.reshape(tgt_3d)

    assert len(new_3d_map) == tgt_3d.dp_degree
    for new_2d_map in new_3d_map:
        assert new_2d_map.pp_degree == tgt_3d.pp_degree
        assert new_2d_map.tp_degree == tgt_3d.tp_degree

    return new_3d_map


# Specify 3d shape as pp/tp/dp
def test_reshape_222_to_111():
    src_3d = model_3d_desc(pp_degree=2, tp_degree=2, dp_degree=2)
    tgt_3d = model_3d_desc(pp_degree=1, tp_degree=1, dp_degree=1)

    new_3d_map = _do_reshape(src_3d, tgt_3d)

    assert new_3d_map[0].get_data(pp_index=0, tp_index=0) == [0, 4, 1, 5, 2, 6, 3, 7]


def test_reshape_222_to_121():
    src_3d = model_3d_desc(pp_degree=2, tp_degree=2, dp_degree=2)
    tgt_3d = model_3d_desc(pp_degree=1, tp_degree=2, dp_degree=1)

    new_3d_map = _do_reshape(src_3d, tgt_3d)

    assert new_3d_map[0].get_data(pp_index=0, tp_index=0) == [0, 4, 2, 6]
    assert new_3d_map[0].get_data(pp_index=0, tp_index=1) == [1, 5, 3, 7]


def test_reshape_222_to_122():
    src_3d = model_3d_desc(pp_degree=2, tp_degree=2, dp_degree=2)
    tgt_3d = model_3d_desc(pp_degree=1, tp_degree=2, dp_degree=2)

    new_3d_map = _do_reshape(src_3d, tgt_3d)

    assert new_3d_map[0].get_data(pp_index=0, tp_index=0) == [0, 4]
    assert new_3d_map[0].get_data(pp_index=0, tp_index=1) == [1, 5]
    assert new_3d_map[1].get_data(pp_index=0, tp_index=0) == [2, 6]
    assert new_3d_map[1].get_data(pp_index=0, tp_index=1) == [3, 7]


def test_reshape_222_to_211():
    src_3d = model_3d_desc(pp_degree=2, tp_degree=2, dp_degree=2)
    tgt_3d = model_3d_desc(pp_degree=2, tp_degree=1, dp_degree=1)

    new_3d_map = _do_reshape(src_3d, tgt_3d)

    assert new_3d_map[0].get_data(pp_index=0, tp_index=0) == [0, 4, 1, 5]
    assert new_3d_map[0].get_data(pp_index=1, tp_index=0) == [2, 6, 3, 7]


@pytest.mark.parametrize("dimensions,error", [
    ([None, None], None),
    ([PP2_TP1, None], "missing from model-state files"),
    ([PP2_TP1, PP1_TP2], "disagrees across model-state files"),
])
def test_checkpoint_descriptor_legacy_and_invalid_metadata(tmpdir, dimensions, error):
    _write_checkpoint_layout(tmpdir, dimensions)
    if error:
        with pytest.raises(RuntimeError, match=error):
            get_model_3d_descriptor(str(tmpdir))
    else:
        descriptor = get_model_3d_descriptor(str(tmpdir))
        assert (descriptor.pp_degree, descriptor.tp_degree, descriptor.dp_degree) == (1, 2, 2)
        assert ZeROCheckpoint(str(tmpdir)).get_src_tp_degree() == 2


def test_sequence_parallel_mpu_records_no_model_parallelism():
    dimensions = _checkpoint_parallel_metadata(ULYSSES_SP2_MPU)[CHECKPOINT_PARALLEL_DIMS]
    assert dimensions == PP1_TP1
    assert _default_universal_checkpoint_info(dimensions) == {
        UNIVERSAL_CHECKPOINT_VERSION_KEY: UNIVERSAL_CHECKPOINT_VERSION_VALUE
    }
    assert _universal_checkpoint_tp_info(ULYSSES_SP2_MPU) == (0, 1)


def test_model_parallel_checkpoints_get_no_default_universal_info():
    assert _checkpoint_parallel_metadata(TP2_MPU)[CHECKPOINT_PARALLEL_DIMS] == PP1_TP2
    assert _default_universal_checkpoint_info(PP1_TP2) is None
    assert _default_universal_checkpoint_info(PP2_TP1) is None
    assert _universal_checkpoint_tp_info(TP2_MPU) == (1, 2)


def test_legacy_sequence_parallel_checkpoint_converts_as_tp1(tmpdir):
    _write_checkpoint_layout(tmpdir, [PP1_TP2], mp_world_size=1)
    descriptor = get_model_3d_descriptor(str(tmpdir))
    assert (descriptor.pp_degree, descriptor.tp_degree, descriptor.dp_degree) == (1, 1, 2)
    checkpoint = DeepSpeedCheckpoint(str(tmpdir))
    assert (checkpoint.pp_degree, checkpoint.tp_degree, checkpoint.dp_degree) == (1, 1, 2)


@pytest.mark.parametrize("mp_world_size", [None, 2])
def test_missing_tensor_parallel_file_is_not_relabeled(tmpdir, mp_world_size):
    _write_checkpoint_layout(tmpdir, [PP1_TP2], mp_world_size=mp_world_size)
    with pytest.raises(RuntimeError, match="does not match"):
        get_model_3d_descriptor(str(tmpdir))


def test_checkpoint_writer_discovery_and_consumers_load_model_files_once(tmpdir, monkeypatch):
    mpu = SimpleNamespace(get_pipe_parallel_world_size=lambda: 2, get_slice_parallel_world_size=lambda: 1)
    dimensions = _checkpoint_parallel_metadata(mpu)[CHECKPOINT_PARALLEL_DIMS]
    _write_checkpoint_layout(tmpdir, [dimensions, dimensions], autoep_metadata="malformed")

    original_load = torch.load
    model_loads = []

    def tracked_load(path, *args, **kwargs):
        if str(path).endswith("_model_states.pt"):
            model_loads.append(str(path))
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(torch, "load", tracked_load)
    checkpoint = DeepSpeedCheckpoint(str(tmpdir))
    with pytest.raises(RuntimeError, match="AutoEP metadata must be a list"):
        _aggregate_autoep_zero12_metadata(checkpoint.model_state_metadata)
    assert checkpoint.get_checkpoint_info(UNIVERSAL_CHECKPOINT_INFO) == {"source": "writer"}
    assert (checkpoint.pp_degree, checkpoint.tp_degree, checkpoint.dp_degree) == (2, 1, 2)
    assert model_loads == checkpoint.mp_rank_files


def _random_file(path, size):
    data = os.urandom(size)
    with open(path, "wb") as f:
        f.write(data)
    return data


@pytest.mark.skipif(not (hasattr(os, "O_DIRECT") and hasattr(os, "preadv")), reason="no direct I/O on this platform")
@pytest.mark.parametrize("size", [0, 1, 4096, 10 * 4096 + 7])
def test_direct_file_copy_is_byte_identical(tmpdir, monkeypatch, size):
    # Interleaved chunks and the unaligned tail must neither drop nor repeat bytes, whatever the file size.
    monkeypatch.setattr(checkpoint_utils, "COPY_CHUNK_BYTES", 4096)
    src, dst = os.path.join(tmpdir, "src.pt"), os.path.join(tmpdir, "dst.pt")
    data = _random_file(src, size)
    try:
        checkpoint_utils._direct_copy(src, dst, size, num_workers=3)
    except OSError as e:
        # A file system without direct I/O fails with EINVAL; a short read or write is a copy bug.
        if e.errno != errno.EINVAL:
            raise
        pytest.skip(f"no direct I/O in {tmpdir}: {e}")
    with open(dst, "rb") as f:
        assert f.read() == data


@pytest.mark.parametrize("clone", [True, False])
def test_copy_file_is_byte_identical(tmpdir, monkeypatch, clone):
    monkeypatch.setattr(checkpoint_utils, "PARALLEL_COPY_MIN_BYTES", 1)
    monkeypatch.setattr(checkpoint_utils, "COPY_CHUNK_BYTES", 4096)
    if not clone:
        monkeypatch.setattr(checkpoint_utils, "_clone_file", lambda src, dst: False)
    src = os.path.join(tmpdir, "mp_rank_00_model_states.pt")
    data = _random_file(src, 10 * 4096 + 7)
    out = os.path.join(tmpdir, "out")
    os.makedirs(out)
    checkpoint_utils.copy_file(src, out, num_workers=3)
    dst = os.path.join(out, os.path.basename(src))
    with open(dst, "rb") as f:
        assert f.read() == data
    assert os.stat(dst).st_mtime == os.stat(src).st_mtime


@pytest.mark.parametrize("clone", [True, False])
@pytest.mark.parametrize("same", ["same_dir", "hard_link"])
def test_copy_file_refuses_to_copy_a_file_onto_itself(tmpdir, monkeypatch, clone, same):
    monkeypatch.setattr(checkpoint_utils, "PARALLEL_COPY_MIN_BYTES", 1)
    if not clone:
        monkeypatch.setattr(checkpoint_utils, "_clone_file", lambda src, dst: False)
    src = os.path.join(tmpdir, "mp_rank_00_model_states.pt")
    data = _random_file(src, 10 * 4096 + 7)
    out = str(tmpdir)
    if same == "hard_link":
        out = os.path.join(tmpdir, "out")
        os.makedirs(out)
        os.link(src, os.path.join(out, os.path.basename(src)))
    with pytest.raises(shutil.SameFileError):
        checkpoint_utils.copy_file(src, out, num_workers=3)
    with open(src, "rb") as f:
        assert f.read() == data


@pytest.mark.parametrize("configs, expected", [
    ([{}, {}], True),
    ([{
        "checkpoint": {}
    }], True),
    ([{
        "checkpoint": {
            "universal_skip_expert_fp32": True
        }
    }], True),
    ([{
        "checkpoint": {
            "universal_skip_expert_fp32": False
        }
    }], False),
    ([{
        "checkpoint": {
            "universal_skip_expert_fp32": False
        }
    }, {}], False),
])
def test_skip_expert_fp32_is_read_from_the_checkpointed_ds_config(tmpdir, configs, expected):
    """DeepSpeedCheckpoint keeps only some of each model-states file's ds_config; the opt-out must be part of it."""
    _write_checkpoint_layout(tmpdir, [PP2_TP1] * len(configs) if len(configs) > 1 else [PP1_TP1], ds_configs=configs)
    assert _skip_expert_fp32(DeepSpeedCheckpoint(str(tmpdir)).model_state_metadata) is expected


def test_skip_expert_fp32_must_be_a_boolean(tmpdir):
    _write_checkpoint_layout(tmpdir, [PP1_TP1], ds_configs=[{"checkpoint": {"universal_skip_expert_fp32": "no"}}])
    with pytest.raises(RuntimeError, match="must be a boolean"):
        _skip_expert_fp32(DeepSpeedCheckpoint(str(tmpdir)).model_state_metadata)


def test_universal_skip_expert_fp32_config_knob():
    base = {"train_batch_size": 1}
    assert DeepSpeedConfig(base).universal_skip_expert_fp32 is True
    assert DeepSpeedConfig({
        **base, "checkpoint": {
            "universal_skip_expert_fp32": False
        }
    }).universal_skip_expert_fp32 is False


def test_aio_settings_are_chosen_by_the_caller_and_default_to_the_tuned_values():
    try:
        aio_io.configure()
        assert (aio_io.block_size(), aio_io.queue_depth()) == (aio_io.BLOCK_SIZE, aio_io.QUEUE_DEPTH)
        assert [aio_io.default_par(n) for n in (8, 16, 32)] == [4, 2, 1]
        aio_io.configure(block_size=4 << 20, queue_depth=32, intra_op_parallelism=3)
        assert (aio_io.block_size(), aio_io.queue_depth()) == (4 << 20, 32)
        assert [aio_io.default_par(n) for n in (8, 16, 32)] == [3, 3, 3]
        with pytest.raises(ValueError, match="block_size"):
            aio_io.configure(block_size=6144)
        assert aio_io.settings() == dict(block_size=4 << 20, queue_depth=32, intra_op_parallelism=3, enabled=False)
        with pytest.raises(ValueError, match="queue_depth must be positive"):
            aio_io.configure(queue_depth=0)
    finally:
        aio_io.configure()


@pytest.mark.parametrize("change", [dict(block_size=8192), dict(queue_depth=64), dict(intra_op_parallelism=3)])
def test_reconfiguring_aio_rebuilds_the_reader_writer_and_expert_handles(monkeypatch, change):
    from deepspeed.ops.op_builder import AsyncIOBuilder

    created, locked = [], set()

    class Handle:

        def __init__(self, single_submit, overlap_events, **options):
            created.append(options)

        def new_cpu_locked_tensor(self, nbytes, example):
            # Exercise allocation and release without reserving a full checkpoint write window.
            buf = example.new_empty(1).expand(nbytes)
            locked.add(id(buf))
            return buf

        def free_cpu_locked_tensor(self, buf):
            locked.remove(id(buf))

    def use_handles():
        aio_io.read_fragments([])
        aio_io.zero12().ensure(4096)
        aio_io.zero12().ensure_stage(4096)

    monkeypatch.setattr(AsyncIOBuilder, "load", lambda self, **kwargs: SimpleNamespace(aio_handle=Handle))
    config = dict(block_size=4096, queue_depth=32, intra_op_parallelism=2)
    try:
        aio_io.configure(**config)
        use_handles()
        count = len(created)
        assert locked
        aio_io.configure(**config, enabled=True)
        with pytest.raises(ValueError):
            aio_io.configure(block_size=6144)
        use_handles()
        assert len(created) == count

        config.update(change)
        aio_io.configure(**config, enabled=True)
        assert not locked
        use_handles()
        assert created[count:] == [config] * count
    finally:
        aio_io.configure()


def test_ds_to_universal_takes_aio_arguments(monkeypatch):
    monkeypatch.setattr("sys.argv", [
        "ds_to_universal", "--input_folder", "in", "--output_folder", "out", "--aio_block_size", "2097152",
        "--aio_queue_depth", "64", "--aio_intra_op_parallelism", "2"
    ])
    args = ds_to_universal.parse_arguments()
    assert (args.aio_block_size, args.aio_queue_depth, args.aio_intra_op_parallelism) == (2097152, 64, 2)
    monkeypatch.setattr("sys.argv", ["ds_to_universal", "--input_folder", "in", "--output_folder", "out"])
    args = ds_to_universal.parse_arguments()
    assert (args.aio_block_size, args.aio_queue_depth, args.aio_intra_op_parallelism) == (None, None, None)
