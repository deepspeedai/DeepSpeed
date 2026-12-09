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
                                            CHECKPOINT_TP_DEGREE, PARAM_SHAPES, UNIVERSAL_CHECKPOINT_INFO)
from deepspeed.checkpoint.ds_to_universal import _aggregate_autoep_zero12_metadata
from deepspeed.runtime.engine import _checkpoint_parallel_metadata

PP2_TP1 = {CHECKPOINT_PP_DEGREE: 2, CHECKPOINT_TP_DEGREE: 1}
PP1_TP2 = {CHECKPOINT_PP_DEGREE: 1, CHECKPOINT_TP_DEGREE: 2}


def _write_checkpoint_layout(tmpdir, parallel_dimensions, autoep_metadata=None):
    for mp_rank, dimensions in enumerate(parallel_dimensions):
        state = {PARAM_SHAPES: [{}], UNIVERSAL_CHECKPOINT_INFO: {"source": "writer"}, "ds_config": {}}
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
