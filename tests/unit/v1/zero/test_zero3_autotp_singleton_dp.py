# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""Unit tests for unsharding pre-partitioned ZeRO-3 params when DP world size is 1 (#9278)."""

from types import SimpleNamespace

import pytest
import torch

from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.engine import DeepSpeedEngine
from deepspeed.runtime.swap_tensor.partitioned_param_swapper import PartitionedParamStatus
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus


class _FakeProcessGroup:

    def __init__(self, ranks, rank=0):
        self.ranks = list(ranks)
        self.rank = rank


def _make_partitioned_param(full_values: torch.Tensor, actual_group: _FakeProcessGroup):
    """Simulate a parameter partitioned over ``actual_group`` during ``zero.Init``."""
    world_size = len(actual_group.ranks)
    shard_len = full_values.numel() // world_size
    param = torch.nn.Parameter(torch.empty(0, dtype=full_values.dtype))
    param.ds_id = 1
    param.ds_process_group = actual_group
    param.ds_zero_placement_family = "replicated"
    param.ds_numel = full_values.numel()
    param.ds_numel_aligned = full_values.numel()
    param.ds_status = ZeroParamStatus.NOT_AVAILABLE

    shard = full_values.reshape(-1)[:shard_len].clone()
    shard.requires_grad = False
    shard.ds_numel = shard_len
    shard.status = PartitionedParamStatus.AVAILABLE
    shard.final_location = "nvme"
    param.ds_tensor = shard

    def _all_gather():
        param.data = full_values.clone()
        param.ds_status = ZeroParamStatus.AVAILABLE

    param.all_gather = _all_gather
    return param


def _patch_dist(monkeypatch):
    import deepspeed.runtime.engine as engine_mod

    monkeypatch.setattr(engine_mod.dist, "get_world_size", lambda group=None: len(group.ranks))
    monkeypatch.setattr(engine_mod.dist, "get_rank", lambda group=None: group.rank)
    monkeypatch.setattr(engine_mod.dist, "get_all_ranks_from_group", lambda group: group.ranks)


def test_resolve_zero3_param_placement_unshards_wider_group_for_singleton_dp(monkeypatch):
    """Parameters created under zero.Init over a wider world group must be unsharded and
    re-tagged to the singleton DP group when AutoTP consumes every rank (dp_world_size == 1)."""
    _patch_dist(monkeypatch)

    world_group = _FakeProcessGroup(ranks=[0, 1], rank=0)
    singleton_dp_group = _FakeProcessGroup(ranks=[0], rank=0)

    full = torch.arange(16, dtype=torch.float32)
    norm_weight = _make_partitioned_param(full, world_group)
    module = torch.nn.Module()
    module.register_parameter("norm_weight", norm_weight)

    engine = SimpleNamespace(
        module=module,
        seq_data_parallel_group=singleton_dp_group,
        _is_same_process_group=DeepSpeedEngine._is_same_process_group,
        _unshard_param_for_singleton_dp=DeepSpeedEngine._unshard_param_for_singleton_dp,
    )

    DeepSpeedEngine._resolve_zero3_param_placement(engine)

    assert norm_weight.ds_process_group is singleton_dp_group
    assert norm_weight.ds_zero_partition_process_group is singleton_dp_group
    assert norm_weight.ds_zero_partition_rank == 0
    assert norm_weight.ds_zero_partition_world_size == 1
    assert norm_weight.ds_numel == full.numel()
    assert norm_weight.ds_numel_aligned == full.numel()
    assert norm_weight.ds_tensor.ds_numel == full.numel()
    assert norm_weight.ds_tensor.status == PartitionedParamStatus.AVAILABLE
    assert norm_weight.ds_tensor.final_location is None
    assert norm_weight.ds_tensor.requires_grad is False
    assert norm_weight.ds_status == ZeroParamStatus.AVAILABLE
    assert torch.equal(norm_weight.ds_tensor, full)


def test_resolve_zero3_param_placement_keeps_actual_group_when_dp_not_singleton(monkeypatch):
    """When DP world size > 1, pre-partitioned parameters keep their original actual_group."""
    _patch_dist(monkeypatch)

    world_group = _FakeProcessGroup(ranks=[0, 1, 2, 3], rank=1)
    dp_group = _FakeProcessGroup(ranks=[0, 2], rank=0)

    full = torch.arange(16, dtype=torch.float32)
    param = _make_partitioned_param(full, world_group)
    called = []
    param.all_gather = lambda: called.append(True)
    module = torch.nn.Module()
    module.register_parameter("w", param)

    engine = SimpleNamespace(
        module=module,
        seq_data_parallel_group=dp_group,
        _is_same_process_group=DeepSpeedEngine._is_same_process_group,
        _unshard_param_for_singleton_dp=DeepSpeedEngine._unshard_param_for_singleton_dp,
    )

    DeepSpeedEngine._resolve_zero3_param_placement(engine)

    assert called == []
    assert param.ds_process_group is world_group
    assert param.ds_zero_partition_process_group is world_group
    assert param.ds_zero_partition_world_size == 4


@pytest.mark.skipif(not get_accelerator().is_available(), reason="requires accelerator device")
def test_unshard_param_for_singleton_dp_preserves_offloaded_ds_tensor_device(monkeypatch):
    """If ``param.ds_tensor`` was offloaded to CPU while ``all_gather()`` materializes on GPU,
    unsharding must preserve the offloaded ``ds_tensor`` device."""
    _patch_dist(monkeypatch)

    world_group = _FakeProcessGroup(ranks=[0, 1], rank=0)
    singleton_dp_group = _FakeProcessGroup(ranks=[0], rank=0)

    full_cpu = torch.arange(16, dtype=torch.float32)
    param = _make_partitioned_param(full_cpu, world_group)
    # Simulate all_gather materializing on accelerator while ds_tensor lives on CPU.
    device = get_accelerator().current_device_name()
    param.all_gather = lambda: (setattr(param, "data", full_cpu.to(device)),
                                setattr(param, "ds_status", ZeroParamStatus.AVAILABLE))

    module = torch.nn.Module()
    module.register_parameter("w", param)
    engine = SimpleNamespace(
        module=module,
        seq_data_parallel_group=singleton_dp_group,
        _is_same_process_group=DeepSpeedEngine._is_same_process_group,
        _unshard_param_for_singleton_dp=DeepSpeedEngine._unshard_param_for_singleton_dp,
    )

    DeepSpeedEngine._resolve_zero3_param_placement(engine)

    assert param.ds_tensor.device.type == "cpu"
    assert torch.equal(param.ds_tensor, full_cpu)
