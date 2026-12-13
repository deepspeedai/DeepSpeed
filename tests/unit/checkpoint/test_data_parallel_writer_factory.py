# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import pytest

from deepspeed.runtime.model_checkpointing.data_parallel_writer_factory import DataParallelWriterFactory
from deepspeed.runtime.model_checkpointing.utils import MPUInfo, UniversalParallelInfo
from deepspeed.runtime.zero.config import ZeroStageEnum


def _parallel_info(global_rank, world_size=4, mpu_info=None):
    return UniversalParallelInfo(global_world_size=world_size,
                                 global_rank=global_rank,
                                 local_rank=global_rank,
                                 mpu_info=mpu_info,
                                 ep_info=None,
                                 pure_dp=mpu_info is None,
                                 num_machines=1,
                                 machine_rank=0,
                                 num_sockets=2)


@pytest.mark.parametrize("global_rank", [0, 1, 3])
def test_data_parallel_unset_without_mpu_is_written_by_rank_0(global_rank):
    """With no ``data_parallel`` and no mpu, rank 0 writes and the other ranks do not."""
    factory = DataParallelWriterFactory(_parallel_info(global_rank), None)
    config = factory.create_config(ZeroStageEnum.disabled, has_moe_layers=False)
    if global_rank == 0:
        assert (config.world_size, config.rank, config.global_rank) == (1, 0, 0)
    else:
        assert config is None


@pytest.mark.parametrize("dp_rank", [0, 1])
def test_data_parallel_unset_with_mpu_follows_the_mpu_data_parallel_rank(dp_rank):
    """With an mpu, the data-parallel rank decides, not the global rank."""
    mpu_info = MPUInfo(pp_world_size=1,
                       pp_rank=0,
                       tp_world_size=2,
                       tp_rank=0,
                       dp_world_size=2,
                       dp_peer_ranks=[0, 2],
                       dp_rank=dp_rank)
    factory = DataParallelWriterFactory(_parallel_info(global_rank=2 * dp_rank, mpu_info=mpu_info), None)
    config = factory.create_config(ZeroStageEnum.disabled, has_moe_layers=False)
    assert (config is not None) == (dp_rank == 0)


@pytest.mark.parametrize("zero_stage", [ZeroStageEnum.optimizer_states, ZeroStageEnum.gradients])
@pytest.mark.parametrize("global_rank", [0, 1, 3])
def test_data_parallel_unset_with_zero_1_2_writes_the_model_states_from_rank_0_only(zero_stage, global_rank):
    """Every rank writes its own ZeRO shard, but only rank 0 writes the model states."""
    factory = DataParallelWriterFactory(_parallel_info(global_rank), None)
    config = factory.create_config(zero_stage, has_moe_layers=False)
    assert (config.world_size, config.rank) == (1, 0)
    assert config.model_states == (global_rank == 0)
