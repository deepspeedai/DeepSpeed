# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import os

import pytest

from deepspeed.accelerator import get_accelerator
from deepspeed.ops.op_builder import AsyncIOBuilder
from deepspeed.runtime.model_checkpointing.constants import CheckpointDataParallel
from deepspeed.runtime.model_checkpointing.data_parallel_writer_factory import DataParallelWriterFactory
from deepspeed.runtime.model_checkpointing.utils import ExpertParallelInfo, MPUInfo, UniversalParallelInfo
from deepspeed.runtime.zero.config import ZeroStageEnum

from unit.common import DistributedTest
from unit.simple_model import SimpleModel
from unit.checkpoint.common import checkpoint_correctness_verification


def _parallel_info(global_rank, world_size=4, mpu_info=None, ranks_per_machine=4):
    return UniversalParallelInfo(global_world_size=world_size,
                                 global_rank=global_rank,
                                 local_rank=global_rank % ranks_per_machine,
                                 mpu_info=mpu_info,
                                 ep_info=None,
                                 pure_dp=mpu_info is None,
                                 num_machines=world_size // ranks_per_machine,
                                 machine_rank=global_rank // ranks_per_machine,
                                 num_sockets=2 * world_size // ranks_per_machine)


def _tensor_parallel_pairs(global_rank, world_size=8):
    # Ranks 2k and 2k+1 form a tensor-parallel group, so data-parallel rank 0 is global rank 0 or 1.
    tp_rank = global_rank % 2
    return MPUInfo(pp_world_size=1,
                   pp_rank=0,
                   tp_world_size=2,
                   tp_rank=tp_rank,
                   dp_world_size=world_size // 2,
                   dp_peer_ranks=list(range(tp_rank, world_size, 2)),
                   dp_rank=global_rank // 2)


ZERO_STAGES = [ZeroStageEnum.disabled, ZeroStageEnum.optimizer_states, ZeroStageEnum.gradients]


@pytest.mark.parametrize("zero_stage", ZERO_STAGES)
@pytest.mark.parametrize("with_mpu", [False, True])
@pytest.mark.parametrize("global_rank", range(8))
def test_data_parallel_unset_writes_the_model_states_from_data_parallel_rank_0(zero_stage, with_mpu, global_rank):
    """Data-parallel rank 0 of each model-parallel slice writes the model states; every rank keeps a writer for
    the files it owns alone, such as its ZeRO or BF16_Optimizer shard."""
    mpu_info = _tensor_parallel_pairs(global_rank) if with_mpu else None
    factory = DataParallelWriterFactory(_parallel_info(global_rank, world_size=8, mpu_info=mpu_info), None)
    config = factory.create_config(zero_stage, has_moe_layers=False)
    assert (config.world_size, config.rank) == (1, 0)
    model_states_writers = (0, 1) if with_mpu else (0, )
    assert config.model_states == (global_rank in model_states_writers)


@pytest.mark.parametrize("zero_stage", ZERO_STAGES)
@pytest.mark.parametrize("with_mpu", [False, True])
@pytest.mark.parametrize("global_rank", range(8))
def test_data_parallel_unset_with_node_local_storage_writes_the_model_states_on_every_node(
        zero_stage, with_mpu, global_rank):
    """With node-local storage each node restores from its own disk, so each node needs every model-parallel slice
    of the model states."""
    mpu_info = _tensor_parallel_pairs(global_rank) if with_mpu else None
    factory = DataParallelWriterFactory(_parallel_info(global_rank, world_size=8, mpu_info=mpu_info),
                                        None,
                                        use_node_local_storage=True)
    config = factory.create_config(zero_stage, has_moe_layers=False)
    assert (config.world_size, config.rank) == (1, 0)
    local_model_states_writers = (0, 1) if with_mpu else (0, )
    assert config.model_states == (global_rank % 4 in local_model_states_writers)


@pytest.mark.parametrize("parallel_unit", [CheckpointDataParallel.SOCKET, CheckpointDataParallel.MACHINE])
def test_one_rank_writes_each_expert_slice(parallel_unit):
    """8 ranks on one machine with two sockets; the expert data-parallel groups are strided by ep_size."""
    world_size, ep_size = 8, 2
    writers = []
    for rank in range(world_size):
        info = _parallel_info(rank, world_size=world_size, ranks_per_machine=world_size)
        info.ep_info = ExpertParallelInfo(ep_world_size=ep_size,
                                          ep_rank=rank % ep_size,
                                          dp_world_size=world_size // ep_size,
                                          dp_peer_ranks=list(range(rank % ep_size, world_size, ep_size)),
                                          dp_rank=rank // ep_size)
        config = DataParallelWriterFactory(info, parallel_unit).create_config(ZeroStageEnum.disabled,
                                                                              has_moe_layers=True)
        assert (config.world_size, config.rank) == (1, 0)
        if config.model_states:
            writers.append(rank)
    assert sorted(rank % ep_size for rank in writers) == list(range(ep_size))


@pytest.mark.skipif(get_accelerator().device_name() != "cuda", reason="the FAST writer needs CUDA pinned memory")
@pytest.mark.skipif(not AsyncIOBuilder().is_compatible(), reason="needs the async_io op")
@pytest.mark.parametrize("zero_stage", [0, 1, 2])
class TestFastWriterCheckpointLoads(DistributedTest):
    world_size = 2

    def test_checkpoint_saved_by_the_fast_writer_loads(self, tmpdir, zero_stage):
        """A FAST writer without ``data_parallel`` saves every file under the name ``load_checkpoint`` reads."""
        # The deepspeed launcher sets these; the writer factory reads them to place the rank on a machine.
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
                    "type": "FAST"
                }
            },
        }
        if get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}
        else:
            config_dict["fp16"] = {"enabled": True}
        models = [SimpleModel(hidden_dim=hidden_dim) for _ in range(2)]
        checkpoint_correctness_verification(config_dict, models, hidden_dim, tmpdir, load_optimizer_states=True)
