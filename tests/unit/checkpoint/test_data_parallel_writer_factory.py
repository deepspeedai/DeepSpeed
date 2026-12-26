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


def _parallel_info(global_rank, world_size=4, mpu_info=None, ep_info=None, ranks_per_machine=4):
    return UniversalParallelInfo(global_world_size=world_size,
                                 global_rank=global_rank,
                                 local_rank=global_rank % ranks_per_machine,
                                 mpu_info=mpu_info,
                                 ep_info=ep_info,
                                 pure_dp=mpu_info is None,
                                 num_machines=world_size // ranks_per_machine,
                                 machine_rank=global_rank // ranks_per_machine,
                                 num_sockets=2 * world_size // ranks_per_machine)


def _expert_parallel_info(global_rank, ep_world_size, world_size=8):
    ep_rank = global_rank % ep_world_size
    return ExpertParallelInfo(ep_world_size=ep_world_size,
                              ep_rank=ep_rank,
                              dp_world_size=world_size // ep_world_size,
                              dp_peer_ranks=list(range(ep_rank, world_size, ep_world_size)),
                              dp_rank=global_rank // ep_world_size)


def _tensor_parallel_info(global_rank, tp_world_size, world_size):
    tp_rank = global_rank % tp_world_size
    return MPUInfo(pp_world_size=1,
                   pp_rank=0,
                   tp_world_size=tp_world_size,
                   tp_rank=tp_rank,
                   dp_world_size=world_size // tp_world_size,
                   dp_peer_ranks=list(range(tp_rank, world_size, tp_world_size)),
                   dp_rank=global_rank // tp_world_size)


def _tensor_parallel_pairs(global_rank, world_size=8):
    # Ranks 2k and 2k+1 form a tensor-parallel group, so data-parallel rank 0 is global rank 0 or 1.
    return _tensor_parallel_info(global_rank, tp_world_size=2, world_size=world_size)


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


@pytest.mark.parametrize("zero_stage", ZERO_STAGES)
@pytest.mark.parametrize("use_node_local_storage", [False, True])
@pytest.mark.parametrize("global_rank", range(8))
def test_moe_data_parallel_unset_respects_node_local_storage(zero_stage, use_node_local_storage, global_rank):
    """With node-local storage every node needs the first expert-DP peer for each expert slice."""
    ep_info = _expert_parallel_info(global_rank, ep_world_size=2, world_size=8)
    uni_info = _parallel_info(global_rank, world_size=8, ep_info=ep_info, ranks_per_machine=4)
    factory = DataParallelWriterFactory(uni_info, None, use_node_local_storage=use_node_local_storage)
    config = factory.create_config(zero_stage, has_moe_layers=True)
    assert (config.world_size, config.rank) == (1, 0)
    expected_writers = (0, 1, 4, 5) if use_node_local_storage else (0, 1)
    assert config.model_states == (global_rank in expected_writers)


@pytest.mark.parametrize(
    "world_size,ranks_per_machine,ep_world_size,parallel_unit,expected_writers_per_expert",
    [
        (8, 4, 2, CheckpointDataParallel.MACHINE, {
            0: [(0, 1, 0)],
            1: [(5, 1, 0)],
        }),
        (8, 4, 4, CheckpointDataParallel.MACHINE, {
            0: [(0, 1, 0)],
            1: [(5, 1, 0)],
            2: [(2, 1, 0)],
            3: [(7, 1, 0)],
        }),
        (8, 2, 2, CheckpointDataParallel.MACHINE, {
            0: [(0, 2, 0), (2, 2, 1)],
            1: [(5, 2, 0), (7, 2, 1)],
        }),
        (8, 4, 2, CheckpointDataParallel.SOCKET, {
            0: [(0, 2, 0), (2, 2, 1)],
            1: [(5, 2, 0), (7, 2, 1)],
        }),
        (4, 4, 4, CheckpointDataParallel.MACHINE, {
            0: [(0, 1, 0)],
            1: [(1, 1, 0)],
            2: [(2, 1, 0)],
            3: [(3, 1, 0)],
        }),
    ],
)
def test_moe_parallel_writer_assigns_unique_ranks_across_resources(world_size, ranks_per_machine, ep_world_size,
                                                                   parallel_unit, expected_writers_per_expert):
    """MoE MACHINE/SOCKET parallel checkpointing assigns contiguous writer indices to every expert slice."""
    writers_by_expert = {ep_rank: [] for ep_rank in range(ep_world_size)}
    for global_rank in range(world_size):
        ep_info = _expert_parallel_info(global_rank, ep_world_size=ep_world_size, world_size=world_size)
        uni_info = _parallel_info(global_rank,
                                  world_size=world_size,
                                  ep_info=ep_info,
                                  ranks_per_machine=ranks_per_machine)
        config = DataParallelWriterFactory(uni_info, parallel_unit).create_config(ZeroStageEnum.gradients,
                                                                                  has_moe_layers=True)
        if config.model_states:
            writers_by_expert[ep_info.ep_rank].append((global_rank, config.world_size, config.rank))
        else:
            assert (config.world_size, config.rank) == (1, 0)
    assert writers_by_expert == expected_writers_per_expert


def test_3d_parallel_writer_assigns_distinct_indices_with_unaligned_local_ranks():
    """Writers for a tensor-parallel slice whose DP peers land on different local ranks must get unique indices 0..N-1."""
    world_size = 24
    tp_world_size = 3
    writers_by_tp = {tp_rank: [] for tp_rank in range(tp_world_size)}
    for global_rank in range(world_size):
        mpu_info = _tensor_parallel_info(global_rank, tp_world_size=tp_world_size, world_size=world_size)
        uni_info = _parallel_info(global_rank, world_size=world_size, mpu_info=mpu_info, ranks_per_machine=4)
        config = DataParallelWriterFactory(uni_info,
                                           CheckpointDataParallel.MACHINE).create_config(ZeroStageEnum.gradients,
                                                                                         has_moe_layers=False)
        if config.model_states:
            writers_by_tp[mpu_info.tp_rank].append((global_rank, config.world_size, config.rank))

    assert writers_by_tp == {
        0: [(0, 2, 0), (6, 2, 1)],
        1: [(10, 2, 0), (13, 2, 1)],
        2: [(17, 2, 0), (20, 2, 1)],
    }


def test_assign_resources_uses_writer_position_for_non_contiguous_resources():
    """Non-contiguous resource assignments must still produce 0..world_size-1 writer indices."""
    writers = []
    for global_rank in (0, 8):
        uni_info = _parallel_info(global_rank, world_size=12, ranks_per_machine=4)
        config = DataParallelWriterFactory(uni_info, CheckpointDataParallel.MACHINE)._assign_resources_to_tensor_slice(
            slice_resources=[0, 2], my_slice_index=0, my_dp_ranks=[0, 8])
        assert config is not None
        writers.append((global_rank, config.world_size, config.rank))
    assert writers == [(0, 2, 0), (8, 2, 1)]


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
