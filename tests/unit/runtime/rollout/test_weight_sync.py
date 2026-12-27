# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Keeping a tensor-parallel copy of a ZeRO model current with ``weight_sync``."""

import gc
import weakref

import pytest
import torch

import deepspeed
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.checkpoint.affine import contiguous_split_map, replicated_map
from deepspeed.checkpoint.affine_transfer_executor import AffineTransferExecutionError
from deepspeed.checkpoint.zero_affine import zero_param_storage_shard
from deepspeed.runtime.rollout.affine_weight_sync import WeightArena
from deepspeed.runtime.rollout.weight_sync import weight_sync
from deepspeed.runtime.rollout.zero3_repartition import TrainerMPU, Zero3Repartition
from deepspeed.runtime.zero.offload_config import OffloadStateTypeEnum
from unit.common import DistributedTest
from unit.simple_model import SimpleModel, random_dataloader

# Odd, so that a TP=2 layout splits each weight unevenly.
HIDDEN = 13


class _DataParallelMPU:
    """Data parallel over ``ranks`` alone, with no model parallelism, for a trainer on part of the world."""

    def __init__(self, ranks):
        self.ranks = list(ranks)
        # new_group is collective, so every rank makes every group.
        self.data_parallel_group = dist.new_group(self.ranks)
        singles = [dist.new_group([rank]) for rank in range(dist.get_world_size())]
        self.model_parallel_group = singles[dist.get_rank()]

    def get_model_parallel_rank(self):
        return 0

    def get_model_parallel_world_size(self):
        return 1

    def get_model_parallel_group(self):
        return self.model_parallel_group

    def get_data_parallel_rank(self):
        return self.ranks.index(dist.get_rank())

    def get_data_parallel_world_size(self):
        return len(self.ranks)

    def get_data_parallel_group(self):
        return self.data_parallel_group


def _dtype():
    return torch.bfloat16 if get_accelerator().is_bf16_supported() else torch.float32


def _engine(zero_stage, trainer_ranks, dtype, mpu=None):
    """A ZeRO engine of a two-layer ``SimpleModel`` on ``trainer_ranks``, and ``None`` on the other ranks."""
    if mpu is None and len(trainer_ranks) < dist.get_world_size():
        mpu = _DataParallelMPU(trainer_ranks)
    if dist.get_rank() not in trainer_ranks:
        return None
    config = {
        'train_micro_batch_size_per_gpu': 1,
        'optimizer': {
            'type': 'Adam',
            'params': {
                'lr': 1e-2,
                'torch_adam': True
            }
        },
        'zero_optimization': {
            'stage': zero_stage
        },
    }
    if dtype == torch.bfloat16:
        config['bf16'] = {'enabled': True}
    if zero_stage == 3:
        data_parallel_group = mpu.get_data_parallel_group() if mpu is not None else None
        with deepspeed.zero.Init(data_parallel_group=data_parallel_group, config_dict_or_path=config):
            model = SimpleModel(HIDDEN, nlayers=2)
    else:
        model = SimpleModel(HIDDEN, nlayers=2)
    engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config, mpu=mpu)
    return engine


def _layouts(tp_size):
    """A column-parallel then a row-parallel linear, as a transformer MLP is split."""
    sizes = [HIDDEN // tp_size + (part < HIDDEN % tp_size) for part in range(tp_size)]
    return {
        'linears.0.weight': contiguous_split_map((HIDDEN, HIDDEN), sizes, 0),
        'linears.0.bias': contiguous_split_map((HIDDEN, ), sizes, 0),
        'linears.1.weight': contiguous_split_map((HIDDEN, HIDDEN), sizes, 1),
        'linears.1.bias': replicated_map((HIDDEN, ), tp_size),
    }


def _tp_rank(replicas, rank):
    for ranks in replicas:
        if rank in ranks:
            return ranks.index(rank)
    return None


def _arena(layouts, tp_rank, dtype):
    if tp_rank is None:
        return None
    shapes = {name: layout.shard_shapes[tp_rank] for name, layout in layouts.items()}
    return WeightArena(shapes, dtype, get_accelerator().current_device_name())


def _full_params(engine):
    """Every parameter of the engine whole, on every rank, to check the shards against."""
    full = None
    if engine is not None:
        full = {}
        for name, param in engine.module.named_parameters():
            with deepspeed.zero.GatheredParameters([param], enabled=hasattr(param, 'ds_id')):
                full[name] = param.data.detach().cpu().clone()
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, full)
    return [entry for entry in gathered if entry is not None][0]


def _check(arena, layouts, tp_rank, full):
    for name, layout in layouts.items():
        assert torch.equal(arena[name].cpu(), layout.extract(full[name], tp_rank)), name


def _train_step(engine, dtype):
    for x, y in random_dataloader(engine, 1, HIDDEN, engine.device, dtype):
        engine.backward(engine(x, y))
        engine.step()


class TestWeightSync(DistributedTest):
    world_size = 4

    # The trainer on every rank, colocated with two TP=2 replicas; and the trainer on two ranks with one TP=2 replica
    # on the other two, which hold no engine. The ZeRO-3 trainer leaves rank 0 out, as its rank checks once ran from it.
    @pytest.mark.parametrize(
        'zero_stage, trainer_ranks, replicas', [
            (1, [0, 1, 2, 3], [[0, 1], [2, 3]]),
            (2, [0, 1, 2, 3], [[0, 1], [2, 3]]),
            (3, [0, 1, 2, 3], [[0, 1], [2, 3]]),
            (1, [0, 1], [[2, 3]]),
            (2, [0, 1], [[2, 3]]),
            (3, [2, 3], [[0, 1]]),
        ],
        ids=['zero1-colocated', 'zero2-colocated', 'zero3-colocated', 'zero1-apart', 'zero2-apart', 'zero3-apart'])
    def test_every_replica_holds_the_trainers_weights_after_each_sync(self, zero_stage, trainer_ranks, replicas):
        dtype = _dtype()
        engine = _engine(zero_stage, trainer_ranks, dtype)
        layouts = _layouts(len(replicas[0]))
        sync = weight_sync(engine, layouts, replicas)
        tp_rank = _tp_rank(replicas, dist.get_rank())
        arena = _arena(layouts, tp_rank, dtype)

        synced = []
        for step in range(2):
            # The first sync prepares the batch, and the second runs it prepared.
            sync(dict(arena.items()) if arena is not None else {})
            full = _full_params(engine)
            if arena is not None:
                _check(arena, layouts, tp_rank, full)
                synced.append((arena.buffer.data_ptr(), arena.buffer.clone()))
            if engine is not None:
                _train_step(engine, dtype)

        if arena is not None:
            (first_address, first_values), (second_address, second_values) = synced
            assert second_address == first_address
            # Otherwise the second sync proves nothing about copying the trainer's new weights.
            assert not torch.equal(second_values, first_values)
        if engine is not None:
            engine.destroy()

    def test_a_sync_after_the_shards_moved_copies_from_their_new_storage(self):
        # After offload_states(), ZeRO-3's reload_states() re-points every partition at a new buffer
        # (``ds_tensor.data = ...``). Re-pointing them here, with new values, moves them without an offload, which
        # needs DeepSpeed's FusedAdam. A sync that ran the batch prepared on the old storage would copy its values.
        dtype = _dtype()
        replicas = [[0, 1], [2, 3]]
        engine = _engine(3, [0, 1, 2, 3], dtype)
        layouts = _layouts(2)
        sync = weight_sync(engine, layouts, replicas)
        tp_rank = _tp_rank(replicas, dist.get_rank())
        arena = _arena(layouts, tp_rank, dtype)
        sync(dict(arena.items()))

        engine.empty_partition_cache()
        for param in engine.module.parameters():
            param.ds_tensor.data = param.ds_tensor.data + 1
        sync(dict(arena.items()))

        _check(arena, layouts, tp_rank, _full_params(engine))
        engine.destroy()

    @pytest.mark.parametrize('release', [True, False], ids=['released', 'kept'])
    def test_a_sync_after_offload_and_reload_copies_the_reloaded_weights(self, release):
        # On a device, reload_states() gives every ZeRO-3 partition new storage. Released before the offload, the batch
        # is prepared again at the next sync; kept, every rank refuses its run on the old storage and then prepares.
        dtype = _dtype()
        replicas = [[0, 1], [2, 3]]
        engine = _engine(3, [0, 1, 2, 3], dtype)
        layouts = _layouts(2)
        sync = weight_sync(engine, layouts, replicas)
        tp_rank = _tp_rank(replicas, dist.get_rank())
        arena = _arena(layouts, tp_rank, dtype)
        sync(dict(arena.items()))
        _train_step(engine, dtype)

        engine.empty_partition_cache()
        # Held past the reload, which could otherwise get the freed memory back, at the same addresses.
        shards = [zero_param_storage_shard(param) for param in engine.module.parameters()]
        before = [shard.data_ptr() for shard in shards]
        if release:
            sync.release()
        # The weights alone: moving the optimizer states needs DeepSpeed's FusedAdam.
        on_device = get_accelerator().device_name() != 'cpu'
        engine.offload_states(include=[OffloadStateTypeEnum.lp_params], pin_memory=on_device)
        engine.reload_states()
        after = [zero_param_storage_shard(param).data_ptr() for param in engine.module.parameters()]
        if on_device:
            # Otherwise this test would not cover a move.
            assert after != before
        # Trained after the reload, as in a training loop, so that copying from the storage the batch was prepared
        # on would leave the old weights.
        _train_step(engine, dtype)
        sync(dict(arena.items()))

        _check(arena, layouts, tp_rank, _full_params(engine))
        engine.destroy()

    def test_an_engine_that_moved_to_other_ranks_needs_a_sync_of_its_own(self):
        # Zero3Repartition changes the partitions of ranks 2 and 3 and frees those of ranks 0 and 1, which keep the
        # engine. All of them have to refuse the sync planned before the move: one that raised alone would leave the
        # others waiting in the transfer. And a new sync must not take the layout from rank 0, which left.
        dtype = _dtype()
        replicas = [[0, 1], [2, 3]]
        all_ranks, half = TrainerMPU([0, 1, 2, 3]), TrainerMPU([2, 3])
        engine = _engine(3, all_ranks.ranks, dtype, all_ranks)
        to_half, to_all = Zero3Repartition(engine, half), Zero3Repartition(engine, all_ranks)
        layouts = _layouts(2)
        tp_rank = _tp_rank(replicas, dist.get_rank())
        arena = _arena(layouts, tp_rank, dtype)
        targets = dict(arena.items())
        sync = weight_sync(engine, layouts, replicas)
        sync(targets)
        synced = arena.buffer.clone()

        to_half.execute()
        with pytest.raises(AffineTransferExecutionError):
            sync(targets)
        assert torch.equal(arena.buffer, synced)

        holds_state = Zero3Repartition.holds_state(engine)
        assert holds_state == (dist.get_rank() in half.ranks)
        if holds_state:
            # The global batch is kept, so half the ranks take twice the micro-batches per step.
            for _ in range(2):
                _train_step(engine, dtype)
        half_sync = weight_sync(engine, layouts, replicas)
        half_sync(targets)
        _check(arena, layouts, tp_rank, _full_params(engine if holds_state else None))
        assert not torch.equal(arena.buffer, synced)

        to_all.execute()
        with pytest.raises(AffineTransferExecutionError):
            half_sync(targets)
        _train_step(engine, dtype)
        sync(targets)
        _check(arena, layouts, tp_rank, _full_params(engine))
        engine.destroy()

    def test_release_lets_go_of_the_buffers_the_batch_was_prepared_with(self):
        # A prepared batch holds every buffer it was prepared with, the trainer's shards included, so without
        # release() the memory that offload_states() moves off the device would stay allocated.
        dtype = _dtype()
        replicas = [[0, 1], [2, 3]]
        engine = _engine(2, [0, 1, 2, 3], dtype)
        layouts = _layouts(2)
        sync = weight_sync(engine, layouts, replicas)
        tp_rank = _tp_rank(replicas, dist.get_rank())
        device = get_accelerator().current_device_name()
        targets = {
            name: torch.zeros(layout.shard_shapes[tp_rank], dtype=dtype, device=device)
            for name, layout in layouts.items()
        }
        sync(targets)
        held = weakref.ref(targets['linears.0.weight'])

        sync.release()
        del targets
        gc.collect()
        assert held() is None

        arena = _arena(layouts, tp_rank, dtype)
        sync(dict(arena.items()))
        _check(arena, layouts, tp_rank, _full_params(engine))
        engine.destroy()
