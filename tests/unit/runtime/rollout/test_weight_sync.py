# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Keeping a tensor-parallel copy of a ZeRO model current with ``weight_sync``."""

import gc
import json
import pickle
import weakref

import pytest
import torch

import deepspeed
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.checkpoint import affine_delta, affine_digest, affine_streams
from deepspeed.checkpoint.affine import contiguous_split_map, replicated_map
from deepspeed.checkpoint.affine_transfer_calibration import CALIBRATION_SCHEMA, calibrate_links, node_path_of
from deepspeed.checkpoint.affine_transfer_executor import (AffineTransferExecutionError, PreparedTransfer,
                                                           StagingBudget)
from deepspeed.checkpoint.zero_affine import zero_param_storage_shard
from deepspeed.runtime.config import AffineTransferConfig
from deepspeed.runtime.rollout.affine_weight_sync import WeightArena, zero_param_shaped_storage_map
from deepspeed.runtime.rollout.weight_sync import DeltaStats, weight_sync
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


def _engine(zero_stage, trainer_ranks, dtype, mpu=None, affine_transfer=None, lr=1e-2):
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
                'lr': lr,
                'torch_adam': True
            }
        },
        'zero_optimization': {
            'stage': zero_stage
        },
    }
    if dtype == torch.bfloat16:
        config['bf16'] = {'enabled': True}
    if affine_transfer is not None:
        config['affine_transfer'] = affine_transfer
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
        sync = weight_sync(engine=engine, target_layouts=layouts, replicas=replicas)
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

    def test_a_group_without_every_rank_of_the_world_syncs(self):
        # Ranks 1-3 are ranks 0-2 of the group, so no rank has the same number in both.
        dtype = _dtype()
        engine = _engine(2, [2, 3], dtype)
        group = dist.new_group([1, 2, 3])
        layouts = _layouts(1)
        arena = _arena(layouts, _tp_rank([[1]], dist.get_rank()), dtype)
        if dist.get_rank() != 0:
            sync = weight_sync(engine=engine, target_layouts=layouts, replicas=[[1]], group=group)
            sync(dict(arena.items()) if arena is not None else {})
        full = _full_params(engine)
        if arena is not None:
            _check(arena, layouts, 0, full)
        if engine is not None:
            engine.destroy()

    def test_planning_sends_each_rank_one_copy_of_the_storage_maps(self):
        # A map names every rank that holds a piece, so a copy from every engine rank would grow with the square of
        # their number.
        engine = _engine(2, [0, 1, 2, 3], _dtype())
        maps = {name: zero_param_shaped_storage_map(param) for name, param in engine.module.named_parameters()}
        one_copy = len(pickle.dumps(maps))
        received = []
        all_gather_object, broadcast = dist.all_gather_object, dist.broadcast

        def counted_gather(object_list, obj, group=None):
            all_gather_object(object_list, obj, group=group)
            received.append(sum(len(pickle.dumps(entry)) for entry in object_list))

        def counted_broadcast(tensor, src, group=None):
            broadcast(tensor, src, group=group)
            received.append(tensor.numel() * tensor.element_size())

        dist.all_gather_object, dist.broadcast = counted_gather, counted_broadcast
        try:
            weight_sync(engine=engine, target_layouts=_layouts(2), replicas=[[0, 1], [2, 3]])
        finally:
            dist.all_gather_object, dist.broadcast = all_gather_object, broadcast

        assert one_copy <= sum(received) < 2 * one_copy, (received, one_copy)
        engine.destroy()

    def test_a_sync_after_the_shards_moved_copies_from_their_new_storage(self):
        # After offload_states(), ZeRO-3's reload_states() re-points every partition at a new buffer
        # (``ds_tensor.data = ...``). Re-pointing them here, with new values, moves them without an offload, which
        # needs DeepSpeed's FusedAdam. A sync that ran the batch prepared on the old storage would copy its values.
        dtype = _dtype()
        replicas = [[0, 1], [2, 3]]
        engine = _engine(3, [0, 1, 2, 3], dtype)
        layouts = _layouts(2)
        sync = weight_sync(engine=engine, target_layouts=layouts, replicas=replicas)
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
        sync = weight_sync(engine=engine, target_layouts=layouts, replicas=replicas)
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
        sync = weight_sync(engine=engine, target_layouts=layouts, replicas=replicas)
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
        half_sync = weight_sync(engine=engine, target_layouts=layouts, replicas=replicas)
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

    @pytest.mark.parametrize('verify', [False, True])
    def test_release_lets_go_of_the_buffers_the_batch_was_prepared_with(self, verify):
        # A prepared batch holds every buffer it was prepared with, the trainer's shards included, so without
        # release() the memory that offload_states() moves off the device would stay allocated.
        dtype = _dtype()
        replicas = [[0, 1], [2, 3]]
        engine = _engine(2, [0, 1, 2, 3], dtype, affine_transfer={'verify': verify})
        layouts = _layouts(2)
        sync = weight_sync(engine=engine, target_layouts=layouts, replicas=replicas)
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


def test_the_default_config_changes_nothing():
    config = AffineTransferConfig()
    assert not config.verify and not config.delta and config.calibration_file is None
    assert config.staging_bytes_per_peer == StagingBudget().bytes_per_peer


@pytest.mark.parametrize('setting', [{
    'staging_bytes_per_peer': 0
}, {
    'staging_bytes': 1024
}],
                         ids=['no staging', 'unknown key'])
def test_a_config_that_cannot_work_is_refused(setting):
    with pytest.raises(ValueError):
        AffineTransferConfig(**setting)


class TestWeightSyncConfig(DistributedTest):
    world_size = 4

    def _sync(self, affine_transfer):
        """One sync from a trainer on ranks 0-1 into a replica on ranks 2-3, which hold no engine and no config."""
        dtype = _dtype()
        replicas = [[2, 3]]
        engine = _engine(2, [0, 1], dtype, affine_transfer=affine_transfer)
        layouts = _layouts(2)
        sync = weight_sync(engine=engine, target_layouts=layouts, replicas=replicas)
        tp_rank = _tp_rank(replicas, dist.get_rank())
        arena = _arena(layouts, tp_rank, dtype)
        try:
            stats = sync(dict(arena.items()) if arena is not None else {})
            full = _full_params(engine)
            if arena is not None:
                _check(arena, layouts, tp_rank, full)
            return stats
        finally:
            if engine is not None:
                engine.destroy()

    def test_the_staging_cap_reaches_every_rank(self):
        # The executor refuses ranks that disagree on the cap, and a smaller cap takes more rounds.
        default = self._sync(None)
        capped = self._sync({'staging_bytes_per_peer': 64})
        assert capped.rounds > default.rounds

    # Colocated with a ZeRO-2 trainer, every rank copies from its own shards, so nothing crosses between ranks.
    @pytest.mark.parametrize('trainer_ranks, verify', [([0, 1], True), ([0, 1], False), ([0, 1, 2, 3], True)],
                             ids=['apart', 'apart-off', 'colocated'])
    def test_verify_raises_on_every_rank_when_one_element_differs(self, trainer_ranks, verify, monkeypatch):
        # A copy that writes one element wrong on rank 3 alone.
        run = PreparedTransfer.run

        def run_and_corrupt(prepared, *args, **kwargs):
            stats = run(prepared, *args, **kwargs)
            if dist.get_rank() == 3:
                shard = self.targets['linears.1.weight']
                shard[0, 0] = shard[0, 0] + 1
            return stats

        dtype = _dtype()
        replicas = [[2, 3]]
        engine = _engine(2, trainer_ranks, dtype, affine_transfer={'verify': verify})
        layouts = _layouts(2)
        sync = weight_sync(engine=engine, target_layouts=layouts, replicas=replicas)
        arena = _arena(layouts, _tp_rank(replicas, dist.get_rank()), dtype)
        self.targets = dict(arena.items()) if arena is not None else {}
        sync(self.targets)  # intact, so it passes the check

        monkeypatch.setattr(PreparedTransfer, 'run', run_and_corrupt)
        if verify:
            with pytest.raises(AffineTransferExecutionError, match=r"left \['linears\.1\.weight'\] different"):
                sync(self.targets)
        else:
            sync(self.targets)
        if engine is not None:
            engine.destroy()

    @pytest.mark.parametrize('hosts', ['abab', 'abba'])
    def test_a_calibration_file_keeps_the_copies_off_the_slower_network(self, hosts, tmpdir, monkeypatch):
        # A result calibrate_links wrote on ranks 0-1 and 2-3, with its times replaced by a 10 GB/s node and a 1 GB/s
        # network.
        calibration = calibrate_links(sizes=[1 << 12, 1 << 16], repeats=1, warmup=0, path_of=node_path_of(2))
        for sample in calibration['peer']:
            rate = 1e10 if sample['path'] == 'intra_node' else 1e9
            sample['seconds'] = [sample['bytes'] / rate]
        path = tmpdir.join(f'links_{dist.get_rank()}.json')
        path.write(json.dumps(calibration))

        dtype = _dtype()
        # Under ZeRO-2, ranks 0 and 1 each hold every parameter, and each shares a host with one rollout rank.
        replicas = [[2, 3]]
        engine = _engine(2, [0, 1], dtype, affine_transfer={'calibration_file': str(path)})
        layouts = _layouts(2)
        with monkeypatch.context() as patch:
            patch.setattr('socket.gethostname', lambda: hosts[dist.get_rank()])
            sync = weight_sync(engine=engine, target_layouts=layouts, replicas=replicas)
        tp_rank = _tp_rank(replicas, dist.get_rank())
        arena = _arena(layouts, tp_rank, dtype)
        stats = sync(dict(arena.items()) if arena is not None else {})
        full = _full_params(engine)
        if arena is not None:
            _check(arena, layouts, tp_rank, full)
        moved = [None] * dist.get_world_size()
        dist.all_gather_object(moved, (stats.sent_bytes, stats.received_bytes))
        for host in 'ab':
            here = [moved[rank] for rank in range(len(hosts)) if hosts[rank] == host]
            assert sum(sent for sent, _ in here) == sum(received for _, received in here) > 0
        if engine is not None:
            engine.destroy()

    @pytest.mark.parametrize('calibration', [
        None, {}, [],
        dict(schema=CALIBRATION_SCHEMA),
        dict(schema=CALIBRATION_SCHEMA, local=[], peer=[], relay=[], fan_out=[], fan_in=[])
    ],
                             ids=['missing', 'not a calibration', 'not an object', 'no samples', 'no node paths'])
    def test_a_calibration_file_that_cannot_be_used_is_refused_on_every_rank(self, calibration, tmpdir):
        path = tmpdir.join(f'links_{dist.get_rank()}.json')
        if calibration is not None:
            path.write(json.dumps(calibration))
        engine = _engine(2, [0, 1], _dtype(), affine_transfer={'calibration_file': str(path)})
        with pytest.raises(ValueError, match='calibration_file'):
            weight_sync(engine=engine, target_layouts=_layouts(2), replicas=[[2, 3]])
        if engine is not None:
            engine.destroy()


NO_LAST_SYNC = 'no last sync to compare with'


def _change_one_element_each(engine):
    """Give one element of every parameter, or of this rank's part of it, a new value, as a small update would."""
    if engine is None:
        return
    if engine.zero_optimization_stage() == 3:
        engine.empty_partition_cache()
    for param in engine.module.parameters():
        shard = zero_param_storage_shard(param)
        shard[shard.numel() // 2] += 1


class TestWeightSyncDelta(DistributedTest):
    """``delta``: after a full first sync, each sync sends only the elements that changed since the last one."""
    world_size = 4

    def _start(self,
               zero_stage=3,
               trainer_ranks=(0, 1, 2, 3),
               replicas=((0, 1), (2, 3)),
               verify=False,
               **engine_options):
        """A trainer and replicas that hold its weights after a first sync."""
        self.dtype = _dtype()
        affine_transfer = {'delta': True, 'verify': verify}
        self.engine = _engine(zero_stage,
                              list(trainer_ranks),
                              self.dtype,
                              affine_transfer=affine_transfer,
                              **engine_options)
        self.layouts = _layouts(len(replicas[0]))
        self.sync = weight_sync(engine=self.engine, target_layouts=self.layouts, replicas=replicas)
        self.tp_rank = _tp_rank(replicas, dist.get_rank())
        self.arena = _arena(self.layouts, self.tp_rank, self.dtype)
        self.targets = dict(self.arena.items()) if self.arena is not None else {}
        first = self.sync(self.targets)
        assert first.reason == NO_LAST_SYNC and first.full is not None

    def _check_replicas(self):
        full = _full_params(self.engine)
        if self.arena is not None:
            _check(self.arena, self.layouts, self.tp_rank, full)

    def _check_nothing_is_left_to_send(self):
        stats = self.sync(self.targets)
        # A full sync sends no delta either.
        assert stats.full is None and stats.changed_elements == 0

    def _sum(self, number):
        total = torch.tensor([number], device=get_accelerator().current_device_name())
        dist.all_reduce(total)
        return total.item()

    # The smallest windows cut every parameter and mix their pieces.
    @pytest.mark.parametrize('window_bytes', [16, affine_streams.WINDOW_BYTES])
    @pytest.mark.parametrize('zero_stage, trainer_ranks, replicas', [
        (1, [0, 1, 2, 3], [[0, 1], [2, 3]]),
        (3, [0, 1, 2, 3], [[0, 1], [2, 3]]),
        (2, [0, 1], [[2, 3]]),
        (3, [2, 3], [[0, 1]]),
    ],
                             ids=['zero1-colocated', 'zero3-colocated', 'zero2-apart', 'zero3-apart'])
    def test_after_each_delta_every_replica_holds_the_trainers_weights(self, zero_stage, trainer_ranks, replicas,
                                                                       window_bytes, monkeypatch):
        monkeypatch.setattr(affine_streams, 'WINDOW_BYTES', window_bytes)
        self._start(zero_stage, trainer_ranks, replicas)
        for _ in range(2):
            before = self.arena.buffer.clone() if self.arena is not None else None
            _change_one_element_each(self.engine)

            stats = self.sync(self.targets)

            assert stats.full is None and stats.reason is None
            self._check_replicas()
            if self.arena is not None:
                assert not torch.equal(self.arena.buffer, before)
            # Colocated with a ZeRO-1 trainer, every rank copies from its own shards.
            crossed = self._sum(stats.changed_elements)
            assert crossed == 0 if zero_stage == 1 else crossed > 0
            assert self._sum(stats.sent_bytes) == self._sum(stats.received_bytes)
        # The last delta is what the next one compares with.
        self._check_nothing_is_left_to_send()

    @pytest.mark.skipif(not get_accelerator().is_bf16_supported(),
                        reason='in fp32 every element changes at every step')
    def test_a_small_optimizer_step_is_sent_as_a_delta(self):
        # In bf16 most weights round back to what they were.
        self._start(lr=1e-5)
        for _ in range(3):
            _train_step(self.engine, self.dtype)

            stats = self.sync(self.targets)

            assert stats.full is None
            self._check_replicas()

    def test_with_nothing_changed_no_element_is_sent(self):
        self._start()

        stats = self.sync(self.targets)

        assert stats == DeltaStats(changed_elements=0,
                                   sent_bytes=stats.sent_bytes,
                                   received_bytes=stats.received_bytes)
        self._check_replicas()

    def test_a_change_of_sign_alone_is_sent(self):
        # 0.0 == -0.0, but their bits differ.
        self._start(2, [0, 1], [[2, 3]])
        weight = self.engine.module.linears[0].weight if self.engine is not None else None
        for zero in (0.0, -0.0):
            if weight is not None:
                zero_param_storage_shard(weight)[4] = zero
            stats = self.sync(self.targets)
            assert stats.full is None
            assert self._sum(stats.changed_elements) == 1
        self._check_replicas()
        if self.arena is not None and self.tp_rank == 0:
            assert torch.signbit(self.arena['linears.0.weight'].view(-1)[4])

    def test_many_changes_are_synced_in_full(self):
        self._start()
        self.engine.empty_partition_cache()
        for param in self.engine.module.parameters():
            # On one rank alone, and still every rank must run the full sync.
            if dist.get_rank() == 1:
                param.ds_tensor.data += 1

        stats = self.sync(self.targets)

        assert stats.full is not None and stats.reason == 'too many changes'
        self._check_replicas()
        # That sync is the new baseline.
        self._check_nothing_is_left_to_send()

    def test_a_target_changed_between_syncs_is_caught_and_synced_in_full(self):
        # Nothing changes on the trainer, so the delta itself sends nothing: only the digest can see the edit.
        self._start(2, [0, 1], [[2, 3]])
        if dist.get_rank() == 3:
            self.arena['linears.1.weight'][0, 0] += 1

        stats = self.sync(self.targets)

        assert stats.full is not None and stats.reason == 'digests differ'
        self._check_replicas()
        assert self.sync(self.targets).full is None

    def test_an_error_that_cancels_in_the_digest_does_not_stay(self):
        # The first two weights of a stream are 1 and the base, so these changes of its first two words cancel in the
        # digest as it is defined. Each trainer holds whole parameters, and the first one starts a stream.
        self._start(1, [0, 1], [[2], [3]])
        if self.arena is not None:
            words = self.arena['linears.0.bias'].view(torch.int8)[:8].view(torch.int32)
            sign = -1 if words[0] > 0 else 1  # so that nothing overflows
            words += torch.tensor([sign * affine_digest._WEIGHT_BASE, -sign], dtype=torch.int32, device=words.device)

        reasons = [self.sync(self.targets).reason for _ in range(2)]

        assert 'digests differ' in reasons
        self._check_replicas()

    def test_a_target_over_the_trainers_own_weights_is_refused(self):
        # A buffer given after the first sync, which only that one checks against all the others.
        self._start(1)
        overlapping = self.engine.module.linears[0].bias.data
        weights = _full_params(self.engine)

        with pytest.raises(AffineTransferExecutionError):
            self.sync({**self.targets, 'linears.1.bias': overlapping})

        for name, value in _full_params(self.engine).items():
            assert torch.equal(value, weights[name]), name
        assert self.sync(self.targets).reason == NO_LAST_SYNC
        self._check_replicas()

    def test_targets_that_are_the_trainers_own_shards_are_synced_in_place(self):
        # Every rank holds the model whole on both sides. A full sync accepts such targets, and then deltas use them.
        self._start(1, replicas=[[0], [1], [2], [3]])
        self.targets = {name: param.data for name, param in self.engine.module.named_parameters()}

        assert self.sync(self.targets).full is not None
        _change_one_element_each(self.engine)
        weights = _full_params(self.engine)

        assert self.sync(self.targets).full is None
        for name, value in _full_params(self.engine).items():
            assert torch.equal(value, weights[name]), name

    def test_a_sync_that_fails_its_check_is_nothing_to_compare_with(self, monkeypatch):
        self._start(verify=True)
        run = affine_delta.DeltaTransfer.run

        def run_and_corrupt(transfer, bind):
            result = run(transfer, bind)
            if dist.get_rank() == 3:
                self.arena['linears.1.weight'][0, 0] += 1
            return result

        with monkeypatch.context() as patched:
            patched.setattr(affine_delta.DeltaTransfer, 'run', run_and_corrupt)
            with pytest.raises(AffineTransferExecutionError, match='different from the trainer'):
                self.sync(self.targets)

        assert self.sync(self.targets).reason == NO_LAST_SYNC
        self._check_replicas()

    def test_other_target_buffers_are_filled(self):
        self._start(2, [0, 1], [[2, 3]])
        self.arena = _arena(self.layouts, self.tp_rank, self.dtype)
        self.targets = dict(self.arena.items()) if self.arena is not None else {}

        assert self.sync(self.targets).full is not None

        self._check_replicas()

    def test_shards_that_moved_are_compared_by_value(self):
        # As after offload_states() and reload_states(), which give every ZeRO-3 partition new storage.
        self._start()
        self._move_the_shards()
        self.sync.release()
        # Of the shards' storage, the engine knows only the one it made itself, so only the sync could keep this one.
        assert self.sync(self.targets).full is not None
        old_storage = self._move_the_shards()

        self._check_nothing_is_left_to_send()
        gc.collect()
        assert old_storage() is None

        for _ in range(2):
            self._move_the_shards()
            _change_one_element_each(self.engine)
            stats = self.sync(self.targets)
            assert stats.full is None and self._sum(stats.changed_elements) > 0
            self._check_replicas()
            self._check_nothing_is_left_to_send()

    def _move_the_shards(self):
        """Give every partition new storage with the same values; returns a weak reference to an old one."""
        self.engine.empty_partition_cache()
        old_storage = None
        for param in self.engine.module.parameters():
            old = param.ds_tensor.data
            param.ds_tensor.data = old.clone()
            # A sync that still read the old storage would send these.
            old.fill_(7)
            old_storage = weakref.ref(old.untyped_storage())
        return old_storage

    @pytest.mark.parametrize('shard', ['missing', 'too small'])
    def test_a_shard_that_cannot_be_used_is_refused_on_every_rank(self, shard):
        self._start()
        if dist.get_rank() == 2:
            whole = self.targets.pop('linears.0.bias')
            if shard == 'too small':
                # Part of a larger storage, so writing past its end would raise nothing.
                self.targets['linears.0.bias'] = whole[:-1]

        with pytest.raises(AffineTransferExecutionError):
            self.sync(self.targets)

    def test_an_engine_that_moved_and_came_back_is_compared_by_value(self):
        # Zero3Repartition frees the partitions of ranks 2 and 3 and allocates new ones when they come back.
        all_ranks, half = TrainerMPU([0, 1, 2, 3]), TrainerMPU([0, 1])
        self._start(mpu=all_ranks)
        to_half, to_all = Zero3Repartition(self.engine, half), Zero3Repartition(self.engine, all_ranks)
        _change_one_element_each(self.engine)
        assert self.sync(self.targets).full is None

        # A move makes the weights anew from the fp32 master, which undoes that change.
        to_half.execute()
        to_all.execute()
        stats = self.sync(self.targets)
        assert stats.full is None and self._sum(stats.changed_elements) > 0
        self._check_replicas()

        synced = self.arena.buffer.clone()
        to_half.execute()
        with pytest.raises(AffineTransferExecutionError):
            self.sync(self.targets)
        assert torch.equal(self.arena.buffer, synced)

        # The refused sync dropped what there was to compare with.
        to_all.execute()
        assert self.sync(self.targets).reason == NO_LAST_SYNC
        self._check_nothing_is_left_to_send()
        self._check_replicas()

    def test_after_release_the_next_sync_is_a_full_one(self):
        self._start()
        self.sync.release()

        assert self.sync(self.targets).reason == NO_LAST_SYNC
        assert self.sync(self.targets).full is None
        self._check_replicas()
