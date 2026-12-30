# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""``weight_sync`` from a trainer to a rollout that run in separate torch worlds.

Each role has its own default world, as RL frameworks run them, and every process also joins a weight-update group
built with ``_new_process_group_helper`` on its own store. Ranks start at 0 in both worlds, so the maps are keyed by
the weight-update group's ranks instead (``ranks='group'``).
"""
import datetime
import os
import tempfile

import pytest
import torch
import torch.multiprocessing as mp

from deepspeed.accelerator import get_accelerator

TRAINERS = 2
ROLLOUTS = 2


def _role(rank):
    """``(trainer?, rank in the role's own world, size of that world)`` of weight-update group rank ``rank``.

    The rollout comes first in the group and the trainer's ranks are reversed in it, so that no trainer rank has the
    same number in the group as in its own world.
    """
    if rank < ROLLOUTS:
        return False, rank, ROLLOUTS
    return True, TRAINERS - 1 - (rank - ROLLOUTS), TRAINERS


def _worker(rank, tmp, zero_stage, delta):
    # Using torch.distributed directly is intended: RL frameworks build these worlds and this group outside
    # deepspeed.comm.
    import torch.distributed as tdist
    from torch.distributed.distributed_c10d import PrefixStore, _new_process_group_helper, _world

    accelerator = get_accelerator()
    backend = accelerator.communication_backend_name()
    os.environ['LOCAL_RANK'] = str(rank)
    if accelerator.device_name() != 'cpu':
        accelerator.set_device(rank)
    trainer, role_rank, role_size = _role(rank)
    role = 'trainer' if trainer else 'rollout'
    tdist.init_process_group(backend, init_method=f'file://{tmp}/{role}', rank=role_rank, world_size=role_size)
    import deepspeed
    import deepspeed.comm as dist
    deepspeed.init_distributed(dist_backend=backend)
    # A file store, not a TCP port, as in test_affine_transfer_executor_external_group.py.
    store = tdist.FileStore(f'{tmp}/weight-update-store', TRAINERS + ROLLOUTS)
    store.set_timeout(datetime.timedelta(seconds=120))
    group, _ = _new_process_group_helper(TRAINERS + ROLLOUTS,
                                         rank, [],
                                         tdist.Backend(backend),
                                         PrefixStore('weight-update', store),
                                         group_name='weight-update',
                                         backend_options=None,
                                         timeout=datetime.timedelta(seconds=120))
    _world.pg_group_ranks[group] = {member: member for member in range(TRAINERS + ROLLOUTS)}

    from deepspeed.runtime.rollout.weight_sync import weight_sync
    from unit.runtime.rollout.test_weight_sync import (_arena, _change_one_element_each, _dtype, _engine, _layouts,
                                                       _train_step)

    dtype = _dtype()
    # The trainer's world is its two ranks, so ZeRO-3 sets up its optimizer there alone.
    # Its config is not known to the rollout's world, which must still take part in the check.
    affine_transfer = {'verify': True, 'delta': delta}
    engine = _engine(zero_stage, list(range(TRAINERS)), dtype, affine_transfer=affine_transfer) if trainer else None
    layouts = _layouts(ROLLOUTS)
    # One TP=2 replica on the rollout's ranks of the weight-update group.
    replicas = [list(range(ROLLOUTS))]
    sync = weight_sync(engine=engine, target_layouts=layouts, replicas=replicas, group=group, ranks='group')
    tp_rank = None if trainer else rank
    arena = _arena(layouts, tp_rank, dtype)

    mismatched, synced = [], []
    for step in range(2):
        # The first sync prepares the batch, and the second runs it prepared or sends the changes alone.
        stats = sync(dict(arena.items()) if arena is not None else {})
        if delta:
            assert (stats.full is None) == (step == 1), stats.reason
        # The reference crosses the group as pickled objects, not through the affine path under test.
        full = None
        if engine is not None:
            full = {}
            for name, param in engine.module.named_parameters():
                with deepspeed.zero.GatheredParameters([param], enabled=hasattr(param, 'ds_id')):
                    full[name] = param.data.detach().cpu().clone()
        gathered = [None] * group.size()
        dist.all_gather_object(gathered, full, group=group)
        full = next(entry for entry in gathered if entry is not None)
        if arena is not None:
            mismatched += [(step, name) for name, layout in layouts.items()
                           if not torch.equal(arena[name].cpu(), layout.extract(full[name], tp_rank))]
            synced.append(arena.buffer.cpu().clone())
        if engine is not None and delta:
            # A step at this learning rate changes too many elements for a delta.
            _change_one_element_each(engine)
        elif engine is not None:
            _train_step(engine, dtype)

    # Leave together, so that no process tears the group down while another still uses it.
    tdist.barrier(group=group)
    if engine is not None:
        engine.destroy()
    tdist.destroy_process_group(group)
    tdist.destroy_process_group()
    del store
    assert not mismatched, mismatched
    if arena is not None:
        # Otherwise the second sync proves nothing about copying the trainer's new weights.
        assert not torch.equal(synced[0], synced[1])


@pytest.mark.parametrize('zero_stage, delta', [(2, False), (3, False), (3, True)],
                         ids=['zero2', 'zero3', 'zero3-delta'])
def test_a_trainer_and_a_rollout_in_two_torch_worlds_sync_over_a_weight_update_group(zero_stage, delta):
    accelerator = get_accelerator()
    if accelerator.device_name() != 'cpu' and accelerator.device_count() < TRAINERS + ROLLOUTS:
        pytest.skip(f'needs {TRAINERS + ROLLOUTS} devices')
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(_worker, args=(tmp, zero_stage, delta), nprocs=TRAINERS + ROLLOUTS, join=True)
