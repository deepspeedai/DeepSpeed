# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Contract tests for relayed transfers: every target ends up exact, each element enters a node once, and the relay
shards lie inside the targets."""

import random

import pytest
import torch

import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.checkpoint.affine import (AffinePiece, ParamAffineMap, contiguous_split_map, nest_affine_maps,
                                         replicated_map, sub_param_map)
from deepspeed.checkpoint.affine_relay import plan_relay_transfers, relay_map
from deepspeed.checkpoint.affine_transfer import UnsupportedLayoutError, plan_transfers
from deepspeed.checkpoint.affine_transfer_cost import TransferCostModel, TransferStage, cheapest, node_route
from deepspeed.checkpoint.affine_transfer_executor import (AffineTransferExecutionError, StagingBudget,
                                                           TransferEndpoints, schedule_transfers)
from deepspeed.checkpoint.zero_affine import zero_storage_affine_map
from unit.common import DistributedTest


def product(shape):
    return int(torch.Size(shape).numel())


def zero3(shape, ranks):
    """ZeRO-3 partitions of a parameter over ``ranks`` trainers."""
    numel = product(shape)
    inner = zero_storage_affine_map(numel, range(ranks), -(-numel // ranks))
    return nest_affine_maps(replicated_map(shape, 1), {0: inner})


def replicas(tp_map, tp, copies):
    """``copies`` engines of ``tp`` ranks each, all holding ``tp_map``; engine ``c`` is ranks ``c * tp`` and on."""
    ranks = {rank: [rank + copy * tp for copy in range(copies)] for rank in range(tp)}
    pieces, shapes = {}, {}
    for rank, copied in ranks.items():
        for new in copied:
            shapes[new] = tp_map.shard_shapes[rank]
            pieces[new] = [
                AffinePiece(piece.shape, piece.source_offset, piece.source_strides, piece.dest_offset,
                            piece.dest_strides, [n for old in piece.locations for n in ranks[old]])
                for piece in tp_map.pieces_by_rank[rank]
            ]
    return ParamAffineMap(tp_map.logical_shape, shapes, pieces)


def shards(affine_map, full):
    return {rank: affine_map.extract(full, rank).contiguous() for rank in affine_map.pieces_by_rank}


def apply(plan, sources, targets):
    for segment in plan.segments:
        source, target = sources[segment.source_rank].view(-1), targets[segment.target_rank].view(-1)
        region = source.as_strided(segment.shape, segment.source_strides,
                                   source.storage_offset() + segment.source_offset).clone()
        target.as_strided(segment.shape, segment.target_strides,
                          target.storage_offset() + segment.target_offset).copy_(region)


def relayed(target_map, source_map, node_of_target, min_split_elements=1):
    """Plan one parameter from trainers on a node of their own, run both plans on tensors and check the result."""
    trainers = sorted(source_map.pieces_by_rank)
    targets = sorted(target_map.pieces_by_rank)
    source_processes = {rank: rank for rank in trainers}
    target_processes = {rank: len(trainers) + rank for rank in targets}
    nodes = {process: 0 for process in source_processes.values()}
    nodes.update({target_processes[rank]: 1 + node_of_target[rank] for rank in targets})
    plans = plan_relay_transfers({'p': (target_map, source_map)},
                                 nodes,
                                 source_processes=source_processes,
                                 target_processes=target_processes,
                                 min_split_elements=min_split_elements)
    full = torch.randn(target_map.logical_shape)
    held, want = shards(source_map, full), shards(target_map, full)
    got = {rank: torch.full_like(shard, float('nan')) for rank, shard in want.items()}
    if 'p' in plans.relays:
        relay = plans.relays['p']
        relay.map.validate()
        assert relay.map.uncovered_offsets() == []
        buffers = relay.buffers(got)
        apply(plans.first['p'], held, buffers)
        apply(plans.second['p'], buffers, got)
    else:
        apply(plans.first['p'], held, got)
    for rank in want:
        assert torch.equal(got[rank], want[rank]), rank
    return plans, nodes


def crossing(plans, endpoints, nodes):
    """Elements each process receives from other nodes, by process."""
    received = {}
    for plan in plans.values():
        for segment in plan.segments:
            source, target = endpoints.source[segment.source_rank], endpoints.target[segment.target_rank]
            if nodes[source] != nodes[target]:
                received[target] = received.get(target, 0) + segment.numel
    return received


def targets_of(kind, shape):
    if kind == 'whole':
        return replicas(replicated_map(shape, 1), 1, 4), {0: 0, 1: 0, 2: 1, 3: 1}
    if kind == 'rows':
        return replicas(contiguous_split_map(shape, [shape[0] // 2] * 2, 0), 2, 4), {r: r // 4 for r in range(8)}
    if kind == 'columns':
        return replicas(contiguous_split_map(shape, [shape[1] // 2] * 2, 1), 2, 4), {r: r // 4 for r in range(8)}
    if kind == 'fused':
        third = shape[0] // 3
        return replicas(sub_param_map(shape, [third] * 3, [[third // 2] * 2] * 3, 0), 2, 2), dict.fromkeys(range(4), 0)
    raise AssertionError(kind)


@pytest.mark.parametrize('kind', ['whole', 'rows', 'columns', 'fused'])
@pytest.mark.parametrize('trainers', ['zero3', 'zero1'])
def test_every_target_is_exact_and_each_element_enters_a_node_once(kind, trainers):
    shape = (24, 10)
    target_map, node_of_target = targets_of(kind, shape)
    if trainers == 'zero3':
        source_map = zero3(shape, 4)
    else:
        source_map = replicated_map(shape, 4)
    plans, nodes = relayed(target_map, source_map, node_of_target)
    assert 'p' in plans.relays

    received = crossing(plans.first, plans.first_endpoints, nodes)
    per_node = {}
    for process, elements in received.items():
        per_node.setdefault(nodes[process], []).append(elements)
    # The whole parameter once per node, in equal parts: every row count here divides evenly.
    for node, elements in per_node.items():
        ranks = sum(1 for rank in node_of_target if 1 + node_of_target[rank] == node)
        assert elements == [product(shape) // ranks] * ranks
    assert crossing(plans.second, plans.second_endpoints, nodes) == {}


def test_nodes_with_different_numbers_of_engines():
    # Three engines on one node and one on the other: the blocks are cut alike on both, so the single engine holds
    # every band of its node.
    shape = (12, 4)
    plans, nodes = relayed(replicas(replicated_map(shape, 1), 1, 4), zero3(shape, 3), {0: 0, 1: 0, 2: 0, 3: 1})
    received = crossing(plans.first, plans.first_endpoints, nodes)
    assert sorted(received.values()) == [16, 16, 16, 48]


def test_a_small_block_goes_to_one_rank_and_the_turns_spread_them():
    target_map = replicas(replicated_map((8, ), 1), 1, 4)
    nodes = dict.fromkeys(range(4), 0)
    holders = []
    for turn in range(4):
        relay = relay_map(target_map, nodes, min_split_elements=9, turn=turn)
        ((_, shard), ) = relay.shards.items()
        assert (shard.offset, shard.numel) == (0, 8)
        holders.append(shard.rank)
    assert sorted(holders) == [0, 1, 2, 3]


def test_a_parameter_that_no_node_needs_twice_is_planned_directly():
    shape = (8, 6)
    source_map, target_map = zero3(shape, 2), contiguous_split_map(shape, [4, 4], 0)
    plans, _ = relayed(target_map, source_map, {0: 0, 1: 0})
    assert plans.relays == {} and plans.second == {}
    direct = plan_transfers({'p': (target_map, source_map)},
                            source_processes={
                                0: 0,
                                1: 1
                            },
                            target_processes={
                                0: 2,
                                1: 3
                            })
    assert plans.first == direct


def test_a_block_that_is_not_one_run_of_its_shard_has_no_relay_shard():
    # Two column blocks interleave in each shard, as a fused column split leaves them.
    target_map = replicas(sub_param_map((6, 8), [4, 4], [[2, 2], [2, 2]], 1), 2, 2)
    with pytest.raises(UnsupportedLayoutError):
        relay_map(target_map, dict.fromkeys(range(4), 0), min_split_elements=1)
    plans, _ = relayed(target_map, zero3((6, 8), 2), dict.fromkeys(range(4), 0))
    assert plans.relays == {}


@pytest.mark.parametrize('seed', range(40))
def test_random_layouts(seed):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    shape = tuple(rng.choice([1, 2, 3, 4, 6, 8, 12]) for _ in range(rng.choice([0, 1, 2, 3])))
    axes = [axis for axis, size in enumerate(shape) if size > 1]
    tp = 1
    if axes and rng.random() < 0.7:
        axis = rng.choice(axes)
        first = rng.randint(1, shape[axis] - 1)
        tp, layout = 2, contiguous_split_map(shape, [first, shape[axis] - first], axis)
    else:
        layout = replicated_map(shape, 1)
    copies = rng.randint(1, 4)
    trainers = rng.randint(1, 5)
    source_map = zero3(shape, trainers) if rng.random() < 0.6 else replicated_map(shape, trainers)
    node_of_target = {rank: rng.randint(0, 2) for rank in range(tp * copies)}
    plans, nodes = relayed(replicas(layout, tp, copies), source_map, node_of_target, rng.choice([1, 5, 1000]))
    if plans.relays:
        assert crossing(plans.second, plans.second_endpoints, nodes) == {}
        needing = {}
        for rank, node in node_of_target.items():
            needing.setdefault(node, set()).add(rank % tp)
        blocks = {rank: product(layout.shard_shapes[rank]) for rank in range(tp)}
        once = sum(blocks[rank] for ranks in needing.values() for rank in ranks)
        assert sum(crossing(plans.first, plans.first_endpoints, nodes).values()) == once


def test_the_callers_policy_is_kept():
    # Two trainers hold every parameter whole, and the policy always reads the second one, which the default does not.
    pairs = {name: (replicas(replicated_map((8, ), 1), 1, 2), replicated_map((8, ), 2)) for name in 'abc'}
    plans = plan_relay_transfers(pairs,
                                 dict(enumerate([0, 0, 1, 1])),
                                 source_processes={
                                     0: 0,
                                     1: 1
                                 },
                                 target_processes={
                                     0: 2,
                                     1: 3
                                 },
                                 replica_policy=lambda requests: [1] * len(requests))
    assert {segment.source_rank for plan in plans.first.values() for segment in plan.segments} == {1}


def test_replicas_cut_at_different_boundaries_are_planned_directly():
    # Three engines of one node hold the parameter whole, and the third describes it as two halves. A relay shard for
    # the whole and one for each half would overlap.
    shape, ranks = (8, 4), [0, 1, 2]
    whole = AffinePiece(shape, 0, (4, 1), 0, (4, 1), ranks)
    halves = [AffinePiece((4, 4), offset, (4, 1), offset, (4, 1), ranks) for offset in (0, 16)]
    target_map = ParamAffineMap(shape, dict.fromkeys(ranks, shape), {0: [whole], 1: [whole], 2: halves})
    nodes = dict.fromkeys(ranks, 0)
    with pytest.raises(UnsupportedLayoutError):
        relay_map(target_map, nodes)
    plans, _ = relayed(target_map, zero3(shape, 4), nodes)
    assert not plans.relays


@pytest.mark.parametrize('kind', ['whole', 'rows', 'columns', 'fused'])
def test_the_second_call_has_no_copy_that_stays_on_its_process(kind):
    # A rank's relay shard is already in its place there. The executor skips such a copy, so a stage that still had it
    # would be priced for work that is not done.
    shape = (12, 8)
    target_map, node_of_target = targets_of(kind, shape)
    plans, _ = relayed(target_map, zero3(shape, 4), node_of_target)
    stage = plans.stages(4)[1]
    schedules = schedule_transfers(stage.plans, stage.endpoints, stage.budget, stage.element_size)
    assert any(schedule.sends for schedule in schedules.values())
    assert not any(schedule.local_copy_elements for schedule in schedules.values())
    for plan in stage.plans:
        assert plan.moved_elements == sum(product(segment.shape) for segment in plan.segments)


def test_the_cost_model_relays_over_a_slow_network_and_not_over_a_fast_one():
    shape = (1 << 10, 1 << 10)
    source_map, target_map = zero3(shape, 4), replicas(replicated_map(shape, 1), 1, 4)
    source_processes, target_processes = {r: r for r in range(4)}, {r: 4 + r for r in range(4)}
    nodes = {process: process // 4 for process in range(8)}
    pairs = {'p': (target_map, source_map)}
    direct = plan_transfers(pairs, source_processes=source_processes, target_processes=target_processes)
    plans = plan_relay_transfers(pairs, nodes, source_processes=source_processes, target_processes=target_processes)
    endpoints = TransferEndpoints(source_processes, target_processes)
    candidates = {'direct': [TransferStage([direct['p']], endpoints, 4)], 'relay': plans.stages(4)}
    fast = {'device_send': 100e9, 'device_receive': 100e9}
    slow_network = TransferCostModel(node_route(nodes), dict(fast, network_send=10e9, network_receive=10e9))
    fast_network = TransferCostModel(node_route(nodes), dict(fast, network_send=1e15, network_receive=1e15))
    assert cheapest(candidates, slow_network).name == 'relay'
    assert cheapest(candidates, fast_network).name == 'direct'


class TestRelayTransfers(DistributedTest):
    world_size = 4

    @pytest.mark.parametrize('budget, node_groups', [(64, False), (8 << 20, True)])
    def test_both_calls_fill_every_target_at_every_run(self, budget, node_groups):
        # Ranks 0 and 1 train, and ranks 2 and 3 are two engines of another node that hold the parameters whole.
        rank = dist.get_rank()
        shapes = {'weight': (16, 6), 'bias': (6, ), 'scale': ()}
        nodes = {0: 0, 1: 0, 2: 1, 3: 1}
        source_processes, target_processes = {0: 0, 1: 1}, {0: 2, 1: 3}
        pairs = {name: (replicas(replicated_map(shape, 1), 1, 2), zero3(shape, 2)) for name, shape in shapes.items()}
        plans = plan_relay_transfers(pairs,
                                     nodes,
                                     source_processes=source_processes,
                                     target_processes=target_processes,
                                     min_split_elements=8)
        device = get_accelerator().current_device_name()
        generator = torch.Generator().manual_seed(0)
        steps = [{name: torch.randn(shape, generator=generator) for name, shape in shapes.items()} for _ in range(2)]
        sources, targets = {}, {}
        for name, shape in shapes.items():
            if rank < 2:
                sources[name] = {rank: torch.empty(pairs[name][1].shard_shapes[rank], device=device)}
            else:
                targets[name] = {rank - 2: torch.full(shape, float('nan'), device=device)}
        # The trainers' node has no part in the second call.
        groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        node_group = groups[nodes[rank]] if node_groups else None
        relay = plans.prepare(sources, targets, torch.float32, StagingBudget(budget), node_group=node_group)
        for full in steps:
            for name, held in sources.items():
                held[rank].copy_(pairs[name][1].extract(full[name], rank))
            received = relay.run()[0].received_bytes
            wrong = [name for name, held in targets.items() if not torch.equal(held[rank - 2].cpu(), full[name])]
            everyone = [None] * 4
            dist.all_gather_object(everyone, (wrong, received))
            assert not any(wrong for wrong, _ in everyone), everyone
            # Between the two of them, the engines receive every element from the trainers once.
            assert everyone[2][1] + everyone[3][1] == 4 * sum(product(shape) for shape in shapes.values())

    def _colocated(self):
        """Every rank trains and holds an engine that has the parameters whole; ranks 0 and 2 are one node, and ranks 1
        and 3 the other. Returns the plans, a group per node, the shards of this rank and the parameters."""
        rank = dist.get_rank()
        shapes = {'weight': (16, 6), 'bias': (6, ), 'scale': ()}
        processes = {process: process for process in range(4)}
        pairs = {name: (replicas(replicated_map(shape, 1), 1, 4), zero3(shape, 4)) for name, shape in shapes.items()}
        plans = plan_relay_transfers(pairs,
                                     dict(enumerate([0, 1, 0, 1])),
                                     source_processes=processes,
                                     target_processes=processes,
                                     min_split_elements=8)
        groups = [dist.new_group([0, 2]), dist.new_group([1, 3])]
        generator = torch.Generator().manual_seed(0)
        full = {name: torch.randn(shape, generator=generator) for name, shape in shapes.items()}
        device = get_accelerator().current_device_name()
        sources = {name: {rank: pairs[name][1].extract(full[name], rank).contiguous().to(device)} for name in shapes}
        targets = {name: {rank: torch.full(shape, -1.0, device=device)} for name, shape in shapes.items()}
        return plans, groups, sources, targets, full

    def _refused_everywhere(self, call, targets):
        """Whether every rank refuses ``call`` and keeps its ``targets`` as they are."""
        before = [shard.clone() for held in targets.values() for shard in held.values()]
        refused = False
        try:
            call()
        except AffineTransferExecutionError:
            refused = True
        after = [shard for held in targets.values() for shard in held.values()]
        kept = all(torch.equal(old, new) for old, new in zip(before, after))
        everyone = [None] * 4
        dist.all_gather_object(everyone, (refused, kept))
        return everyone == [(True, True)] * 4, everyone

    def test_the_second_call_can_run_over_a_group_of_each_node(self):
        rank = dist.get_rank()
        plans, groups, sources, targets, full = self._colocated()
        plans.prepare(sources, targets, torch.float32, node_group=groups[rank % 2]).run()
        wrong = [name for name, held in targets.items() if not torch.equal(held[rank].cpu(), full[name])]
        everyone = [None] * 4
        dist.all_gather_object(everyone, wrong)
        assert not any(everyone), everyone

    @pytest.mark.parametrize('problem', [
        'a target is missing', 'a target is too short', 'a target is not contiguous', 'a source is missing',
        'one process has no node group', 'one node has no node group'
    ])
    def test_a_problem_on_one_node_is_refused_on_every_rank(self, problem):
        rank = dist.get_rank()
        plans, groups, sources, targets, _ = self._colocated()
        # The rank of node 0 that holds no relay shard of 'scale', so that only the second call uses its target.
        (holder, ) = [shard.rank for shard in plans.relays['scale'].shards.values() if shard.rank % 2 == 0]
        node_group = groups[rank % 2]
        if rank == 2 - holder:
            if problem == 'a target is missing':
                del targets['scale'][rank]
            elif problem == 'a target is too short':
                targets['weight'][rank] = targets['weight'][rank][:1]
            elif problem == 'a target is not contiguous':
                targets['weight'][rank] = torch.full((6, 16), -1.0, device=targets['weight'][rank].device).t()
            elif problem == 'a source is missing':
                del sources['weight'][rank]
            elif problem == 'one process has no node group':
                node_group = None
        if problem == 'one node has no node group' and rank % 2 == 0:
            node_group = None
        refused, everyone = self._refused_everywhere(
            lambda: plans.prepare(sources, targets, torch.float32, node_group=node_group), targets)
        assert refused, everyone

    def test_a_node_group_of_other_processes_is_refused(self):
        rank = dist.get_rank()
        plans, _, sources, targets, _ = self._colocated()
        # Each group has two processes and each node has one of either rank, but no group is a node.
        groups = [dist.new_group([0, 3]), dist.new_group([1, 2])]
        node_group = groups[0] if rank in (0, 3) else groups[1]
        refused, everyone = self._refused_everywhere(
            lambda: plans.prepare(sources, targets, torch.float32, node_group=node_group), targets)
        assert refused, everyone

    @pytest.mark.parametrize('rebuilt', [False, True])
    @pytest.mark.parametrize('name', ['weight', 'scale'])
    def test_a_run_after_a_target_moved_is_refused_before_either_call(self, name, rebuilt):
        rank = dist.get_rank()
        plans, groups, sources, targets, _ = self._colocated()
        (holder, ) = [shard.rank for shard in plans.relays['scale'].shards.values() if shard.rank % 2 == 0]
        relay = plans.prepare(sources, targets, torch.float32, node_group=groups[rank % 2])
        # Rank 0 or 2 holds no relay shard of 'scale', so the first call does not use that target there.
        if rank == 2 - holder:
            target = targets[name][rank]
            if rebuilt:
                targets = {**targets, name: {rank: target.clone()}}
            else:
                target.data = target.clone()
        refused, everyone = self._refused_everywhere(lambda: relay.run(sources, targets)
                                                     if rebuilt else relay.run(), targets)
        assert refused, everyone

    @pytest.mark.parametrize('node_groups', [False, True])
    def test_a_target_over_a_trainers_shard_is_refused_before_anything_moves(self, node_groups):
        # The shard of one parameter lies in the part of another's target that only the second call writes, and that
        # call does not read any trainer's shard, so it cannot see the overlap.
        rank = dist.get_rank()
        plans, groups, sources, targets, _ = self._colocated()
        ((_, relayed), ) = [(location, shard) for location, shard in plans.relays['weight'].shards.items()
                            if shard.rank == rank]
        whole = targets['weight'][rank].view(-1)
        shard = sources['bias'][rank]
        other_half = whole.numel() // 2 - relayed.offset
        sources['bias'][rank] = whole.narrow(0, other_half, shard.numel()).copy_(shard)
        refused, everyone = self._refused_everywhere(
            lambda: plans.prepare(
                sources, targets, torch.float32, node_group=groups[rank % 2] if node_groups else None), targets)
        assert refused, everyone
