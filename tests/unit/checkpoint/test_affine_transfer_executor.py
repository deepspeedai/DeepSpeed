# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Check transfer payloads against extraction from the logical tensor."""

import gc
import math
import os
import time
from dataclasses import replace
from unittest import mock

import pytest
import torch
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.checkpoint.affine import (ParamAffineMap, contiguous_split_map, nest_affine_maps, replicated_map,
                                         union_affine_maps)
from deepspeed.checkpoint.affine_transfer import PlanBudget, plan_transfer
from deepspeed.checkpoint.affine_transfer_executor import (AffineTransferExecutionError, NodeGroup, StagingBudget,
                                                           TransferEndpoints, TransferRequest, TransferWindow,
                                                           _is_packed, _registered_locations, execute_transfer,
                                                           execute_transfers, make_node_group, prepare_transfers,
                                                           schedule_transfers)
from deepspeed.checkpoint.affine_transfer_copy import fused_copies, sequential_copies
from deepspeed.checkpoint.zero_affine import zero_storage_affine_map
from unit.common import DistributedTest

UNWRITTEN = float('nan')
DTYPES = [torch.float32, torch.float16, torch.bfloat16]


def _join_transfer_group():
    if not dist.is_initialized():
        dist.init_distributed(dist_backend=get_accelerator().communication_backend_name(), init_method='env://')


def _skip_without_cross_host_windows():
    # A window across hosts takes torch symmetric memory from the communication backend, which torch has
    # only for NCCL; elsewhere the window is refused, which these tests do not exercise.
    if get_accelerator().communication_backend_name() != 'nccl':
        pytest.skip('a window across hosts needs torch symmetric memory from the communication backend')


def _device():
    local_rank = int(os.environ.get('LOCAL_RANK', dist.get_rank()))
    get_accelerator().set_device(local_rank)
    return torch.device(get_accelerator().current_device_name())


def _full(rows, cols, dtype):
    """Identical markers that stay distinct after fp16 or bf16 conversion."""
    values = torch.arange(rows * cols, dtype=torch.float32, device=_device()).reshape(rows, cols).to(dtype)
    flat = values.reshape(-1)
    assert torch.unique(flat).numel() == flat.numel(), f'{dtype} markers collided; this case cannot detect a swap'
    return values


def _targets(map_, endpoints, dtype):
    return {
        location: torch.full(shape, UNWRITTEN, dtype=dtype, device=_device())
        for location, shape in map_.shard_shapes.items() if endpoints.target[location] == dist.get_rank()
    }


def _assert_matches(plan_targets, target_map, full):
    for location, buffer in plan_targets.items():
        want = target_map.extract(full, location)
        assert torch.equal(buffer, want), (f'target location {location}: {int((~torch.eq(buffer, want)).sum())} '
                                           f'of {want.numel()} elements differ from the extracted shard')


def _row_to_column(world_size, tp_size=2):
    rows, cols = 8 * tp_size, 8 * tp_size
    source = contiguous_split_map((rows, cols), [rows // tp_size] * tp_size, 0)
    target = contiguous_split_map((rows, cols), [cols // world_size] * world_size, 1)
    return source, target


def _mixed_batch(world, rank):
    """Packed and strided regions over guarded storage windows; endpoints shift by half the world."""
    width = 4 * world
    endpoints = TransferEndpoints({location: location
                                   for location in range(world)},
                                  {location: (location + world // 2) % world
                                   for location in range(world)})
    requests, checks, guards = [], [], []
    # Flattening a noncontiguous region or ignoring a shard's storage offset corrupts this batch.
    for index, (source_axis, target_axis) in enumerate(((0, 0), (0, 1), (1, 0))):
        full = _full(width, width, torch.float32) + index * width * width
        source_map = contiguous_split_map((width, width), [4] * world, source_axis)
        target_map = contiguous_split_map((width, width), [4] * world, target_axis)
        sources, targets = {}, {}
        for map_, bindings, buffers, is_source in ((source_map, endpoints.source, sources, True),
                                                   (target_map, endpoints.target, targets, False)):
            for location, shape in map_.shard_shapes.items():
                if bindings[location] != rank:
                    continue
                size = math.prod(shape)
                storage = torch.full((size + 12, ), -17.0, device=_device())
                buffer = storage[5:5 + size].view(shape)
                if is_source:
                    buffer.copy_(map_.extract(full, location))
                buffers[location] = buffer
                guards.append((storage, size))
        requests.append(TransferRequest(f'mixed-{index}', plan_transfer(target_map, source_map), sources, targets))
        checks.append((targets, target_map, full))
    return endpoints, requests, checks, guards


class TestB2Transfer(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize('dtype', DTYPES, ids=['fp32', 'fp16', 'bf16'])
    def test_pure_copy_lands_every_element(self, dtype):
        _join_transfer_group()
        source, target = _row_to_column(self.world_size)
        full = _full(16, 16, dtype)
        endpoints = TransferEndpoints(source={loc: loc
                                              for loc in source.shard_shapes},
                                      target={loc: loc
                                              for loc in target.shard_shapes})
        source_buffers = {
            location: source.extract(full, location).contiguous()
            for location, process in endpoints.source.items() if process == dist.get_rank()
        }
        target_buffers = _targets(target, endpoints, dtype)

        plan = plan_transfer(target, source, PlanBudget())
        stats = execute_transfer(plan, source_buffers, target_buffers, endpoints, dtype)

        _assert_matches(target_buffers, target, full)
        assert stats.chunks > 0
        assert sum(segment.numel for segment in plan.segments) == math.prod(target.logical_shape), \
            'the plan must cover the parameter exactly once'

    @pytest.mark.parametrize('batched', [False, True])
    def test_scalar_plan_crosses_processes(self, batched):
        _join_transfer_group()
        rank = dist.get_rank()
        map_ = replicated_map((), 1)
        plan, endpoints = plan_transfer(map_, map_), TransferEndpoints({0: 0}, {0: 1})
        sources = {0: torch.tensor(3.0, device=_device())} if rank == 0 else {}
        storage = torch.full((3, ), -9.0, device=_device())
        targets = {0: storage[1].view(())} if rank == 1 else {}
        if batched:
            execute_transfers([TransferRequest('scalar', plan, sources, targets)], endpoints, torch.float32,
                              StagingBudget(4))
        else:
            execute_transfer(plan, sources, targets, endpoints, torch.float32, StagingBudget(4))
        expected = torch.tensor([-9.0, 3.0 if rank == 1 else -9.0, -9.0], device=_device())
        assert torch.equal(storage, expected)

    def test_ranks_disagreeing_about_the_schedule_refuse_everywhere(self):
        _join_transfer_group()
        """A lone refusal would strand its peers, so disagreement has to become a collective failure.

        One rank sizes its staging differently, which changes the chunk schedule and therefore the
        digest. Nobody may post communication after that, so this asserts that all ranks raise rather
        than that some rank does.
        """
        source, target = _row_to_column(self.world_size)
        dtype = torch.float32
        full = _full(16, 16, dtype)
        endpoints = TransferEndpoints(source={loc: loc
                                              for loc in source.shard_shapes},
                                      target={loc: loc
                                              for loc in target.shard_shapes})
        source_buffers = {
            location: source.extract(full, location).contiguous()
            for location, process in endpoints.source.items() if process == dist.get_rank()
        }
        target_buffers = _targets(target, endpoints, dtype)
        budget = StagingBudget(bytes_per_peer=4 << 20 if dist.get_rank() == 0 else 1 << 20)

        with pytest.raises(AffineTransferExecutionError, match='transfer schedule'):
            execute_transfer(plan_transfer(target, source, PlanBudget()), source_buffers, target_buffers, endpoints,
                             dtype, budget)

    def test_shared_plan_batch_keeps_distinct_payloads_and_revalidates(self):
        _join_transfer_group()
        rank, world = dist.get_rank(), dist.get_world_size()
        map_ = contiguous_split_map((4 * world, 8), [4] * world, 0)
        plan = plan_transfer(map_, map_)
        endpoints = TransferEndpoints({location: location
                                       for location in range(world)},
                                      {location: (location + world // 2) % world
                                       for location in range(world)})
        target_location = (rank + world // 2) % world
        requests, checks = [], []
        for index in range(6):
            full = _full(4 * world, 8, torch.float32) + index * 32 * world
            source = map_.extract(full, rank).contiguous()
            target = torch.full((4, 8), UNWRITTEN, device=_device())
            requests.append(TransferRequest(str(index), plan, {rank: source}, {target_location: target}))
            checks.append((target, map_.extract(full, target_location)))
        previous_rounds = 0
        # The smallest budget spans 48 rounds, crossing the bounded work-handle retention interval.
        for budget in (1024, 32, 16):
            stats = execute_transfers(requests, endpoints, torch.float32, StagingBudget(budget))
            assert stats.rounds > previous_rounds
            assert stats.sent_bytes == stats.received_bytes == 6 * 4 * 8 * 4
            previous_rounds = stats.rounds
            for request, (target, expected) in zip(requests, checks):
                assert torch.equal(target, expected)
                request.source_buffers[rank].add_(1)
                expected.add_(1)
                target.fill_(UNWRITTEN)
        if rank == 0:
            requests[1].target_buffers[target_location] = checks[1][0][:1]
        with pytest.raises(AffineTransferExecutionError, match='rejected the transfer batch'):
            execute_transfers(requests, endpoints, torch.float32, StagingBudget(1024))
        assert all(torch.isnan(target).all().item() for target, _ in checks)

    def test_mixed_packed_and_strided_regions_preserve_storage_windows(self):
        _join_transfer_group()
        endpoints, requests, checks, guards = _mixed_batch(dist.get_world_size(), dist.get_rank())
        if not get_accelerator().is_synchronized_device():
            stream = get_accelerator().Stream()
            stream.wait_stream(get_accelerator().current_stream())
            with get_accelerator().stream(stream):
                execute_transfers(requests, endpoints, torch.float32, StagingBudget(256))
        else:
            execute_transfers(requests, endpoints, torch.float32, StagingBudget(256))
        # The return contract makes targets ready even after leaving the caller's stream context.
        for targets, target_map, full in checks:
            _assert_matches(targets, target_map, full)
        for storage, size in guards:
            assert torch.all(storage[:5] == -17).item()
            assert torch.all(storage[5 + size:] == -17).item()

    def test_batch_parameter_order_must_match(self):
        _join_transfer_group()
        source, target = _row_to_column(self.world_size)
        full = _full(16, 16, torch.float32)
        endpoints = TransferEndpoints(source={0: 0, 1: 1}, target={0: 0, 1: 1})
        sources = {
            location: source.extract(full, location).contiguous()
            for location in source.shard_shapes if endpoints.source[location] == dist.get_rank()
        }
        plan = plan_transfer(target, source)
        first = TransferRequest('first', plan, sources, _targets(target, endpoints, torch.float32))
        second = TransferRequest('second', plan, sources, _targets(target, endpoints, torch.float32))
        requests = [first, second] if dist.get_rank() == 0 else [second, first]
        with pytest.raises(AffineTransferExecutionError, match='batch schedule'):
            execute_transfers(requests, endpoints, torch.float32)


def _two_row_halves_to_one_target():
    """Row halves on locations 0 (process 0) and 1 (process 1) into one whole copy on process 1.

    Location 0's 8 elements cross from process 0 to process 1; location 1's 8 are a local copy on process 1.
    """
    plan = plan_transfer(replicated_map((4, 4), 1), contiguous_split_map((4, 4), [2, 2], 0))
    return plan, TransferEndpoints(source={0: 0, 1: 1}, target={0: 1}), StagingBudget(1 << 20)


class TestB2Schedule(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize('world_size', [2, 4])
    def test_schedule_is_what_the_executor_runs(self, world_size):
        _join_transfer_group()
        rank = dist.get_rank()
        endpoints, requests, checks, _ = _mixed_batch(world_size, rank)
        # 16 elements per message: single-region rounds, some packed on one side only.
        budget = StagingBudget(64)
        element_size = torch.empty((), dtype=torch.float32).element_size()
        plans = [request.plan for request in requests]
        schedules = schedule_transfers(plans, endpoints, budget, element_size)
        assert sorted(schedules) == list(range(world_size))
        assert schedule_transfers(plans, endpoints, budget, element_size, process=rank) == {rank: schedules[rank]}
        mine = schedules[rank]
        stats = execute_transfers(requests, endpoints, torch.float32, budget)
        for targets, target_map, full in checks:
            _assert_matches(targets, target_map, full)
        assert mine.rounds == stats.rounds
        assert sum(r.elements for rounds in mine.sends.values() for r in rounds) * element_size == stats.sent_bytes
        assert sum(r.elements for rounds in mine.receives.values()
                   for r in rounds) * element_size == stats.received_bytes
        assert mine.local_copy_elements * element_size == stats.local_copy_bytes
        for process, schedule in schedules.items():
            # Each message is one round on both sides; only the in-place decision is per side.
            for peer, rounds in schedule.sends.items():
                assert [(r.elements, r.chunks) for r in rounds] == [(r.elements, r.chunks)
                                                                    for r in schedules[peer].receives[process]]
            for peer, rounds in schedule.receives.items():
                staged = [r.elements for r in rounds if not r.direct]
                assert schedule.receive_arena_elements.get(peer) == (max(staged) if staged else None)
        every = [r for s in schedules.values() for side in (s.sends, s.receives) for rs in side.values() for r in rs]
        # Otherwise this batch would not exercise both the in-place and the staged path.
        assert any(r.direct for r in every) and any(not r.direct for r in every)

    def test_schedule_stages_a_round_that_starts_in_a_registered_window(self):
        """A buffer in a window the transfer was not told about is registered *CCL memory.

        *CCL then leaves a message that ends in it undefined, so the executor stages it through the
        arena. The schedule must report that arena, or a caller sizing its memory from it is wrong.
        Without the ``window_registered`` input this batch reported the round in place, with no arena.
        """
        source = contiguous_split_map((8, 8), [4, 4], 0)
        target = contiguous_split_map((8, 8), [4, 4], 0)
        plan = plan_transfer(target, source)
        endpoints = TransferEndpoints(source={0: 0, 1: 1}, target={0: 1, 1: 0})
        # A budget wide enough for one round per peer; this test is about the in-place call, not packing.
        budget = StagingBudget(bytes_per_peer=1 << 20)
        staged = schedule_transfers([plan], endpoints, budget, 4)
        # Every region is packed in place on both sides, so without the input every round is direct
        # and no arena is allocated: the batch this test would be checking.
        for process in staged.values():
            assert process.send_arena_elements == {} and process.receive_arena_elements == {}
            assert all(r.direct for r in process.sends.values() for r in r)
            assert all(r.direct for r in process.receives.values() for r in r)
        # Rank 0's source is in a window the transfer was not told about, so rank 0 stages its send
        # through its arena; no other side of the batch knows or cares, so every other round stays in
        # place and no other arena is allocated.
        registered = schedule_transfers([plan], endpoints, budget, 4, window_registered={0: {(0, True, 0)}})
        send, receive = registered[0].sends, registered[0].receives
        assert not send[1][0].direct and send == {1: send[1]}
        assert receive[1][0].direct
        assert registered[0].send_arena_elements == {1: send[1][0].elements}
        assert registered[0].receive_arena_elements == {}
        for side in (registered[1].sends, registered[1].receives):
            assert all(r.direct for r in side.values() for r in r)
        assert registered[1].send_arena_elements == {} and registered[1].receive_arena_elements == {}

    def test_schedule_reports_the_window_copies_each_process_makes(self):
        plan, endpoints, budget = _two_row_halves_to_one_target()
        pulled = schedule_transfers([plan], endpoints, budget, 4, window_locations=[({0}, set())])
        # Process 1 pulls location 0's 8 elements through the window, so no message is left.
        assert pulled[1].window_reads == {0: 8} and pulled[1].window_writes == {} and pulled[1].window_copy_chunks == 1
        assert pulled[0].window_reads == {} and pulled[0].window_writes == {} and pulled[0].window_copy_chunks == 0
        assert pulled[0].sends == {} and pulled[1].receives == {}
        assert (pulled[1].local_copy_chunks, pulled[1].local_copy_elements) == (1, 8)
        pushed = schedule_transfers([plan], endpoints, budget, 4, window_locations=[(set(), {0})])
        assert pushed[0].window_writes == {1: 8} and pushed[1].window_reads == {}

    def test_schedule_lists_contiguous_window_copies_in_the_order_the_process_reaches_its_peers(self):
        # Process 1 pushes 1, 2 and 3 of a parameter's 6 rows to processes 0, 2 and 3. Rotated by its rank, it starts
        # at the second of its peers, so that the copiers do not all write to one peer at a time.
        whole = replicated_map((6, 8), 1)
        rows = plan_transfer(contiguous_split_map((6, 8), [1, 2, 3], 0), whole)
        columns = plan_transfer(contiguous_split_map((6, 8), [2, 2, 4], 1), whole)
        endpoints = TransferEndpoints(source={0: 1}, target={0: 0, 1: 2, 2: 3})
        pushed = [(set(), {0, 1, 2})]
        budget = StagingBudget(1 << 20)
        copier = schedule_transfers([rows], endpoints, budget, 4, window_locations=pushed)[1]
        assert list(copier.window_contiguous.items()) == [((1, 2), 16), ((1, 3), 24), ((1, 0), 8)]
        # Column blocks are strided in the source, so they count as window copies only.
        both = schedule_transfers([rows, columns], endpoints, budget, 4, window_locations=2 * pushed)[1]
        assert both.window_contiguous == copier.window_contiguous
        assert both.window_writes == {0: 8 + 12, 2: 16 + 12, 3: 24 + 24}
        # So do column blocks that are contiguous in the source and strided in the target.
        joined = plan_transfer(whole, contiguous_split_map((6, 8), [4, 4], 1))
        join = schedule_transfers([joined],
                                  TransferEndpoints({
                                      0: 1,
                                      1: 1
                                  }, {0: 0}),
                                  budget,
                                  4,
                                  window_locations=[(set(), {0})])[1]
        assert join.window_writes == {0: 48} and join.window_contiguous == {}
        # A process that makes no window copy lists none.
        others = schedule_transfers([rows], endpoints, budget, 4, window_locations=pushed)
        assert all(others[process].window_contiguous == {} for process in (0, 2, 3))
        # Processes 1 and 2 swap two rows for one. Process 2 reads its two from process 1's window and writes the one
        # into it, so it lists that peer in both directions.
        swapped = contiguous_split_map((3, 8), [2, 1], 0)
        endpoints = TransferEndpoints(source={0: 1, 1: 2}, target={0: 2, 1: 1})
        plan = plan_transfer(swapped, swapped)
        swap = schedule_transfers([plan], endpoints, budget, 4, window_locations=[({0}, {1})])
        assert swap[2].window_contiguous == {(1, 2): 16, (2, 1): 8} and swap[1].window_contiguous == {}

    def test_the_window_direction_decides_who_copies_when_both_sides_are_in_a_window(self):
        plan, endpoints, budget = _two_row_halves_to_one_target()
        both = [({0}, {0})]
        assert schedule_transfers([plan], endpoints, budget, 4, window_locations=both)[1].window_reads == {0: 8}
        pushed = schedule_transfers([plan], endpoints, budget, 4, window_locations=both, window_direction='push')
        assert pushed[0].window_writes == {1: 8} and pushed[1].window_reads == {}

    def test_a_window_location_on_the_target_process_stays_a_local_copy(self):
        plan, endpoints, budget = _two_row_halves_to_one_target()
        local = schedule_transfers([plan], endpoints, budget, 4, window_locations=[({1}, set())])
        assert all(schedule.window_copy_chunks == 0 for schedule in local.values())
        assert [r.elements for r in local[0].sends[1]] == [8] and local[1].local_copy_chunks == 1

    def test_schedule_reports_what_a_process_puts_to_another_host(self):
        # Location 0's 8 elements lie in one run on both sides, so process 0 puts them, whatever the staging chunk.
        plan, endpoints, _ = _two_row_halves_to_one_target()
        window = dict(window_locations=[({0, 1}, {0})], window_hosts=(0, 1), window_puts=True)
        for staged_bytes in (1 << 20, 8):
            schedules = schedule_transfers([plan], endpoints, StagingBudget(staged_bytes), 4, **window)
            assert schedules[0].window_puts == {1: 8} and schedules[0].window_put_runs == 1
            assert schedules[0].window_packs == schedules[1].window_unpacks == 0
            assert schedules[1].window_puts == {} and schedules[1].window_put_runs == 0
            # A put is neither a message nor a copy that a process makes in place.
            assert schedules[0].sends == {} and schedules[0].window_writes == {}
            assert all(schedule.window_copy_chunks == 0 for schedule in schedules.values())

    def test_schedule_reports_packed_operations_as_one_put_with_their_copies(self):
        # Two parameters, each a column half that process 0 cannot put as it lies: 2 packs there, one put of all 16
        # elements, and 2 unpacks on process 1.
        plan = plan_transfer(replicated_map((4, 4), 1), contiguous_split_map((4, 4), [2, 2], 1))
        endpoints = TransferEndpoints(source={0: 0, 1: 1}, target={0: 1})
        window = dict(window_locations=[({0, 1}, {0})] * 2, window_hosts=(0, 1), window_puts=True)
        packed = schedule_transfers([plan, plan],
                                    endpoints,
                                    StagingBudget(1 << 20),
                                    4,
                                    window_pack_bytes=512,
                                    **window)
        assert packed[0].window_puts == {1: 16} and packed[0].window_put_runs == 1
        assert (packed[0].window_packs, packed[0].window_unpacks) == (2, 0)
        assert (packed[1].window_packs, packed[1].window_unpacks) == (0, 2)
        assert (packed[0].window_packed_elements, packed[0].window_unpacked_elements) == (16, 0)
        assert (packed[1].window_packed_elements, packed[1].window_unpacked_elements) == (0, 16)
        assert packed[0].sends == {}
        # Without a reserve they stay messages.
        staged = schedule_transfers([plan, plan], endpoints, StagingBudget(1 << 20), 4, **window)
        assert staged[0].window_puts == {} and staged[0].window_packs == 0 and staged[0].sends[1][0].elements == 16

    def test_an_unknown_window_direction_is_refused(self):
        plan, endpoints, budget = _two_row_halves_to_one_target()
        with pytest.raises(AffineTransferExecutionError, match="window direction must be 'pull' or 'push'"):
            schedule_transfers([plan], endpoints, budget, 4, window_locations=[({0}, set())], window_direction='up')
        with pytest.raises(AffineTransferExecutionError, match='one pair of location sets per plan'):
            schedule_transfers([plan], endpoints, budget, 4, window_locations=[])


def _refill(requests, offset):
    """Shift every source by ``offset`` in place, keeping its storage."""
    for request in requests:
        for buffer in request.source_buffers.values():
            buffer.add_(offset)


class TestB2Prepared(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize('world_size', [2, 4])
    def test_repeated_runs_move_the_current_contents(self, world_size):
        _join_transfer_group()
        rank = dist.get_rank()
        endpoints, requests, checks, guards = _mixed_batch(world_size, rank)
        # 16 elements per message: packed and in-place rounds, as in the schedule test.
        budget = StagingBudget(64)
        prepared = prepare_transfers(requests, endpoints, torch.float32, budget)
        once = execute_transfers(requests, endpoints, torch.float32, budget)
        for run in range(3):
            if run:
                _refill(requests, 1000.0)
            stats = prepared.run()
            assert stats == once
            for targets, target_map, full in checks:
                _assert_matches(targets, target_map, full + 1000.0 * run)
        for storage, size in guards:
            assert torch.equal(storage[:5], torch.full((5, ), -17.0, device=storage.device))
            assert torch.equal(storage[5 + size:], torch.full((12 - 5, ), -17.0, device=storage.device))

    @pytest.mark.parametrize('world_size', [2, 4])
    @pytest.mark.parametrize('fused', [False, True])
    def test_a_copier_runs_every_copy_list(self, world_size, fused):
        _join_transfer_group()
        rank = dist.get_rank()
        endpoints, requests, checks, guards = _mixed_batch(world_size, rank)
        budget = StagingBudget(64)
        lists = []

        def copier(pairs):
            pairs = list(pairs)
            lists.append(pairs)
            return (fused_copies if fused else sequential_copies)(pairs)

        prepared = prepare_transfers(requests, endpoints, torch.float32, budget, copier=copier)
        once = execute_transfers(requests, endpoints, torch.float32, budget)
        # A pack list and an unpack list per round, then the local copies.
        assert len(lists) == 2 * once.rounds + 1
        for run in range(3):
            if run:
                _refill(requests, 1000.0)
            assert prepared.run() == once
            for targets, target_map, full in checks:
                _assert_matches(targets, target_map, full + 1000.0 * run)
        for storage, size in guards:
            assert torch.equal(storage[:5], torch.full((5, ), -17.0, device=storage.device))
            assert torch.equal(storage[5 + size:], torch.full((12 - 5, ), -17.0, device=storage.device))

    @pytest.mark.parametrize('world_size', [2, 4])
    def test_a_released_handle_stages_again_on_its_next_run(self, world_size):
        _join_transfer_group()
        endpoints, requests, checks, guards = _mixed_batch(world_size, dist.get_rank())
        budget = StagingBudget(64)
        prepared = prepare_transfers(requests, endpoints, torch.float32, budget, copier=fused_copies)
        once = execute_transfers(requests, endpoints, torch.float32, budget)
        for run in range(4):
            if run:
                _refill(requests, 1000.0)
            prepared.release_staging()
            assert prepared.run(check=run % 2 == 0) == once
            for targets, target_map, full in checks:
                _assert_matches(targets, target_map, full + 1000.0 * run)
        for storage, size in guards:
            assert torch.equal(storage[:5], torch.full((5, ), -17.0, device=storage.device))
            assert torch.equal(storage[5 + size:], torch.full((12 - 5, ), -17.0, device=storage.device))

    def test_one_process_may_release_on_its_own(self):
        _join_transfer_group()
        endpoints, requests, checks, _ = _mixed_batch(self.world_size, dist.get_rank())
        budget = StagingBudget(64)
        prepared = prepare_transfers(requests, endpoints, torch.float32, budget)
        once = execute_transfers(requests, endpoints, torch.float32, budget)
        for run in range(3):
            if run:
                _refill(requests, 1000.0)
            if dist.get_rank() == run % self.world_size:
                prepared.release_staging()
            assert prepared.run(check=run != 1) == once
            for targets, target_map, full in checks:
                _assert_matches(targets, target_map, full + 1000.0 * run)

    def test_a_process_that_cannot_stage_again_stops_every_process(self):
        _join_transfer_group()
        rank = dist.get_rank()
        endpoints, requests, checks, _ = _mixed_batch(self.world_size, rank)
        prepared = prepare_transfers(requests, endpoints, torch.float32, StagingBudget(64))
        prepared.run()
        _refill(requests, 1000.0)
        prepared.release_staging()
        if rank == self.world_size - 1:

            def out_of_memory():
                raise RuntimeError('out of memory for the staging')

            prepared._restage = out_of_memory
        with pytest.raises(AffineTransferExecutionError, match='could not rebuild the released staging'):
            prepared.run()
        for targets, target_map, full in checks:
            _assert_matches(targets, target_map, full)
        # Still released, so the next run stages again and moves the current contents.
        if rank == self.world_size - 1:
            del prepared._restage
        prepared.run()
        for targets, target_map, full in checks:
            _assert_matches(targets, target_map, full + 1000.0)

    @pytest.mark.parametrize('released', [False, True])
    @pytest.mark.parametrize('world_size', [2, 4])
    def test_a_buffer_moved_on_one_process_stops_every_process(self, world_size, released):
        _join_transfer_group()
        rank = dist.get_rank()
        source, target = _row_to_column(world_size)
        full = _full(16, 16, torch.float32)
        endpoints = TransferEndpoints({location: location
                                       for location in source.shard_shapes},
                                      {location: location
                                       for location in target.shard_shapes})
        sources = {
            location: source.extract(full, location).contiguous()
            for location, process in endpoints.source.items() if process == rank
        }
        targets = _targets(target, endpoints, torch.float32)
        request = TransferRequest('weight', plan_transfer(target, source), sources, targets)
        prepared = prepare_transfers([request], endpoints, torch.float32, StagingBudget(64))
        prepared.run()
        _assert_matches(targets, target, full)

        # The last process re-points one target in place, as a reload into new storage would. After a release
        # it also changes the dtype, so the views the run would stage again cannot even be built.
        moved = None
        if rank == world_size - 1:
            if released:
                prepared.release_staging()
            location = next(iter(targets))
            old = targets[location].data
            targets[location].data = torch.full_like(old, -3.0, dtype=torch.float16 if released else old.dtype)
            moved = (location, old)
        before = {location: buffer.clone() for location, buffer in targets.items()}
        for buffer in sources.values():
            buffer.add_(1.0)
        with pytest.raises(AffineTransferExecutionError, match='moved or changed'):
            prepared.run()
        for location, buffer in targets.items():
            assert torch.equal(buffer, before[location])
        if moved is not None:
            assert torch.equal(moved[1], target.extract(full, moved[0]))

    @pytest.mark.parametrize('world_size', [2, 4])
    def test_requests_rebuilt_from_the_live_state_are_checked(self, world_size):
        _join_transfer_group()
        rank = dist.get_rank()
        endpoints, requests, checks, _ = _mixed_batch(world_size, rank)
        prepared = prepare_transfers(requests, endpoints, torch.float32, StagingBudget(64))

        def rebuilt(view):
            return [
                replace(request,
                        source_buffers={
                            location: view(buffer)
                            for location, buffer in request.source_buffers.items()
                        },
                        target_buffers=dict(request.target_buffers)) for request in requests
            ]

        # Fresh views of the same storage, as accessors return them, pass.
        prepared.run(rebuilt(lambda buffer: buffer.view(buffer.shape)))
        for targets, target_map, full in checks:
            _assert_matches(targets, target_map, full)
        # A source copied to new storage on one process stops every process.
        moved = rebuilt(lambda buffer: buffer.clone() if rank == 0 else buffer)
        with pytest.raises(AffineTransferExecutionError, match='moved or changed'):
            prepared.run(moved)
        # So does a batch that is not the prepared one.
        with pytest.raises(AffineTransferExecutionError, match='moved or changed'):
            prepared.run(requests[:-1] if rank == 0 else requests)
        prepared.run(requests)

    def test_staging_is_rebuilt_over_the_buffers_that_were_checked(self):
        _join_transfer_group()
        rank = dist.get_rank()
        endpoints, requests, checks, _ = _mixed_batch(self.world_size, rank)
        prepared = prepare_transfers(requests, endpoints, torch.float32, StagingBudget(64))
        prepared.release_staging()
        live = [
            replace(request, source_buffers=dict(request.source_buffers), target_buffers=dict(request.target_buffers))
            for request in requests
        ]
        real_targets = [dict(request.target_buffers) for request in requests]
        # The caller reuses the dicts the handle was prepared with for other storage.
        for request in requests:
            for location, buffer in request.target_buffers.items():
                request.target_buffers[location] = torch.full_like(buffer, -3.0)
        prepared.run(live)
        for targets, (_, target_map, full) in zip(real_targets, checks):
            _assert_matches(targets, target_map, full)

    def test_processes_running_different_handles_are_refused(self):
        _join_transfer_group()
        rank = dist.get_rank()
        endpoints, requests, _, _ = _mixed_batch(self.world_size, rank)
        whole = prepare_transfers(requests, endpoints, torch.float32, StagingBudget(64))
        first = prepare_transfers(requests[:1], endpoints, torch.float32, StagingBudget(64))
        with pytest.raises(AffineTransferExecutionError, match='not running the same prepared transfer'):
            (whole if rank == 0 else first).run()
        # The refusal came before any data moved, so both handles still run.
        assert whole.run() == execute_transfers(requests, endpoints, torch.float32, StagingBudget(64))
        first.run()

    def test_handles_prepared_alike_are_told_apart(self):
        # Same keys, plans and endpoints, so the same schedule and digest; only the buffers differ.
        _join_transfer_group()
        rank = dist.get_rank()
        endpoints, one, checks, _ = _mixed_batch(self.world_size, rank)
        _, other, other_checks, _ = _mixed_batch(self.world_size, rank)
        _refill(other, 1000.0)
        first = prepare_transfers(one, endpoints, torch.float32, StagingBudget(64))
        second = prepare_transfers(other, endpoints, torch.float32, StagingBudget(64))
        with pytest.raises(AffineTransferExecutionError, match='not running the same prepared transfer'):
            (first if rank == 0 else second).run()
        for targets, _, _ in checks + other_checks:
            for buffer in targets.values():
                assert torch.equal(buffer, torch.full_like(buffer, -17.0))
        first.run()
        second.run()
        for targets, target_map, full in checks:
            _assert_matches(targets, target_map, full)
        for targets, target_map, full in other_checks:
            _assert_matches(targets, target_map, full + 1000.0)

    @pytest.mark.parametrize('failure', [AssertionError('no'), OSError('io')])
    def test_a_copier_that_fails_on_one_process_refuses_everywhere(self, failure):
        """A copier is caller code, and its errors are not the executor's to sort by kind.

        A refusal keyed on which kind the caller raises would let one kind escape a lone process
        while its peers wait, so every kind must reach the same collective refusal: this asserts
        that all ranks see the collective outcome, and that rank 0's error kind never leaks.
        """
        _join_transfer_group()
        rank = dist.get_rank()
        source, target = _row_to_column(self.world_size)
        full = _full(16, 16, torch.float32)
        endpoints = TransferEndpoints(source={loc: loc
                                              for loc in source.shard_shapes},
                                      target={loc: loc
                                              for loc in target.shard_shapes})
        plan = plan_transfer(target, source)
        requests = [
            TransferRequest(
                str(index), plan, {
                    location: source.extract(full, location).contiguous()
                    for location, process in endpoints.source.items() if process == rank
                }, _targets(target, endpoints, torch.float32)) for index in range(4)
        ]

        def copier(pairs):
            if rank == 0:
                raise failure
            return sequential_copies(list(pairs))

        with pytest.raises(AffineTransferExecutionError, match='rejected the transfer batch'):
            prepare_transfers(requests, endpoints, torch.float32, StagingBudget(1 << 20), copier=copier)
        for request in requests:
            for buffer in request.target_buffers.values():
                assert torch.isnan(buffer).all().item()

        fail_restage = False

        def restage_copier(pairs):
            if fail_restage and rank == 0:
                raise failure
            return sequential_copies(list(pairs))

        prepared = prepare_transfers(requests, endpoints, torch.float32, StagingBudget(64), copier=restage_copier)
        prepared.release_staging()
        fail_restage = True
        with pytest.raises(AffineTransferExecutionError, match='could not rebuild the released staging'):
            prepared.run()
        for request in requests:
            for buffer in request.target_buffers.values():
                assert torch.isnan(buffer).all().item()


def _window_batch(window, placement, dtype):
    """A row-to-column batch whose sources, targets, both or neither are carved from ``window``."""
    world_size, rank = dist.get_world_size(), dist.get_rank()
    source, target = _row_to_column(world_size)
    endpoints = TransferEndpoints(source={loc: loc
                                          for loc in source.shard_shapes},
                                  target={loc: loc
                                          for loc in target.shard_shapes})
    in_source = placement in ('source', 'both_pull', 'both_push')
    in_target = placement in ('target', 'both_pull', 'both_push')
    sources, targets = {}, {}
    for map_, bindings, buffers, windowed in ((source, endpoints.source, sources, in_source),
                                              (target, endpoints.target, targets, in_target)):
        for location, shape in map_.shard_shapes.items():
            if bindings[location] == rank:
                buffer = window.tensor(shape, dtype) if windowed else torch.empty(shape, dtype=dtype, device=_device())
                buffers[location] = buffer.fill_(UNWRITTEN)
    request = TransferRequest('weight', plan_transfer(target, source, PlanBudget()), sources, targets)
    windowed = (set(source.shard_shapes) if in_source else set(), set(target.shard_shapes) if in_target else set())
    return endpoints, request, source, target, windowed


class TestNodeGroup(DistributedTest):
    world_size = 4

    def _node_group(self):
        """This process's group, with processes 0 and 3 on one node and 1 and 2 on the other."""
        groups = {node: dist.new_group(list(node)) for node in ((0, 3), (1, 2))}
        node = (0, 3) if dist.get_rank() in (0, 3) else (1, 2)
        return NodeGroup(node, groups[node])

    @pytest.mark.parametrize('runs', [0, 2], ids=['one-shot', 'prepared'])
    def test_only_messages_inside_a_node_go_through_its_group(self, runs):
        _join_transfer_group()
        rank = dist.get_rank()
        endpoints, requests, checks, guards = _mixed_batch(self.world_size, rank)
        node_group = self._node_group()
        messages = []

        def recorded(op, tensor, peer, group=None, tag=0):
            messages.append((peer, group))
            return dist_p2p(op, tensor, peer, group, tag)

        dist_p2p = dist.P2POp
        with mock.patch.object(dist, 'P2POp', recorded):
            if runs:
                prepared = prepare_transfers(requests, endpoints, torch.float32, node_group=node_group)
                for _ in range(runs):
                    for targets, _, _ in checks:
                        for buffer in targets.values():
                            buffer.fill_(UNWRITTEN)
                    prepared.run()
            else:
                execute_transfers(requests, endpoints, torch.float32, node_group=node_group)

        for targets, target_map, full in checks:
            for location, buffer in targets.items():
                assert torch.equal(buffer, target_map.extract(full, location))
        for storage, size in guards:
            assert (storage[:5] == -17.0).all() and (storage[5 + size:] == -17.0).all()
        assert {peer for peer, _ in messages} == set(range(self.world_size)) - {rank}
        for peer, group in messages:
            assert group is (node_group.group if peer in node_group.processes else None)

    @pytest.mark.parametrize('wrong', [
        'missing on a peer', 'another set on a peer', 'wrong order on both', 'not a member', 'a larger group on both'
    ])
    def test_processes_that_disagree_about_the_groups_refuse_everywhere(self, wrong):
        _join_transfer_group()
        rank = dist.get_rank()
        endpoints, requests, checks, _ = _mixed_batch(self.world_size, rank)
        for targets, _, _ in checks:
            for buffer in targets.values():
                buffer.fill_(UNWRITTEN)
        everyone = dist.new_group([0, 1, 2, 3])
        node_group = self._node_group()
        passed = {
            'missing on a peer': {
                3: None
            },
            'another set on a peer': {
                3: NodeGroup((0, 1, 2, 3), everyone)
            },
            'wrong order on both': dict.fromkeys([0, 3], NodeGroup((3, 0), node_group.group)),
            'not a member': {
                3: NodeGroup((1, 2), node_group.group)
            },
            'a larger group on both': {
                0: NodeGroup((0, 1), everyone),
                1: NodeGroup((0, 1), everyone),
                2: None,
                3: None
            },
        }[wrong]
        node_group = passed.get(rank, node_group)
        with pytest.raises(AffineTransferExecutionError):
            execute_transfers(requests, endpoints, torch.float32, node_group=node_group)
        for targets, _, _ in checks:
            for buffer in targets.values():
                assert torch.isnan(buffer).all()

    def test_one_group_is_made_for_each_host_of_several_processes(self):
        _join_transfer_group()
        rank = dist.get_rank()
        for hosts, expected in (('abba', [(0, 3), (1, 2), (1, 2), (0, 3)]), ('abbc', [None, (1, 2), (1, 2),
                                                                                      None]), ('aaaa', [None] * 4)):
            with mock.patch('socket.gethostname', return_value=hosts[rank]):
                made = make_node_group()
            assert (None if made is None else made.processes) == expected[rank]
            if made is not None:
                total = torch.ones(1, device=_device())
                dist.all_reduce(total, group=made.group)
                assert total.item() == 2


class TestWindowConstruction(DistributedTest):
    world_size = 2

    def test_incompatible_put_modes_refuse_before_the_probe(self):
        _join_transfer_group()
        rank = dist.get_rank()
        for modes in ((False, True), (False, 'auto'), (True, 'auto')):
            with pytest.raises(AffineTransferExecutionError, match='puts'):
                TransferWindow(512, puts=modes[rank])

    def test_unrepresentable_window_refuses_on_both_ranks(self):
        _join_transfer_group()
        rank = dist.get_rank()
        for size, reserve in ((2**63, 0), (0, 2**63)):
            with pytest.raises(AffineTransferExecutionError, match='refused the window'):
                TransferWindow(size if rank else 0, puts=True, pack_bytes=reserve if rank else 0)
        # Distinguish overflow after alignment or combining ranks' maxima from a failed allocation.
        for size, reserve in ((2**63 - 1, 0), (2**63 - 512, 1)):
            with pytest.raises(AffineTransferExecutionError, match='int64'):
                TransferWindow(size if rank else 0, puts=True, pack_bytes=0 if rank else reserve)

    def test_empty_window_can_probe_without_exposing_the_scratch_byte(self):
        _join_transfer_group()
        rank = dist.get_rank()

        def allocate(numel, dtype, backend=None):
            return torch.empty(numel, dtype=dtype, device=_device())

        def handle_at(buffer, byte_offset, nbytes, group=None):
            return buffer.narrow(0, byte_offset, nbytes)

        with mock.patch('socket.gethostname', return_value=f'host{rank}'), mock.patch.multiple(
                dist,
                symm_mem_empty=allocate,
                symm_mem_rendezvous=mock.Mock(return_value=object()),
                symm_mem_handle_at=handle_at,
                symm_mem_put_signals=mock.Mock(return_value=None),
                symm_mem_wait_signal=mock.Mock(return_value=None),
                symm_mem_mapped_peers=mock.Mock(return_value=[rank])):
            window = TransferWindow(0, puts=True)
            assert window.nbytes == 0
            assert window.tensor((0, ), torch.uint8).numel() == 0
            with pytest.raises(AffineTransferExecutionError):
                window.tensor((1, ), torch.uint8)


class TestWindowTransfer(DistributedTest):
    # With four processes the copiers have several peers each, which exercises the staggered copy order.
    world_size = [2, 4]

    @pytest.mark.parametrize('copier', [sequential_copies, fused_copies])
    @pytest.mark.parametrize('placement', ['source', 'target', 'both_pull', 'both_push', 'neither'])
    def test_window_shards_are_copied_in_place_on_every_run(self, placement, copier):
        if get_accelerator().device_name() not in ('cuda', 'xpu'):
            pytest.skip('symmetric memory needs a CUDA or XPU device')
        _join_transfer_group()
        dtype = torch.bfloat16
        world_size, rank = dist.get_world_size(), dist.get_rank()
        # Shard sizes differ between processes, so each one asks for its own window size.
        window = TransferWindow((1 << 20) + rank * 4096, direction='push' if placement == 'both_push' else 'pull')
        endpoints, request, source, target, windowed = _window_batch(window, placement, dtype)
        budget = StagingBudget()
        prepared = prepare_transfers([request], endpoints, dtype, budget, copier=copier, window=window)
        schedule = schedule_transfers([request.plan],
                                      endpoints,
                                      budget,
                                      2,
                                      rank, [windowed],
                                      window_direction=window.direction)[rank]

        full = _full(16, 16, dtype)
        # Each run must see the sources as rewritten in place since prepare or the previous run, unchecked runs
        # included, the first one too; process 0 writes late, so a copier that does not wait reads stale shards.
        for run, values in enumerate((full, full.flip(0), full.flip(1))):
            if rank == 0 and run != 1:
                time.sleep(0.3)
            for location, buffer in request.source_buffers.items():
                buffer.copy_(source.extract(values, location))
            stats = prepared.run(check=run == 1)
            _assert_matches(request.target_buffers, target, values)
        for buffer in request.target_buffers.values():
            buffer.fill_(UNWRITTEN)
        assert execute_transfers([request], endpoints, dtype, budget, window=window) == stats
        _assert_matches(request.target_buffers, target, values)

        assert schedule.rounds == stats.rounds
        assert sum(r.elements for rounds in schedule.sends.values() for r in rounds) * 2 == stats.sent_bytes
        # The schedule names the copies this process makes through the window, as the run counts them.
        windowed_elements = sum(schedule.window_reads.values()) + sum(schedule.window_writes.values())
        assert windowed_elements * 2 == stats.mapped_bytes
        # Processes 0 and 1 hold the source rows; a target block is local only where its process holds them,
        # which is 1/world_size of the matrix in total.
        remote = full.numel() * (world_size - 1) // world_size * full.element_size()
        moved = torch.tensor([stats.mapped_bytes, stats.sent_bytes, stats.received_bytes], device=_device())
        dist.all_reduce(moved)
        if placement == 'neither':
            assert moved.tolist() == [0, remote, remote]
        else:
            assert moved.tolist() == [remote, 0, 0], 'window shards must bypass staged messages'

    def test_ranks_disagreeing_about_the_window_refuse_everywhere(self):
        if get_accelerator().device_name() not in ('cuda', 'xpu'):
            pytest.skip('symmetric memory needs a CUDA or XPU device')
        _join_transfer_group()
        dtype = torch.bfloat16
        # Each rank would make itself the copier, so both would write every target.
        window = TransferWindow(1 << 20, direction='pull' if dist.get_rank() == 0 else 'push')
        endpoints, request, _, _, _ = _window_batch(window, 'both_pull', dtype)
        with pytest.raises(AffineTransferExecutionError, match='disagree'):
            prepare_transfers([request], endpoints, dtype, window=window)
        for buffer in request.target_buffers.values():
            assert buffer.isnan().all(), 'a refused batch must not write'

    def test_an_invalid_window_option_on_one_rank_refuses_everywhere(self):
        _join_transfer_group()
        rank = dist.get_rank()
        with pytest.raises(AffineTransferExecutionError, match='refused the window') as refused:
            TransferWindow(1 << 20, direction='pull' if rank == 0 else 'diagonal')
        if rank == 0:
            assert refused.value.__cause__ is None
        else:
            assert "window direction must be 'pull' or 'push'" in str(refused.value.__cause__)

    @pytest.mark.parametrize('failure', [RuntimeError('map'), OSError('map')], ids=['whitelisted', 'unexpected'])
    def test_a_one_shot_refuses_whole_before_data_moves_when_a_map_fails_on_one_rank(self, failure):
        """A one-shot's map into a peer's window can fail on one process after the agreement.

        That must refuse every process before a message or write begins, as the prepare path does
        for the same failure; a map built lazily in the move would let the other ranks write, and an
        error kind not caught by name would escape one process while its peers wait.
        """
        if get_accelerator().device_name() not in ('cuda', 'xpu'):
            pytest.skip('symmetric memory needs a CUDA or XPU device')
        _join_transfer_group()
        rank = dist.get_rank()
        dtype = torch.bfloat16
        window = TransferWindow(1 << 20)
        endpoints, request, _, _, _ = _window_batch(window, 'both_pull', dtype)
        # Both sides lie in the window, so the move makes no messages at all: with maps built lazily in
        # the move, a one process failing alone would leave its peers at the final barrier while it
        # raised, and a map failure not in the refusal whitelist would escape it for the same reason.
        real_peer = TransferWindow.peer

        def peer(self, process, dtype):
            if rank == 0:
                raise failure
            return real_peer(self, process, dtype)

        with mock.patch.object(TransferWindow, 'peer', new=peer):
            with pytest.raises(AffineTransferExecutionError, match='rejected the transfer batch'):
                execute_transfers([request], endpoints, dtype, StagingBudget(), window=window)
        for buffer in request.target_buffers.values():
            assert buffer.isnan().all(), 'a refused batch must not write'

    def test_different_windows_on_different_ranks_are_refused(self):
        if get_accelerator().device_name() not in ('cuda', 'xpu'):
            pytest.skip('symmetric memory needs a CUDA or XPU device')
        _join_transfer_group()
        dtype, rank = torch.bfloat16, dist.get_rank()
        # Two windows of one size with shards at the same offsets: only their identity tells them apart.
        first, second = TransferWindow(1 << 20), TransferWindow(1 << 20)
        window = first if rank == 0 else second
        endpoints, request, _, _, _ = _window_batch(window, 'both_pull', dtype)
        with pytest.raises(AffineTransferExecutionError, match='disagree'):
            prepare_transfers([request], endpoints, dtype, window=window)
        for buffer in request.target_buffers.values():
            assert buffer.isnan().all(), 'a refused batch must not write'

    @pytest.mark.parametrize('failing_rank', [0, 1])
    def test_a_process_that_cannot_allocate_the_window_stops_every_process(self, failing_rank):
        if get_accelerator().device_name() not in ('cuda', 'xpu'):
            pytest.skip('symmetric memory needs a CUDA or XPU device')
        _join_transfer_group()
        rank = dist.get_rank()

        def out_of_memory(numel, dtype, backend=None):
            raise RuntimeError('out of memory for the window')

        with mock.patch.object(dist,
                               'symm_mem_empty',
                               new=out_of_memory if rank == failing_rank else dist.symm_mem_empty):
            with pytest.raises(AffineTransferExecutionError, match='could not allocate the window'):
                TransferWindow(1 << 20)

    def test_a_shard_is_window_memory_after_its_window_is_dropped(self):
        if get_accelerator().device_name() not in ('cuda', 'xpu'):
            pytest.skip('symmetric memory needs a CUDA or XPU device')
        _join_transfer_group()
        window = TransferWindow(1 << 20)
        shard = window.tensor((8, 8), torch.float32)
        del window
        request = TransferRequest('shard', None, {0: shard}, {})
        # Pins the guard that keeps a message from starting or ending in registered memory.
        assert _registered_locations([request]) == {(0, True, 0)}

    def test_a_negative_shard_dimension_is_refused(self):
        if get_accelerator().device_name() not in ('cuda', 'xpu'):
            pytest.skip('symmetric memory needs a CUDA or XPU device')
        _join_transfer_group()
        window = TransferWindow(1 << 20)
        with pytest.raises(AffineTransferExecutionError, match='negative'):
            window.tensor((-1, ), torch.uint8)

    def test_a_window_passed_on_some_processes_only_is_refused_everywhere(self):
        if get_accelerator().device_name() not in ('cuda', 'xpu'):
            pytest.skip('symmetric memory needs a CUDA or XPU device')
        _join_transfer_group()
        dtype, rank = torch.bfloat16, dist.get_rank()
        window = TransferWindow(1 << 20)
        endpoints, request, _, _, _ = _window_batch(window, 'both_pull', dtype)
        with pytest.raises(AffineTransferExecutionError, match='rejected the transfer batch') as refused:
            prepare_transfers([request], endpoints, dtype, window=window if rank == 0 else None)
        assert 'some processes only' in str(refused.value.__cause__ or refused.value)
        for buffer in request.target_buffers.values():
            assert buffer.isnan().all(), 'a refused batch must not write'

    def test_window_shards_ignore_a_tiny_staging_budget(self):
        if get_accelerator().device_name() not in ('cuda', 'xpu'):
            pytest.skip('symmetric memory needs a CUDA or XPU device')
        _join_transfer_group()
        dtype = torch.bfloat16
        window = TransferWindow(1 << 20)
        endpoints, request, source, target, windowed = _window_batch(window, 'both_pull', dtype)
        for location, buffer in request.source_buffers.items():
            buffer.copy_(source.extract(_full(16, 16, dtype), location))
        # One element per message would split every shard into single-element copies if the window shards were tiled.
        budget = StagingBudget(2)
        stats = prepare_transfers([request], endpoints, dtype, budget, window=window).run()
        _assert_matches(request.target_buffers, target, _full(16, 16, dtype))
        schedule = schedule_transfers([request.plan], endpoints, budget, 2, dist.get_rank(), [windowed])
        assert stats.rounds == 0 and stats.sent_bytes == 0
        assert not schedule[dist.get_rank()].sends

    def test_window_memory_is_never_a_message_buffer(self):
        if get_accelerator().device_name() not in ('cuda', 'xpu'):
            pytest.skip('symmetric memory needs a CUDA or XPU device')
        _join_transfer_group()
        dtype, rank, world_size = torch.float32, dist.get_rank(), dist.get_world_size()
        rows, cols = 4 * world_size, 8
        band = rows // world_size
        split = contiguous_split_map((rows, cols), [band] * world_size, 0)
        # Each band goes whole to the next process, so both sides could be sent and received in place. The
        # source sits in a window that is not passed, so the band is a message, and the peer receives it
        # into plain memory, which *CCL must not pair with registered memory: the source side is staged.
        endpoints = TransferEndpoints(source={location: location
                                              for location in range(world_size)},
                                      target={location: (location + 1) % world_size
                                              for location in range(world_size)})
        window = TransferWindow(1 << 20)
        shard = window.tensor((band, cols), dtype)
        shard.copy_(_full(rows, cols, dtype)[rank * band:(rank + 1) * band])
        target = torch.full((band, cols), UNWRITTEN, dtype=dtype, device=_device())
        held = (rank - 1) % world_size
        request = TransferRequest('weight', plan_transfer(split, split), {rank: shard}, {held: target})
        prepared = prepare_transfers([request], endpoints, dtype)
        assert prepared.run().mapped_bytes == 0
        assert torch.equal(target, _full(rows, cols, dtype)[held * band:(held + 1) * band])
        assert not any(any(direct) for direct in prepared._lane.send_direct.values()), 'window memory was sent'
        assert all(all(direct) for direct in prepared._lane.recv_direct.values()), 'plain memory was staged'

    @pytest.mark.parametrize('direction', ['pull', 'push'])
    @pytest.mark.parametrize('prepared', [False, True])
    def test_a_window_region_written_here_while_a_peer_reads_it_is_refused(self, direction, prepared):
        if get_accelerator().device_name() not in ('cuda', 'xpu'):
            pytest.skip('symmetric memory needs a CUDA or XPU device')
        _join_transfer_group()
        dtype, rank = torch.float32, dist.get_rank()
        world_size = dist.get_world_size()
        rows, cols = 4 * world_size, 8
        band = rows // world_size
        split = contiguous_split_map((rows, cols), [band] * world_size, 0)
        # Each process sends its band to the next and receives the previous one's, into the same memory:
        # every operation crosses processes, so every copy goes through the window and none is in a round.
        endpoints = TransferEndpoints(source={location: location
                                              for location in range(world_size)},
                                      target={location: (location + 1) % world_size
                                              for location in range(world_size)})
        window = TransferWindow(1 << 20, direction=direction)
        shard = window.tensor((band, cols), dtype)
        shard.copy_(_full(rows, cols, dtype)[rank * band:(rank + 1) * band])
        before = shard.clone()
        held = (rank - 1) % world_size
        request = TransferRequest('weight', plan_transfer(split, split), {rank: shard}, {held: shard})
        call = prepare_transfers if prepared else execute_transfers
        with pytest.raises(AffineTransferExecutionError, match='rejected the transfer batch') as refused:
            call([request], endpoints, dtype, window=window)
        assert 'a source and a target overlap' in str(refused.value.__cause__)
        assert torch.equal(shard, before), 'a refused batch must not write'


def _cross_host_window(puts, pack_bytes=0, group=None, member=True):
    # Skip only missing torch APIs. A backend that exposes the API but fails the probe is a test failure.
    window = None
    missing = None
    if member:
        try:
            window = TransferWindow(1 << 20, group=group, puts=puts, pack_bytes=pack_bytes)
        except AffineTransferExecutionError as error:
            cause = error.__cause__
            missing = getattr(cause, 'name', None)
            if not isinstance(cause, AttributeError) or missing not in ('get_backend', 'set_backend', 'put_signal',
                                                                        'wait_signal'):
                raise
    if group is not None:
        # DistributedTest requires the same skip on nonmembers of the subgroup.
        reasons = [None] * dist.get_world_size()
        dist.all_gather_object(reasons, missing)
        missing = next((reason for reason in reasons if reason), None)
    if missing:
        pytest.skip(f'torch symmetric memory lacks {missing}')
    return window


class TestWindowAcrossHosts(DistributedTest):
    world_size = 4

    @pytest.mark.parametrize('puts', [True, False, 'auto', 'pack'])
    def test_puts_and_staged_rounds_cross_hosts(self, puts):
        _skip_without_cross_host_windows()
        _join_transfer_group()
        dtype = torch.bfloat16
        rank = dist.get_rank()
        # Two processes per host; *CCL reaches a peer on the same machine just as it reaches one elsewhere.
        # *CCL maps every window on one machine, so map only the fake host's.
        with mock.patch('deepspeed.checkpoint.affine_transfer_executor.socket.gethostname',
                        return_value=f'host{rank // 2}'), \
                mock.patch('deepspeed.comm.symm_mem_mapped_peers', return_value=[rank // 2 * 2, rank // 2 * 2 + 1]):
            window = _cross_host_window(True, 4096) if puts == 'pack' else _cross_host_window(puts)
        assert window.hosts == (0, 0, 2, 2)
        assert dist.symm_mem_mapped_peers(window._handle) == [0, 1, 2, 3]
        # Row to column: same-host chunks are pulled, while chunks between hosts are strided and staged.
        endpoints, strided, source, target, _ = _window_batch(window, 'both_pull', dtype)
        # Rows to rows on the other host: packed on both sides, so put if the window allows. A small budget
        # cuts them into chunks adjacent on both sides, which land only if they are put whole or each counted.
        rows = contiguous_split_map((16, 16), [4] * 4, 0)
        shifted = TransferEndpoints({location: location
                                     for location in range(4)},
                                    {location: (location + 2) % 4
                                     for location in range(4)})
        row_sources = {rank: window.tensor((4, 16), dtype)}
        row_targets = {(rank + 2) % 4: window.tensor((4, 16), dtype).fill_(UNWRITTEN)}
        packed = TransferRequest('rows', plan_transfer(rows, rows, PlanBudget()), row_sources, row_targets)
        # Every request in a batch shares its endpoints, so the two run as separate batches over one window.
        budget = StagingBudget(16)
        # Small enough that 'auto' puts the rows, as the row batch carries one parameter to one peer.
        with mock.patch.object(TransferWindow, 'AUTO_PUT_BYTES', 4 * 16 * 2):
            prepared = [
                prepare_transfers([strided], endpoints, dtype, budget, window=window),
                prepare_transfers([packed], shifted, dtype, budget, window=window)
            ]

        full = _full(16, 16, dtype)
        for run, values in enumerate((full, full.flip(0), full.flip(1))):
            for location, buffer in strided.source_buffers.items():
                buffer.copy_(source.extract(values, location))
            row_sources[rank].copy_(rows.extract(values, rank))
            stats = [handle.run(check=run == 0) for handle in prepared]
            _assert_matches(strided.target_buffers, target, values)
            _assert_matches(row_targets, rows, values)
        for buffer in list(strided.target_buffers.values()) + list(row_targets.values()):
            buffer.fill_(UNWRITTEN)
        with mock.patch.object(TransferWindow, 'AUTO_PUT_BYTES', 4 * 16 * 2):
            assert execute_transfers([packed], shifted, dtype, budget, window=window) == stats[1]
            assert execute_transfers([strided], endpoints, dtype, budget, window=window) == stats[0]
            # The schedule names what this process puts and copies through the window, as the run counts it.
            for request, bound, ran in ((strided, endpoints, stats[0]), (packed, shifted, stats[1])):
                schedule = schedule_transfers([request.plan],
                                              bound,
                                              budget,
                                              2,
                                              rank, [(set(bound.source), set(bound.target))],
                                              window_direction=window.direction,
                                              window_hosts=window.hosts,
                                              window_puts=window.puts,
                                              window_pack_bytes=window.pack_bytes)[rank]
                through_window = (schedule.window_reads, schedule.window_writes, schedule.window_puts)
                assert sum(sum(peers.values()) for peers in through_window) * 2 == ran.mapped_bytes
        _assert_matches(row_targets, rows, values)
        _assert_matches(strided.target_buffers, target, values)
        packs = puts == 'pack'
        if packs:
            # A handle prepared with the reserve refuses once it is gone, and a reserve without puts is refused.
            window.pack_bytes, reserve = 0, window.pack_bytes
            with pytest.raises(AffineTransferExecutionError, match='moved or changed'):
                prepared[0].run()
            window.puts, window.pack_bytes = False, reserve
            with pytest.raises(AffineTransferExecutionError):
                execute_transfers([strided], endpoints, dtype, budget, window=window)
            window.puts = True
        puts = bool(window.puts)

        element_size = full.element_size()
        moved = torch.tensor([stats[0].sent_bytes, stats[1].sent_bytes, stats[1].mapped_bytes], device=_device())
        dist.all_reduce(moved)
        # The sources are the rows on host 0, and host 1 holds half of the columns.
        rows_bytes = full.numel() * element_size
        assert moved.tolist() == [
            0 if packs else rows_bytes // 2, 0 if puts else rows_bytes, rows_bytes if puts else 0
        ]

    @pytest.mark.parametrize('pack', [False, True])
    @pytest.mark.parametrize('prepared', [False, True])
    def test_a_region_put_or_packed_here_while_it_is_read_is_refused(self, pack, prepared):
        _skip_without_cross_host_windows()
        _join_transfer_group()
        dtype, rank = torch.bfloat16, dist.get_rank()
        with mock.patch('deepspeed.checkpoint.affine_transfer_executor.socket.gethostname',
                        return_value=f'host{rank // 2}'), \
                mock.patch('deepspeed.comm.symm_mem_mapped_peers', return_value=[rank // 2 * 2, rank // 2 * 2 + 1]):
            window = _cross_host_window(True, 4096 if pack else 0)
        # Every operation crosses hosts, so none is in a round, and each process receives into the memory it
        # sends from. Rows to rows are packed on both sides and put; column bands to narrower ones are strided
        # on the source side and packed into the reserve.
        if pack:
            source_map = contiguous_split_map((4, 16), [4] * 4, 1)
            target_map = contiguous_split_map((4, 16), [2] * 8, 1)
            endpoints = TransferEndpoints({location: location
                                           for location in range(4)},
                                          {location: (location // 2 + 2) % 4
                                           for location in range(8)})
            shard = window.tensor((4, 4), dtype)
            shard.copy_(source_map.extract(_full(4, 16, dtype), rank))
            held = [location for location in range(8) if endpoints.target[location] == rank]
            targets = {
                location: shard.view(-1)[8 * index:8 * (index + 1)].view(4, 2)
                for index, location in enumerate(held)
            }
        else:
            source_map = target_map = contiguous_split_map((16, 16), [4] * 4, 0)
            endpoints = TransferEndpoints({location: location
                                           for location in range(4)},
                                          {location: (location + 2) % 4
                                           for location in range(4)})
            shard = window.tensor((4, 16), dtype)
            shard.copy_(source_map.extract(_full(16, 16, dtype), rank))
            targets = {(rank + 2) % 4: shard}
        before = shard.clone()
        request = TransferRequest('weight', plan_transfer(target_map, source_map, PlanBudget()), {rank: shard},
                                  targets)
        call = prepare_transfers if prepared else execute_transfers
        with pytest.raises(AffineTransferExecutionError, match='rejected the transfer batch') as refused:
            call([request], endpoints, dtype, StagingBudget(16), window=window)
        assert 'a source and a target overlap' in str(refused.value.__cause__)
        assert torch.equal(shard, before), 'a refused batch must not write'

    def test_hosts_that_map_each_other_copy_in_place(self):
        _skip_without_cross_host_windows()
        _join_transfer_group()
        dtype = torch.bfloat16
        rank = dist.get_rank()
        # Four hostnames on one machine, as hosts sharing a device-link domain: *CCL maps every window, so
        # nothing is put or staged.
        with mock.patch('deepspeed.checkpoint.affine_transfer_executor.socket.gethostname',
                        return_value=f'host{rank}'):
            window = _cross_host_window(True)
        assert window.hosts == (0, 0, 0, 0)
        rows = contiguous_split_map((16, 16), [4] * 4, 0)
        shifted = TransferEndpoints({location: location
                                     for location in range(4)},
                                    {location: (location + 2) % 4
                                     for location in range(4)})
        plan = plan_transfer(rows, rows, PlanBudget())
        logical = torch.arange(256, dtype=torch.float32).view(16, 16).to(dtype).to(get_accelerator().device_name())
        source = {rank: window.tensor((4, 16), dtype)}
        source[rank].copy_(rows.extract(logical, rank))
        target = {(rank + 2) % 4: window.tensor((4, 16), dtype)}
        stats = execute_transfers([TransferRequest('rows', plan, source, target)],
                                  shifted,
                                  dtype,
                                  StagingBudget(16),
                                  window=window)
        assert stats.sent_bytes == 0 and stats.mapped_bytes == 4 * 16 * 2
        for location, tensor in target.items():
            assert torch.equal(tensor, rows.extract(logical, location))

    def test_cross_host_window_without_put_signal_falls_back_for_auto_and_staged(self):
        _skip_without_cross_host_windows()
        _join_transfer_group()
        dtype, rank = torch.bfloat16, dist.get_rank()

        # A torch whose puts are absent or broken: the construction probe exercises put_signal itself,
        # so puts=True refuses everywhere with the probe error chained, 'auto' degrades collectively
        # with the reason recorded on the window, and staged windows never probe.
        def no_puts(*args, **kwargs):
            raise RuntimeError('this torch has no working symmetric-memory puts')

        with mock.patch('deepspeed.checkpoint.affine_transfer_executor.socket.gethostname',
                        return_value=f'host{rank // 2}'), mock.patch(
                            'deepspeed.comm.symm_mem_mapped_peers',
                            return_value=[rank // 2 * 2,
                                          rank // 2 * 2 + 1]), mock.patch('deepspeed.comm.symm_mem_put_signals',
                                                                          side_effect=no_puts):
            with pytest.raises(AffineTransferExecutionError,
                               match='symmetric-memory puts do not work with this torch') as refused:
                TransferWindow(1 << 20, puts=True)
            assert 'no working symmetric-memory puts' in str(refused.value.__cause__)

            staged_window = TransferWindow(1 << 20, puts=False)
            auto_window = TransferWindow(1 << 20, puts='auto')
        assert staged_window.puts is False
        assert auto_window.puts is False
        assert 'no working symmetric-memory puts' in auto_window.puts_degraded_reason
        rows = contiguous_split_map((16, 16), [4] * 4, 0)
        shifted = TransferEndpoints({location: location
                                     for location in range(4)},
                                    {location: (location + 2) % 4
                                     for location in range(4)})
        plan = plan_transfer(rows, rows, PlanBudget())
        full = _full(16, 16, dtype)
        source = {rank: auto_window.tensor((4, 16), dtype)}
        source[rank].copy_(rows.extract(full, rank))
        target = {(rank + 2) % 4: auto_window.tensor((4, 16), dtype).fill_(UNWRITTEN)}
        with mock.patch.object(TransferWindow, 'AUTO_PUT_BYTES', 4 * 16 * 2):
            stats = execute_transfers([TransferRequest('rows', plan, source, target)],
                                      shifted,
                                      dtype,
                                      StagingBudget(16),
                                      window=auto_window)
        assert stats.sent_bytes > 0 and stats.mapped_bytes == 0
        for location, tensor in target.items():
            assert torch.equal(tensor, rows.extract(full, location))

    def test_a_window_no_process_maps_refuses_everywhere(self):
        # A backend that exposes no peer addresses (or a rendezvous that registered nothing) populates no
        # buffer_ptrs, so symm_mem_mapped_peers returns an empty reach on every rank. The hosts gather must
        # refuse with a clear error instead of indexing an empty reach, and every rank derives the refusal
        # from the same gathered lists, so they stop together.
        _skip_without_cross_host_windows()
        _join_transfer_group()
        rank = dist.get_rank()
        with mock.patch('deepspeed.checkpoint.affine_transfer_executor.socket.gethostname',
                        return_value=f'host{rank // 2}'), mock.patch('deepspeed.comm.symm_mem_mapped_peers',
                                                                     return_value=[]):
            with pytest.raises(AffineTransferExecutionError, match='symmetric memory is not functional'):
                TransferWindow(1 << 20)

    def test_a_backend_without_symmetric_memory_refuses_everywhere(self):
        _skip_without_cross_host_windows()
        _join_transfer_group()
        rank = dist.get_rank()
        # A communication backend torch has no symmetric memory for: every process fails to allocate, and
        # all of them refuse instead of one raising alone.
        with mock.patch('deepspeed.checkpoint.affine_transfer_executor.socket.gethostname',
                        return_value=f'host{rank // 2}'), \
                mock.patch.object(type(get_accelerator()), 'communication_backend_name', return_value='ccl'):
            with pytest.raises(AffineTransferExecutionError, match='could not allocate the window') as refused:
                TransferWindow(1 << 20)
        assert refused.value.__cause__ is not None

    def test_a_window_over_a_subgroup_puts_between_its_members(self):
        _skip_without_cross_host_windows()
        _join_transfer_group()
        dtype, rank = torch.bfloat16, dist.get_rank()
        members = [1, 2, 3]
        subgroup = dist.new_group(members)
        # Group ranks differ from global ranks here: global 1 is alone on host0, globals 2 and 3 share host1.
        member = members.index(rank) if rank in members else None
        with mock.patch('deepspeed.checkpoint.affine_transfer_executor.socket.gethostname',
                        return_value=f'host{rank // 2}'), \
                mock.patch('deepspeed.comm.symm_mem_mapped_peers', return_value=[0] if member == 0 else [1, 2]):
            window = _cross_host_window(True, group=subgroup, member=member is not None)
        if member is None:
            return
        assert window.puts is True and window.puts_degraded_reason is None
        assert window.hosts == (0, 1, 1)
        # Each member sends its rows to the next: 0 -> 1 and 2 -> 0 are put between hosts, 1 -> 2 is copied.
        rows = contiguous_split_map((12, 16), [4] * 3, 0)
        shifted = TransferEndpoints({location: location
                                     for location in range(3)},
                                    {location: (location + 1) % 3
                                     for location in range(3)})
        full = _full(12, 16, dtype)
        source = {member: window.tensor((4, 16), dtype)}
        source[member].copy_(rows.extract(full, member))
        target = {(member - 1) % 3: window.tensor((4, 16), dtype).fill_(UNWRITTEN)}
        stats = execute_transfers([TransferRequest('rows', plan_transfer(rows, rows, PlanBudget()), source, target)],
                                  shifted,
                                  dtype,
                                  StagingBudget(16),
                                  group=subgroup,
                                  window=window)
        assert stats.sent_bytes == 0
        _assert_matches(target, rows, full)


class TestB2DisjointEndpoints(DistributedTest):
    """Every process is either a reader or a writer, never both.

    A transfer that only appears to work by falling back to local copies fails here. Two ranks fit the
    two-device pull-request runners; four fit the CPU multi-rank nightly and give each writer two readers.
    """

    @pytest.mark.parametrize('world_size', [2, 4])
    def test_source_and_target_ranks_do_not_overlap(self, world_size):
        _join_transfer_group()
        source, target = _row_to_column(2)
        dtype = torch.float32
        full = _full(16, 16, dtype)
        half = world_size // 2
        # Readers are the lower half of the ranks and writers the upper half.
        endpoints = TransferEndpoints(source={location: location % half
                                              for location in source.shard_shapes},
                                      target={location: half + location % half
                                              for location in target.shard_shapes})
        source_buffers = {
            location: source.extract(full, location).contiguous()
            for location, process in endpoints.source.items() if process == dist.get_rank()
        }
        target_buffers = _targets(target, endpoints, dtype)

        stats = execute_transfer(plan_transfer(target, source, PlanBudget()), source_buffers, target_buffers,
                                 endpoints, dtype)

        # With no process holding both ends, each element crosses the transport exactly once.
        assert stats.local_copy_bytes == 0
        assert stats.sent_bytes == sum(buffer.numel() for buffer in source_buffers.values()) * 4
        assert stats.received_bytes == sum(buffer.numel() for buffer in target_buffers.values()) * 4
        _assert_matches(target_buffers, target, full)


class TestB2RelayBandInPlace(DistributedTest):
    """Stage two of a relay: each rank holds one band of the weight inside its own full copy.

    The band is a view of the rank's destination, so the band onto itself is the same memory and is
    skipped, while the bands from the peers land around it.
    """

    @pytest.mark.parametrize('world_size', [2, 4])
    @pytest.mark.parametrize('swapped', [False, True])
    @pytest.mark.parametrize('prepared', [False, True])
    def test_every_rank_completes_its_copy_around_its_own_band(self, world_size, swapped, prepared):
        _join_transfer_group()
        rank, dtype = dist.get_rank(), torch.float32
        rows, cols = 4 * world_size, 6
        full = _full(rows, cols, dtype)
        band = rows // world_size
        source = contiguous_split_map((rows, cols), [band] * world_size, 0)
        target = replicated_map((rows, cols), world_size)
        endpoints = TransferEndpoints(source={location: location
                                              for location in range(world_size)},
                                      target={location: location
                                              for location in range(world_size)})
        mine = torch.full((rows, cols), UNWRITTEN, dtype=dtype, device=_device())
        mine[rank * band:(rank + 1) * band] = full[rank * band:(rank + 1) * band]
        # Swapped: the view is of a peer's rows, which that peer's band then writes.
        held = (rank + 1) % world_size if swapped else rank
        view = mine[held * band:(held + 1) * band]
        before = mine.clone()

        def call():
            plan, budget = plan_transfer(target, source), StagingBudget(band * cols * 4)
            if not prepared:
                return execute_transfer(plan, {rank: view}, {rank: mine}, endpoints, dtype, budget)
            # The band is kept in place by the decision made at prepare, for every run.
            handle = prepare_transfers([TransferRequest('weight', plan, {rank: view}, {rank: mine})], endpoints, dtype,
                                       budget)
            handle.run()
            assert torch.equal(mine, full)
            mine.copy_(before)
            return handle.run()

        if swapped:
            with pytest.raises(AffineTransferExecutionError, match='rejected the transfer batch') as refused:
                call()
            assert 'a source and a target overlap' in str(refused.value.__cause__)
            assert torch.equal(mine.isnan(), before.isnan()) and torch.equal(mine.nan_to_num(), before.nan_to_num())
            return
        stats = call()
        assert torch.equal(mine, full)
        assert stats.local_copy_bytes == 0
        assert stats.sent_bytes == stats.received_bytes == (world_size - 1) * band * cols * 4

    def test_a_prepared_band_rebuilt_at_run_is_checked(self):
        # Whether the band onto itself is copied was decided at prepare. A band that is no longer that view
        # of the destination, or newly is one, is refused on every process before any data moves.
        _join_transfer_group()
        rank, world_size, dtype = dist.get_rank(), dist.get_world_size(), torch.float32
        rows, cols = 4 * world_size, 6
        full = _full(rows, cols, dtype)
        band = rows // world_size
        own = slice(rank * band, (rank + 1) * band)
        plan = plan_transfer(replicated_map((rows, cols), world_size),
                             contiguous_split_map((rows, cols), [band] * world_size, 0))
        bindings = {location: location for location in range(world_size)}
        endpoints, budget = TransferEndpoints(bindings, dict(bindings)), StagingBudget(band * cols * 4)
        mine = torch.full((rows, cols), UNWRITTEN, dtype=dtype, device=_device())
        mine[own] = full[own]
        start = mine.clone()
        kept = [TransferRequest('weight', plan, {rank: mine[own]}, {rank: mine})]
        apart = [TransferRequest('weight', plan, {rank: full[own].clone()}, {rank: mine})]
        in_place = prepare_transfers(kept, endpoints, dtype, budget)
        copied = prepare_transfers(apart, endpoints, dtype, budget)
        assert in_place.run([replace(kept[0], source_buffers={rank: mine[own]})]).local_copy_bytes == 0
        assert torch.equal(mine, full)
        assert copied.run(apart).local_copy_bytes == band * cols * 4
        assert torch.equal(mine, full)

        mine.copy_(start)
        last = rank == world_size - 1
        rebuilt = [
            # The band copied to new storage on one process: the copy it skips would now be needed.
            (in_place, [replace(kept[0], source_buffers={rank: mine[own].clone()})] if last else kept),
            # The band as a negative view on one process.
            (in_place, [replace(kept[0], source_buffers={rank: torch._neg_view(mine[own])})] if last else kept),
            # A band prepared on its own storage, now a view of the destination on one process.
            (copied, kept if last else apart),
        ]
        for handle, requests in rebuilt:
            with pytest.raises(AffineTransferExecutionError, match='moved or changed'):
                handle.run(requests)
        assert torch.equal(mine.isnan(), start.isnan()) and torch.equal(mine.nan_to_num(), start.nan_to_num())


class TestB2LazyViewsRefused(DistributedTest):
    """A conjugate or negative view is refused before data moves, wherever its copy would run.

    Such a view of a destination is not the destination itself, so it cannot stand for a relay band,
    and point-to-point transport does not carry the lazy bit.
    """
    world_size = 2

    @staticmethod
    def _values(kind):
        if kind == 'conj':
            return torch.complex(torch.arange(6.), torch.arange(1., 7.)).to(_device())
        return torch.arange(1., 7., device=_device())

    @staticmethod
    def _lazy(buffer, kind):
        return buffer.conj() if kind == 'conj' else torch._neg_view(buffer)

    @staticmethod
    def _transfer(prepared, plan, sources, targets, endpoints, dtype):
        if prepared:
            # Refused when the handle is prepared, before it can run.
            return prepare_transfers([TransferRequest('weight', plan, sources, targets)], endpoints, dtype)
        return execute_transfer(plan, sources, targets, endpoints, dtype)

    @pytest.mark.parametrize('kind', ['conj', 'neg'])
    @pytest.mark.parametrize('prepared', [False, True])
    def test_a_lazy_view_of_the_destination_is_refused(self, kind, prepared):
        _join_transfer_group()
        rank, world = dist.get_rank(), dist.get_world_size()
        map_ = replicated_map((6, ), world)
        own = {location: location for location in range(world)}
        endpoints = TransferEndpoints(own, dict(own))
        base = self._values(kind)
        before = base.clone()
        with pytest.raises(AffineTransferExecutionError, match='rejected the transfer batch') as refused:
            self._transfer(prepared, plan_transfer(map_, map_), {rank: self._lazy(base, kind)}, {rank: base},
                           endpoints, base.dtype)
        assert 'conjugate or negative view' in str(refused.value.__cause__)
        assert torch.equal(base, before)

    @pytest.mark.parametrize('kind', ['conj', 'neg'])
    @pytest.mark.parametrize('side', ['source', 'target'])
    @pytest.mark.parametrize('prepared', [False, True])
    def test_a_lazy_view_crossing_processes_is_refused_on_both(self, kind, side, prepared):
        _join_transfer_group()
        rank = dist.get_rank()
        map_ = replicated_map((6, ), 1)
        endpoints = TransferEndpoints({0: 0}, {0: 1})
        values = self._values(kind)
        store = torch.zeros_like(values)
        if rank == 0:
            sources, targets = {0: self._lazy(values, kind) if side == 'source' else values}, {}
        else:
            sources, targets = {}, {0: self._lazy(store, kind) if side == 'target' else store}
        with pytest.raises(AffineTransferExecutionError, match='rejected the transfer batch') as refused:
            self._transfer(prepared, plan_transfer(map_, map_), sources, targets, endpoints, values.dtype)
        if rank == (0 if side == 'source' else 1):
            assert 'conjugate or negative view' in str(refused.value.__cause__)
        assert not store.any()


class TestB2TwoLayoutsOnOneProcess(DistributedTest):
    """A process that holds a parameter in two layouts serves each of its buffers under its own location."""
    world_size = 2

    def test_a_union_source_reads_both_buffers_of_one_process(self):
        _join_transfer_group()
        rows, cols = 8, 6
        numel = rows * cols
        zero = nest_affine_maps(replicated_map((rows, cols), 1),
                                {0: zero_storage_affine_map(numel, [100, 101], numel // 2)})
        # Process 0 also keeps row shard 0 of a tensor-parallel copy that is still current.
        layout = contiguous_split_map((rows, cols), [4, 4], 0)
        shard = ParamAffineMap((rows, cols), {0: layout.shard_shapes[0]}, {0: layout.pieces_by_rank[0]})
        source = union_affine_maps([zero, shard])
        target = contiguous_split_map((rows, cols), [3, 3], 1)
        endpoints = TransferEndpoints(source={0: 0, 100: 0, 101: 1}, target={0: 1, 1: 0})
        dtype = torch.float32
        full = _full(rows, cols, dtype)
        source_buffers = {
            location: source.extract(full, location).contiguous()
            for location, process in endpoints.source.items() if process == dist.get_rank()
        }
        target_buffers = _targets(target, endpoints, dtype)

        plan = plan_transfer(target, source, PlanBudget())
        # The lowest holder is read by default, so the row shard serves the rows it holds.
        assert 0 in {segment.source_rank for segment in plan.segments}
        execute_transfer(plan, source_buffers, target_buffers, endpoints, dtype)

        _assert_matches(target_buffers, target, full)


class TestB2TransferCPU:

    def test_packed_regions_are_exactly_the_contiguous_views(self):
        generator = torch.Generator().manual_seed(0)
        storage = torch.empty(4096)
        for _ in range(2000):
            ndim = int(torch.randint(1, 5, (1, ), generator=generator))
            shape = tuple(int(size) for size in torch.randint(1, 4, (ndim, ), generator=generator))
            row_major = [math.prod(shape[axis + 1:]) for axis in range(ndim)]
            # Mostly row-major strides, perturbed on some axes, so both answers occur, including on extent-1 axes.
            strides = tuple(stride if bool(
                torch.rand((), generator=generator) < 0.7) else int(torch.randint(1, 9, (1, ), generator=generator))
                            for stride in row_major)
            view = torch.as_strided(storage, shape, strides, storage_offset=3)
            assert _is_packed(shape, strides) == view.is_contiguous(), (shape, strides)
        for shape, strides in (((0, ), (2, )), ((2, 0, 3), (1, 7, 5))):
            view = torch.as_strided(storage, shape, strides)
            assert _is_packed(shape, strides) == view.is_contiguous(), (shape, strides)

    def test_schedule_of_a_single_process_is_all_local_copies(self):
        source = contiguous_split_map((6, 4), [3, 3], 0)
        target = contiguous_split_map((6, 4), [2, 2], 1)
        plan = plan_transfer(target, source)
        endpoints = TransferEndpoints({0: 0, 1: 0}, {0: 0, 1: 0})
        schedules = schedule_transfers([plan, plan], endpoints, StagingBudget(8), 4)
        assert list(schedules) == [0]
        only = schedules[0]
        assert (only.sends, only.receives, only.rounds) == ({}, {}, 0)
        assert only.local_copy_elements == 2 * 24
        with pytest.raises(AffineTransferExecutionError, match='endpoint binding'):
            schedule_transfers([plan], TransferEndpoints({0: 0}, {0: 0, 1: 0}), StagingBudget(8), 4)
        with pytest.raises(AffineTransferExecutionError, match='element_size'):
            schedule_transfers([plan], endpoints, StagingBudget(8), 0)
        # A budget or process the executor would refuse is refused here too, even for an empty batch.
        for budget in (StagingBudget(0), StagingBudget(3), StagingBudget(8.0)):
            with pytest.raises(AffineTransferExecutionError, match='staging budget'):
                schedule_transfers([], endpoints, budget, 4)
        with pytest.raises(AffineTransferExecutionError, match='not named'):
            schedule_transfers([plan], endpoints, StagingBudget(8), 4, process=1)

    def test_schedule_leaves_window_copies_out_of_the_rounds(self):
        source = contiguous_split_map((6, 4), [3, 3], 0)
        target = contiguous_split_map((6, 4), [2, 2], 1)
        plan = plan_transfer(target, source)
        endpoints = TransferEndpoints({0: 0, 1: 1}, {0: 0, 1: 1})
        staged = schedule_transfers([plan, plan], endpoints, StagingBudget(8), 4)
        assert staged[0].sends and staged[0].receives
        # Only the first parameter's sources lie in a window, so only its cross-process chunks leave the rounds.
        locations = [({0, 1}, set()), (set(), set())]
        windowed = schedule_transfers([plan, plan], endpoints, StagingBudget(8), 4, window_locations=locations)
        single = schedule_transfers([plan], endpoints, StagingBudget(8), 4)
        for process in (0, 1):
            assert windowed[process].sends == single[process].sends
            assert windowed[process].receives == single[process].receives
            assert windowed[process].local_copy_elements == staged[process].local_copy_elements
        with pytest.raises(AffineTransferExecutionError, match='window_locations'):
            schedule_transfers([plan, plan], endpoints, StagingBudget(8), 4, window_locations=locations[:1])

    def test_schedule_keeps_only_strided_operations_between_hosts_in_the_rounds(self):
        rows = plan_transfer(contiguous_split_map((6, 4), [2, 4], 0), contiguous_split_map((6, 4), [3, 3], 0))
        columns = plan_transfer(contiguous_split_map((6, 4), [2, 2], 1), contiguous_split_map((6, 4), [3, 3], 0))
        endpoints = TransferEndpoints({0: 0, 1: 1}, {0: 0, 1: 1})
        everywhere = [({0, 1}, {0, 1})] * 2
        # Whole regions per chunk: a budget of one row would make every column chunk packed too.
        budget = StagingBudget(1024)
        # One host maps every window, so nothing is staged.
        one_host = schedule_transfers([rows, columns],
                                      endpoints,
                                      budget,
                                      4,
                                      window_locations=everywhere,
                                      window_hosts=(0, 0))
        assert all(not schedule.sends and not schedule.receives for schedule in one_host.values())
        # Between hosts a packed row is one put, while a column is strided and must be staged.
        two_hosts = schedule_transfers([rows, columns],
                                       endpoints,
                                       budget,
                                       4,
                                       window_locations=everywhere,
                                       window_hosts=(0, 1),
                                       window_puts=True)
        columns_only = schedule_transfers([columns], endpoints, budget, 4)
        # A window that does not put stages everything between hosts.
        no_puts = schedule_transfers([rows, columns],
                                     endpoints,
                                     budget,
                                     4,
                                     window_locations=everywhere,
                                     window_hosts=(0, 1))
        staged = schedule_transfers([rows, columns], endpoints, budget, 4)
        # Each column chunk lands as one packed block, so without a window it is received in place; in a
        # window it goes through the arena, since *CCL leaves send/recv undefined between registered memory
        # and ordinary memory on the peer.
        assert any(scheduled.direct for schedule in columns_only.values() for rounds in schedule.receives.values()
                   for scheduled in rounds)

        def staged_only(rounds_by_peer):
            return {
                peer: tuple(replace(scheduled, direct=False) for scheduled in rounds)
                for peer, rounds in rounds_by_peer.items()
            }

        for process in (0, 1):
            assert two_hosts[process].sends == staged_only(columns_only[process].sends)
            assert two_hosts[process].receives == staged_only(columns_only[process].receives)
            assert no_puts[process].sends == staged_only(staged[process].sends)
            assert no_puts[process].receives == staged_only(staged[process].receives)
        with pytest.raises(AffineTransferExecutionError, match='window_hosts'):
            schedule_transfers([rows], endpoints, budget, 4, window_locations=everywhere[:1], window_hosts=(0, ))

    def test_cross_host_round_stages_window_source_and_offloaded_target(self):
        layout = contiguous_split_map((8, 4), [4, 4], 0)
        plan = plan_transfer(layout, layout)
        endpoints = TransferEndpoints({0: 0, 1: 1}, {0: 1, 1: 0})
        # Only the source is in the window, so a put cannot reach the CPU target.
        schedules = schedule_transfers([plan],
                                       endpoints,
                                       StagingBudget(1024),
                                       4,
                                       window_locations=[({0}, set())],
                                       host_locations={1: {(0, False, 0)}},
                                       window_hosts=(0, 1),
                                       window_puts=True)
        assert schedules[0].send_arena_elements == {1: 16}
        assert schedules[1].receive_arena_elements == {0: 16}
        assert schedules[1].sends[0][0].direct
        assert schedules[0].receives[1][0].direct

    def test_auto_puts_only_from_a_process_that_sends_one_peer_enough(self):
        rows = contiguous_split_map((8, 4), [2] * 4, 0)
        mirror = plan_transfer(rows, rows)
        shifted = TransferEndpoints({location: location for location in range(4)}, {l: (l + 2) % 4 for l in range(4)})
        # Each source block split between both processes of the other host.
        halves = plan_transfer(contiguous_split_map((8, 4), [1] * 8, 0), rows)
        fanned = TransferEndpoints({location: location
                                    for location in range(4)}, {t: (2 if t < 4 else 0) + t % 2
                                                                for t in range(8)})
        hosts, budget = (0, 0, 2, 2), StagingBudget(1024)

        def staged_peers(plans, endpoints):
            locations = [({0, 1, 2, 3}, set(range(8)))] * len(plans)
            schedule = schedule_transfers(plans,
                                          endpoints,
                                          budget,
                                          4,
                                          window_locations=locations,
                                          window_hosts=hosts,
                                          window_puts='auto')
            return [sorted(schedule[process].sends) for process in range(4)]

        many = TransferWindow.AUTO_PUT_PARAMETERS
        assert staged_peers([mirror] * many, shifted) == [[]] * 4
        assert staged_peers([mirror] * (many - 1), shifted) == [[2], [3], [0], [1]]
        assert staged_peers([halves] * many, fanned) == [[2, 3]] * 2 + [[0, 1]] * 2
        # Two rows of four float32 elements per process.
        with mock.patch.object(TransferWindow, 'AUTO_PUT_BYTES', 32):
            assert staged_peers([mirror], shifted) == [[]] * 4
        with mock.patch.object(TransferWindow, 'AUTO_PUT_BYTES', 33):
            assert staged_peers([mirror], shifted) == [[2], [3], [0], [1]]
        # A strided column to a second peer on the other host counts as fanning out, so nothing is put.
        columns = plan_transfer(contiguous_split_map((8, 4), [1] * 4, 1), rows)
        plans = [mirror] * many + [columns]
        locations = [({0, 1, 2, 3}, set(range(8)))] * len(plans)
        auto = schedule_transfers(plans,
                                  shifted,
                                  budget,
                                  4,
                                  window_locations=locations,
                                  window_hosts=hosts,
                                  window_puts='auto')
        staged = schedule_transfers(plans,
                                    shifted,
                                    budget,
                                    4,
                                    window_locations=locations,
                                    window_hosts=hosts,
                                    window_puts=False)
        assert auto == staged
        with pytest.raises(AffineTransferExecutionError, match="'auto'"):
            TransferWindow(1 << 20, puts='always')
        with pytest.raises(AffineTransferExecutionError, match='puts=True'):
            TransferWindow(1 << 20, puts='auto', pack_bytes=512)

    def test_pack_takes_pairs_between_hosts_out_of_the_rounds_while_they_fit(self):
        # Rows to columns: every chunk between the two hosts is strided, so it can only be staged or packed.
        columns = plan_transfer(contiguous_split_map((8, 8), [2] * 4, 1), contiguous_split_map((8, 8), [2] * 4, 0))
        endpoints = TransferEndpoints({l: l for l in range(4)}, {l: l for l in range(4)})
        hosts, budget = (0, 0, 2, 2), StagingBudget(1024)
        everywhere = [({0, 1, 2, 3}, {0, 1, 2, 3})]

        def staged_peers(pack_bytes):
            schedule = schedule_transfers([columns],
                                          endpoints,
                                          budget,
                                          4,
                                          window_locations=everywhere,
                                          window_hosts=hosts,
                                          window_puts=True,
                                          window_pack_bytes=pack_bytes)
            return [sorted(schedule[process].sends) for process in range(4)]

        # Each pair carries a 2x2 block of 16 bytes, which takes one 512-byte slot of each end's reserve.
        assert staged_peers(0) == [[2, 3], [2, 3], [0, 1], [0, 1]]
        assert staged_peers(4 * 512) == [[]] * 4
        # Two slots per process: pairs are laid out in order, so what 0 and 1 send fills every reserve and what
        # 2 and 3 send back is staged.
        assert staged_peers(2 * 512) == [[], [], [0, 1], [0, 1]]
        # The schedule refuses a reserve that no window could have.
        for puts, pack_bytes in ((False, 512), ('auto', 512), (True, -1), ('always', 0)):
            with pytest.raises(AffineTransferExecutionError):
                schedule_transfers([columns],
                                   endpoints,
                                   budget,
                                   4,
                                   window_locations=everywhere,
                                   window_hosts=hosts,
                                   window_puts=puts,
                                   window_pack_bytes=pack_bytes)

    def test_shared_plan_uses_each_buffer_and_rechecks_each_call(self):
        map_ = replicated_map((3, 4), 1)
        plan = plan_transfer(map_, map_)
        endpoints = TransferEndpoints({0: 0}, {0: 0})
        sources = [torch.arange(12, dtype=torch.float32).view(3, 4) + i * 100 for i in range(2)]
        targets = [torch.full((3, 4), -1.0) for _ in sources]
        requests = [
            TransferRequest(str(i), plan, {0: source}, {0: target})
            for i, (source, target) in enumerate(zip(sources, targets))
        ]
        for budget, chunks in ((48, 2), (8, 12)):
            for source, target in zip(sources, targets):
                source.add_(1)
                target.fill_(-1)
            stats = execute_transfers(requests, endpoints, torch.float32, StagingBudget(budget))
            assert stats.chunks == chunks
            assert stats.local_copy_bytes == 96
            for source, target in zip(sources, targets):
                assert torch.equal(target, source)
        for target in targets:
            target.fill_(-1)
        # Reusing geometry must not reuse a different request's buffer validation.
        requests[1].target_buffers[0] = targets[1][:1]
        with pytest.raises(AffineTransferExecutionError):
            execute_transfers(requests, endpoints, torch.float32, StagingBudget(48))
        for target in targets:
            assert torch.equal(target, torch.full((3, 4), -1.0))

    @pytest.mark.parametrize('shape', [(3, 7, 11), (13, 17, 1), (2, 5, 7, 3)])
    def test_nd_tiles_fit_a_small_packed_budget_and_preserve_guards(self, shape):
        # Last-axis-only splitting rejects these valid shapes even when one element fits.
        numel = math.prod(shape)
        full = torch.arange(numel, dtype=torch.float32).reshape(shape)
        source_storage = torch.full((numel + 10, ), -7.0)
        target_storage = torch.full((numel + 12, ), -9.0)
        source = source_storage[5:5 + numel].view(shape)
        target = target_storage[6:6 + numel].view(shape)
        source.copy_(full)
        map_ = replicated_map(shape, 1)
        request = TransferRequest('expert', plan_transfer(map_, map_), {0: source}, {0: target})
        stats = execute_transfers([request], TransferEndpoints({0: 0}, {0: 0}), torch.float32,
                                  StagingBudget(bytes_per_peer=28))
        assert torch.equal(target, full)
        assert torch.equal(target_storage[:6], torch.full((6, ), -9.0))
        assert torch.equal(target_storage[-6:], torch.full((6, ), -9.0))
        assert stats.local_copy_bytes == numel * 4
        assert stats.chunks > 1

    @pytest.mark.parametrize('shape', [(4, 7, 11), (4, 5, 7, 3)])
    def test_nd_strided_pieces_land_in_the_target_map(self, shape):
        source_map = contiguous_split_map(shape, [2, 2], 0)
        last = shape[-1]
        target_map = contiguous_split_map(shape, [last // 2, last - last // 2], len(shape) - 1)
        full = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
        sources = {rank: source_map.extract(full, rank).contiguous() for rank in source_map.shard_shapes}
        targets = {rank: torch.full(local_shape, -1.0) for rank, local_shape in target_map.shard_shapes.items()}
        endpoints = TransferEndpoints({0: 0, 1: 0}, {0: 0, 1: 0})
        execute_transfer(plan_transfer(target_map, source_map), sources, targets, endpoints, torch.float32,
                         StagingBudget(bytes_per_peer=20))
        for rank, target in targets.items():
            assert torch.equal(target, target_map.extract(full, rank))

    @pytest.mark.parametrize('invalid', [
        'source_noncontiguous',
        'target_noncontiguous',
        'missing_source',
        'missing_target',
        'negative_offset',
        'short_stride',
        'zero_stride',
        'wrong_dtype',
        'zero_budget',
        'sub_element_budget',
        'unowned_source',
        'unowned_target',
        'invalid_endpoint',
    ])
    @pytest.mark.parametrize('batched', [False, True])
    def test_invalid_buffers_and_metadata_are_rejected_before_any_write(self, invalid, batched):
        map_ = replicated_map((2, 3), 1)
        plan = plan_transfer(map_, map_)
        source = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        target = torch.full((2, 3), -11.0)
        targets = {0: target}
        sources = {0: source}
        endpoints = TransferEndpoints({0: 0}, {0: 0})
        budget = StagingBudget(16)
        if invalid == 'source_noncontiguous':
            sources[0] = source.t()
        elif invalid == 'target_noncontiguous':
            targets[0] = target.t()
        elif invalid == 'missing_source':
            sources = {}
        elif invalid == 'missing_target':
            targets = {}
        elif invalid in ('negative_offset', 'short_stride', 'zero_stride'):
            changes = {
                'negative_offset': {
                    'source_offset': -1
                },
                'short_stride': {
                    'source_strides': (1, )
                },
                'zero_stride': {
                    'target_strides': (0, 1)
                }
            }
            segment = replace(plan.segments[0], **changes[invalid])
            plan = replace(plan, segments=(segment, ))
        elif invalid == 'wrong_dtype':
            sources[0] = source.to(torch.bfloat16)
        elif invalid == 'zero_budget':
            budget = StagingBudget(0)
        elif invalid == 'sub_element_budget':
            budget = StagingBudget(3)
        elif invalid == 'unowned_source':
            sources = {1: source}
        elif invalid == 'unowned_target':
            targets = {1: target}
        elif invalid == 'invalid_endpoint':
            endpoints = TransferEndpoints({0: 1}, {0: 0})
        first_target = torch.full((2, 3), -13.0)
        with pytest.raises(AffineTransferExecutionError):
            if batched:
                first = TransferRequest('first', plan_transfer(map_, map_), {0: source}, {0: first_target})
                second = TransferRequest('second', plan, sources, targets)
                execute_transfers([first, second], endpoints, torch.float32, budget)
            else:
                execute_transfer(plan, sources, targets, endpoints, torch.float32, budget)
        assert torch.equal(target, torch.full((2, 3), -11.0))
        assert torch.equal(first_target, torch.full((2, 3), -13.0))

    @pytest.mark.parametrize('alias', ['read_write', 'write_write'])
    def test_aliases_between_requests_are_rejected_before_any_write(self, alias):
        map_ = replicated_map((6, ), 1)
        plan = plan_transfer(map_, map_)
        shared = torch.full((6, ), -11.0)
        other = torch.full((6, ), -13.0)
        first = TransferRequest('first', plan, {0: torch.arange(6, dtype=torch.float32)}, {0: shared})
        second = TransferRequest('second', plan,
                                 {0: shared if alias == 'read_write' else torch.arange(6, dtype=torch.float32)},
                                 {0: other if alias == 'read_write' else shared})
        with pytest.raises(AffineTransferExecutionError):
            execute_transfers([first, second], TransferEndpoints({0: 0}, {0: 0}), torch.float32)
        assert torch.equal(shared, torch.full((6, ), -11.0))
        assert torch.equal(other, torch.full((6, ), -13.0))

    def test_disjoint_windows_of_one_storage_are_valid(self):
        map_ = replicated_map((6, ), 1)
        storage = torch.arange(12, dtype=torch.float32)
        source, target = storage[:6], storage[6:]
        expected = source.clone()
        execute_transfer(plan_transfer(map_, map_), {0: source}, {0: target}, TransferEndpoints({0: 0}, {0: 0}),
                         torch.float32, StagingBudget(8))
        assert torch.equal(target, expected)
        assert torch.equal(source, expected)

    def test_a_band_kept_in_place_is_not_copied(self):
        # A relay rank holds its band as a view of its own destination: that copy moves nothing.
        full = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        target = full.clone()
        target[2:] = -1.0
        source = contiguous_split_map((4, 3), [2, 2], 0)
        stats = execute_transfer(plan_transfer(replicated_map((4, 3), 1), source), {
            0: target[:2],
            1: full[2:].clone()
        }, {0: target}, TransferEndpoints({
            0: 0,
            1: 0
        }, {0: 0}), torch.float32, StagingBudget(8))
        assert torch.equal(target, full)
        assert stats.local_copy_bytes == 2 * 3 * 4

    @pytest.mark.parametrize('case, reason', [('swapped_bands', 'a source and a target overlap'),
                                              ('kept_band_is_read', 'a source and a target overlap'),
                                              ('second_writer', 'two targets overlap')])
    def test_a_view_of_the_target_is_still_refused_where_it_aliases(self, case, reason):
        full = torch.arange(12, dtype=torch.float32).reshape(4, 3)
        target = full.clone()
        before = target.clone()
        source = contiguous_split_map((4, 3), [2, 2], 0)
        plan = plan_transfer(replicated_map((4, 3), 1), source)
        endpoints = TransferEndpoints({0: 0, 1: 0}, {0: 0})
        if case == 'swapped_bands':
            # Each band reads rows that the other band's copy writes.
            requests = [TransferRequest('weight', plan, {0: target[2:], 1: target[:2]}, {0: target})]
        elif case == 'kept_band_is_read':
            # Both bands stay in place, so the first request writes nothing; its bands still count as
            # read, and the second request may not write into one of them.
            rows = replicated_map((2, 3), 1)
            requests = [
                TransferRequest('weight', plan, {
                    0: target[:2],
                    1: target[2:]
                }, {0: target}),
                TransferRequest('other', plan_transfer(rows, rows), {0: torch.zeros(2, 3)}, {0: target[:2]}),
            ]
        else:
            # Two requests write the same rows.
            whole = replicated_map((4, 3), 1)
            requests = [
                TransferRequest('weight', plan, {
                    0: target[:2],
                    1: full[2:].clone()
                }, {0: target}),
                TransferRequest('other', plan_transfer(whole, whole), {0: torch.zeros(4, 3)}, {0: target}),
            ]
        with pytest.raises(AffineTransferExecutionError, match=reason):
            execute_transfers(requests, endpoints, torch.float32, StagingBudget(8))
        assert torch.equal(target, before)

    def test_a_prepared_transfer_writes_where_it_was_prepared(self):
        # Why run checks by default: a re-pointed target keeps receiving into its old storage.
        map_ = replicated_map((2, 3), 1)
        source = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        target = torch.full((2, 3), -1.0)
        prepared = prepare_transfers([TransferRequest('weight', plan_transfer(map_, map_), {0: source}, {0: target})],
                                     TransferEndpoints({0: 0}, {0: 0}), torch.float32, StagingBudget(8))
        old = target.data
        target.data = torch.full((2, 3), -2.0)
        with pytest.raises(AffineTransferExecutionError, match='moved or changed'):
            prepared.run()
        assert torch.equal(old, torch.full((2, 3), -1.0)) and torch.equal(target, torch.full((2, 3), -2.0))
        prepared.run(check=False)
        assert torch.equal(old, source) and torch.equal(target, torch.full((2, 3), -2.0))

    def test_requests_rebuilt_after_a_reload_show_the_move(self):
        # As zero_param_storage_shard: a fresh view of ds_tensor on each call, which ZeRO-3 reload_states
        # re-points with .data = ...; a view taken before that keeps the old storage.
        map_ = replicated_map((2, 3), 1)
        plan = plan_transfer(map_, map_)
        endpoints = TransferEndpoints({0: 0}, {0: 0})
        source = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        ds_tensor = torch.full((6, ), -1.0)

        def requests():
            return [TransferRequest('weight', plan, {0: source}, {0: ds_tensor.data.view(-1).narrow(0, 0, 6)})]

        prepared = prepare_transfers(requests(), endpoints, torch.float32, StagingBudget(8))
        ds_tensor.data = torch.full((6, ), -2.0)
        with pytest.raises(AffineTransferExecutionError, match='moved or changed'):
            prepared.run(requests())
        assert torch.equal(ds_tensor, torch.full((6, ), -2.0))
        # Prepared again after the reload, the batch lands in the new storage.
        prepare_transfers(requests(), endpoints, torch.float32, StagingBudget(8)).run(requests())
        assert torch.equal(ds_tensor, source.view(-1))

    def test_prepared_runs_keep_frozen_parameters_in_place(self):
        map_ = replicated_map((2, 3), 1)
        source = torch.nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3))
        target = torch.nn.Parameter(torch.full((2, 3), -1.0))
        identity, pointer = id(target), target.data_ptr()
        prepared = prepare_transfers([TransferRequest('weight', plan_transfer(map_, map_), {0: source}, {0: target})],
                                     TransferEndpoints({0: 0}, {0: 0}), torch.float32, StagingBudget(8))
        for step in range(2):
            with torch.no_grad():
                source.add_(step)
            prepared.run()
            assert id(target) == identity and target.data_ptr() == pointer
            assert target.requires_grad and target.grad is None
            assert torch.equal(target, source)

    @pytest.mark.parametrize('enabled', [True, False])
    def test_preparing_leaves_the_garbage_collector_as_it_was(self, enabled):
        map_ = replicated_map((2, 3), 1)
        request = TransferRequest('weight', plan_transfer(map_, map_), {0: torch.ones(2, 3)}, {0: torch.zeros(2, 3)})
        endpoints = TransferEndpoints({0: 0}, {0: 0})
        was = gc.isenabled()
        try:
            gc.enable() if enabled else gc.disable()
            prepare_transfers([request], endpoints, torch.float32, StagingBudget(8))
            assert gc.isenabled() == enabled
            with pytest.raises(AffineTransferExecutionError, match='at least one element'):
                prepare_transfers([request], endpoints, torch.float32, StagingBudget(2))
            assert gc.isenabled() == enabled
        finally:
            gc.enable() if was else gc.disable()

    def test_frozen_parameters_keep_their_identity_and_storage(self):
        map_ = replicated_map((2, 3), 1)
        source = torch.nn.Parameter(torch.arange(6, dtype=torch.float32).reshape(2, 3))
        target = torch.nn.Parameter(torch.full((2, 3), -1.0))
        identity, pointer = id(target), target.data_ptr()
        execute_transfer(plan_transfer(map_, map_), {0: source}, {0: target}, TransferEndpoints({0: 0}, {0: 0}),
                         torch.float32, StagingBudget(8))
        assert id(target) == identity and target.data_ptr() == pointer
        assert target.requires_grad and target.grad is None
        assert torch.equal(target, source)

    @pytest.mark.parametrize('batched', [False, True])
    def test_scalar_plan_preserves_storage_offsets_and_guards(self, batched):
        source_storage = torch.tensor([-7.0, 3.0, -7.0])
        target_storage = torch.full((3, ), -9.0)
        source, target = source_storage[1].view(()), target_storage[1].view(())
        map_ = replicated_map((), 1)
        plan, endpoints = plan_transfer(map_, map_), TransferEndpoints({0: 0}, {0: 0})
        if batched:
            execute_transfers([TransferRequest('scalar', plan, {0: source}, {0: target})], endpoints, torch.float32,
                              StagingBudget(4))
        else:
            execute_transfer(plan, {0: source}, {0: target}, endpoints, torch.float32, StagingBudget(4))
        assert torch.equal(target_storage, torch.tensor([-9.0, 3.0, -9.0]))
        assert torch.equal(source_storage, torch.tensor([-7.0, 3.0, -7.0]))


def test_fused_copies_convert_between_dtypes_like_copy():
    device = torch.device(get_accelerator().current_device_name())
    source = torch.arange(300 * 64, device=device, dtype=torch.float32).reshape(300, 64)
    target = torch.zeros(300, 64, device=device, dtype=torch.int32)
    fused_copies([(target, source)])()
    get_accelerator().synchronize()
    assert torch.equal(target, source.to(torch.int32))


@pytest.mark.parametrize('dtype',
                         [torch.int8, torch.bfloat16, torch.float32, torch.float64, torch.complex64, torch.complex128])
def test_fused_copies_match_copy_for_every_region_shape(dtype):
    device = torch.device(get_accelerator().current_device_name())
    values = torch.arange(300 * 520, device=device).reshape(300, 520)
    # Distinct imaginary parts, so a copy of only some of a complex element's bytes shows.
    source = torch.complex(values.double(), -values.double()).to(dtype) if dtype.is_complex else values.to(dtype)
    target = torch.zeros(520, 300, device=device, dtype=dtype)
    arena = torch.zeros(1 << 17, device=device, dtype=dtype)
    pairs = [
        (arena[:300 * 64].view(300, 64), source[:, 128:192]),  # aligned strided rows into an arena
        (target[7:9, :100], source[3, 5:205].view(2, 100)),  # contiguous into strided rows
        (arena[300 * 64 + 3:300 * 64 + 80], source[11, 13:90]),  # unaligned run
        (target[100:400, 17:297], source[:300, 1:281]),  # unaligned strided rows on both sides
        (target[500:510, 0:10].t(), source[0:10, 0:10]),  # transposed: not tileable
        (target[3:6, 0:0], source[3:6, 0:0]),  # empty
        (arena[-1], source[299, 519]),  # a single element
    ]
    expected = [destination.clone().copy_(region) for destination, region in pairs]
    fused_copies(pairs)()
    get_accelerator().synchronize()
    for (destination, _), want in zip(pairs, expected):
        assert torch.equal(destination, want)
