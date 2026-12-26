# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Host-residency transfers: buffers in host CPU memory beside a transport on the device.

Offloaded optimizer states keep their shards on the host, so a transfer's regions cross the host
bus instead of only the device's interconnect. These tests live under ``tests/unit/v1`` because
the crossings between host and device memory are exercised only where the transport device is not
the host; on a CPU-only runner they cover the plumbing around it.
"""

import math
import os

import pytest
import torch
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.checkpoint.affine import contiguous_split_map
from deepspeed.checkpoint.affine_transfer import PlanBudget, plan_transfer
from deepspeed.checkpoint.affine_transfer_executor import (AffineTransferExecutionError, StagingBudget,
                                                           TransferEndpoints, TransferRequest, execute_transfer,
                                                           execute_transfers)
from deepspeed.checkpoint.zero_affine import zero_storage_affine_map
from unit.common import DistributedTest

UNWRITTEN = float('nan')


def _join_transfer_group():
    if not dist.is_initialized():
        dist.init_distributed(dist_backend=get_accelerator().communication_backend_name(), init_method='env://')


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


class TestB2HostResidency(DistributedTest):
    """Buffers in host CPU memory next to a transport on the device.

    Offloaded optimizer states keep their shards on the host, so a transfer's regions cross the host
    bus: out of the host into the peer-direction arena before a send, out of the arena into the host
    after a receive, and never on the wire itself. On a CPU-only host the transport device is the
    host, so these cases cover the plumbing; the crossings run on a device runner.
    """

    world_size = 2

    @pytest.mark.parametrize('source_on_host', [False, True], ids=['device_sources', 'host_sources'])
    @pytest.mark.parametrize('target_on_host', [False, True], ids=['device_targets', 'host_targets'])
    def test_uneven_partitions_with_guards(self, source_on_host, target_on_host):
        _join_transfer_group()
        rank, transport = dist.get_rank(), _device()
        host = torch.device('cpu')

        def device_of(on_host):
            return host if on_host else transport

        source = contiguous_split_map((12, 4), [6, 6], 0)
        target = contiguous_split_map((12, 4), [3, 3, 3, 3], 0)
        full = _full(12, 4, torch.float32)
        endpoints = TransferEndpoints(source={0: 0, 1: 1}, target={0: 0, 1: 1, 2: 0, 3: 1})
        # 4-element chunks under a 16-byte budget, so host and device regions are staged in pieces.
        budget = StagingBudget(bytes_per_peer=16)

        source_buffers, source_guards = {}, []
        for location, shape in source.shard_shapes.items():
            if endpoints.source[location] != rank:
                continue
            size = math.prod(shape)
            storage = torch.full((size + 12, ), -17.0, device=device_of(source_on_host))
            buffer = storage[5:5 + size].view(shape)
            buffer.copy_(source.extract(full, location))
            source_buffers[location] = buffer
            source_guards.append((storage, size, 5))

        target_buffers, target_guards = {}, []
        for location, shape in target.shard_shapes.items():
            if endpoints.target[location] != rank:
                continue
            size = math.prod(shape)
            storage = torch.full((size + 10, ), -23.0, device=device_of(target_on_host))
            buffer = storage[3:3 + size].view(shape)
            target_buffers[location] = buffer
            target_guards.append((storage, size, 3))

        stats = execute_transfer(plan_transfer(target, source, PlanBudget()), source_buffers, target_buffers,
                                 endpoints, torch.float32, budget)

        assert stats.chunks >= 8
        for location, buffer in target_buffers.items():
            assert torch.equal(buffer, target.extract(full, location).to(buffer.device))
        for storage, size, offset in source_guards + target_guards:
            assert torch.all(storage[:offset] == storage[0].item()).item()
            assert torch.all(storage[offset + size:] == storage[0].item()).item()

    def test_mixed_residency_batch(self):
        """One batch whose requests run host-to-device, device-to-host and host-to-host at once."""
        _join_transfer_group()
        rank, transport = dist.get_rank(), _device()
        host = torch.device('cpu')

        source = contiguous_split_map((12, 4), [6, 6], 0)
        target = contiguous_split_map((12, 4), [3, 3, 3, 3], 0)
        plan = plan_transfer(target, source, PlanBudget())
        endpoints = TransferEndpoints(source={0: 0, 1: 1}, target={0: 0, 1: 1, 2: 0, 3: 1})
        budget = StagingBudget(bytes_per_peer=16)

        requests, checks = [], []
        for index, (source_on_host, target_on_host) in enumerate(((True, False), (False, True), (True, True))):
            full = _full(12, 4, torch.float32) + index * 48
            sources, targets = {}, {}
            for map_, bindings, buffers, is_source, on_host in ((source, endpoints.source, sources, True,
                                                                 source_on_host), (target, endpoints.target, targets,
                                                                                   False, target_on_host)):
                for location, shape in map_.shard_shapes.items():
                    if bindings[location] != rank:
                        continue
                    device = host if on_host else transport
                    if is_source:
                        buffers[location] = map_.extract(full, location).contiguous().to(device)
                    else:
                        buffers[location] = torch.full(shape, UNWRITTEN, dtype=torch.float32, device=device)
            requests.append(TransferRequest(f'mixed-residency-{index}', plan, sources, targets))
            checks.append((targets, target, full))

        execute_transfers(requests, endpoints, torch.float32, budget)

        for targets, target_map, full in checks:
            for location, buffer in targets.items():
                want = target_map.extract(full, location)
                assert torch.equal(buffer, want.to(buffer.device))

    def test_offloaded_moments_round_trip_in_place(self):
        """CPU-offloaded moments move to device shards and back, and the host views keep the writes."""
        _join_transfer_group()
        rank, transport = dist.get_rank(), _device()
        host = torch.device('cpu')

        source = contiguous_split_map((24, ), [12, 12], 0)
        target = contiguous_split_map((24, ), [8, 8, 8], 0)
        full = torch.arange(24., device=host)
        endpoints = TransferEndpoints(source={0: 0, 1: 1}, target={0: 0, 1: 1, 2: 0})
        budget = StagingBudget(bytes_per_peer=16)

        moments = {
            location: source.extract(full, location).contiguous()
            for location, process in endpoints.source.items() if process == rank
        }
        shards = {
            location: torch.zeros(shape, dtype=torch.float32, device=transport)
            for location, shape in target.shard_shapes.items() if endpoints.target[location] == rank
        }

        execute_transfer(plan_transfer(target, source, PlanBudget()), moments, shards, endpoints, torch.float32,
                         budget)
        for location, shard in shards.items():
            assert torch.equal(shard, target.extract(full, location).to(shard.device))

        for shard in shards.values():
            shard.mul_(2.0)
        reverse_plan = plan_transfer(source, target, PlanBudget())
        reverse_endpoints = TransferEndpoints(source={0: 0, 1: 1, 2: 0}, target={0: 0, 1: 1})
        execute_transfer(reverse_plan, shards, moments, reverse_endpoints, torch.float32, budget)

        for location, moment in moments.items():
            assert torch.equal(moment, source.extract(full, location) * 2.0)

    @pytest.mark.parametrize('source_on_host', [False, True], ids=['device_sources', 'host_sources'])
    def test_zero3_padding_shard(self, source_on_host):
        """A ZeRO-3 partition whose tail is padding in storage is read whole, from host or device."""
        _join_transfer_group()
        rank, transport = dist.get_rank(), _device()
        host = torch.device('cpu')

        source = zero_storage_affine_map(19, [0, 1, 2, 3], partition_numel=6)
        target = contiguous_split_map((19, ), [7, 7, 5], 0)
        full = torch.arange(19., device=host)
        endpoints = TransferEndpoints(source={0: 0, 1: 1, 2: 0, 3: 1}, target={0: 0, 1: 1, 2: 0})

        source_buffers = {}
        for location, shape in source.shard_shapes.items():
            if endpoints.source[location] != rank:
                continue
            device = host if source_on_host else transport
            valid = torch.full((shape[0], ), UNWRITTEN, dtype=torch.float32, device=device)
            valid.copy_(source.extract(full, location).to(device))
            source_buffers[location] = valid

        target_buffers, target_storage = {}, {}
        for location, shape in target.shard_shapes.items():
            if endpoints.target[location] != rank:
                continue
            storage = torch.full((shape[0] + 4, ), -888.0, device=transport)
            target_buffers[location] = storage[2:2 + shape[0]]
            target_storage[location] = storage

        execute_transfer(plan_transfer(target, source, PlanBudget()), source_buffers, target_buffers, endpoints,
                         torch.float32, StagingBudget(bytes_per_peer=16))

        for location, buffer in target_buffers.items():
            want = target.extract(full, location).to(transport)
            assert torch.equal(buffer, want)
        for location, storage in target_storage.items():
            assert torch.all(storage[:2] == -888.0).item()
            assert torch.all(storage[2 + target.shard_shapes[location][0]:] == -888.0).item()

    def test_a_read_write_overlap_is_refused_across_mixed_residency(self):
        """Writes on the host and on the device are validated separately, never compared across devices.

        A batch whose writes span host and device memory refuses a device read-write overlap while a
        host write stands beside it: the ranges are grouped by address space, which a plain sort of
        ``(device, low, high)`` tuples cannot order. On a CPU-only runner every region names the same
        device, so the mixed-device ordering itself runs on a device runner.
        """
        _join_transfer_group()
        rank, transport, host = dist.get_rank(), _device(), torch.device('cpu')
        map_ = zero_storage_affine_map(6, [0])
        plan = plan_transfer(map_, map_, PlanBudget())
        endpoints = TransferEndpoints(source={0: 0}, target={0: 0})
        budget = StagingBudget(bytes_per_peer=64)

        # Location 0 is bound to process 0, so only that process holds buffers for it; the other
        # passes empty ones, and the same plans keep the batch schedule agreed.
        mine = rank == 0
        if mine:
            device_target = torch.full((6, ), UNWRITTEN, device=transport)
            host_target = torch.full((6, ), UNWRITTEN, device=host)

        # One write on the device and one on the host, where the device source reads what the device
        # target is written by.
        if mine:
            requests = [
                TransferRequest('device-write', plan, {0: torch.arange(6., device=host)}, {0: device_target}),
                TransferRequest('host-write', plan, {0: device_target}, {0: host_target}),
            ]
        else:
            requests = [TransferRequest('device-write', plan, {}, {}), TransferRequest('host-write', plan, {}, {})]
        with pytest.raises(AffineTransferExecutionError, match='rejected the transfer batch') as refused:
            execute_transfers(requests, endpoints, torch.float32, budget)
        if mine:
            # This process made the refusal, so its cause names the overlap it found.
            assert 'a source and a target overlap' in str(refused.value.__cause__)
            assert torch.all(device_target.isnan()).item()
            assert torch.all(host_target.isnan()).item()

        # Two device writes into the same storage, beside a host write: the double write is caught.
        if mine:
            requests = [
                TransferRequest('device-write', plan, {0: torch.arange(6., device=host)}, {0: device_target}),
                TransferRequest('host-write', plan, {0: torch.arange(6., device=host)}, {0: host_target}),
                TransferRequest('second-device-write', plan, {0: torch.arange(6., device=transport)},
                                {0: device_target}),
            ]
        else:
            requests = [
                TransferRequest('device-write', plan, {}, {}),
                TransferRequest('host-write', plan, {}, {}),
                TransferRequest('second-device-write', plan, {}, {}),
            ]
        with pytest.raises(AffineTransferExecutionError, match='rejected the transfer batch') as refused:
            execute_transfers(requests, endpoints, torch.float32, budget)
        if mine:
            assert 'two targets overlap' in str(refused.value.__cause__)
            assert torch.all(device_target.isnan()).item()
            assert torch.all(host_target.isnan()).item()
