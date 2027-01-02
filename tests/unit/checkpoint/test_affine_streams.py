# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""The streams two processes exchange: both ends must find the same element at the same place, in any layout."""

import pytest
import torch

from deepspeed.checkpoint import affine_streams
from deepspeed.checkpoint.affine import contiguous_split_map, nest_affine_maps, replicated_map
from deepspeed.checkpoint.affine_streams import BoundStreams, PeerStreams
from deepspeed.checkpoint.affine_transfer import plan_transfers
from deepspeed.checkpoint.affine_transfer_executor import TransferEndpoints, TransferRequest
from deepspeed.checkpoint.zero_affine import zero_storage_affine_map
from deepspeed.runtime.rollout.affine_weight_sync import replicated_layout_map

WORLD = 4
SHAPES = {'columns': (13, 10), 'rows': (12, 7), 'whole': (9, )}


def _setup(dtype=torch.bfloat16):
    """A ZeRO-3 trainer on four processes and two TP=2 replicas on the same ones: plans, whole tensors and shards."""
    layouts = {
        'columns': contiguous_split_map(SHAPES['columns'], [7, 3], 1),
        'rows': contiguous_split_map(SHAPES['rows'], [6, 6], 0),
        'whole': replicated_map(SHAPES['whole'], 2),
    }
    pairs, full, sources, targets = {}, {}, {}, {}
    for seed, (name, shape) in enumerate(SHAPES.items()):
        numel = torch.Size(shape).numel()
        storage = zero_storage_affine_map(numel, range(WORLD), -(-numel // WORLD))
        source_map = nest_affine_maps(replicated_map(shape, 1), {0: storage})
        target_map = replicated_layout_map(layouts[name], [[0, 1], [2, 3]])
        pairs[name] = (target_map, source_map)
        # Distinct values, so that an element out of place shows.
        full[name] = (torch.arange(numel, dtype=torch.float32) + 1).view(shape).to(dtype)
        sources[name] = {rank: source_map.extract(full[name], rank) for rank in range(WORLD)}
        targets[name] = {rank: target_map.extract(full[name], rank) for rank in range(WORLD)}
    return plan_transfers(pairs), sources, targets


def _requests(plans, sources, targets, process):
    return [
        TransferRequest(name, plan, {process: sources[name][process]}, {process: targets[name][process]})
        for name, plan in plans.items()
    ]


def _bound(plans, sources, targets, process, dtype=torch.bfloat16):
    endpoints = TransferEndpoints({rank: rank for rank in range(WORLD)}, {rank: rank for rank in range(WORLD)})
    streams = PeerStreams(list(plans.values()), endpoints, dtype, process)
    return BoundStreams(streams, _requests(plans, sources, targets, process), 'cpu')


def _packed(windows):
    """The windows' contents: each is packed into the same scratch buffer."""
    return [window.pack().clone() for window in windows]


# 24 bytes cut every region and mix the pieces of several parameters; by default everything fits one window.
@pytest.mark.parametrize('window_bytes', [24, affine_streams.WINDOW_BYTES])
def test_both_ends_have_the_same_element_at_the_same_place(window_bytes, monkeypatch):
    monkeypatch.setattr(affine_streams, 'WINDOW_BYTES', window_bytes)
    plans, sources, targets = _setup()
    bound = [_bound(plans, sources, targets, process) for process in range(WORLD)]

    moved = 0
    for sender in range(WORLD):
        for receiver, windows in bound[sender].outgoing.items():
            sent, held = _packed(windows), _packed(bound[receiver].incoming[sender])
            assert len(sent) == len(held)
            for left, right in zip(sent, held):
                assert torch.equal(left, right)
                assert left.numel() * 2 <= window_bytes
                moved += left.numel()
        assert set(bound[sender].incoming) == {peer for peer in range(WORLD) if sender in bound[peer].outgoing}
    between_processes = sum(segment.numel for plan in plans.values() for segment in plan.segments
                            if segment.source_rank != segment.target_rank)
    assert moved == between_processes > 0


@pytest.mark.parametrize('window_bytes', [24, affine_streams.WINDOW_BYTES])
def test_unpacking_what_the_senders_packed_fills_every_target(window_bytes, monkeypatch):
    monkeypatch.setattr(affine_streams, 'WINDOW_BYTES', window_bytes)
    plans, sources, targets = _setup()
    empty = {name: {rank: torch.zeros_like(shard) for rank, shard in held.items()} for name, held in targets.items()}
    bound = [_bound(plans, sources, empty, process) for process in range(WORLD)]

    for receiver in range(WORLD):
        bound[receiver].copy_local()
        for sender, windows in bound[receiver].incoming.items():
            for theirs, ours in zip(bound[sender].outgoing[receiver], windows):
                contents = theirs.pack().clone()
                ours.pack().copy_(contents)
                ours.unpack()

    for name, held in targets.items():
        for rank, shard in held.items():
            assert torch.equal(empty[name][rank], shard)


def test_only_a_moved_buffer_needs_new_streams():
    plans, sources, targets = _setup()
    bound = _bound(plans, sources, targets, 1)

    assert bound.holds(_requests(plans, sources, targets, 1))
    sources['rows'][1] = sources['rows'][1].clone()
    assert not bound.holds(_requests(plans, sources, targets, 1))
