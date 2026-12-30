# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Send each element across the network once per node, then spread it inside the node.

When several ranks of one node need the same block, a direct plan (``affine_transfer.plan_transfers``) sends it
across the network once for each of them. A relay takes two plans instead, through a map of *relay shards* that
between them hold each element once per node: the first plan fills the relay shards from the source, and the
second copies them to every rank of the node that needs them. Both are ordinary plans, so each is exact, and so
are the two together (RFC #9026).

A relay shard is a band of the destination of the rank that holds it, as in #9074, so a relay needs no memory of its
own: the first plan writes a part of each target in its final place, and the second one fills in the rest.

Whether a relay is faster than a direct plan depends on the links. ``RelayPlans.stages`` gives the two plans in the
form ``affine_transfer_cost.cheapest`` compares.
"""

from dataclasses import dataclass, replace
from typing import Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import torch

from .affine import AffinePiece, ParamAffineMap, _dest_interval
from .affine_geometry import row_major_strides
from .affine_transfer import (AffineTransferError, PlanBudget, ReplicaAnswer, ReplicaPolicy, ReplicaRequest,
                              TransferPlan, UnsupportedLayoutError, plan_transfers)
from .affine_transfer_cost import TransferStage
from .affine_transfer_executor import StagingBudget, TransferEndpoints, TransferRequest, _buffers_alias

__all__ = ['RelayMap', 'RelayPlans', 'RelayShard', 'plan_relay_transfers', 'relay_map']


class RelayShard(NamedTuple):
    """``numel`` elements of the target shard of ``rank``, from its element ``offset``."""
    rank: int
    offset: int
    numel: int


@dataclass(frozen=True)
class RelayMap:
    """One parameter's relay shards: ``map`` describes them, and ``shards`` says where each of its locations lies.

    A rank can hold several, so a location is not a rank: location ``rank + k * stride`` is the ``k``-th relay shard
    of ``rank``. ``stride`` is the same for every parameter whose relay is made with the same ``nodes``, so one
    location is on one rank throughout a batch.
    """
    map: ParamAffineMap
    shards: Mapping[int, RelayShard]

    def buffers(self, target_buffers: Mapping[int, torch.Tensor]) -> Dict[int, torch.Tensor]:
        """The relay shards inside this process's target shards, as views of them."""
        return {
            location: target_buffers[shard.rank].view(-1).narrow(0, shard.offset, shard.numel)
            for location, shard in self.shards.items() if shard.rank in target_buffers
        }


def relay_map(target_map: ParamAffineMap,
              nodes: Mapping[int, int],
              *,
              min_split_elements: int = 1 << 16,
              turn: int = 0) -> RelayMap:
    """Give each block of ``target_map`` one holder per element on every node that needs it.

    ``nodes`` is the node of every target rank. A block of at least ``min_split_elements`` that several ranks of a
    node need is cut into bands along its first axis, one for each of them; a smaller one goes to one of them whole.
    ``turn`` rotates which rank that is, so that the small parameters of a batch do not all go through the same rank.
    A block is cut alike on every node, as the holders of a block must agree on its boundaries.

    Raises ``UnsupportedLayoutError`` when a rank does not store a block it shares as one contiguous run, since a relay
    shard is one.
    """
    for rank in target_map.pieces_by_rank:
        if rank not in nodes:
            raise AffineTransferError(f'target rank {rank} has no node')
    # block of the parameter -> node -> [(rank, its piece)]
    blocks: Dict[Tuple, Dict[int, List[Tuple[int, AffinePiece]]]] = {}
    for rank in sorted(target_map.pieces_by_rank):
        for piece in target_map.pieces_by_rank[rank]:
            if piece.numel:
                block = (piece.source_offset, piece.shape, piece.source_strides)
                blocks.setdefault(block, {}).setdefault(nodes[rank], []).append((rank, piece))

    stride = max(nodes) + 1
    held = dict.fromkeys(target_map.pieces_by_rank, 0)  # relay shards per rank so far
    shards: Dict[int, RelayShard] = {}
    pieces: Dict[int, List[AffinePiece]] = {}
    for (source_offset, shape, source_strides), holders_by_node in sorted(blocks.items()):
        # A band is contiguous when only axes of one element come before the one it is cut along.
        axis = next((axis for axis, size in enumerate(shape) if size > 1), None)
        most = max(len(holders) for holders in holders_by_node.values())
        numel = holders_by_node[min(holders_by_node)][0][1].numel
        bands = min(most, shape[axis]) if axis is not None and numel >= min_split_elements else 1
        for band in range(bands):
            start, stop = (0, 1) if axis is None else (shape[axis] * band // bands, shape[axis] * (band + 1) // bands)
            band_shape = shape if axis is None else shape[:axis] + (stop - start, ) + shape[axis + 1:]
            band_numel = numel if axis is None else numel // shape[axis] * (stop - start)
            locations = {}
            for node, holders in sorted(holders_by_node.items()):
                rank, piece = holders[(turn + band) % len(holders)]
                if _dest_interval(piece) is None:
                    raise UnsupportedLayoutError(f'rank {rank} does not store {piece!r} as one contiguous run')
                location = rank + held[rank] * stride
                held[rank] += 1
                skipped = 0 if axis is None else start * piece.dest_strides[axis]
                locations[location] = RelayShard(rank, piece.dest_offset + skipped, band_numel)
            shards.update(locations)
            band_offset = source_offset + (0 if axis is None else start * source_strides[axis])
            for location in locations:
                pieces[location] = [
                    AffinePiece(band_shape, band_offset, source_strides, 0, row_major_strides(band_shape), locations)
                ]
    shapes = {location: (shard.numel, ) for location, shard in shards.items()}
    return RelayMap(ParamAffineMap(target_map.logical_shape, shapes, pieces), shards)


@dataclass(frozen=True)
class RelayPlans:
    """A batch's two plans per parameter, by name. A parameter that no node needs twice, or that has no relay map, is
    in ``first`` alone, as its direct plan."""
    first: Mapping[str, TransferPlan]
    second: Mapping[str, TransferPlan]
    relays: Mapping[str, RelayMap]
    first_endpoints: TransferEndpoints
    second_endpoints: TransferEndpoints

    def stages(self,
               element_size: int,
               budget: StagingBudget = StagingBudget(),
               order: Optional[Sequence[str]] = None,
               **options) -> List[TransferStage]:
        """The two calls as the cost model takes them; ``options`` are ``TransferStage``'s, such as ``prepared``.

        A model has one speed for the links inside a node. When the second call runs over a group of its node, as with
        ``node_processes`` in :meth:`requests`, give it the speed measured in such a group.
        """
        names = sorted(self.first) if order is None else order
        return [
            TransferStage([plans[name] for name in names if name in plans], endpoints, element_size, budget, **options)
            for plans, endpoints in ((self.first, self.first_endpoints), (self.second, self.second_endpoints)) if plans
        ]

    def requests(
            self,
            source_buffers: Mapping[str, Mapping[int, torch.Tensor]],
            target_buffers: Mapping[str, Mapping[int, torch.Tensor]],
            order: Optional[Sequence[str]] = None,
            node_processes: Optional[Sequence[int]] = None) -> List[Tuple[List[TransferRequest], TransferEndpoints]]:
        """What to give ``execute_transfers`` or ``prepare_transfers``, one call after the other: each call's requests
        and its endpoints. The buffers are this process's shards, by parameter and location.

        ``node_processes`` are the processes of this process's node, in the order of their ranks in a group of their
        own. The second call is then this node's part of it, to run over that group, and is left out on a node that
        has none. That is faster where NCCL connects the GPUs of a group through as many channels as its slowest pair
        needs, so that a group with a peer behind the network uses only a part of NVLink. Pass it on every process or
        on none.

        Prepare both calls before running the first one: if the second is refused after the first has run, the targets
        hold the new values in part. A process whose targets share memory with its sources, or with each other, has the
        first call refused on every process.
        """
        names = sorted(self.first) if order is None else order
        # The second call does not read the sources, so it could write over one without noticing.
        held = [
            TransferRequest(name, None, source_buffers.get(name, {}), target_buffers.get(name, {})) for name in names
        ]
        error = None
        if _buffers_alias(held):
            error = 'a relay cannot take targets that share memory with a source or a target'
        second, second_endpoints = self.second, self.second_endpoints
        if node_processes is not None:
            second, second_endpoints = self._second_call_of(node_processes)
        calls = []
        firsts, seconds = [], []
        for name in names:
            sources, targets = source_buffers.get(name, {}), target_buffers.get(name, {})
            if name not in self.relays:
                firsts.append(TransferRequest(name, self.first[name], sources, targets))
                continue
            relay = self.relays[name].buffers(targets)
            firsts.append(TransferRequest(name, self.first[name], sources, relay, preflight_error=error))
            if name in second:
                seconds.append(TransferRequest(name, second[name], relay, targets))
        calls.append((firsts, self.first_endpoints))
        if seconds:
            calls.append((seconds, second_endpoints))
        return calls

    def _second_call_of(self, node_processes: Sequence[int]) -> Tuple[Dict[str, TransferPlan], TransferEndpoints]:
        """The copies of the second plans between ``node_processes``, with endpoints that are positions in it."""
        ranks = {process: rank for rank, process in enumerate(node_processes)}
        sources, targets = self.second_endpoints.source, self.second_endpoints.target
        plans = {}
        for name, plan in self.second.items():
            segments = []
            for segment in plan.segments:
                source, target = sources[segment.source_rank], targets[segment.target_rank]
                if (source in ranks) != (target in ranks):
                    outside, inside = (source, target) if target in ranks else (target, source)
                    raise AffineTransferError(
                        f'process {outside} exchanges {name!r} with process {inside}, but is not '
                        'one of node_processes')
                if target in ranks:
                    segments.append(segment)
            if segments:
                moved = sum(segment.numel for segment in segments)
                plans[name] = replace(plan, segments=tuple(segments), moved_elements=moved)
        endpoints = TransferEndpoints(*({
            location: ranks[process]
            for location, process in side.items() if process in ranks
        } for side in (sources, targets)))
        return plans, endpoints


def plan_relay_transfers(pairs: Mapping[str, Tuple[ParamAffineMap, ParamAffineMap]],
                         nodes: Mapping[int, int],
                         limits: Optional[PlanBudget] = None,
                         *,
                         source_processes: Mapping[int, int],
                         target_processes: Mapping[int, int],
                         element_size: Optional[Mapping[str, int]] = None,
                         min_split_elements: int = 1 << 16,
                         replica_policy: Optional[ReplicaPolicy] = None) -> RelayPlans:
    """Plan every parameter of one sync through relay shards.

    ``pairs``, ``limits``, the process mappings and ``element_size`` are those of ``plan_transfers``, and ``nodes`` is
    the node of every process, as in ``affine_transfer_cost.node_route``. ``replica_policy`` picks the sources of the
    first plan. The second one always reads the relay shard on the target's own node.
    """
    target_nodes = {rank: nodes[process] for rank, process in target_processes.items()}
    relays: Dict[str, RelayMap] = {}
    for turn, name in enumerate(sorted(pairs)):
        target_map, _ = pairs[name]
        try:
            relay = relay_map(target_map, target_nodes, min_split_elements=min_split_elements, turn=turn)
        except UnsupportedLayoutError:
            continue
        needed = sum(piece.numel for pieces in target_map.pieces_by_rank.values() for piece in pieces)
        if sum(shard.numel for shard in relay.shards.values()) < needed:
            relays[name] = relay

    relay_processes = dict(target_processes)
    for relay in relays.values():
        relay_processes.update({location: target_processes[shard.rank] for location, shard in relay.shards.items()})

    def on_the_same_node(requests: Sequence[ReplicaRequest]) -> List[ReplicaAnswer]:
        return [
            next(candidate.source_rank for candidate, process in zip(request.candidates, request.candidate_processes)
                 if nodes[process] == nodes[request.target_process]) for request in requests
        ]

    first = plan_transfers(
        {
            name: (relays[name].map if name in relays else target, source)
            for name, (target, source) in pairs.items()
        },
        limits,
        source_processes=source_processes,
        target_processes=relay_processes,
        element_size=element_size,
        replica_policy=replica_policy)
    second = plan_transfers({
        name: (pairs[name][0], relay.map)
        for name, relay in relays.items()
    },
                            limits,
                            source_processes=relay_processes,
                            target_processes=target_processes,
                            element_size=element_size,
                            replica_policy=on_the_same_node)
    return RelayPlans(first, second, relays, TransferEndpoints(source_processes, relay_processes),
                      TransferEndpoints(relay_processes, target_processes))
