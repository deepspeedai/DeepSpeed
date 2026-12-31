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

import deepspeed.comm as dist

from .affine import AffinePiece, ParamAffineMap, _dest_interval
from .affine_geometry import row_major_strides
from .affine_transfer import (AffineTransferError, PlanBudget, ReplicaAnswer, ReplicaPolicy, ReplicaRequest,
                              TransferPlan, TransferSegment, UnsupportedLayoutError, plan_transfers)
from .affine_transfer_cost import TransferStage
from .affine_transfer_executor import (AffineTransferExecutionError, Copier, PreparedTransfer, StagingBudget,
                                       TransferEndpoints, TransferRequest, TransferStats, _buffer_layout,
                                       _buffers_alias, prepare_transfers)

__all__ = ['PreparedRelay', 'RelayMap', 'RelayPlans', 'RelayShard', 'plan_relay_transfers', 'relay_map']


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
    shard is one, or when two ranks cut the same elements into different pieces, since a relay shard is a part of one.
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

    for holders_by_node in blocks.values():
        holders = [holder for on_node in holders_by_node.values() for holder in on_node]
        ranks = {rank for rank, _ in holders}
        for rank, piece in holders:
            if piece.locations != ranks:
                raise UnsupportedLayoutError(f'the ranks that hold {piece!r} of rank {rank} cut it differently')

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
    in ``first`` alone, as its direct plan. ``nodes`` is the node of every process."""
    first: Mapping[str, TransferPlan]
    second: Mapping[str, TransferPlan]
    relays: Mapping[str, RelayMap]
    first_endpoints: TransferEndpoints
    second_endpoints: TransferEndpoints
    nodes: Mapping[int, int]

    def stages(self, element_size: int, budget: StagingBudget = StagingBudget(), **options) -> List[TransferStage]:
        """The two calls as the cost model takes them; ``options`` are ``TransferStage``'s, such as ``prepared``.

        A model has one speed for the links inside a node. When the second call runs over a group of its node, as with
        ``node_group`` in :meth:`prepare`, give it the speed measured in such a group.
        """
        return [
            TransferStage([plans[name] for name in sorted(plans)], endpoints, element_size, budget, **options)
            for plans, endpoints in ((self.first, self.first_endpoints), (self.second, self.second_endpoints)) if plans
        ]

    def prepare(self,
                source_buffers: Mapping[str, Mapping[int, torch.Tensor]],
                target_buffers: Mapping[str, Mapping[int, torch.Tensor]],
                dtype: torch.dtype,
                budget: StagingBudget = StagingBudget(),
                group: Optional[object] = None,
                node_group: Optional[object] = None,
                copier: Optional[Copier] = None) -> 'PreparedRelay':
        """Prepare both calls with ``prepare_transfers``. The buffers are this process's shards, by parameter and
        location. A target must not share memory with a source or with another target.

        Collective over ``group``. If any process cannot make its part of either call, every process refuses.

        ``node_group`` is a group of exactly the processes that ``nodes`` puts on this process's node, for the second
        call to run over. That is faster where NCCL connects the GPUs of a group through as many channels as its
        slowest pair needs, so that a group with a peer behind the network uses only a part of NVLink. Pass it on every
        process or on none.
        """
        names = sorted(self.first)
        firsts, seconds, place, error = [], [], None, None
        try:
            # The second call does not read the sources, so it could write over one without noticing.
            if _buffers_alias(_whole_shards(names, source_buffers, target_buffers)):
                raise AffineTransferError('a target shares memory with a source or with another target')
            for name in names:
                sources, targets = source_buffers.get(name, {}), target_buffers.get(name, {})
                if name in self.relays:
                    relay = self.relays[name].buffers(targets)
                    firsts.append(TransferRequest(name, self.first[name], sources, relay))
                    seconds.append(TransferRequest(name, self.second[name], relay, targets))
                else:
                    firsts.append(TransferRequest(name, self.first[name], sources, targets))
            if node_group is not None:
                place = (node_group.rank(), node_group.size())
        except Exception as caught:
            error = f'{type(caught).__name__}: {caught}'
        _refuse_together(error, group)

        second_group, second_endpoints = group, self.second_endpoints
        if self._runs_by_node(place, group):
            # The endpoints are positions in node_group. A member from another node needs no check of its own: the
            # executor refuses a copy that has an end outside the group.
            process = dist.get_rank() if group is None else group.rank()
            members = [None] * node_group.size()
            dist.all_gather_object(members, process, group=node_group)
            second_group = node_group
            seconds, second_endpoints = self._second_call_among(members, seconds)

        first = prepare_transfers(firsts, self.first_endpoints, dtype, budget, group, copier)
        second, layout = None, ()
        try:
            if seconds:
                second = prepare_transfers(seconds, second_endpoints, dtype, budget, second_group, copier)
            layout = _buffer_layout(_whole_shards(names, source_buffers, target_buffers))
        except Exception as caught:
            error = f'{caught.__cause__ or caught}'
        # The processes of other nodes were not part of a refusal in this node's group.
        _refuse_together(error, group)
        return PreparedRelay(first, second, names, source_buffers, target_buffers, layout)

    def _runs_by_node(self, place: Optional[Tuple[int, int]], group) -> bool:
        """Whether every process passed a group of its node, of which ``place`` is its rank in it and its size.

        Every process checks the places of all of them, so all of them raise when one is wrong.
        """
        places = [None] * dist.get_world_size(group=group)
        dist.all_gather_object(places, place, group=group)
        if not any(places):
            return False
        places_by_node: Dict[Optional[int], List[Optional[Tuple[int, int]]]] = {}
        for process, held in enumerate(places):
            places_by_node.setdefault(self.nodes.get(process), []).append(held)
        for node, held in places_by_node.items():
            if set(held) != {(rank, len(held)) for rank in range(len(held))}:
                raise AffineTransferExecutionError(f'node {node} has {len(held)} processes, but their ranks in '
                                                   f'node_group and its sizes are {held}')
        return True

    def _second_call_among(self, members: Sequence[int],
                           requests: Sequence[TransferRequest]) -> Tuple[List[TransferRequest], TransferEndpoints]:
        """The part of the second call that one node makes, with endpoints that are positions in ``members``."""
        ranks = {process: rank for rank, process in enumerate(members)}
        sources, targets = ({
            location: ranks[process]
            for location, process in side.items() if process in ranks
        } for side in (self.second_endpoints.source, self.second_endpoints.target))
        kept = []
        for request in requests:
            # Both ends of a copy are on one node.
            segments = [segment for segment in request.plan.segments if segment.target_rank in targets]
            if segments:
                kept.append(replace(request, plan=_with_segments(request.plan, segments)))
        return kept, TransferEndpoints(sources, targets)


@dataclass(eq=False)
class PreparedRelay:
    """Both calls of a relay, made by :meth:`RelayPlans.prepare`; :meth:`run` only moves data.

    It keeps every buffer it was prepared with allocated, so drop it before that memory should be freed, and prepare
    again after a buffer has moved.
    """
    _first: PreparedTransfer
    _second: Optional[PreparedTransfer]  # None where this process's node has no part in the second call
    _names: Sequence[str]
    _source_buffers: Mapping[str, Mapping[int, torch.Tensor]]
    _target_buffers: Mapping[str, Mapping[int, torch.Tensor]]
    _layout: Tuple

    def run(self,
            source_buffers: Optional[Mapping[str, Mapping[int, torch.Tensor]]] = None,
            target_buffers: Optional[Mapping[str, Mapping[int, torch.Tensor]]] = None) -> List[TransferStats]:
        """Move the batch again from the buffers' current contents, and return the stats of the calls made here.

        Collective; synchronous on return. If a buffer has moved on any process since ``prepare``, every process
        refuses before either call moves data, since the first call alone would leave the targets with only a part of
        the new values. The buffers compared are the given ones, rebuilt from the live state, or else those of
        ``prepare``, as in ``PreparedTransfer.run``.
        """
        sources = self._source_buffers if source_buffers is None else source_buffers
        targets = self._target_buffers if target_buffers is None else target_buffers
        try:
            moved = int(_buffer_layout(_whole_shards(self._names, sources, targets)) != self._layout)
        except (AttributeError, TypeError, RuntimeError):
            moved = 1
        self._first._check(moved)
        # Every process has now agreed to both calls, so neither needs a check of its own.
        stats = [self._first.run(check=False)]
        if self._second is not None:
            stats.append(self._second.run(check=False))
        return stats


def _whole_shards(names: Sequence[str], source_buffers: Mapping[str, Mapping[int, torch.Tensor]],
                  target_buffers: Mapping[str, Mapping[int, torch.Tensor]]) -> List[TransferRequest]:
    """Every buffer of both calls, for the checks that look at the buffers alone."""
    return [TransferRequest(name, None, source_buffers.get(name, {}), target_buffers.get(name, {})) for name in names]


def _refuse_together(error: Optional[str], group) -> None:
    """Raise on every process of ``group`` if one has an ``error``: one that raised alone would leave them waiting."""
    errors = [None] * dist.get_world_size(group=group)
    dist.all_gather_object(errors, error, group=group)
    for process, reason in enumerate(errors):
        if reason is not None:
            raise AffineTransferExecutionError(f'process {process} refused the relay before any data moved: {reason}')


def _with_segments(plan: TransferPlan, segments: Sequence[TransferSegment]) -> TransferPlan:
    return replace(plan, segments=tuple(segments), moved_elements=sum(segment.numel for segment in segments))


def plan_relay_transfers(pairs: Mapping[str, Tuple[ParamAffineMap, ParamAffineMap]],
                         nodes: Mapping[int, int],
                         limits: Optional[PlanBudget] = None,
                         *,
                         source_processes: Mapping[int, int],
                         target_processes: Mapping[int, int],
                         element_size: Optional[Mapping[str, int]] = None,
                         min_split_elements: int = 1 << 16,
                         min_split_bytes: Optional[int] = None,
                         replica_policy: Optional[ReplicaPolicy] = None) -> RelayPlans:
    """Plan every parameter of one sync through relay shards.

    ``pairs``, ``limits``, the process mappings and ``element_size`` are those of ``plan_transfers``, and ``nodes`` is
    the node of every process, as in ``affine_transfer_cost.node_route``. ``replica_policy`` picks the sources of the
    first plan, where ``min_split_bytes`` bounds the parts it may split a region into, as in ``plan_transfers``. The
    second one always reads the relay shard on the target's own node.
    """
    for process in (*source_processes.values(), *target_processes.values()):
        if process not in nodes:
            raise AffineTransferError(f'process {process} has no node')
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
        min_split_bytes=min_split_bytes,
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
    # A rank's relay shard is already in its place in that rank's target, so only the copies to other ranks move data.
    for name, plan in second.items():
        shards = relays[name].shards
        second[name] = _with_segments(
            plan, [segment for segment in plan.segments if shards[segment.source_rank].rank != segment.target_rank])
    return RelayPlans(first, second, relays, TransferEndpoints(source_processes, relay_processes),
                      TransferEndpoints(relay_processes, target_processes), dict(nodes))
