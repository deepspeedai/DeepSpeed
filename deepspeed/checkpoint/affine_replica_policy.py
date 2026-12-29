# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Replica policies for ``affine_transfer.plan_transfers``.

A policy takes every ``ReplicaRequest`` of one sync and returns one answer per request: the
location of a validated holder, or ``ReplicaPart``\\ s that cut the request along axis 0. The planner
checks every answer before it emits a segment, so a policy decides only where data is read from;
what arrives is fixed by the maps. Policies live here, not in the planner, so cost-aware ones can
grow without the planner growing with them.

A policy that keeps state across syncs can be any callable object; the planner holds none. Its
answers must agree across every rank of a sync, so cost inputs must come from data every rank
shares, never from a rank-local measurement.
"""

from typing import Callable, Dict, Hashable, List, Optional, Sequence, Tuple

from .affine_transfer import (AffineTransferError, ReplicaAnswer, ReplicaPart, ReplicaPolicy, ReplicaRequest,
                              ReplicaSelectionRequest)

__all__ = ['first_holder', 'least_time', 'local_first_least_loaded', 'per_request']

ReplicaSelector = Callable[[ReplicaSelectionRequest], int]


def first_holder(requests: Sequence[ReplicaRequest]) -> List[ReplicaAnswer]:
    """The lowest holder location for every request, which is what ``plan_transfer`` does by default."""
    return [request.candidates[0].source_rank for request in requests]


def local_first_least_loaded(requests: Sequence[ReplicaRequest]) -> List[ReplicaAnswer]:
    """Read locally when the target's own process holds the region, otherwise from the least loaded holder.

    Load is what a sending process has been assigned so far in this batch: bytes when the requests
    carry them, elements otherwise. Requests with a single holder count, since that load cannot
    move, and local copies do not, since they use no link. Without process mappings a local copy
    cannot be recognised, so each holder location counts as its own sender. Ties go to the lowest
    location and requests arrive in the planner's fixed order, so the answer is deterministic. Nothing
    is split.
    """
    load: Dict[Hashable, int] = {}
    answers: List[ReplicaAnswer] = []
    for request in requests:
        local = [
            candidate.source_rank for candidate, process in zip(request.candidates, request.candidate_processes)
            if process is not None and process == request.target_process
        ]
        if local:
            answers.append(min(local))
            continue

        def sender(index: int) -> Hashable:
            process = request.candidate_processes[index]
            if process is not None:
                return ('process', process)
            return ('location', request.candidates[index].source_rank)

        chosen = min(range(len(request.candidates)),
                     key=lambda index: (load.get(sender(index), 0), request.candidates[index].source_rank))
        size = request.bytes if request.bytes is not None else request.numel
        load[sender(chosen)] = load.get(sender(chosen), 0) + size
        answers.append(request.candidates[chosen].source_rank)
    return answers


def least_time(model, *, min_split_bytes: Optional[int] = None) -> ReplicaPolicy:
    """Read each region from the holder whose links the cost model expects to finish soonest.

    ``model`` is an ``affine_transfer_cost.TransferCostModel``: its ``route`` names the resources a
    message between two processes occupies, which is where the topology enters, and its capacities say
    how fast each one drains. It must be built from data every rank shares. The requests must carry
    processes and bytes, so ``plan_transfers`` needs ``source_processes``, ``target_processes`` and
    ``element_size``.

    A resource's time is the bytes assigned to it so far over its capacity. Regions that only one
    process holds are assigned first, since that load cannot move. The others go largest first, each to
    the holder after which the resources it touches finish soonest; among equal finishes, to the one
    that leaves those resources least loaded, then to the sender assigned fewer bytes so far, whose copies
    the model does not price, then to the one with fewer remote senders, then to the lowest location. A
    holder on the target's own process occupies no resource and sends no message, so a local copy always
    wins, and the locations of one process count as one sender. Only link bandwidth is estimated here,
    not rounds or copy launches; ``affine_transfer_cost.cheapest_plans`` prices those on whole plans.

    With ``min_split_bytes``, a region of two or more rows may also be cut along axis 0 into ``m``
    near-equal parts, read from the ``m`` holders that would finish its whole read soonest, when that
    finishes sooner than any single read. No part is smaller than ``min_split_bytes``; pass the same
    value to ``plan_transfers``. A cut that finishes no sooner is never taken, as when every part would
    queue on the receiver's one link, since it only adds copies.
    """
    if min_split_bytes is not None and (type(min_split_bytes) is not int or min_split_bytes <= 0):
        raise AffineTransferError(f'min_split_bytes is {min_split_bytes!r}, not a positive int')
    from .affine_transfer_cost import _capacity

    def policy(requests: Sequence[ReplicaRequest]) -> List[ReplicaAnswer]:
        for request in requests:
            if request.target_process is None or None in request.candidate_processes or request.bytes is None:
                raise AffineTransferError('least_time needs source_processes, target_processes and element_size '
                                          'passed to plan_transfers')
        load: Dict[Hashable, int] = {}
        # Bytes each process sends. A sender's copies queue on it even where the model sees separate links, so
        # these break the ties the model leaves.
        sent: Dict[int, int] = {}

        def added_load(parts: Sequence[Tuple[int, int]], target_process: int) -> Dict[Hashable, int]:
            added: Dict[Hashable, int] = {}
            for process, size in parts:
                # A copy on the target's own process uses no link.
                routed = () if process == target_process else model.route(process, target_process)
                for resource in routed:
                    added[resource] = added.get(resource, 0) + size
            return added

        def score(added: Dict[Hashable, int], parts: int, senders: Sequence[int]) -> Tuple:
            times = []
            for resource, size in added.items():
                times.append((load.get(resource, 0) + size) / _capacity(model, resource))
            times.sort(reverse=True)
            finish = times[0] if times else 0.0
            busiest_sender = max((sent.get(process, 0) for process in senders), default=0)
            # A route through no resource ties a remote read with a local copy, which sends no message.
            return (finish, parts, tuple(times), busiest_sender, len(senders))

        def assign(added: Dict[Hashable, int], parts: Sequence[Tuple[int, int]], target_process: int) -> None:
            for resource, size in added.items():
                load[resource] = load.get(resource, 0) + size
            for process, size in parts:
                if process != target_process:
                    sent[process] = sent.get(process, 0) + size

        def spreads(request: ReplicaRequest, ranked: Sequence[Tuple[int, int]]) -> List[Tuple]:
            # ``ranked`` lists each sender's (location, process), best single read first.
            rows = request.shape[0]
            row_bytes = request.bytes // rows
            options = []
            for count in range(2, min(len(ranked), rows) + 1):
                base, extra = divmod(rows, count)
                # Parts only shrink as the count grows.
                if base * row_bytes < min_split_bytes:
                    break
                chosen = sorted(ranked[:count])
                parts, answer = [], []
                start = request.logical_origin[0]
                for position, (location, process) in enumerate(chosen):
                    height = base + 1 if position < extra else base
                    parts.append((process, height * row_bytes))
                    answer.append(
                        ReplicaPart((start, ) + request.logical_origin[1:], (height, ) + request.shape[1:], location))
                    start += height
                added = added_load(parts, request.target_process)
                locations = tuple(location for location, _ in chosen)
                senders = [process for _, process in chosen if process != request.target_process]
                options.append((score(added, count, senders), locations, answer, added, parts))
            return options

        senders = []
        for request in requests:
            lowest: Dict[int, int] = {}
            for candidate, process in zip(request.candidates, request.candidate_processes):
                lowest[process] = min(lowest.get(process, candidate.source_rank), candidate.source_rank)
            senders.append(lowest)

        answers: List[Optional[ReplicaAnswer]] = [None] * len(requests)
        movable = []
        for index, (request, lowest) in enumerate(zip(requests, senders)):
            if len(lowest) == 1:
                ((process, location), ) = lowest.items()
                parts = [(process, request.bytes)]
                assign(added_load(parts, request.target_process), parts, request.target_process)
                answers[index] = location
            else:
                movable.append(index)

        for index in sorted(movable, key=lambda index: (-requests[index].bytes, index)):
            request = requests[index]
            options = []
            singles = []
            for process, location in senders[index].items():
                parts = [(process, request.bytes)]
                added = added_load(parts, request.target_process)
                remote = [] if process == request.target_process else [process]
                option = (score(added, 1, remote), (location, ), location, added, parts)
                options.append(option)
                singles.append((option[:2], location, process))
            if min_split_bytes is not None and request.shape and request.shape[0] >= 2:
                singles.sort()
                ranked = [(location, process) for _, location, process in singles]
                options.extend(spreads(request, ranked))
            _, _, answer, added, parts = min(options, key=lambda option: option[:2])
            assign(added, parts, request.target_process)
            answers[index] = answer
        return answers

    return policy


def per_request(selector: ReplicaSelector) -> ReplicaPolicy:
    """Run a ``plan_transfer``-style ``replica_selector`` as a batch policy.

    As in ``plan_transfer``, the selector is consulted only where a region has several holders, and
    it sees each request on its own.
    """

    def policy(requests: Sequence[ReplicaRequest]) -> List[ReplicaAnswer]:
        answers: List[ReplicaAnswer] = []
        for request in requests:
            if len(request.candidates) == 1:
                answers.append(request.candidates[0].source_rank)
                continue
            answers.append(
                selector(
                    ReplicaSelectionRequest(target_rank=request.target_location,
                                            logical_origin=request.logical_origin,
                                            shape=request.shape,
                                            target_offset=request.target_offset,
                                            target_strides=request.target_strides,
                                            candidates=request.candidates)))
        return answers

    return policy
