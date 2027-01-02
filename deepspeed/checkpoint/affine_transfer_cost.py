# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Estimate how long a set of affine transfers takes, and keep the cheapest way to run it.

Plans that move the same data can differ in time by more than 5x: which holder each target reads,
whether a node's copy crosses the network once and then spreads inside the node, how many rounds
the staging budget cuts each message into. A plan says what moves, and by the planner's guarantee
it is exact whichever holder it reads (``affine_transfer``). This module only prices plans, so
choosing between them never changes what arrives.

The model starts from the one of RFC #9026. ``execute_transfers`` runs a batch as rounds: in round ``k``,
each process posts its ``k``-th message to or from every peer in one ``batch_isend_irecv``, which
``schedule_transfers`` lists without running anything. Every byte of a message occupies resources
on its way, such as the sender's network send, the receiver's network receive, or the link between
two GPUs of a node. Each resource binds on its own, so a message takes the bytes of its most loaded
resource in that round over that resource's capacity, plus ``seconds_per_round``.

Around the messages, each process has a host that launches work and a device that does it in order. The
estimate follows both through the rounds, as the executor runs them:

- the host launches one copy for each region it packs, then posts the round's messages, which takes
  ``seconds_per_post`` and ``seconds_per_message`` for each one;
- the device makes the copies, at ``copy_capacity`` and ``device_seconds_per_region``, and the messages start
  once both sides have finished their earlier work;
- the receiver unpacks what it did not receive in place, and every ``ROUNDS_PER_WAIT`` rounds and after the
  last one, the host waits for its messages, which takes ``seconds_per_wait``.

Local copies come last. So the launches of one round overlap the bytes of the rounds before it, but a message
never leaves before its own regions are packed.

A one-shot call first takes ``seconds_per_call``, and ``seconds_per_segment`` for each segment of each distinct
plan, which every process turns into operations and digests. In the rounds it then takes ``seconds_per_region`` for
each region, to build its views and launch its copy; one sent or received in place needs the view too. A prepared
transfer
(``prepare_transfers``) validates, agrees, allocates and builds its views once, so each ``run`` pays
``seconds_per_run`` in place of ``seconds_per_call``, and ``seconds_per_run_region`` for each region it copies. By
default ``run`` also checks that no buffer has moved, which costs ``seconds_per_buffer`` for each buffer on the
process that holds the most. Built with ``copier=fused_copies``, it copies each list of regions in one launch of
``seconds_per_launch``: per round, one list for the packs and one for the unpacks, each across every peer, and one
list for the local copies.

A batch run with a ``TransferWindow`` copies the operations that touch a window shard in place. Each process
starts on its own as soon as its rounds and local copies are done, and all of them then wait at a barrier, which
takes ``seconds_per_window_barrier``. A process makes its copies one after another, each over the slowest resource
on its route plus ``device_seconds_per_region``, while its host launches them at the cost of a region each. A
resource that several processes copy over is also busy for all of their bytes, from when each of them starts. Both
use ``window_capacity`` (the message capacity when none is given), and each copy is routed from its source's process
to its target's and counted once, by the process that makes it. A fused stage makes a process's copies in one launch of
``seconds_per_launch``. A kernel makes those and the strided ones of any other stage, at ``kernel_window_capacity``
when it is given, since a kernel can be slower than the copy engine that moves a contiguous region.

Plain copies of contiguous regions to several peers can take longer than the same copies one at a time. On nodes of
four A100s with NVLink between each pair, a GPU that queued them one behind the other made those to one of its peers,
usually the last, at 39 GB/s instead of 94. ``seconds_per_last_peer_byte`` is what each contiguous byte copied to or
from the last peer takes on top of its ``window_capacity``. The copies a kernel makes did not slow down there, and on
A100s joined by NVSwitch neither kind did.

A window across hosts can also put data straight into another host's window. All of a process's puts go out in
one call, and the network carries them while the copies inside each host run. Those into one process take their
bytes over ``put_capacity`` on the busiest resource, which differs from a message's, plus ``seconds_per_put`` for
each put of the sender that makes the most. The copies that gather strided regions into one run come before a
process's puts, and those that spread it again after its peers' puts and its own window copies. The device makes
them at ``copy_capacity`` and ``device_seconds_per_region``, as it does those around a message.

The capacities and costs depend on the machine, the transport configuration and the executor, so
they are calibrated for each. Every rank must reach the same choice, because each rank runs its own
half of the chosen plan, so the model must be built from data every rank shares, never from a
rank-local measurement. A plan's one-time preparation is not priced here.
"""

import math
from dataclasses import dataclass
from typing import (TYPE_CHECKING, AbstractSet, Callable, Dict, Hashable, List, Mapping, Optional, Sequence, Set,
                    Tuple, Union)

from .affine import ParamAffineMap
from .affine_transfer import AffineTransferError, PlanBudget, ReplicaPolicy, TransferPlan, plan_transfers
from .affine_transfer_executor import (ROUNDS_PER_WAIT, ProcessSchedule, ScheduledRound, StagingBudget,
                                       TransferEndpoints, schedule_transfers)

if TYPE_CHECKING:
    from .affine_relay import RelayPlans

__all__ = [
    'TransferCostModel', 'TransferStage', 'PlanChoice', 'node_route', 'estimate_seconds', 'cheapest', 'cheapest_plans'
]

# A resource is a tuple whose first entry names its kind, such as ('network_send', 3).
Resource = Tuple[Hashable, ...]
Route = Callable[[int, int], Sequence[Resource]]

_INTRA_NODE_KINDS = ('device_send', 'device_receive', 'device_pair')


@dataclass(frozen=True)
class TransferCostModel:
    """The calibrated costs of one machine, transport configuration and executor.

    ``route(sender, receiver)`` names the resources that a message between two processes occupies.
    ``capacity`` gives bytes per second for every kind of resource a route names; a resource that no
    route names does not limit anything. ``copy_capacity`` is the bytes per second of the copies a device makes
    of its staged and local regions, which take no time for their bytes without it. ``seconds_per_run`` and
    ``seconds_per_run_region`` price prepared runs, and ``seconds_per_launch`` fused copies; a model
    calibrated without them refuses such stages rather than pricing them as free. ``window_capacity``
    gives bytes per second for copies through a window, by resource kind as ``capacity`` does; without
    it they move at ``capacity``. ``kernel_window_capacity`` replaces it for the copies a kernel makes, which are the
    fused and the strided ones. ``put_capacity`` does the same for puts to another host, and a model without it
    refuses them: priced at ``capacity``, a put would always look cheaper than the message it replaces.
    """
    route: Route
    capacity: Mapping[Hashable, float]
    seconds_per_call: float = 0.0
    seconds_per_round: float = 0.0
    seconds_per_region: float = 0.0
    seconds_per_run: Optional[float] = None
    seconds_per_run_region: Optional[float] = None
    seconds_per_buffer: float = 0.0
    seconds_per_launch: Optional[float] = None
    window_capacity: Optional[Mapping[Hashable, float]] = None
    seconds_per_window_barrier: float = 0.0
    put_capacity: Optional[Mapping[Hashable, float]] = None
    seconds_per_put: float = 0.0
    seconds_per_segment: float = 0.0
    seconds_per_post: float = 0.0
    seconds_per_message: float = 0.0
    seconds_per_wait: float = 0.0
    device_seconds_per_region: float = 0.0
    copy_capacity: Optional[float] = None
    kernel_window_capacity: Optional[Mapping[Hashable, float]] = None
    seconds_per_last_peer_byte: float = 0.0

    def __post_init__(self):
        for name in ('capacity', 'window_capacity', 'kernel_window_capacity', 'put_capacity'):
            for kind, value in (getattr(self, name) or {}).items():
                if not _is_number(value) or not value > 0 or math.isinf(value):
                    raise AffineTransferError(f'{name.replace("_", " ")} of {kind!r} is {value!r}, not a positive '
                                              'finite number')
        copying = self.copy_capacity
        if copying is not None and (not _is_number(copying) or not copying > 0 or math.isinf(copying)):
            raise AffineTransferError(f'copy_capacity is {copying!r}, not a positive finite number')
        for name in ('seconds_per_call', 'seconds_per_round', 'seconds_per_region', 'seconds_per_run',
                     'seconds_per_run_region', 'seconds_per_buffer', 'seconds_per_launch',
                     'seconds_per_window_barrier', 'seconds_per_put', 'seconds_per_segment', 'seconds_per_post',
                     'seconds_per_message', 'seconds_per_wait', 'device_seconds_per_region',
                     'seconds_per_last_peer_byte'):
            value = getattr(self, name)
            if value is None and name in ('seconds_per_run', 'seconds_per_run_region', 'seconds_per_launch'):
                continue
            if not _is_number(value) or not value >= 0 or math.isinf(value):
                raise AffineTransferError(f'{name} is {value!r}, not a non-negative finite number')


@dataclass(frozen=True)
class TransferStage:
    """What one ``execute_transfers`` call is given, apart from the buffers.

    ``plans`` are in request order, since that order fixes how chunks are packed into rounds. With
    ``prepared``, the stage runs as ``PreparedTransfer.run`` instead, and with ``fused`` as well, on a
    prepared transfer built with ``copier=fused_copies``; where ``fused_copies`` falls back to one copy
    per region (a device without Triton), leave ``fused`` unset. ``window_locations`` describes a
    ``TransferWindow`` the call is given: per plan, the source and the target locations whose shards
    lie in it, as ``schedule_transfers`` takes them; ``window_direction`` is the window's ``direction``, and
    for one across hosts, ``window_hosts``, ``window_puts`` and ``window_pack_bytes`` are its ``hosts``, ``puts``
    and ``pack_bytes``.
    """
    plans: Sequence[TransferPlan]
    endpoints: TransferEndpoints
    element_size: int
    budget: StagingBudget = StagingBudget()
    prepared: bool = False
    fused: bool = False
    window_locations: Optional[Sequence[Tuple[AbstractSet[int], AbstractSet[int]]]] = None
    window_direction: str = 'pull'
    window_hosts: Optional[Sequence[int]] = None
    window_puts: Union[bool, str] = False
    window_pack_bytes: int = 0


@dataclass(frozen=True)
class PlanChoice:
    """The name of the cheapest candidate, and the estimate in seconds of every candidate."""
    name: str
    seconds: Mapping[str, float]


def node_route(nodes: Mapping[int, int],
               intra_node: Sequence[str] = ('device_send', 'device_receive'),
               network_cards: Optional[Mapping[int, Hashable]] = None) -> Route:
    """Route each message by the nodes of its two processes.

    Across nodes, a message occupies the sender's ``network_send`` and the receiver's
    ``network_receive``. Within a node, it occupies the kinds named in ``intra_node``:
    ``device_send`` and ``device_receive`` are each process's own link, as on NVSwitch, and
    ``device_pair`` is the link from the sender to the receiver, as with NVLink between two GPUs.

    ``network_cards`` is for nodes whose GPUs share a network card. It gives the card of each process, by any name
    that tells the cards of one node apart. A message across nodes then also occupies the ``card_send`` of the
    sender's card and the ``card_receive`` of the receiver's, which are shared by all the processes of that card.
    """
    nodes = dict(nodes)
    intra_node = tuple(intra_node)
    cards = None if network_cards is None else dict(network_cards)
    for kind in intra_node:
        if kind not in _INTRA_NODE_KINDS:
            raise AffineTransferError(f'unknown intra-node resource {kind!r}; expected one of {_INTRA_NODE_KINDS}')

    def route(sender: int, receiver: int) -> Tuple[Resource, ...]:
        for process in (sender, receiver):
            if process not in nodes:
                raise AffineTransferError(f'process {process} has no node')
        if nodes[sender] != nodes[receiver]:
            across = (('network_send', sender), ('network_receive', receiver))
            if cards is None:
                return across
            for process in (sender, receiver):
                if process not in cards:
                    raise AffineTransferError(f'process {process} has no network card')
            return across + (('card_send', nodes[sender], cards[sender]),
                             ('card_receive', nodes[receiver], cards[receiver]))
        resources = []
        for kind in intra_node:
            if kind == 'device_send':
                resources.append((kind, sender))
            elif kind == 'device_receive':
                resources.append((kind, receiver))
            else:
                resources.append((kind, sender, receiver))
        return tuple(resources)

    return route


def estimate_seconds(stages: Sequence[TransferStage], model: TransferCostModel) -> float:
    """The model's time for running ``stages`` one after another, each as one ``execute_transfers`` call.

    A two-stage relay is two stages. The executor does not overlap them, so neither does the estimate.
    """
    return sum(_call_seconds(stage, model) for stage in stages)


def cheapest(candidates: Mapping[str, Sequence[TransferStage]], model: TransferCostModel) -> PlanChoice:
    """Estimate every candidate and keep the cheapest.

    Each candidate is a way to run the same move, as the stages ``estimate_seconds`` takes. A tie goes
    to the name that sorts first, so every rank that is given the same candidates chooses the same one.
    """
    if not candidates:
        raise AffineTransferError('there is no candidate to choose from')
    for name in candidates:
        if not isinstance(name, str):
            raise AffineTransferError(f'candidate names must be strings, got {name!r}')
    seconds = {name: estimate_seconds(candidates[name], model) for name in sorted(candidates)}
    name = min(seconds, key=lambda name: (seconds[name], name))
    return PlanChoice(name=name, seconds=seconds)


def cheapest_plans(pairs: Mapping[str, Tuple[ParamAffineMap, ParamAffineMap]],
                   model: TransferCostModel,
                   policies: Mapping[str, ReplicaPolicy],
                   *,
                   source_processes: Mapping[int, int],
                   target_processes: Mapping[int, int],
                   element_size: int,
                   budget: StagingBudget = StagingBudget(),
                   limits: Optional[PlanBudget] = None,
                   min_split_bytes: Optional[int] = None,
                   order: Optional[Sequence[str]] = None,
                   nodes: Optional[Mapping[int, int]] = None,
                   prepared: bool = False,
                   fused: bool = False) -> Tuple[Union[Dict[str, TransferPlan], 'RelayPlans'], PlanChoice]:
    """Plan one move with each replica policy, and keep the plans the model prices cheapest.

    Each policy plans the whole move with ``plan_transfers``, which checks every answer, so when the
    replicas agree every candidate moves the same data. Each is then priced as one
    ``execute_transfers`` call, rounds and copy launches included, which a policy such as
    ``affine_replica_policy.least_time`` does not see.
    ``element_size`` is the bytes per element of every parameter, since one call moves one dtype.
    ``order`` is the order in which the caller hands the parameters to ``execute_transfers``, because
    that order packs their chunks into rounds; it defaults to ``sorted(pairs)``. Every rank must pass the
    same arguments, so that every rank keeps the same plans.

    With ``nodes``, the node of every process, each policy also plans a relay with
    ``affine_relay.plan_relay_transfers``, which sends a block across the network once for each node that needs it. It
    is named after its policy, as in ``'least_time+relay'``. Where no node needs a block twice there is none, since it
    would be the direct plan again. Pass ``nodes`` only when ``RelayPlans.prepare`` can take the targets, which must
    not share memory with each other or with a source.

    ``prepared`` and ``fused`` say how the calls will run, as in ``TransferStage``. A relay runs prepared.

    Returns the chosen plans and the ``PlanChoice`` with every candidate's estimate. The plans are a dictionary by
    parameter name, or the ``RelayPlans`` when a relay is the cheapest.
    """
    names = sorted(pairs) if order is None else list(order)
    if sorted(names) != sorted(pairs):
        raise AffineTransferError(f'order {names} must name every parameter of pairs exactly once')
    endpoints = TransferEndpoints(source=source_processes, target=target_processes)
    sizes = {name: element_size for name in pairs}
    plans_of: Dict[str, Union[Dict[str, TransferPlan], 'RelayPlans']] = {}
    candidates: Dict[str, Sequence[TransferStage]] = {}
    for candidate, policy in policies.items():
        plans = plan_transfers(pairs,
                               limits,
                               source_processes=source_processes,
                               target_processes=target_processes,
                               element_size=sizes,
                               min_split_bytes=min_split_bytes,
                               replica_policy=policy)
        plans_of[candidate] = plans
        candidates[candidate] = [
            TransferStage([plans[name] for name in names],
                          endpoints,
                          element_size,
                          budget,
                          prepared=prepared,
                          fused=fused)
        ]
    if nodes is not None:
        from .affine_relay import plan_relay_transfers  # affine_relay imports this module
        for policy_name, policy in policies.items():
            candidate = f'{policy_name}+relay'
            if candidate in policies:
                raise AffineTransferError(f'policy {candidate!r} has the name of the relay of {policy_name!r}')
            relay = plan_relay_transfers(pairs,
                                         nodes,
                                         limits,
                                         source_processes=source_processes,
                                         target_processes=target_processes,
                                         element_size=sizes,
                                         min_split_bytes=min_split_bytes,
                                         replica_policy=policy)
            if relay.relays:
                plans_of[candidate] = relay
                candidates[candidate] = relay.stages(element_size, budget, prepared=prepared, fused=fused)
    choice = cheapest(candidates, model)
    return plans_of[choice.name], choice


def _call_seconds(stage: TransferStage, model: TransferCostModel) -> float:
    if stage.fused and not stage.prepared:
        raise AffineTransferError('fused copies need a prepared transfer, so a fused stage must be prepared')
    if stage.prepared and model.seconds_per_run is None:
        raise AffineTransferError('the model has no seconds_per_run, so it cannot price a prepared run')
    if stage.fused and model.seconds_per_launch is None:
        raise AffineTransferError('the model has no seconds_per_launch, so it cannot price fused copies')
    if stage.prepared and not stage.fused and model.seconds_per_run_region is None:
        raise AffineTransferError('the model has no seconds_per_run_region, so it cannot price the copies of a '
                                  'prepared run')
    region_seconds = model.seconds_per_run_region if stage.prepared else model.seconds_per_region
    schedules = schedule_transfers(stage.plans,
                                   stage.endpoints,
                                   stage.budget,
                                   stage.element_size,
                                   window_locations=stage.window_locations,
                                   window_direction=stage.window_direction,
                                   window_hosts=stage.window_hosts,
                                   window_puts=stage.window_puts,
                                   window_pack_bytes=stage.window_pack_bytes)

    if stage.prepared:
        call_seconds = model.seconds_per_run + _most_buffers(stage) * model.seconds_per_buffer
    else:
        # Requests that share a plan object share this work, as they do in the executor.
        distinct_plans = {id(plan): plan for plan in stage.plans}.values()
        segments = sum(len(plan.segments) for plan in distinct_plans)
        call_seconds = model.seconds_per_call + segments * model.seconds_per_segment
    finished = _move_seconds(stage, model, schedules, region_seconds)
    if any(schedule.window_copy_chunks or schedule.window_puts for schedule in schedules.values()):
        finished = _window_seconds(stage, model, schedules, region_seconds, finished)
    return call_seconds + max(finished.values(), default=0.0)


@dataclass
class _Clock:
    """When one process's host is free to launch more work, and when its device has done what was launched."""
    host: float = 0.0
    device: float = 0.0

    @property
    def done(self) -> float:
        return max(self.host, self.device)

    def copy(self, launch_seconds: float, device_seconds: float) -> None:
        # The device starts with the first copy launched, while the host is still launching the others.
        self.device = self.done + device_seconds
        self.host += launch_seconds


def _move_seconds(stage: TransferStage, model: TransferCostModel, schedules: Mapping[int, ProcessSchedule],
                  region_seconds: Optional[float]) -> Dict[int, float]:
    """When each process has finished its rounds and its local copies, in the order ``_run_rounds`` makes them."""

    def copy_all(process: int, regions: int, elements: int) -> None:
        if regions:
            launch_seconds = _list_seconds(stage, model, regions, region_seconds)
            clocks[process].copy(launch_seconds, _device_copy_seconds(stage, model, regions, elements))

    clocks = {process: _Clock() for process in schedules}
    round_counts = {process: _round_count(schedule) for process, schedule in schedules.items()}
    for index in range(max(round_counts.values(), default=0)):
        active = [process for process, count in round_counts.items() if index < count]
        sends = {process: _messages(schedules[process].sends, index) for process in active}
        receives = {process: _messages(schedules[process].receives, index) for process in active}

        # The sender and the receiver both list a message, so the senders' side counts each byte once.
        loads: Dict[Resource, int] = {}
        for process in active:
            for peer, message in sends[process].items():
                for resource in model.route(process, peer):
                    loads[resource] = loads.get(resource, 0) + message.elements * stage.element_size

        for process in active:
            messages = list(sends[process].values()) + list(receives[process].values())
            clock = clocks[process]
            if not stage.prepared:
                clock.host += region_seconds * sum(message.chunks for message in messages if message.direct)
            copy_all(process, *_staged(sends[process]))
            clock.host += model.seconds_per_post + len(messages) * model.seconds_per_message

        # A process's messages start once it and all its peers of this round are ready, and take the slowest one.
        ready = {process: clocks[process].done for process in active}
        for process in active:
            routes = [model.route(process, peer) for peer in sends[process]]
            routes += [model.route(peer, process) for peer in receives[process]]
            slowest = max((loads[resource] / _capacity(model, resource) for route in routes for resource in route),
                          default=0.0)
            start = max(ready[other] for other in (process, *sends[process], *receives[process]))
            clocks[process].device = start + model.seconds_per_round + slowest

        for process in active:
            copy_all(process, *_staged(receives[process]))
            if (index + 1) % ROUNDS_PER_WAIT == 0 or index + 1 == round_counts[process]:
                clocks[process].host = clocks[process].done + model.seconds_per_wait

    for process, schedule in schedules.items():
        copy_all(process, schedule.local_copy_chunks, schedule.local_copy_elements)
    return {process: clock.done for process, clock in clocks.items()}


def _round_count(schedule: ProcessSchedule) -> int:
    return max((len(rounds) for rounds in (*schedule.sends.values(), *schedule.receives.values())), default=0)


def _messages(rounds_by_peer: Mapping[int, Sequence[ScheduledRound]], index: int) -> Dict[int, ScheduledRound]:
    """Each peer's message in round ``index``."""
    return {peer: rounds[index] for peer, rounds in rounds_by_peer.items() if index < len(rounds)}


def _staged(messages: Mapping[int, ScheduledRound]) -> Tuple[int, int]:
    """The regions and elements copied between the buffers and the staging arena for these messages."""
    staged = [message for message in messages.values() if not message.direct]
    return sum(message.chunks for message in staged), sum(message.elements for message in staged)


def _most_buffers(stage: TransferStage) -> int:
    """The buffers of the process that holds the most, of those the plans read or write."""
    buffers: Dict[int, Set[Tuple[int, str, int]]] = {}
    for item, plan in enumerate(stage.plans):
        for segment in plan.segments:
            source, target = segment.source_rank, segment.target_rank
            buffers.setdefault(stage.endpoints.source[source], set()).add((item, 'source', source))
            buffers.setdefault(stage.endpoints.target[target], set()).add((item, 'target', target))
    return max((len(held) for held in buffers.values()), default=0)


def _window_seconds(stage: TransferStage, model: TransferCostModel, schedules: Mapping[int, ProcessSchedule],
                    region_seconds: Optional[float], finished: Mapping[int, float]) -> Dict[int, float]:
    """When each process leaves the barrier that ends its window copies and puts, given when it could start them."""

    def list_seconds(regions: int) -> float:
        return _list_seconds(stage, model, regions, region_seconds)

    def pack_seconds(regions: int, elements: int) -> float:
        # The device copies while the host is still launching.
        return max(list_seconds(regions), _device_copy_seconds(stage, model, regions, elements))

    # Only the barrier orders the processes: each packs and copies as soon as its own rounds are done.
    started = {
        process: finished[process] + pack_seconds(schedule.window_packs, schedule.window_packed_elements)
        for process, schedule in schedules.items()
    }
    copied = dict(started)
    # Per resource, how long each process that copies over it would take on its own.
    busy: Dict[Resource, Dict[int, float]] = {}
    for process, schedule in schedules.items():
        # Each copy is listed once, by the process that makes it, and crosses from its source's process
        # to its target's.
        copies = [(peer, process, elements) for peer, elements in schedule.window_reads.items()]
        copies += [(process, peer, elements) for peer, elements in schedule.window_writes.items()]
        copier_seconds = 0.0
        for sender, receiver, elements in copies:
            plain = 0 if stage.fused else schedule.window_contiguous.get((sender, receiver), 0)
            crossing = {
                resource:
                _crossing_seconds(model, resource, plain * stage.element_size, (elements - plain) * stage.element_size)
                for resource in model.route(sender, receiver)
            }
            for resource, seconds in crossing.items():
                users = busy.setdefault(resource, {})
                users[process] = users.get(process, 0.0) + seconds
            copier_seconds += max(crossing.values(), default=0.0)
        if not stage.fused:
            copier_seconds += schedule.window_copy_chunks * model.device_seconds_per_region
            copier_seconds += _last_peer_elements(schedule) * stage.element_size * model.seconds_per_last_peer_byte
        copied[process] += max(copier_seconds, list_seconds(schedule.window_copy_chunks))

    for users in busy.values():
        for process, end in _shared_ends(users, started).items():
            copied[process] = max(copied[process], end)

    landed = _landed_seconds(stage, model, schedules, started)
    ended = max(
        max(copied[process], landed.get(process, 0.0)) +
        pack_seconds(schedule.window_unpacks, schedule.window_unpacked_elements)
        for process, schedule in schedules.items())
    return dict.fromkeys(schedules, ended + model.seconds_per_window_barrier)


def _shared_ends(users: Mapping[int, float], started: Mapping[int, float]) -> Dict[int, float]:
    """When each process is done with a resource that the processes using it at any one time share equally.

    ``users`` is how long each process would take on its own.
    """
    left = dict(users)
    ends = {}
    now = 0.0
    while left:
        using = [process for process in left if started[process] <= now]
        joins = min((started[process] for process in left if started[process] > now), default=math.inf)
        if not using:
            now = joins
            continue
        first = min(using, key=left.get)
        first_ends = now + left[first] * len(using)
        until = min(first_ends, joins)
        for process in using:
            left[process] -= (until - now) / len(using)
        if first_ends <= joins:
            ends[first] = first_ends
            del left[first]
        now = until
    return ends


def _crossing_seconds(model: TransferCostModel, resource: Resource, plain_bytes: int, kernel_bytes: int) -> float:
    """How long window copies of these many bytes occupy ``resource``."""
    seconds = 0.0
    if plain_bytes:
        seconds += plain_bytes / _window_capacity(model, resource)
    if kernel_bytes:
        seconds += kernel_bytes / _kernel_window_capacity(model, resource)
    return seconds


def _last_peer_elements(schedule: ProcessSchedule) -> int:
    """The contiguous elements copied to or from the last peer, when a process makes such copies with several."""
    by_peer: Dict[int, int] = {}
    for (sender, receiver), elements in schedule.window_contiguous.items():
        peer = receiver if sender == schedule.process else sender
        by_peer[peer] = by_peer.get(peer, 0) + elements
    return list(by_peer.values())[-1] if len(by_peer) > 1 else 0


def _list_seconds(stage: TransferStage, model: TransferCostModel, regions: int,
                  region_seconds: Optional[float]) -> float:
    """The launches of one list of region copies: one when fused, and one per region otherwise."""
    if not regions:
        return 0.0
    return model.seconds_per_launch if stage.fused else regions * region_seconds


def _device_copy_seconds(stage: TransferStage, model: TransferCostModel, regions: int, elements: int) -> float:
    """How long a device takes for one list of region copies within its own memory."""
    seconds = 0.0 if stage.fused else regions * model.device_seconds_per_region
    if model.copy_capacity is not None:
        seconds += elements * stage.element_size / model.copy_capacity
    return seconds


def _landed_seconds(stage: TransferStage, model: TransferCostModel, schedules: Mapping[int, ProcessSchedule],
                    started: Mapping[int, float]) -> Dict[int, float]:
    """When the last put into each process's window has landed. All puts are under way at once."""
    senders: Dict[int, List[int]] = {}
    loads: Dict[Resource, int] = {}
    for process, schedule in schedules.items():
        for peer, elements in schedule.window_puts.items():
            senders.setdefault(peer, []).append(process)
            for resource in model.route(process, peer):
                loads[resource] = loads.get(resource, 0) + elements * stage.element_size

    landed = {}
    for receiver, putting in senders.items():
        begun = max(started[sender] for sender in putting)
        routes = [model.route(sender, receiver) for sender in putting]
        slowest = max((loads[resource] / _put_capacity(model, resource) for route in routes for resource in route),
                      default=0.0)
        most_puts = max(schedules[sender].window_put_runs for sender in putting)
        landed[receiver] = begun + slowest + most_puts * model.seconds_per_put
    return landed


def _capacity(model: TransferCostModel, resource: Resource) -> float:
    kind = resource[0]
    if kind not in model.capacity:
        raise AffineTransferError(f'resource {resource!r} is routed, but the model has no capacity for {kind!r}')
    return model.capacity[kind]


def _window_capacity(model: TransferCostModel, resource: Resource) -> float:
    if model.window_capacity is None:
        return _capacity(model, resource)
    kind = resource[0]
    if kind not in model.window_capacity:
        raise AffineTransferError(f'resource {resource!r} is copied through a window, but the model has no window '
                                  f'capacity for {kind!r}')
    return model.window_capacity[kind]


def _kernel_window_capacity(model: TransferCostModel, resource: Resource) -> float:
    if model.kernel_window_capacity is None:
        return _window_capacity(model, resource)
    kind = resource[0]
    if kind not in model.kernel_window_capacity:
        raise AffineTransferError(f'resource {resource!r} is copied through a window, but the model has no kernel '
                                  f'window capacity for {kind!r}')
    return model.kernel_window_capacity[kind]


def _put_capacity(model: TransferCostModel, resource: Resource) -> float:
    if model.put_capacity is None:
        raise AffineTransferError('the model has no put_capacity, so it cannot price puts to another host')
    kind = resource[0]
    if kind not in model.put_capacity:
        raise AffineTransferError(f'resource {resource!r} carries puts, but the model has no put capacity for '
                                  f'{kind!r}')
    return model.put_capacity[kind]


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)
