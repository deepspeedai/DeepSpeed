# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Move a parameter between two shardings by executing a plan from ``affine_transfer``.

The plan names, for each copy, a region of one source shard and the region of one target shard that
should receive it. This module turns those names into data movement: pack out of the source buffer,
across a transport group, through a staging buffer, and into the target buffer. The full logical
parameter is never formed anywhere, which was the point of planning instead of converting.

Three things are deliberately not decided here.

*Endpoints.* Which process actually holds a plan location is supplied by the caller. The plan's two
rank namespaces are not one world size: a source rank 0 has no claim to be the process that is target
rank 0, and folding the two together is how a transfer reads one rank's shard as another's.

*Budget.* How many bytes may be in flight is the caller's, because what fits depends on what else is
resident on the device. A budget that is exhausted is an error, never a silently larger transfer.

*Dtype.* Passed in rather than read from the buffers, because a process that holds no buffer at all
still has to reach the same conclusion as the ones that do -- see ``plan_digest``.

The protocol is: agree on a digest of the schedule before any communication, then work in rounds. In
each round every rank arms all of its receives first and only then posts its sends, so two ranks that
each have something for the other cannot both be waiting on the other's send. That ordering is the
entire deadlock argument, and it only holds because the digest made every rank compute the same
rounds. Returns only once every payload it posted has landed, so a caller can read the target buffers
as soon as it is given control.

Staging is an artifact of the current transport, not of affine transfer. Torch point-to-point
operations move one contiguous tensor per peer per message, so a round whose regions are strided or come
from several segments is packed through a per-peer arena, and ``StagingBudget`` bounds that arena; a
round that is one region already contiguous in its buffer is sent or received in place.
A zero-copy transport such as GPUDirect RDMA would instead take each round's ``(offset, length)`` pairs
as a scatter/gather list over registered memory: that removes the arena copy, but needs a registration
lifetime this API has no place for. Expect the wire contract -- one packed message per peer per round --
to change when such a path lands.

``TransferWindow`` is that registration for peers that can address each other's memory (one node over
PCIe, NVLink or Xe Link). Buffers carved from a window are published to the group, and an operation whose
source or target lies in a window is copied in place by one process -- the target pulls, or the source
pushes -- with no staging, no peer message and no budget. Everything else keeps the protocol above.
Processes on different hosts may not map each other's windows. A window whose group spans hosts is
registered with *CCL instead: processes that map each other still copy in place, and operations between
them and the rest are staged -- or, if the window allows puts, an operation whose source and target are
both packed regions of window shards is a one-sided put from the source, adjacent ones coalesced.

One device per process, with explicit transport-group rank bindings, synchronous on return. No CUDA graphs, no overlap with compute,
and ``copy_`` for every region by default: graphs and overlap change the schedule, which is the last thing
a first version of a data mover should be perturbing. A prepared transfer may replace how a round's
copies run (``prepare_transfers(..., copier=affine_transfer_copy.fused_copies)``), never which regions it
copies or how rounds are ordered.

Host residency is the one thing the wire never sees. A buffer may live in host memory -- a CPU-offloaded
optimizer state -- next to a transport on the device. A region in host memory is then staged through the
peer-direction arena like any other region, and the copies that fill or empty the arena cross the bus:
out of the host into the arena before a send, out of the arena into the host after a receive. The arena
is the only staging there is, and the budget bounds it, so the host crossing allocates no host memory and
never holds more than ``bytes_per_peer`` bytes per active peer per direction; the copies themselves are
``copy_`` without ``non_blocking``, which orders them on the caller's stream and returns only when the
host buffer may be reused again. A host transport (a CPU device or a process group on the host) sends
host regions in place like any other.
"""

import contextlib
import gc
import hashlib
import math
import socket
import sys
import weakref
import zlib
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from itertools import count, product
from typing import AbstractSet, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch
from deepspeed.accelerator import get_accelerator

from .affine_geometry import address_range, dot
from .affine_transfer import TransferPlan, TransferSegment

__all__ = [
    'AffineTransferExecutionError', 'TransferEndpoints', 'StagingBudget', 'TransferStats', 'TransferRequest',
    'plan_digest', 'execute_transfer', 'execute_transfers', 'prepare_transfers', 'PreparedTransfer', 'ScheduledRound',
    'ProcessSchedule', 'schedule_transfers', 'TransferWindow', 'NodeGroup', 'make_node_group'
]

# The host waits for the messages it has posted after this many rounds, and at the end of a move.
ROUNDS_PER_WAIT = 32


class AffineTransferExecutionError(ValueError):
    """Wrong enough that no data should have moved."""


@dataclass(frozen=True)
class TransferEndpoints:
    """Which process holds each location named by the plan. ``source`` covers source ranks, ``target``
    covers target ranks, and the two are separate mappings for the reason given above."""
    source: Mapping[int, int]
    target: Mapping[int, int]


@dataclass(frozen=True)
class StagingBudget:
    """Bytes a rank may stage per peer, in each direction, at one time.

    A property of the current torch point-to-point transport rather than of the plan; see the module
    docstring."""
    bytes_per_peer: int = 8 << 20


@dataclass(frozen=True)
class NodeGroup:
    """A process group for the messages between this process and some others, such as those of its node.

    ``processes`` are the members' ranks in the transfer's group, in the order of their ranks in ``group``.

    NCCL connects all pairs of a group through the same number of channels, the lowest that any pair needs. In a group
    that spans nodes, that can leave the GPUs of one node a part of what NVLink carries, and in a group of their own
    it does not. ``make_node_group`` builds one for each node.
    """
    processes: Tuple[int, ...]
    group: object


def make_node_group() -> Optional[NodeGroup]:
    """The group of this host's processes, or None when it has one process or there is only one host.

    Collective over the default world, whose ranks ``processes`` are: every process must call it, also one that gets
    None. It is for transfers over the default world.
    """
    import deepspeed.comm as dist
    names = [None] * dist.get_world_size()
    dist.all_gather_object(names, socket.gethostname())
    processes_by_host: Dict[str, List[int]] = {}
    for process, name in enumerate(names):
        processes_by_host.setdefault(name, []).append(process)
    mine = None
    if len(processes_by_host) > 1:
        for processes in processes_by_host.values():
            if len(processes) > 1:
                group = dist.new_group(processes)
                if dist.get_rank() in processes:
                    mine = NodeGroup(tuple(processes), group)
    return mine


@dataclass(frozen=True)
class TransferStats:
    segments: int
    chunks: int
    rounds: int
    local_copy_bytes: int
    sent_bytes: int
    received_bytes: int
    mapped_bytes: int = 0


class TransferWindow:
    """Device memory that every process of the transfer group can address.

    Construction is collective over ``group``; processes may ask for different ``nbytes`` and every window
    gets the largest. All processes must request the same ``puts`` mode, since it determines which
    collectives run during construction. Carve long-lived shards with ``tensor`` and pass the window to every call:
    registration is paid once, not per transfer. ``direction`` decides who copies when both the source
    and the target of an operation lie in a window; which one is faster depends on the interconnect, so
    it is the caller's.

    Pass the same window on every process or on none. Windows that disagree, a window passed on some
    processes only, bad window options on any process, and a process that cannot allocate its memory are
    refused on every process. A failure inside the rendezvous itself, or before the first put of a
    window across hosts, is not, and leaves the other processes waiting.

    A group whose processes are on more than one host needs torch symmetric memory from the accelerator's
    communication backend: the window is then allocated under that backend, which is process-wide, so it
    must be the first symmetric memory the process allocates. *CCL
    then reports which windows each process maps, which may span hosts that share a device-link domain
    such as NVLink; ``hosts`` names, per process, the first process of its domain. ``direction`` does not
    apply between domains: their operations are staged, unless ``puts`` lets the source put packed regions
    straight into the target's window. A process's puts go out in one *CCL group call, yet staging, which sends
    to all peers at once too, still won when every process sent to every process of the other host;
    puts won when each process sent to one peer or many small parameters. With ``pack_bytes``
    and ``puts=True``, operations between hosts that cannot be put as they lie -- strided, or outside a
    window -- are packed, per pair of processes, into that many bytes reserved at the end of every window,
    put as one run into the target's reserved bytes, and unpacked there; a pair that does not fit in
    either process's reserve is staged. ``puts='auto'``
    puts only from a process whose operations between hosts all go to one peer and carry at least
    ``AUTO_PUT_BYTES`` or ``AUTO_PUT_PARAMETERS`` parameters, and stages the rest. A put is also
    one-sided: an error after one is issued may leave its target shard partly
    written, and *CCL treats it as fatal to the communicator rather than something a transfer can roll back.
    """
    ALIGNMENT = 512
    AUTO_PUT_BYTES = 256 << 20
    AUTO_PUT_PARAMETERS = 64
    # The newest window identity this process has seen; see __init__.
    _created = 0
    # The memory of every window on this process that is still referenced, by its window or by a shard carved
    # from it, passed to a transfer or not; see _registered_locations.
    _live_spans: Dict[int, Tuple[torch.device, int, int]] = {}

    def __init__(self,
                 nbytes: int,
                 group: Optional[object] = None,
                 direction: str = 'pull',
                 puts: Union[bool, str] = False,
                 pack_bytes: int = 0):
        import deepspeed.comm as dist
        initialized = dist.is_initialized()
        rank = dist.get_rank() if initialized else 0
        if group is not None and callable(getattr(group, 'size', None)):
            world_size = group.size()
        elif initialized:
            world_size = dist.get_world_size(group=group)
        else:
            # No process group: one process, so nothing to agree on or to refuse collectively.
            world_size = 1
        device = get_accelerator().current_device_name()
        # Validate options locally before any collective: a rank that fails must still enter the first
        # gather so every process refuses together instead of entering different collectives.
        error = None
        try:
            if not isinstance(nbytes, int) or isinstance(nbytes, bool) or not 0 <= nbytes < 2**63:
                raise AffineTransferExecutionError('window nbytes must be a non-negative integer in the int64 range')
            if direction not in ('pull', 'push'):
                raise AffineTransferExecutionError("window direction must be 'pull' or 'push'")
            _check_window_options(puts, pack_bytes)
            # A staged window skips the probe, and only auto can continue after a failed probe.
            mode = 2 if puts == 'auto' else int(puts)
        except Exception as caught:
            error = caught
            print(f'[transfer] rank {rank} refused the window: {caught}', file=sys.stderr, flush=True)
        if not (initialized and world_size > 1):
            if error is not None:
                raise error
        # Symmetric memory needs one size on every process, while shard sizes differ between processes. The
        # same gather names the window's processes and gives it an identity the whole group shares, newer than
        # any window any of them made before, so that windows passed on different processes can be told apart.
        # A negative mode reports a local error without encoding an invalid size in the gather.
        if error is not None:
            nbytes, pack_bytes, mode = 0, 0, -1
        local = torch.tensor([nbytes, pack_bytes, TransferWindow._created, rank, mode],
                             dtype=torch.int64,
                             device=device)
        if initialized and world_size > 1:
            seen = torch.empty((world_size, 5), dtype=torch.int64, device=device)
            dist.all_gather(list(seen.unbind(0)), local, group=group)
        else:
            seen = local.reshape(1, 5)
        sizes, packings, created, members, modes = zip(*seen.cpu().tolist())
        if -1 in modes:
            raise AffineTransferExecutionError(
                'a rank refused the window before it was built; no data moved') from error
        if len(set(modes)) != 1:
            raise AffineTransferExecutionError('processes disagree on the window puts mode')
        shards, packing = (-(-max(size) // self.ALIGNMENT) * self.ALIGNMENT for size in (sizes, packings))
        # The largest shard and reserve may come from different processes.
        if shards + packing >= 2**63:
            raise AffineTransferExecutionError('aligned window size exceeds the int64 range')
        self.group = group
        self.direction = direction
        self.identity = max(created) + 1
        TransferWindow._created = self.identity
        self.members = tuple(members)
        # The packing region follows the shards, at the same offset in every process's window.
        self.pack_start, self.pack_bytes = shards, packing
        self.nbytes = shards + packing
        names = [None] * world_size
        if initialized and world_size > 1:
            dist.all_gather_object(names, socket.gethostname(), group=group)
        else:
            names = [socket.gethostname()]
        # Per process, the first process that can map its window: what every process must agree on to tell
        # a put apart. Hostnames only pick the backend; *CCL then says which windows are mapped, which
        # also covers hosts that share a device-link domain such as NVLink.
        self.hosts = tuple(names.index(name) for name in names)
        backend = None
        effective_puts = puts
        # The rendezvous is collective, so agree that every process holds its memory before any enters it;
        # a process that cannot allocate then fails them all instead of leaving the others waiting.
        pool, failure = None, None
        try:
            if len(set(self.hosts)) > 1:
                # Puts go through the group's communicator, so the window's symmetric memory must come from
                # the same library. Torch refuses a name it has no symmetric memory for, and every process
                # then refuses the window below.
                backend = get_accelerator().communication_backend_name().upper()
            # Even an empty window needs storage for rendezvous and the one-byte put probe.
            # Keep that byte out of the capacity exposed by tensor().
            pool = dist.symm_mem_empty(max(self.nbytes, 1), torch.uint8, backend)
        except Exception as caught:
            failure = caught
            print(f'[transfer] rank {rank} could not allocate the window: {caught}', file=sys.stderr, flush=True)
        if initialized and world_size > 1:
            allocated = torch.tensor([pool is not None], dtype=torch.int64, device=device)
            everyone = torch.empty((world_size, 1), dtype=torch.int64, device=device)
            dist.all_gather(list(everyone.unbind(0)), allocated, group=group)
            if not everyone.all().item():
                raise AffineTransferExecutionError(
                    'a process could not allocate the window; no window was built') from failure
        elif pool is None:
            raise AffineTransferExecutionError(
                'a process could not allocate the window; no window was built') from failure
        self.pool = pool
        self._handle = dist.symm_mem_rendezvous(pool, group)
        self.puts_degraded_reason = None
        if backend is not None and puts is not False:
            # Whether puts work is left to put_signal itself, not guessed from torch's API surface:
            # every process puts one scratch byte into its neighbour's window and waits for its
            # predecessor's, so the probe is symmetric and a torch whose puts are absent or broken
            # refuses (puts=True) or degrades collectively ('auto') instead of failing later, mid-transfer.
            # The first put is a collective call in *CCL, so like the rendezvous, a process that fails before
            # reaching it leaves the others waiting there.
            member = dist.get_rank(group=group)
            probe_error = None
            try:
                scratch = pool[0:1]
                landing = dist.symm_mem_handle_at(pool, 0, 1, group)
                dist.symm_mem_put_signals([(scratch, landing, (member + 1) % world_size)], group)
                dist.symm_mem_wait_signal(landing, (member - 1) % world_size)
            except Exception as caught:
                probe_error = caught
            if initialized and world_size > 1:
                failed = torch.tensor([int(probe_error is not None)], dtype=torch.int64, device=device)
                everyone = torch.empty((world_size, 1), dtype=torch.int64, device=device)
                dist.all_gather(list(everyone.unbind(0)), failed, group=group)
                if everyone.any().item():
                    if puts is True:
                        raise AffineTransferExecutionError(
                            'symmetric-memory puts do not work with this torch; no window was built') from probe_error
                    effective_puts = False
                    self.puts_degraded_reason = (str(probe_error) if probe_error is not None else
                                                 'symmetric-memory puts failed on another process')
        self.puts = effective_puts
        if backend is not None:
            mapped = [None] * world_size
            dist.all_gather_object(mapped, tuple(dist.symm_mem_mapped_peers(self._handle)), group=group)
            # A process always maps its own buffer, so an empty reach means symmetric memory is not
            # functional here (e.g. a backend that exposes no peer addresses); a reach of the process alone
            # is the legitimate no-cross-host-mapping case, where everything stages. Every rank derives
            # this from the same gathered lists, so they refuse together instead of one indexing an empty
            # reach and its peers waiting.
            if any(process not in mapped[process] for process in range(world_size)):
                raise AffineTransferExecutionError(
                    'a process mapped none of the window, itself included; symmetric memory is not functional here')
            if any(mapped[peer] != reach for reach in mapped for peer in reach):
                raise AffineTransferExecutionError(
                    f'processes that map each other disagree on whom they map: {mapped}')
            self.hosts = tuple(reach[0] for reach in mapped)
        # Keyed by the pool's storage, which a shard keeps alive after the window object is gone.
        storage = self.pool.untyped_storage()
        key = id(storage)
        TransferWindow._live_spans[key] = (self.pool.device, self.pool.data_ptr(), self.nbytes)
        weakref.finalize(storage, TransferWindow._live_spans.pop, key, None)
        self._used = 0
        self._peers: Dict[Tuple[int, torch.dtype], torch.Tensor] = {}
        self._remotes: Dict[int, object] = {}

    def tensor(self, shape: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
        """A new shard inside the window; never freed before the window."""
        if any(size < 0 for size in shape):
            raise AffineTransferExecutionError(f'window shard shape {tuple(shape)} has a negative dimension')
        nbytes = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        start = self._used
        if start + nbytes > self.pack_start:
            raise AffineTransferExecutionError(
                f'window holds {self.pack_start - start} more bytes, {nbytes} requested')
        self._used = -(-(start + nbytes) // self.ALIGNMENT) * self.ALIGNMENT
        return self.pool[start:start + nbytes].view(dtype).view(tuple(shape))

    def offset_of(self, buffer: torch.Tensor) -> Optional[int]:
        """Element offset of ``buffer`` in this process's window, or None if it lies elsewhere."""
        if buffer.device != self.pool.device:
            return None
        start = buffer.data_ptr() - self.pool.data_ptr()
        size = buffer.element_size()
        if start < 0 or start % size or start + buffer.numel() * size > self.nbytes:
            return None
        return start // size

    def peer(self, process: int, dtype: torch.dtype) -> torch.Tensor:
        """``process``'s window as flat elements of ``dtype``, mapped into this process."""
        key = (process, dtype)
        if key not in self._peers:
            import deepspeed.comm as dist
            numel = self.nbytes // torch.empty((), dtype=dtype).element_size()
            self._peers[key] = dist.symm_mem_peer_tensor(self._handle, process, numel, dtype)
        return self._peers[key]

    def remote(self, byte_offset: int):
        """Where a ``put`` lands: ``byte_offset`` bytes into the destination process's window."""
        if byte_offset not in self._remotes:
            import deepspeed.comm as dist
            self._remotes[byte_offset] = dist.symm_mem_handle_at(self.pool, byte_offset, self.nbytes - byte_offset,
                                                                 self.group)
        return self._remotes[byte_offset]

    def put_all(self, puts: Iterable[Tuple[int, object, torch.Tensor]]) -> None:
        """For each ``(process, target, source)``, write ``source``, which lies in this window, at ``target``
        of ``process``, which counts one signal; all of them in one *CCL group call."""
        import deepspeed.comm as dist
        dist.symm_mem_put_signals(((source, target, process) for process, target, source in puts), self.group)

    def wait(self, process: int, count: int) -> None:
        """Hold the current stream until ``count`` puts from ``process`` have landed."""
        import deepspeed.comm as dist
        for _ in range(count):
            dist.symm_mem_wait_signal(self._handle, process)


@dataclass(frozen=True)
class TransferRequest:
    """One parameter; ``key`` must identify it identically on every process."""
    key: str
    plan: Optional[TransferPlan]
    source_buffers: Mapping[int, torch.Tensor]
    target_buffers: Mapping[int, torch.Tensor]
    preflight_error: Optional[str] = None


@dataclass(frozen=True)
class _Operation:
    """One chunk of one segment, resolved to a pair of processes."""
    segment: TransferSegment
    chunk: int
    chunk_shape: Tuple[int, ...]
    source_offset: int
    target_offset: int
    from_process: int
    to_process: int
    elements: int

    @property
    def key(self) -> Tuple:
        return (self.segment.target_rank, self.segment.target_offset, self.segment.source_rank,
                self.segment.source_offset, self.chunk)

    @property
    def payload_bytes(self) -> int:
        return self.elements * self._element_size

    _element_size: int = 0


def _chunks(segment: TransferSegment, max_elements: int):
    """Tile a strided rectangle by its packed payload, retaining both address spaces."""
    if segment.numel <= max_elements:
        yield segment
        return
    tile = [1] * len(segment.shape)
    remaining = max_elements
    for axis in range(len(tile) - 1, -1, -1):
        tile[axis] = min(segment.shape[axis], remaining)
        remaining //= tile[axis]
    origins = [range(0, extent, step) for extent, step in zip(segment.shape, tile)]
    for origin in product(*origins):
        shape = tuple(min(step, extent - low) for step, extent, low in zip(tile, segment.shape, origin))
        yield TransferSegment(source_rank=segment.source_rank,
                              source_offset=segment.source_offset + dot(origin, segment.source_strides),
                              source_strides=segment.source_strides,
                              target_rank=segment.target_rank,
                              target_offset=segment.target_offset + dot(origin, segment.target_strides),
                              target_strides=segment.target_strides,
                              shape=shape)


def build_operations(plan: TransferPlan,
                     endpoints: TransferEndpoints,
                     budget: StagingBudget,
                     element_size: int,
                     whole: Optional[Callable[[TransferSegment], bool]] = None) -> List[_Operation]:
    """The complete schedule, as a list every rank derives identically.

    A segment for which ``whole`` returns True is one operation, not tiled to the staging budget.
    """
    if element_size <= 0 or budget.bytes_per_peer < element_size:
        raise AffineTransferExecutionError('the staging budget must hold at least one element')
    operations: List[_Operation] = []
    for segment in plan.segments:
        _validate_segment(segment, len(plan.logical_shape))
        max_elements = segment.numel if whole is not None and whole(segment) else budget.bytes_per_peer // element_size
        for index, chunk in enumerate(_chunks(segment, max_elements)):
            operation = _Operation(segment=segment,
                                   chunk=index,
                                   chunk_shape=chunk.shape,
                                   source_offset=chunk.source_offset,
                                   target_offset=chunk.target_offset,
                                   from_process=endpoints.source[segment.source_rank],
                                   to_process=endpoints.target[segment.target_rank],
                                   elements=chunk.numel,
                                   _element_size=element_size)
            operations.append(operation)
    operations.sort(key=lambda operation: operation.key)
    return operations


def plan_digest(plan: TransferPlan, endpoints: TransferEndpoints, budget: StagingBudget, element_size: int) -> int:
    """A checksum over the schedule: geometry, addressing, endpoints and budget.

    Deliberately not over buffer contents -- those differ by design. This is the thing every rank must
    be able to compute before it owns any data, which is why dtype is an argument and not an
    inspection.
    """
    payload = [(segment.source_rank, segment.target_rank, segment.source_offset, segment.target_offset, segment.shape,
                segment.source_strides, segment.target_strides) for segment in plan.segments]
    framed = {
        'schema': 3,
        'segments': payload,
        'logical_shape': plan.logical_shape,
        'source_endpoints': dict(sorted(endpoints.source.items())),
        'target_endpoints': dict(sorted(endpoints.target.items())),
        'bytes_per_peer': budget.bytes_per_peer,
        'element_size': element_size,
    }
    return zlib.crc32(repr(sorted(framed.items(), key=lambda item: item[0])).encode())


def _validate_segment(segment: TransferSegment, ndim: int) -> None:
    if len(segment.shape) != ndim:
        raise AffineTransferExecutionError('segment dimensionality does not match its logical shape')
    for size in segment.shape:
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise AffineTransferExecutionError('segment extents must be positive integers')
    for offset, strides in ((segment.source_offset, segment.source_strides), (segment.target_offset,
                                                                              segment.target_strides)):
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise AffineTransferExecutionError('segment offsets must be non-negative integers')
        if len(strides) != ndim:
            raise AffineTransferExecutionError('segment stride dimensionality does not match its shape')
        for size, stride in zip(segment.shape, strides):
            if not isinstance(stride, int) or isinstance(stride, bool) or stride < 0 or (size > 1 and stride == 0):
                raise AffineTransferExecutionError('segment strides must be positive on non-singleton axes')


def _validate_buffers(plan: TransferPlan, source_buffers: Mapping[int, torch.Tensor],
                      target_buffers: Mapping[int, torch.Tensor], dtype: torch.dtype, device: torch.device,
                      endpoints: TransferEndpoints, rank: int) -> None:
    for which, buffers, bindings in (('source', source_buffers, endpoints.source), ('target', target_buffers,
                                                                                    endpoints.target)):
        for location, buffer in buffers.items():
            if bindings.get(location) != rank:
                raise AffineTransferExecutionError(f'{which} location {location} is not owned by this process')
            _flat(location, buffers, dtype)
            # A host buffer is legal next to a device transport: it is an offloaded optimizer state,
            # staged through the device arena, never put on the wire itself.
            if buffer.device != device and buffer.device.type != 'cpu':
                raise AffineTransferExecutionError(
                    f'{which} location {location}: buffer is on {buffer.device}, transport is on {device}')
    for segment in plan.segments:
        _validate_segment(segment, len(plan.logical_shape))
        for which, location, offset, strides, buffers, bindings in (('source', segment.source_rank,
                                                                     segment.source_offset, segment.source_strides,
                                                                     source_buffers, endpoints.source),
                                                                    ('target', segment.target_rank,
                                                                     segment.target_offset, segment.target_strides,
                                                                     target_buffers, endpoints.target)):
            if location not in bindings:
                raise AffineTransferExecutionError(f'{which} location {location} has no endpoint binding')
            if bindings[location] != rank:
                continue
            if location not in buffers:
                raise AffineTransferExecutionError(f'{which} location {location} is owned here but holds no buffer')
            _, reach = address_range(offset, segment.shape, strides)
            if reach >= buffers[location].numel():
                raise AffineTransferExecutionError(
                    f'{which} of {segment!r} reaches element {reach} of a {buffers[location].numel()}-element buffer')


def _buffers_alias(requests: Sequence[TransferRequest]) -> bool:
    """Whether a target buffer shares storage with a source or with another target of the batch.

    Usually none does, and then no region can alias. Otherwise ``_validate_aliases`` decides from the
    regions this process actually reads and writes. Ranges in different address spaces -- a host
    buffer and a device buffer -- are never compared."""
    sources = [
        _data_range(buffer) for request in requests for buffer in request.source_buffers.values() if buffer.numel()
    ]
    targets = [
        _data_range(buffer) for request in requests for buffer in request.target_buffers.values() if buffer.numel()
    ]
    for device, low, high in targets:
        if any(target_device == device and low < source_high and source_low < high
               for target_device, source_low, source_high in sources):
            return True
    for index, (device, low, high) in enumerate(targets):
        if any(target_device == device and low < other_high and other_low < high
               for target_device, other_low, other_high in targets[:index]):
            return True
    return False


def _validate_aliases(
    requests: Sequence[TransferRequest],
    lane: '_Lane',
    element_size: int,
    rank: int,
    window_operations: Sequence[Tuple[int, '_Operation']] = ()) -> List[Tuple[int, '_Operation']]:
    """Refuse a region this process writes that it also reads, or writes twice; return the local copies to run.

    A local copy whose source and target are the same memory at the same strides moves nothing. That is
    how a relay rank holds its band: as a view of its own destination, which it sends to its peers and
    keeps in place. Such a copy is dropped and its region counts as read, so any other write into it is
    still refused. Regions are compared by the bytes they span, so strided regions that interleave
    without sharing an element are refused as well.

    ``window_operations`` are the window copies, puts and packed operations between this process and a
    peer. They are not in the lane, but they run while this process is in its rounds, whichever side
    copies: a source region here counts as read and a target region here as written.
    """

    def extent(buffers, location, offset, shape, strides) -> Tuple[torch.device, int, int]:
        buffer = buffers[location]
        start = buffer.data_ptr()
        low, high = address_range(offset, shape, strides)
        return buffer.device, start + low * element_size, start + (high + 1) * element_size

    def source_extent(item, operation):
        return extent(requests[item].source_buffers, operation.segment.source_rank, operation.source_offset,
                      operation.chunk_shape, operation.segment.source_strides)

    def target_extent(item, operation):
        return extent(requests[item].target_buffers, operation.segment.target_rank, operation.target_offset,
                      operation.chunk_shape, operation.segment.target_strides)

    reads, writes, copies = [], [], []
    for item, operation in lane.local_copies:
        read, write = source_extent(item, operation), target_extent(item, operation)
        reads.append(read)
        in_place = read == write and all(size <= 1 or source == target for size, source, target in zip(
            operation.chunk_shape, operation.segment.source_strides, operation.segment.target_strides))
        if not in_place:
            writes.append(write)
            copies.append((item, operation))
    for rounds, side, regions in ((lane.send_rounds, source_extent, reads), (lane.recv_rounds, target_extent, writes)):
        for peer_rounds in rounds.values():
            for entries, _ in peer_rounds:
                regions.extend(side(item, operation) for item, operation, _ in entries)
    for item, operation in window_operations:
        if operation.from_process == rank:
            reads.append(source_extent(item, operation))
        if operation.to_process == rank:
            writes.append(target_extent(item, operation))

    # Host and device pointers name different address spaces, so regions are compared within one
    # device only: host buffers staged to a device arena and device shards never alias each other.
    # torch.device names the address space, so it only builds the sort key and is never compared.
    writes.sort(
        key=lambda region: (region[0].type, -1 if region[0].index is None else region[0].index, region[1], region[2]))
    for (device, _, high), (next_device, low, _) in zip(writes, writes[1:]):
        if device == next_device and low < high:
            raise AffineTransferExecutionError('two targets overlap within the transfer batch')
    # Each device's sorted writes and their highs, built once so every read region bisects against them.
    written: Dict[torch.device, Tuple[List[Tuple[int, int]], List[int]]] = {}
    for device, low, high in writes:
        if device not in written:
            written[device] = ([], [])
        spans, highs = written[device]
        spans.append((low, high))
        highs.append(high)
    for device, low, high in reads:
        spans_and_highs = written.get(device)
        if spans_and_highs is None:
            continue
        spans, highs = spans_and_highs
        index = bisect_right(highs, low)
        if index < len(spans) and spans[index][0] < high:
            raise AffineTransferExecutionError('a source and a target overlap within the transfer batch')
    return copies


def execute_transfer(plan: TransferPlan,
                     source_buffers: Mapping[int, torch.Tensor],
                     target_buffers: Mapping[int, torch.Tensor],
                     endpoints: TransferEndpoints,
                     dtype: torch.dtype,
                     budget: StagingBudget = StagingBudget(),
                     group: Optional[object] = None,
                     window: Optional[TransferWindow] = None) -> TransferStats:
    """Execute one plan with the same preflight and completion contract as a batch.

    Bindings use transport-group ranks. Buffers must be packed views on the owning process;
    their storage offsets are retained. Rejection on any participant precedes all target writes.
    Transport failures after payload begins may leave partially written targets.
    """
    request = TransferRequest('parameter', plan, source_buffers, target_buffers)
    return execute_transfers([request], endpoints, dtype, budget, group, window)


def _packed_rounds(indexed_operations: Sequence[Tuple[int, _Operation]], max_elements: int):
    rounds = []
    for item, operation in indexed_operations:
        if not rounds or rounds[-1][1] + operation.elements > max_elements:
            rounds.append(([], 0))
        entries, used = rounds[-1]
        entries.append((item, operation, used))
        rounds[-1] = (entries, used + operation.elements)
    return rounds


def _is_packed(shape: Sequence[int], strides: Sequence[int]) -> bool:
    """Whether a region is one run of consecutive elements in row-major order.

    This is ``Tensor.is_contiguous`` for the ``as_strided`` view ``_region`` builds over a packed
    shard, decided from geometry alone: axes of extent 1 place no constraint on their stride.
    """
    if 0 in shape:
        return True
    expected = 1
    for size, stride in zip(reversed(shape), reversed(strides)):
        if size != 1:
            if stride != expected:
                return False
            expected *= size
    return True


def _round_is_direct(entries,
                     source: bool,
                     window_locations: Optional['_WindowLocations'] = None,
                     registered: Optional[AbstractSet] = None,
                     host: Optional[AbstractSet] = None) -> bool:
    # A view can replace staging only when the transport sees the same packed element order, and only
    # when it is not window memory or host memory; see _registered_locations and _host_locations.
    if len(entries) != 1:
        return False
    item, operation, _ = entries[0]
    location = operation.segment.source_rank if source else operation.segment.target_rank
    if window_locations is not None and location in window_locations[item][0 if source else 1]:
        return False
    if registered is not None and (item, source, location) in registered:
        return False
    if host is not None and (item, source, location) in host:
        return False
    return _is_packed(operation.chunk_shape,
                      operation.segment.source_strides if source else operation.segment.target_strides)


def _direct_payload(entries, requests, dtype, source):
    item, operation, _ = entries[0]
    request, segment = requests[item], operation.segment
    if source:
        flat = _flat(segment.source_rank, request.source_buffers, dtype)
        offset, strides = operation.source_offset, segment.source_strides
    else:
        flat = _flat(segment.target_rank, request.target_buffers, dtype)
        offset, strides = operation.target_offset, segment.target_strides
    return _region(flat, offset, operation.chunk_shape, strides).view(-1)


def _indexed_operations(plans: Sequence[TransferPlan],
                        endpoints: TransferEndpoints,
                        budget: StagingBudget,
                        element_size: int,
                        window_locations: Optional['_WindowLocations'] = None,
                        hosts: Optional[Sequence[int]] = None) -> List[Tuple[int, _Operation]]:
    """Every chunk of a batch in execution order, tagged with the index of its plan.

    Many parameters share one plan object; its geometry is built once per call. A same-host segment
    copied in place through a window uses no staging, so it is not tiled to the budget.
    """
    built: Dict[Tuple, List[_Operation]] = {}
    indexed: List[Tuple[int, _Operation]] = []
    hosts_key = None if hosts is None else tuple(hosts)
    for item, plan in enumerate(plans):
        sources, targets = (frozenset(), frozenset()) if window_locations is None else window_locations[item]

        def in_window(segment, sources=sources, targets=targets):
            from_proc = endpoints.source[segment.source_rank]
            to_proc = endpoints.target[segment.target_rank]
            crosses = from_proc != to_proc
            same_host = hosts is None or hosts[from_proc] == hosts[to_proc]
            return crosses and same_host and (segment.source_rank in sources or segment.target_rank in targets)

        key = (id(plan), frozenset(sources), frozenset(targets), hosts_key)
        if key not in built:
            built[key] = build_operations(plan, endpoints, budget, element_size, in_window)
        indexed.extend((item, operation) for operation in built[key])
    return indexed


# Per request or plan, the source and the target locations whose shards lie in a window.
_WindowLocations = Sequence[Tuple[AbstractSet[int], AbstractSet[int]]]


def _window_offsets(requests: Sequence[TransferRequest], window: TransferWindow) -> Dict[Tuple, int]:
    """This process's shards that lie in the window, keyed so that every process can look them up."""
    offsets = {}
    for request in requests:
        if not isinstance(request.key, str):
            # The agreement refuses such a key; it must not fail to serialize inside the gather.
            continue
        for side, buffers in (('source', request.source_buffers), ('target', request.target_buffers)):
            for location, buffer in buffers.items():
                if isinstance(buffer, torch.Tensor) and buffer.is_contiguous():
                    offset = window.offset_of(buffer)
                    if offset is not None:
                        offsets[(request.key, side, location)] = offset
    return offsets


def _host_locations(requests: Sequence[TransferRequest]) -> AbstractSet[Tuple[int, bool, int]]:
    """``(item, source?, location)`` of this process's buffers that live in host memory.

    A transport on the device cannot put host memory on the wire, so a region in a host buffer --
    an offloaded optimizer state -- is always staged through the arena on this side, whatever the
    peer does with its own side. The caller decides with its transport device whether the set
    forces staging.
    """
    found = set()
    for item, request in enumerate(requests):
        for source, buffers in ((True, request.source_buffers), (False, request.target_buffers)):
            for location, buffer in buffers.items():
                if isinstance(buffer, torch.Tensor) and buffer.device.type == 'cpu':
                    found.add((item, source, location))
    return found


def _registered_locations(requests: Sequence[TransferRequest]) -> Optional[AbstractSet[Tuple[int, bool, int]]]:
    """``(item, source?, location)`` of this process's buffers that lie in any window, or None if none do.

    *CCL leaves a send or receive undefined when one side's buffer is registered with the communicator
    and the other side's is not, and hangs on it between hosts. A peer cannot know whether this process's
    buffer is registered, so a message never starts or ends in window memory: such a region is staged
    through the arena on this side, which is plain memory, whatever the peer does with its own side.
    """
    spans = list(TransferWindow._live_spans.values())
    if not spans:
        return None
    found = set()
    for item, request in enumerate(requests):
        for source, buffers in ((True, request.source_buffers), (False, request.target_buffers)):
            for location, buffer in buffers.items():
                if not isinstance(buffer, torch.Tensor):
                    continue
                address = buffer.data_ptr()
                if any(buffer.device == device and start <= address < start + nbytes
                       for device, start, nbytes in spans):
                    found.add((item, source, location))
    return found or None


def _window_locations(requests: Sequence[TransferRequest], offsets: Mapping[Tuple, int]) -> _WindowLocations:
    """Per request, the source and the target locations whose shards lie in a window on any process."""
    sides = {request.key: (set(), set()) for request in requests}
    for key, side, location in offsets:
        if key in sides:
            sides[key][0 if side == 'source' else 1].add(location)
    return [sides[request.key] for request in requests]


def _check_window_options(puts, pack_bytes) -> None:
    if puts not in (True, False, 'auto') or not isinstance(puts, (bool, str)):
        raise AffineTransferExecutionError("window puts must be True, False or 'auto'")
    if not isinstance(pack_bytes, int) or isinstance(pack_bytes, bool) or not 0 <= pack_bytes < 2**63:
        raise AffineTransferExecutionError('pack_bytes must be a non-negative integer in the int64 range')
    if pack_bytes and puts is not True:
        raise AffineTransferExecutionError('pack_bytes needs puts=True')


def _mapped_direction(item: int,
                      operation: _Operation,
                      window_locations: Optional[_WindowLocations],
                      both: Optional[str],
                      hosts: Optional[Sequence[int]] = None,
                      puts: Union[bool, FrozenSet[int]] = False) -> Optional[str]:
    """``'pull'``, ``'push'``, ``'put'`` or None for a cross-process operation, identically on every process.

    ``both`` is the window's direction, for an operation whose source and target both lie in a window.
    ``hosts`` names each process's host, when the window spans more than one, and ``puts`` whether
    operations between hosts may be put: True, False, or the processes that put theirs, from ``_put_senders``.
    """
    if window_locations is None or operation.from_process == operation.to_process:
        return None
    sources, targets = window_locations[item]
    segment = operation.segment
    pull = segment.source_rank in sources
    push = segment.target_rank in targets
    if hosts is not None and hosts[operation.from_process] != hosts[operation.to_process]:
        # A put reads one packed run of a window and writes one; anything else between hosts is staged.
        packed = (_is_packed(operation.chunk_shape, segment.source_strides)
                  and _is_packed(operation.chunk_shape, segment.target_strides))
        allowed = puts is True or (not isinstance(puts, bool) and operation.from_process in puts)
        return 'put' if allowed and pull and push and packed else None
    if pull and push:
        return both
    if pull:
        return 'pull'
    return 'push' if push else None


def _window_copies(indexed,
                   window_locations: Optional[_WindowLocations],
                   both: str,
                   hosts: Optional[Sequence[int]] = None,
                   puts: Union[bool, FrozenSet[int]] = False) -> List[Tuple[int, _Operation, str, int]]:
    """``(item, operation, direction, copier)`` of every operation a window moves, in plan order.

    A pull is made by the target's process and a push or a put by the source's, identically on every process.
    The arguments after ``indexed`` are ``_mapped_direction``'s.
    """
    copies = []
    for item, operation in indexed:
        direction = _mapped_direction(item, operation, window_locations, both, hosts, puts)
        if direction is None:
            continue
        copier = operation.to_process if direction == 'pull' else operation.from_process
        copies.append((item, operation, direction, copier))
    return copies


def _put_senders(indexed, window_locations: Optional[_WindowLocations], hosts: Optional[Sequence[int]],
                 puts: Union[bool, str]) -> Union[bool, FrozenSet[int]]:
    """A window's ``puts`` with ``'auto'`` resolved, from the whole batch, so identically on every process.

    Between two hosts, a put beat staging when a process sent to one peer on the other host
    either at least 256 MiB or many small parameters, which one put covers when they lie next to each other
    in both windows while staging packs each; to two or more peers, or one peer with fewer and smaller
    parameters, staging was as fast or faster, and its closing barrier is cheaper.
    """
    if puts != 'auto':
        return puts
    if hosts is None or window_locations is None:
        return frozenset()
    peers: Dict[int, set] = {}
    payload: Dict[int, int] = {}
    items: Dict[int, set] = {}
    for item, operation in indexed:
        sender = operation.from_process
        if hosts[sender] == hosts[operation.to_process] or not operation.elements:
            continue
        # Every peer on another host counts, staged or not, since a put to one would compete with the others.
        peers.setdefault(sender, set()).add(operation.to_process)
        if _mapped_direction(item, operation, window_locations, 'pull', hosts, True) != 'put':
            continue
        payload[sender] = payload.get(sender, 0) + operation.payload_bytes
        items.setdefault(sender, set()).add(item)
    return frozenset(sender for sender, reached in peers.items() if len(reached) == 1 and sender in payload and (
        payload[sender] >= TransferWindow.AUTO_PUT_BYTES or len(items[sender]) >= TransferWindow.AUTO_PUT_PARAMETERS))


def _pack_layout(indexed, window_locations: Optional[_WindowLocations], hosts: Optional[Sequence[int]],
                 puts: Union[bool, FrozenSet[int]], pack_bytes: int,
                 element_size: int) -> Dict[Tuple[int, int], Tuple[int, int, int]]:
    """Per pair of processes on different hosts, where its packed operations sit in the reserve.

    Returns ``(source offset, target offset, bytes)`` into the sender's and the receiver's reserve, for every
    pair whose operations between hosts that are not put as they lie fit in both. Every process derives the
    same layout from the batch, so a sender knows where to land without asking.
    """
    if hosts is None or not pack_bytes:
        return {}
    pairs: Dict[Tuple[int, int], int] = {}
    for item, operation in indexed:
        if operation.from_process == operation.to_process or not operation.elements:
            continue
        if hosts[operation.from_process] == hosts[operation.to_process]:
            continue
        if _mapped_direction(item, operation, window_locations, 'pull', hosts, puts) == 'put':
            continue
        pair = (operation.from_process, operation.to_process)
        pairs[pair] = pairs.get(pair, 0) + operation.elements * element_size
    used: Dict[int, int] = {}
    layout = {}
    for (sender, receiver), nbytes in sorted(pairs.items()):
        size = -(-nbytes // TransferWindow.ALIGNMENT) * TransferWindow.ALIGNMENT
        source, target = used.get(sender, 0), used.get(receiver, 0)
        if source + size <= pack_bytes and target + size <= pack_bytes:
            layout[(sender, receiver)] = (source, target, nbytes)
            used[sender], used[receiver] = source + size, target + size
    return layout


def _pack_views(indexed, layout: Mapping[Tuple[int, int], Tuple[int, int,
                                                                int]], window_locations: Optional[_WindowLocations],
                hosts: Sequence[int], puts: Union[bool, FrozenSet[int]], requests, window, rank: int, dtype):
    """This process's packs and unpacks as ``(destination, source)`` views, and its puts of the packed runs.

    Both ends walk a pair's operations in batch order, so each finds an operation at the same place.
    """
    packs, unpacks, landing = [], [], []
    filled: Dict[Tuple[int, int], int] = {}
    for item, operation in indexed:
        pair = (operation.from_process, operation.to_process)
        if rank not in pair or pair not in layout or not operation.elements:
            continue
        if _mapped_direction(item, operation, window_locations, 'pull', hosts, puts) == 'put':
            continue
        source, target, nbytes = layout[pair]
        start = window.pack_start + (source if rank == pair[0] else target)
        used = filled.get(pair, 0)
        filled[pair] = used + operation.elements
        slot = window.pool[start:start + nbytes].view(dtype)[used:used + operation.elements]
        slot = slot.view(operation.chunk_shape)
        if rank == pair[0]:
            packs.append((slot, _operation_region(requests, item, operation, dtype, source=True)))
        else:
            unpacks.append((_operation_region(requests, item, operation, dtype, source=False), slot))
    for (sender, receiver), (source, target, nbytes) in sorted(layout.items()):
        if sender == rank:
            start = window.pack_start + source
            landing.append((receiver, window.remote(window.pack_start + target), window.pool[start:start + nbytes]))
    return packs, unpacks, landing


def _staggered(mapped_copies, rank: int):
    """This process's window copies, starting at a different peer than its neighbours.

    Every copier walking its peers in the same order makes them all read from (or write to) one peer at a
    time, which serializes on that peer's link while the others idle. Rotating the start by rank spreads
    the copiers over the peers; within a peer the plan order is kept.
    """

    def peer_of(entry):
        _, operation, direction = entry
        return operation.from_process if direction == 'pull' else operation.to_process

    peers = sorted({peer_of(entry) for entry in mapped_copies})
    if not peers:
        return []
    start = rank % len(peers)
    position = {peer: (index - start) % len(peers) for index, peer in enumerate(peers)}
    return sorted(mapped_copies, key=lambda entry: position[peer_of(entry)])


def _own_copies(window_copies, process: int):
    """``(item, operation, direction)`` of the window copies ``process`` makes, in the order it makes them.

    ``window_copies`` are ``_window_copies``'s. Puts are left out, since a process sends all of its own in one call.
    """
    mine = [(item, operation, direction) for item, operation, direction, copier in window_copies
            if copier == process and direction != 'put']
    return _staggered(mine, process)


@dataclass
class _Lane:
    """One process's share of a batch schedule, before any buffer is touched."""
    local_copies: List[Tuple[int, _Operation]]
    recv_rounds: Dict[int, list]
    send_rounds: Dict[int, list]
    recv_direct: Dict[int, List[bool]]
    send_direct: Dict[int, List[bool]]
    # Elements of the staging arena for each peer direction that stages at least one round.
    recv_arena: Dict[int, int]
    send_arena: Dict[int, int]


def _lanes(indexed: Sequence[Tuple[int, _Operation]],
           processes: Sequence[int],
           max_elements: int,
           window_locations: Optional[_WindowLocations],
           hosts: Optional[Sequence[int]] = None,
           puts: Union[bool, FrozenSet[int]] = False,
           packed: AbstractSet[Tuple[int, int]] = frozenset(),
           registered: Optional[Union[Dict[int, Optional[AbstractSet]], AbstractSet]] = None,
           host_locations: Optional[Union[Dict[int, Optional[AbstractSet]], AbstractSet]] = None) -> Dict[int, _Lane]:
    """Each process's local copies and staged rounds; ``registered`` gives, per process asked for, the
    regions of that process's buffers in window memory, which only its own process knows; see
    _registered_locations. ``host_locations`` is the same for the buffers in host memory; see
    _host_locations. ``schedule_transfers`` is only asked for this process's own, and so passes
    one entry; a single set passed for the whole group works unchanged."""
    local = {process: [] for process in processes}
    incoming: Dict[int, Dict[int, List[Tuple[int, _Operation]]]] = {process: {} for process in processes}
    outgoing: Dict[int, Dict[int, List[Tuple[int, _Operation]]]] = {process: {} for process in processes}
    for item, operation in indexed:
        if operation.from_process == operation.to_process:
            if operation.from_process in local:
                local[operation.from_process].append((item, operation))
            continue
        # Copied in place or put through the window, so it is neither a message nor staged; who copies does
        # not matter.
        if _mapped_direction(item, operation, window_locations, 'pull', hosts, puts) is not None:
            continue
        if (operation.from_process, operation.to_process) in packed:
            continue
        if operation.to_process in incoming:
            incoming[operation.to_process].setdefault(operation.from_process, []).append((item, operation))
        if operation.from_process in outgoing:
            outgoing[operation.from_process].setdefault(operation.to_process, []).append((item, operation))

    def arenas(rounds_by_peer, direct_by_peer):
        sizes = {}
        for peer, rounds in rounds_by_peer.items():
            staged = [count for (_, count), direct in zip(rounds, direct_by_peer[peer]) if not direct]
            if staged:
                sizes[peer] = max(staged)
        return sizes

    lanes = {}
    for process in processes:
        # A window buffer is only its owner's business, so each process reads its own entry, or, for a
        # flat set, whatever the caller supplied for every process.
        own = None if registered is None else registered.get(process) if isinstance(registered, dict) else registered
        own_host = None if host_locations is None else host_locations.get(process) if isinstance(
            host_locations, dict) else host_locations
        recv_rounds = {peer: _packed_rounds(ops, max_elements) for peer, ops in incoming[process].items()}
        send_rounds = {peer: _packed_rounds(ops, max_elements) for peer, ops in outgoing[process].items()}
        recv_direct = {
            peer: [_round_is_direct(entries, False, window_locations, own, own_host) for entries, _ in rounds]
            for peer, rounds in recv_rounds.items()
        }
        send_direct = {
            peer: [_round_is_direct(entries, True, window_locations, own, own_host) for entries, _ in rounds]
            for peer, rounds in send_rounds.items()
        }
        lanes[process] = _Lane(local[process], recv_rounds, send_rounds, recv_direct, send_direct,
                               arenas(recv_rounds, recv_direct), arenas(send_rounds, send_direct))
    return lanes


@dataclass(frozen=True)
class ScheduledRound:
    """One message to or from a peer: ``elements`` packed from ``chunks`` plan chunks.

    ``direct`` means this side sends or receives the region in place rather than through its arena.
    """
    elements: int
    chunks: int
    direct: bool


@dataclass(frozen=True)
class ProcessSchedule:
    """What one process does for a batch, exactly as ``execute_transfers`` or a prepared transfer runs it.

    ``sends`` and ``receives`` map each peer to its rounds in order. ``send_arena_elements`` and
    ``receive_arena_elements`` give the staging arena, in elements, that each peer direction
    allocates; peers whose rounds are all direct allocate none. ``rounds`` is the most rounds this
    process has with any one peer, which ``TransferStats.rounds`` reports.

    ``window_reads`` and ``window_writes`` map each peer to the elements this process copies in place
    through a window, read from that peer's shards or written into them, and ``window_copy_chunks``
    counts those copies. Each copy is counted once, by the process that makes it. ``window_contiguous`` maps
    ``(from process, to process)`` to the elements of those copies that are contiguous on both sides, in the order
    this process reaches its peers; it finishes one peer's copies before it starts the next's.

    ``window_puts`` maps each peer on another host to the elements this process puts into its window, packed
    ones included, in ``window_put_runs`` puts. The executor may need fewer, since it also joins neighbouring
    parameters where their shards lie next to each other in both windows. ``window_packs`` counts the regions this
    process packs before its puts, of ``window_packed_elements`` elements, and ``window_unpacks`` and
    ``window_unpacked_elements`` those it unpacks after its peers'.
    """
    process: int
    sends: Mapping[int, Tuple[ScheduledRound, ...]]
    receives: Mapping[int, Tuple[ScheduledRound, ...]]
    send_arena_elements: Mapping[int, int]
    receive_arena_elements: Mapping[int, int]
    local_copy_chunks: int
    local_copy_elements: int
    rounds: int
    window_reads: Mapping[int, int] = field(default_factory=dict)
    window_writes: Mapping[int, int] = field(default_factory=dict)
    window_copy_chunks: int = 0
    window_contiguous: Mapping[Tuple[int, int], int] = field(default_factory=dict)
    window_puts: Mapping[int, int] = field(default_factory=dict)
    window_put_runs: int = 0
    window_packs: int = 0
    window_packed_elements: int = 0
    window_unpacks: int = 0
    window_unpacked_elements: int = 0


def _scheduled_rounds(rounds_by_peer, direct_by_peer) -> Dict[int, Tuple[ScheduledRound, ...]]:
    return {
        peer:
        tuple(
            ScheduledRound(count, len(entries), direct)
            for (entries, count), direct in zip(rounds, direct_by_peer[peer]))
        for peer, rounds in sorted(rounds_by_peer.items())
    }


def schedule_transfers(plans: Sequence[TransferPlan],
                       endpoints: TransferEndpoints,
                       budget: StagingBudget,
                       element_size: int,
                       process: Optional[int] = None,
                       window_locations: Optional[_WindowLocations] = None,
                       window_registered: Optional[Dict[int, AbstractSet]] = None,
                       host_locations: Optional[Dict[int, Optional[AbstractSet]]] = None,
                       *,
                       window_direction: str = 'pull',
                       window_hosts: Optional[Sequence[int]] = None,
                       window_puts: Union[bool, str] = False,
                       window_pack_bytes: int = 0) -> Dict[int, ProcessSchedule]:
    """The schedule ``execute_transfers`` would run for a batch, without buffers or communication.

    ``plans`` are the batch's plans in request order, since that order fixes how chunks are packed
    into rounds. Returns a ``ProcessSchedule`` for ``process``, or for every process the endpoints
    name. ``execute_transfers`` builds its own rounds and arenas from the same computation, so a
    cost model or policy reading this sees the messages and staging memory the executor will use.
    It sees no buffers, so a local copy that ``execute_transfers`` drops as in place (source and
    target the same memory at the same strides) still counts in ``local_copy_chunks`` and
    ``local_copy_elements``; ``TransferStats.local_copy_bytes`` does not count it.

    A batch run with a ``TransferWindow`` copies some operations in place instead, which only the
    buffers can tell. ``window_locations`` gives, per plan, the source and the target locations
    whose shards lie in the window on any process; operations between two processes that touch one
    are left out of the rounds, as the executor leaves them out. They are not messages; the process
    that copies each one reports it in ``window_reads``, ``window_writes`` and ``window_copy_chunks``.
    ``window_direction`` is the window's ``direction``, which decides who copies an operation whose
    source and target both lie in a window.
    For a window across hosts, ``window_hosts``, ``window_puts`` and ``window_pack_bytes`` are its ``hosts``,
    ``puts`` and ``pack_bytes``: an operation between two hosts is left out only when it is put, as it lies or
    packed, and otherwise stays in the rounds. The process that puts it reports it in ``window_puts``.

    ``window_registered`` is, per process asked for, the set of ``(plan index, source side?,
    location)`` of that process's buffers that lie in a window -- pass ``_registered_locations``
    with the same requests and process. A message that starts or ends in such memory is staged
    through the arena on that side, exactly as the executor stages it, so this schedule reports
    ``direct=False`` and the arena the executor allocates for it. ``host_locations`` is the same
    for the buffers in host memory -- pass ``_host_locations`` -- but only when the transport
    device is not the host, which the executor decides from its device.
    """
    if not isinstance(element_size, int) or isinstance(element_size, bool) or element_size <= 0:
        raise AffineTransferExecutionError('element_size must be a positive integer')
    if (not isinstance(budget.bytes_per_peer, int) or isinstance(budget.bytes_per_peer, bool)
            or budget.bytes_per_peer < element_size):
        raise AffineTransferExecutionError('the staging budget must hold at least one element')
    for plan in plans:
        for segment in plan.segments:
            if segment.source_rank not in endpoints.source or segment.target_rank not in endpoints.target:
                raise AffineTransferExecutionError(f'{segment!r} names a location with no endpoint binding')
    if window_locations is not None and len(window_locations) != len(plans):
        raise AffineTransferExecutionError('window_locations must name one pair of location sets per plan')
    if window_direction not in ('pull', 'push'):
        raise AffineTransferExecutionError("window direction must be 'pull' or 'push'")
    _check_window_options(window_puts, window_pack_bytes)
    named = set(endpoints.source.values()) | set(endpoints.target.values())
    if process is not None and process not in named:
        raise AffineTransferExecutionError(f'process {process} is not named by the endpoints')
    if window_hosts is not None and any(member >= len(window_hosts) for member in named):
        raise AffineTransferExecutionError('window_hosts must name a host for every process')
    indexed = _indexed_operations(plans, endpoints, budget, element_size, window_locations, window_hosts)
    processes = sorted(named) if process is None else [process]
    schedules = {}
    senders = _put_senders(indexed, window_locations, window_hosts, window_puts)
    packed = _pack_layout(indexed, window_locations, window_hosts, senders, window_pack_bytes, element_size)
    lanes = _lanes(indexed, processes, budget.bytes_per_peer // element_size, window_locations, window_hosts, senders,
                   set(packed), window_registered, host_locations)
    window_copies = _window_copies(indexed, window_locations, window_direction, window_hosts, senders)
    puts = _scheduled_puts(indexed, window_copies, packed, window_locations, window_hosts, senders)
    for member, lane in lanes.items():
        queues = list(lane.recv_rounds.values()) + list(lane.send_rounds.values())
        reads, writes, contiguous = {}, {}, {}
        own_copies = _own_copies(window_copies, member)
        for _, operation, direction in own_copies:
            if direction == 'pull':
                reads[operation.from_process] = reads.get(operation.from_process, 0) + operation.elements
            else:
                writes[operation.to_process] = writes.get(operation.to_process, 0) + operation.elements
            shape, segment = operation.chunk_shape, operation.segment
            if _is_packed(shape, segment.source_strides) and _is_packed(shape, segment.target_strides):
                pair = (operation.from_process, operation.to_process)
                contiguous[pair] = contiguous.get(pair, 0) + operation.elements
        schedules[member] = ProcessSchedule(process=member,
                                            sends=_scheduled_rounds(lane.send_rounds, lane.send_direct),
                                            receives=_scheduled_rounds(lane.recv_rounds, lane.recv_direct),
                                            send_arena_elements=dict(sorted(lane.send_arena.items())),
                                            receive_arena_elements=dict(sorted(lane.recv_arena.items())),
                                            local_copy_chunks=len(lane.local_copies),
                                            local_copy_elements=sum(operation.elements
                                                                    for _, operation in lane.local_copies),
                                            rounds=max((len(queue) for queue in queues), default=0),
                                            window_reads=dict(sorted(reads.items())),
                                            window_writes=dict(sorted(writes.items())),
                                            window_copy_chunks=len(own_copies),
                                            window_contiguous=contiguous,
                                            **puts.get(member, {}))
    return schedules


def _scheduled_puts(indexed, window_copies, packed: Mapping[Tuple[int, int], Tuple[int, int, int]],
                    window_locations: Optional[_WindowLocations], hosts: Optional[Sequence[int]],
                    puts: Union[bool, FrozenSet[int]]) -> Dict[int, Dict[str, object]]:
    """Each process's ``window_put*`` and ``window_*packs`` fields, for the processes that have any."""
    elements: Dict[Tuple[int, int], int] = {}
    runs: Dict[int, int] = {}
    packs: Dict[int, int] = {}
    packed_elements: Dict[int, int] = {}
    unpacks: Dict[int, int] = {}
    unpacked_elements: Dict[int, int] = {}
    # Without the buffers, only the chunks of one pair of shards are known to lie next to each other.
    chunks: Dict[Tuple[int, int, int, int], List[Tuple[int, int, int]]] = {}
    for item, operation, direction, sender in window_copies:
        if direction != 'put' or not operation.elements:
            continue
        segment = operation.segment
        pair = (sender, operation.to_process)
        elements[pair] = elements.get(pair, 0) + operation.elements
        chunks.setdefault((item, sender, segment.source_rank, segment.target_rank), []).append(
            (operation.source_offset, operation.target_offset, operation.elements))
    for (_, sender, _, _), pieces in chunks.items():
        runs[sender] = runs.get(sender, 0) + len(_joined_runs(pieces))
    for item, operation in indexed:
        pair = (operation.from_process, operation.to_process)
        if pair not in packed or not operation.elements:
            continue
        if _mapped_direction(item, operation, window_locations, 'pull', hosts, puts) == 'put':
            continue
        elements[pair] = elements.get(pair, 0) + operation.elements
        sender, receiver = pair
        packs[sender] = packs.get(sender, 0) + 1
        packed_elements[sender] = packed_elements.get(sender, 0) + operation.elements
        unpacks[receiver] = unpacks.get(receiver, 0) + 1
        unpacked_elements[receiver] = unpacked_elements.get(receiver, 0) + operation.elements
    for sender, _ in packed:
        # Everything packed for one peer is one run.
        runs[sender] = runs.get(sender, 0) + 1

    fields: Dict[int, Dict[str, object]] = {}
    for process in {sender for sender, _ in elements} | set(unpacks):
        fields[process] = {
            'window_puts': {
                peer: count
                for (sender, peer), count in sorted(elements.items()) if sender == process
            },
            'window_put_runs': runs.get(process, 0),
            'window_packs': packs.get(process, 0),
            'window_packed_elements': packed_elements.get(process, 0),
            'window_unpacks': unpacks.get(process, 0),
            'window_unpacked_elements': unpacked_elements.get(process, 0),
        }
    return fields


@torch.no_grad()
def execute_transfers(requests: Sequence[TransferRequest],
                      endpoints: TransferEndpoints,
                      dtype: torch.dtype,
                      budget: StagingBudget = StagingBudget(),
                      group: Optional[object] = None,
                      window: Optional[TransferWindow] = None,
                      node_group: Optional[NodeGroup] = None) -> TransferStats:
    """Move a frozen parameter batch with collective preflight and bounded peer messages.

    Each direction stages at most ``bytes_per_peer`` per active peer. All requests and staging
    allocations are checked before payload, including read/write aliases between parameters,
    compared per device so a host buffer and a device buffer are never judged against each other's
    pointers. Buffers may live in host memory; a host region is staged through the device arena and
    the host copies it crosses are synchronous, so the payload itself always leaves the device.
    The caller stream's final unpack and local copies complete before this function returns.
    With a ``window`` (the same one on every process), operations touching window shards are copied
    in place and the call ends with a group barrier, so no peer reads or writes them after return.
    With a ``node_group``, messages between its processes go through it instead of ``group``. Each process passes its
    own, and the processes of one must all pass it.
    A batch moved repeatedly can be prepared once with ``prepare_transfers`` instead.
    """
    agreed = _agree(requests, endpoints, dtype, budget, group, keep=False, window=window, node_group=node_group)
    lane = agreed.lane
    # The local and the mapped copy views were resolved inside the agreement, so a map that fails on one
    # process after everyone else agreed refused the batch before data moved, as it does in prepare; all
    # that is left to build is each round's views, made when the move reaches them, on top of the copy
    # views the round before may still read.
    rounds = _round_views(lane, agreed.recv_arenas, agreed.send_arenas, requests, dtype)
    sent, received, copied = _run_rounds(rounds,
                                         _round_count(lane),
                                         agreed.local_copies,
                                         group,
                                         agreed.element_size,
                                         agreed.stream_ordered,
                                         node_group=node_group)
    _run_mapped(agreed.mapped_copies, None, agreed.mapped_total, group, agreed.stream_ordered, window, agreed.puts,
                agreed.put_counts, agreed.pack_copies, agreed.unpack_copies)
    return TransferStats(agreed.segments, agreed.chunks, _round_count(lane), copied, sent, received,
                         agreed.mapped_bytes)


@dataclass(frozen=True)
class _StagedRound:
    """One peer's message in one round, and the copies that fill or empty it."""
    peer: int
    # What goes on the wire: a slice of the peer's arena, or the region itself when it is sent in place.
    payload: torch.Tensor
    # ``(destination, source)`` view pairs: packs into the arena before a send, unpacks after a receive.
    # Empty when the round is sent or received in place.
    copies: Tuple[Tuple[torch.Tensor, torch.Tensor], ...]


# Turns a list of ``(destination, source)`` region copies into the callable a prepared run invokes for it.
Copier = Callable[[Sequence[Tuple[torch.Tensor, torch.Tensor]]], Callable[[], None]]


@dataclass
class _Agreement:
    """A batch every process agreed to move, and this process's share of it."""
    lane: Optional[_Lane]
    # The lane's local copies, less those dropped as in place.
    copies: List[Tuple[int, _Operation]]
    recv_arenas: Dict[int, torch.Tensor]
    send_arenas: Dict[int, torch.Tensor]
    # Built before the agreement only when a prepared handle keeps them; ``local_copies`` in both paths,
    # since the one-shot's move and the prepared handle's first run run from them alike.
    rounds: List[Tuple[List[_StagedRound], List[_StagedRound]]]
    local_copies: Tuple[Tuple[torch.Tensor, torch.Tensor, int], ...]
    layout: Tuple
    segments: int
    chunks: int
    element_size: int
    identity: int
    world_size: int
    device: torch.device
    stream_ordered: bool
    # What the copier built from ``rounds`` and ``local_copies``; empty unless kept.
    packs: List[Callable[[], None]]
    unpacks: List[Callable[[], None]]
    local_copy: Optional[Callable[[], None]]
    # This process's window copies, as ``(item, operation, direction)`` in the order it makes them.
    mapped: Tuple
    # Every process's shards in the window, by ``(request key, side, location)``.
    offsets: Dict[Tuple, int]
    mapped_bytes: int
    # Window copies over the whole group, so that every process decides the same about barriers.
    mapped_total: int
    # ``(target region, source region)`` for each window copy; in both paths, and what the copier
    # built from them, kept only.
    mapped_copies: Tuple[Tuple[torch.Tensor, torch.Tensor], ...]
    mapped_copy: Optional[Callable[[], None]]
    copier: Optional[Copier]
    # ``(peer, landing handle, source run)`` for each put this process makes, and how many land here per peer.
    puts: Tuple[Tuple[int, object, torch.Tensor], ...]
    put_counts: Dict[int, int]
    # ``(destination, source)`` for each region packed into, or unpacked out of, the window's reserve; and
    # what the copier built from them, kept only.
    pack_copies: Tuple[Tuple[torch.Tensor, torch.Tensor], ...] = ()
    unpack_copies: Tuple[Tuple[torch.Tensor, torch.Tensor], ...] = ()
    pack_copy: Optional[Callable[[], None]] = None
    unpack_copy: Optional[Callable[[], None]] = None


# This process's preparations so far. Two batches prepared alike share a digest, so what tells their
# handles apart is which call prepared them on each process.
_preparations = count()


def _agree(requests: Sequence[TransferRequest],
           endpoints: TransferEndpoints,
           dtype: torch.dtype,
           budget: StagingBudget,
           group: Optional[object],
           keep: bool,
           copier: Optional[Copier] = None,
           window: Optional[TransferWindow] = None,
           node_group: Optional[NodeGroup] = None) -> _Agreement:
    """Validate a batch, lay out this process's share and agree on it with every process.

    Collective. With ``keep``, the views a prepared handle keeps are built here too, before the
    agreement, so a process that cannot build them refuses on every process.
    """
    import deepspeed.comm as dist

    preparation = next(_preparations)
    initialized = dist.is_initialized()
    if initialized and group is not None and callable(getattr(group, 'rank', None)):
        # Ask the group itself: a weight-update group built outside the default world (as trainer <-> engine
        # groups are) maps every member's default-world rank 0 to group rank 0 in torch's bookkeeping.
        rank, world_size = group.rank(), group.size()
    else:
        rank = dist.get_rank(group=group) if initialized else 0
        world_size = dist.get_world_size(group=group) if initialized else 1
    device = torch.device(get_accelerator().current_device_name()) if initialized else torch.device('cpu')
    # Without a process group every buffer is on the host, whatever the accelerator is.
    stream_ordered = initialized and not get_accelerator().is_synchronized_device()
    lane, copies, recv_arenas, send_arenas = None, [], {}, {}
    indexed, rounds, local_copies, layout = [], [], (), ()
    packs, unpacks, local_copy = [], [], None
    element_size, digest, rejected = 0, 0, 0
    members, member_digest = 0, 0
    error = None
    mapped, mapped_bytes, mapped_total, mapped_copies, mapped_copy = (), 0, 0, (), None
    puts, put_counts = (), {}
    pack_copies, unpack_copies, pack_copy, unpack_copy = (), (), None, None
    offsets: Dict[Tuple, int] = {}
    hosts = None if window is None or len(set(window.hosts)) == 1 else window.hosts
    window_error = None
    if world_size > 1:
        # Collective and unconditional: a process without a window must not run ahead of peers that publish
        # theirs. A process that cannot compute its offsets refuses on every process, since a table missing
        # its shards would send the others down a different path.
        local_offsets, offsets_ok = {}, True
        if window is not None:
            try:
                local_offsets = _window_offsets(requests, window)
            except Exception:
                offsets_ok = False
        flags = torch.tensor([window is not None, offsets_ok], dtype=torch.int64, device=device)
        seen_flags = torch.empty((world_size, 2), dtype=torch.int64, device=device)
        dist.all_gather(list(seen_flags.unbind(0)), flags, group=group)
        has_window, flags_ok = seen_flags[:, 0].tolist(), seen_flags[:, 1].tolist()
        if any(has_window) and not all(has_window):
            window_error = 'a window was passed on some processes only'
        elif not all(flags_ok):
            window_error = 'a process could not locate its window shards'
        elif any(has_window):
            published = [None] * world_size
            dist.all_gather_object(published, local_offsets, group=group)
            for table in published:
                offsets.update(table)
    try:
        if window_error is not None:
            raise AffineTransferExecutionError(window_error)
        element_size = torch.empty((), dtype=dtype).element_size()
        if (not isinstance(budget.bytes_per_peer, int) or isinstance(budget.bytes_per_peer, bool)
                or budget.bytes_per_peer < element_size):
            raise AffineTransferExecutionError('the staging budget must hold at least one element')
        if node_group is not None:
            members, member_digest = _node_group_fingerprint(node_group, rank)
        for bindings in (endpoints.source, endpoints.target):
            for location, process in bindings.items():
                if (not isinstance(location, int) or isinstance(location, bool) or location < 0
                        or not isinstance(process, int) or isinstance(process, bool) or not 0 <= process < world_size):
                    raise AffineTransferExecutionError('endpoint bindings must name valid transport-group ranks')
        keys = [request.key for request in requests]
        if any(not isinstance(key, str) or not key for key in keys) or len(set(keys)) != len(keys):
            raise AffineTransferExecutionError('transfer batch keys must be distinct non-empty strings')
        for request in requests:
            if request.preflight_error is not None:
                raise AffineTransferExecutionError(request.preflight_error)
            if request.plan is None:
                raise AffineTransferExecutionError('a transfer request has no plan')
            _validate_buffers(request.plan, request.source_buffers, request.target_buffers, dtype, device, endpoints,
                              rank)
        aliased = _buffers_alias(requests)
        # Many parameters share the same plan. Reuse only geometry within this call;
        # every request still validates its own buffers and participates in the digest.
        if window is not None and initialized and (len(window.members) != world_size
                                                   or window.members[rank] != dist.get_rank()):
            raise AffineTransferExecutionError('the window was created over a different group than the transfer')
        plans = [request.plan for request in requests]
        window_locations = None if window is None else _window_locations(requests, offsets)
        indexed = _indexed_operations(plans, endpoints, budget, element_size, window_locations, hosts)
        digests = {}
        for plan in plans:
            if id(plan) not in digests:
                digests[id(plan)] = plan_digest(plan, endpoints, budget, element_size)
        if window is not None:
            # Options changed after the window was made are checked here, where a refusal is collective.
            _check_window_options(window.puts, window.pack_bytes)
        senders = _put_senders(indexed, window_locations, hosts, False if window is None else window.puts)
        packed = _pack_layout(indexed, window_locations, hosts, senders, 0 if window is None else window.pack_bytes,
                              element_size)
        # Which window, which shards lie in it and who copies decide what each process does, so ranks must agree
        # on them, including the senders and the reserve layout each derived from settings it read locally.
        mapping = None if window is None else (window.identity, window.members, window.direction, hosts, window.puts,
                                               window.pack_bytes, tuple(sorted(offsets.items())),
                                               senders if isinstance(senders, bool) else tuple(sorted(senders)),
                                               tuple(sorted(packed.items())))
        fingerprint = (3, str(dtype), budget.bytes_per_peer, tuple(sorted(endpoints.source.items())),
                       tuple(sorted(endpoints.target.items())),
                       tuple((request.key, digests[id(request.plan)]) for request in requests), mapping)
        digest = zlib.crc32(repr(fingerprint).encode())
        # The same computation as schedule_transfers, so what it reports is what runs here.
        paused = _collector_paused() if keep else contextlib.nullcontext()
        with paused:
            lane = _lanes(indexed, [rank], budget.bytes_per_peer // element_size, window_locations, hosts, senders,
                          set(packed), _registered_locations(requests),
                          None if device.type == 'cpu' else _host_locations(requests))[rank]
            # A local copy whose source and target are the same memory moves nothing. It is dropped here,
            # before the agreement, for a one-shot move and for every run of a prepared handle.
            if aliased:
                # Window copies, puts and packed operations are not in the lane; staged ones are.
                window_operations = [] if window_locations is None else [
                    (item, operation) for item, operation in indexed
                    if rank in (operation.from_process, operation.to_process) and (
                        (operation.from_process, operation.to_process) in packed or _mapped_direction(
                            item, operation, window_locations, window.direction, hosts, senders) is not None)
                ]
                copies = _validate_aliases(requests, lane, element_size, rank, window_operations)
            else:
                copies = lane.local_copies
            recv_arenas = {
                peer: torch.empty(size, dtype=dtype, device=device)
                for peer, size in lane.recv_arena.items()
            }
            send_arenas = {
                peer: torch.empty(size, dtype=dtype, device=device)
                for peer, size in lane.send_arena.items()
            }
            mapped, mapped_bytes, mapped_total = _mapped_share(indexed, window_locations, window, rank, hosts, senders)
            if hosts is not None and senders:
                put_runs, put_counts = _put_share(indexed, window_locations, window, rank, hosts, requests, offsets,
                                                  element_size, senders)
                puts = tuple(_put_views(put_runs, window, rank))
                if packed:
                    into, out_of, landing = _pack_views(indexed, packed, window_locations, hosts, senders, requests,
                                                        window, rank, dtype)
                    pack_copies, unpack_copies = tuple(into), tuple(out_of)
                    puts += tuple(landing)
                    for sender, receiver in packed:
                        if receiver == rank:
                            put_counts[sender] = put_counts.get(sender, 0) + 1
                    mapped_total += len(packed)
                mapped_bytes += sum(source.numel() for _, _, source in puts)
            # Both paths resolve the copy views here, inside the shared check below: the keep path feeds
            # them to the copier, the one-shot path runs them, and a map into a peer's window can still
            # fail on one process after everyone agreed, so either way a failure must refuse every
            # process before data moves, as the prepare path does.
            local_copies = tuple(_local_copy_views(copies, requests, dtype))
            mapped_copies = tuple(_mapped_copy_views(mapped, requests, offsets, window, dtype))
            if keep:
                rounds = list(_round_views(lane, recv_arenas, send_arenas, requests, dtype))
                layout = _buffer_layout(requests)
                if copier is None:
                    from .affine_transfer_copy import sequential_copies as copier
                # Copier build failures, of any kind, refuse the batch on every process: they take the
                # shared exit below instead of raising on one process while its peers wait.
                copier = _safe_copier(copier)
                packs, unpacks = _round_copiers(rounds, copier)
                local_copy = copier([(target, source) for target, source, _ in local_copies])
                # A peer's window is device memory mapped into this process, so the same table format covers
                # copies whose destination or source lies in it.
                if mapped_copies:
                    mapped_copy = copier(mapped_copies)
                if pack_copies:
                    pack_copy = copier(pack_copies)
                if unpack_copies:
                    unpack_copy = copier(unpack_copies)
    except Exception as caught:
        # Any preflight, peer-map or copier build failure must join the collective refusal.
        error = caught
        rejected = 1
        recv_arenas, send_arenas, rounds = {}, {}, []
        packs, unpacks, local_copy = [], [], None
        local_copies, mapped, mapped_copies, mapped_copy = (), (), (), None
        puts, put_counts = (), {}
        pack_copies, unpack_copies, pack_copy, unpack_copy = (), (), None, None
        print(f'[transfer] rank {rank} rejected the batch: {caught}', file=sys.stderr, flush=True)

    preparations = [preparation]
    # Invalid metadata must not be inspected again while constructing the agreement payload.
    if world_size > 1:
        local = torch.tensor([digest, rejected, preparation, members, member_digest], dtype=torch.int64, device=device)
        seen = torch.empty((world_size, 5), dtype=torch.int64, device=device)
        dist.all_gather(list(seen.unbind(0)), local, group=group)
        # Read the complete decision once instead of synchronizing each rank's scalar separately.
        decisions = seen.cpu().tolist()
        if any(row[1] for row in decisions):
            raise AffineTransferExecutionError(
                'a rank rejected the transfer batch before it began; no data moved') from error
        if len({row[0] for row in decisions}) != 1:
            raise AffineTransferExecutionError('ranks disagree about the transfer schedule (batch schedule)')
        # Each process has its own place in the list it passed, so all of a list's processes are there when as many
        # processes passed it as it has places.
        passed = Counter((row[3], row[4]) for row in decisions if row[3])
        if any(times != size for (size, _), times in passed.items()):
            raise AffineTransferExecutionError('the processes of a node group did not all pass it; no data moved')
        preparations = [row[2] for row in decisions]
        if members > 1:
            # Not every member has a message in every round, but all of them must take part in a group's first call.
            dist.all_reduce(torch.zeros(1, device=device), group=node_group.group)
    elif rejected:
        raise AffineTransferExecutionError(f'the transfer batch was rejected before data moved: {error}') from error

    return _Agreement(lane=lane,
                      copies=copies,
                      recv_arenas=recv_arenas,
                      send_arenas=send_arenas,
                      rounds=rounds,
                      local_copies=local_copies,
                      layout=layout,
                      segments=sum(len(request.plan.segments) for request in requests),
                      chunks=len(indexed),
                      element_size=element_size,
                      identity=_identity(digest, preparations),
                      world_size=world_size,
                      device=device,
                      stream_ordered=stream_ordered,
                      packs=packs,
                      unpacks=unpacks,
                      local_copy=local_copy,
                      mapped=mapped,
                      offsets=offsets,
                      mapped_bytes=mapped_bytes,
                      mapped_total=mapped_total,
                      mapped_copies=mapped_copies,
                      mapped_copy=mapped_copy,
                      copier=copier,
                      puts=puts,
                      put_counts=put_counts,
                      pack_copies=pack_copies,
                      unpack_copies=unpack_copies,
                      pack_copy=pack_copy,
                      unpack_copy=unpack_copy)


def _round_copiers(rounds, copier: Copier) -> Tuple[List[Callable[[], None]], List[Callable[[], None]]]:
    """Per round, the callable for its packs and the callable for its unpacks."""
    packs = [copier([pair for staged in sends for pair in staged.copies]) for _, sends in rounds]
    unpacks = [copier([pair for staged in recvs for pair in staged.copies]) for recvs, _ in rounds]
    return packs, unpacks


def _safe_copier(copier: Copier) -> Copier:
    """A caller's copier behind the shared refusal: any build failure is the error prepare refuses on."""

    def build(pairs):
        try:
            return copier(pairs)
        except Exception as build_failure:
            # Without this fold, a copier that raises anything but the checked value errors on one
            # process alone, and its peers wait in the move or the final barrier instead of refusing.
            raise AffineTransferExecutionError(f'the copier failed to build a copy list: {build_failure}') \
                from build_failure

    return build


def _mapped_share(indexed,
                  window_locations: Optional[_WindowLocations],
                  window: Optional[TransferWindow],
                  rank: int,
                  hosts: Optional[Sequence[int]] = None,
                  puts: Union[bool, FrozenSet[int]] = False) -> Tuple[Tuple, int, int]:
    """This process's window copies in the order it makes them, their bytes, and the group's count.

    The count includes puts, which ``_put_share`` lays out.
    """
    if window is None:
        return (), 0, 0
    copies = _window_copies(indexed, window_locations, window.direction, hosts, puts)
    mine = tuple(_own_copies(copies, rank))
    return mine, sum(operation.payload_bytes for _, operation, _ in mine), len(copies)


def _put_share(indexed, window_locations: _WindowLocations, window: TransferWindow, rank: int, hosts: Sequence[int],
               requests: Sequence[TransferRequest], offsets: Mapping[Tuple, int], element_size: int,
               puts: Union[bool, FrozenSet[int]]) -> Tuple[Dict[int, List[Tuple[int, int, int]]], Dict[int, int]]:
    """This process's puts by destination, as ``(source byte, target byte, bytes)`` runs of the two windows,
    and how many puts land here from each process.

    Chunks that sit next to each other on both sides, of one parameter or of neighbouring ones, become one
    put: every put pays a fixed cost, and chunking only follows the staging budget, which a put does not use.
    Capping a put at a staging chunk was no faster. The target computes the same runs as the
    source, so it knows how many signals to wait for.
    """
    runs: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = {}
    for item, operation in indexed:
        if rank not in (operation.from_process, operation.to_process) or not operation.elements:
            continue
        if _mapped_direction(item, operation, window_locations, window.direction, hosts, puts) != 'put':
            continue
        key, segment = requests[item].key, operation.segment
        source = (offsets[(key, 'source', segment.source_rank)] + operation.source_offset) * element_size
        target = (offsets[(key, 'target', segment.target_rank)] + operation.target_offset) * element_size
        pair = (operation.from_process, operation.to_process)
        runs.setdefault(pair, []).append((source, target, operation.elements * element_size))
    outgoing, incoming = {}, {}
    for (from_process, to_process), pair_runs in runs.items():
        merged = _joined_runs(pair_runs)
        if from_process == rank:
            outgoing[to_process] = merged
        else:
            incoming[from_process] = len(merged)
    return outgoing, incoming


def _joined_runs(runs: Sequence[Tuple[int, int, int]]) -> List[Tuple[int, int, int]]:
    """``(source, target, length)`` runs with those next to each other on both sides joined."""
    merged = []
    for source, target, length in sorted(runs):
        if merged and merged[-1][0] + merged[-1][2] == source and merged[-1][1] + merged[-1][2] == target:
            merged[-1] = (merged[-1][0], merged[-1][1], merged[-1][2] + length)
        else:
            merged.append((source, target, length))
    return merged


def _put_views(runs: Mapping[int, List[Tuple[int, int, int]]], window: TransferWindow, rank: int):
    """Each put as ``(peer, landing handle, source)``, starting at a different peer than this process's
    neighbours, for the reason ``_staggered`` gives."""
    peers = sorted(runs)
    if not peers:
        return
    start = rank % len(peers)
    for peer in peers[start:] + peers[:start]:
        for source, target, nbytes in runs[peer]:
            yield peer, window.remote(target), window.pool[source:source + nbytes]


def _identity(digest: int, preparations: Sequence[int]) -> int:
    """One preparation, named the same way on every process: its digest and each process's call count."""
    hashed = hashlib.blake2b(repr((digest, tuple(preparations))).encode(), digest_size=8).digest()
    # Shifted to fit the signed 64-bit element that carries it in run's check.
    return int.from_bytes(hashed, 'little') >> 1


@torch.no_grad()
def prepare_transfers(requests: Sequence[TransferRequest],
                      endpoints: TransferEndpoints,
                      dtype: torch.dtype,
                      budget: StagingBudget = StagingBudget(),
                      group: Optional[object] = None,
                      copier: Optional[Copier] = None,
                      window: Optional[TransferWindow] = None,
                      node_group: Optional[NodeGroup] = None) -> 'PreparedTransfer':
    """Everything ``execute_transfers`` does before data moves, done once for repeated runs.

    Collective, with the same preflight and refusal contract as ``execute_transfers``. The handle keeps
    the requests' buffers, the staging arenas and a view of every region each round packs, unpacks or
    copies locally, so ``PreparedTransfer.run`` only moves data. The buffers must stay where they are,
    and every process must run the handle the same number of times; ``run`` checks both by default.

    ``copier`` turns each list of ``(destination, source)`` region copies -- a round's packs, a round's
    unpacks, the copies that stay on this process, and the copies it makes through a ``window`` -- into
    the callable ``run`` invokes for it.
    ``affine_transfer_copy.sequential_copies`` (one ``copy_`` per region) is the default;
    ``affine_transfer_copy.fused_copies`` copies each list with one kernel launch where the device allows.
    Processes may pass different copiers, since it does not change what moves.

    With a ``window``, created over ``group``, every process must pass the same one; the handle also
    keeps a view of every region this process copies in place through it, peer memory included.

    ``node_group`` is as in ``execute_transfers``.
    """
    agreed = _agree(requests,
                    endpoints,
                    dtype,
                    budget,
                    group,
                    keep=True,
                    copier=copier,
                    window=window,
                    node_group=node_group)
    return PreparedTransfer(_requests=tuple(requests),
                            _layout=agreed.layout,
                            _rounds=agreed.rounds,
                            _local_copies=agreed.local_copies,
                            _packs=agreed.packs,
                            _unpacks=agreed.unpacks,
                            _local_copy=agreed.local_copy,
                            _mapped_copies=agreed.mapped_copies,
                            _mapped_copy=agreed.mapped_copy,
                            _mapped_bytes=agreed.mapped_bytes,
                            _mapped_total=agreed.mapped_total,
                            _window=window,
                            _window_options=None if window is None else (window.puts, window.pack_bytes),
                            _puts=agreed.puts,
                            _put_counts=agreed.put_counts,
                            _pack_copy=agreed.pack_copy,
                            _unpack_copy=agreed.unpack_copy,
                            _lane=agreed.lane,
                            _dtype=dtype,
                            _copier=agreed.copier,
                            _segments=agreed.segments,
                            _chunks=agreed.chunks,
                            _element_size=agreed.element_size,
                            _identity=agreed.identity,
                            _group=group,
                            _node_group=node_group,
                            _world_size=agreed.world_size,
                            _device=agreed.device,
                            _stream_ordered=agreed.stream_ordered)


@dataclass(eq=False)
class PreparedTransfer:
    """A batch validated, agreed and laid out by ``prepare_transfers``; ``run`` only moves data.

    The handle holds the requests' buffers and views into them, so their storage stays allocated while
    the handle lives: drop it before ZeRO-3 ``offload_states`` if that memory should be freed, and
    prepare again after ``reload_states``. A buffer that moves to new storage would leave the views
    writing into the old one, so ``run`` checks first by default, but only the tensors it is shown. A
    view such as ``zero_param_storage_shard`` returns keeps its old storage when the partition behind it
    is re-pointed, so pass views like it rebuilt from the live state, as ``run(requests)``.
    """
    _requests: Tuple[TransferRequest, ...]
    _layout: Tuple
    # Per round: the receives, then the sends, each ordered by peer.
    _rounds: List[Tuple[List[_StagedRound], List[_StagedRound]]]
    # ``(target region, source region, bytes)`` for each copy that stays on this process.
    _local_copies: Tuple[Tuple[torch.Tensor, torch.Tensor, int], ...]
    # What ``copier`` built from the copy lists above: per round, the packs and the unpacks; then the local copies.
    _packs: List[Callable[[], None]]
    _unpacks: List[Callable[[], None]]
    _local_copy: Callable[[], None]
    # ``(target region, source region)`` for each window copy this process makes; one side is peer memory.
    _mapped_copies: Tuple[Tuple[torch.Tensor, torch.Tensor], ...]
    _mapped_copy: Callable[[], None]
    _mapped_bytes: int
    # Window copies over the whole group, so that every process decides the same about barriers.
    _mapped_total: int
    _window: Optional[TransferWindow]
    # The window's ``puts`` and ``pack_bytes`` when prepared, which decided what is put and what is staged.
    _window_options: Optional[Tuple]
    # ``(peer, landing handle, source run)`` for each put this process makes, and how many land here per peer.
    _puts: Tuple[Tuple[int, object, torch.Tensor], ...]
    _put_counts: Dict[int, int]
    # Packs into the window's reserve before the puts, and unpacks out of it after them.
    _pack_copy: Optional[Callable[[], None]]
    _unpack_copy: Optional[Callable[[], None]]
    # What rebuilding the staging after ``release_staging`` needs.
    _lane: '_Lane'
    _dtype: torch.dtype
    _copier: Copier
    _segments: int
    _chunks: int
    _element_size: int
    # Differs between any two prepare_transfers calls, even for the same batch; see _preparations.
    _identity: int
    _group: Optional[object]
    _node_group: Optional[NodeGroup]
    _world_size: int
    _device: torch.device
    _stream_ordered: bool
    _runs: int = 0
    _released: bool = False

    @torch.no_grad()
    def run(self, requests: Optional[Sequence[TransferRequest]] = None, *, check: bool = True) -> TransferStats:
        """Move the batch again from the buffers' current contents. Collective; synchronous on return.

        A run that restages after ``release_staging`` refuses on every process, whatever the caller's
        copier raises when the views are rebuilt, for the same reason prepare does.

        With ``check`` (the default), every process first compares its buffers with what it prepared:
        ``requests``, rebuilt from the live state such as fresh ``zero_param_storage_shard`` views, or
        else the tensors the handle holds, which catches a buffer re-pointed in place (``.data = ...``).
        One small all-gather then refuses, on every process and before any data moves, if a buffer
        moved or changed shape, or the window's ``puts`` or ``pack_bytes`` changed, on any process, or
        if the processes are not running the same handle for the same time. Prepare the batch again after
        a refusal. ``check=False`` skips that collective, for a caller that already guarantees all three;
        every process must pass the same ``check``. The aliases between buffers, and which local copies
        are dropped because their source and target are the same memory, were decided at prepare too, so
        ``check=False`` cannot see that a moved buffer changed them.

        A run after ``release_staging`` first allocates the staging again and rebuilds its views. With
        ``check``, a process that cannot refuses on every process; without it, that process raises alone.

        A run with window copies anywhere in the group ends with a group barrier, and without ``check``
        every run also starts with one, so owners and copiers never overlap on a window shard.
        """
        failed = 0
        # Views of a moved buffer may not even build, and the check refuses the run anyway: skip restaging.
        moved = self._moved(requests) if check else 0
        if self._released and not moved:
            if check and requests is not None:
                # The check passed for these buffers, not for what the held requests' dicts point at now.
                self._requests = tuple(requests)
            try:
                self._restage()
            except Exception as caught:
                # ``_restage`` calls the caller's copier, which may raise anything; a refusal must not
                # depend on the kind of error, or one process would raise alone and its peers wait.
                if not check:
                    raise AffineTransferExecutionError(f'could not rebuild the staging: {caught}') from caught
                failed = 1
                print(f'[transfer] could not rebuild the staging: {caught}', file=sys.stderr, flush=True)
        if check:
            self._check(moved, failed)
        elif self._mapped_total:
            import deepspeed.comm as dist
            # Owners may have rewritten their window shards since prepare or the last run, and nothing else
            # orders those writes before a peer's copies; the check covers that case when it runs.
            dist.barrier(group=self._group)
        return self._move()

    def release_staging(self) -> None:
        """Free the staging arenas between runs; the next ``run`` allocates them again.

        For a caller that needs the memory between syncs more than it needs the next run to be fast. The
        buffers, the local copies and the window copies stay prepared, since they hold no staging. Local
        and idempotent: a process may release on its own, because the next run rebuilds the same rounds and
        messages. If allocating them again may fail, run with ``check``: a process that cannot then refuses
        the run on every process, while without it that process raises alone and its peers wait for it.
        """
        self._rounds, self._packs, self._unpacks = [], [], []
        self._released = True

    def _restage(self) -> None:
        lane, dtype = self._lane, self._dtype
        recv_arenas = {
            peer: torch.empty(size, dtype=dtype, device=self._device)
            for peer, size in lane.recv_arena.items()
        }
        send_arenas = {
            peer: torch.empty(size, dtype=dtype, device=self._device)
            for peer, size in lane.send_arena.items()
        }
        with _collector_paused():
            rounds = list(_round_views(lane, recv_arenas, send_arenas, self._requests, dtype))
        self._packs, self._unpacks = _round_copiers(rounds, self._copier)
        self._rounds = rounds
        self._released = False

    def _moved(self, requests: Optional[Sequence[TransferRequest]]) -> int:
        try:
            moved = int(_buffer_layout(self._requests if requests is None else requests) != self._layout)
            if self._window is not None and (self._window.puts, self._window.pack_bytes) != self._window_options:
                moved = 1
            return moved
        except (AttributeError, TypeError, RuntimeError):
            return 1

    def _check(self, moved: int, failed: int = 0) -> None:
        import deepspeed.comm as dist
        if self._world_size > 1:
            # One process raising alone would leave its peers waiting in the transfer.
            local = torch.tensor([self._identity, self._runs, moved, failed], dtype=torch.int64, device=self._device)
            seen = torch.empty((self._world_size, 4), dtype=torch.int64, device=self._device)
            dist.all_gather(list(seen.unbind(0)), local, group=self._group)
            # The decision is taken on the device, so a run whose buffers did not move pays no host
            # round-trip: only a refusal reads the gathered rows back. The scalar read below is that
            # round-trip's floor, since Python must know whether to raise before it can do anything else.
            refused = seen[:, 3].any() | seen[:, 2].any() | (seen[:, :2] != seen[0, :2]).any()
            if refused.item():
                decisions = seen.cpu().tolist()
                if any(row[3] for row in decisions):
                    failed = 1
                elif any(row[2] for row in decisions):
                    moved = 1
                elif len({(row[0], row[1]) for row in decisions}) != 1:
                    raise AffineTransferExecutionError('processes are not running the same prepared transfer for the '
                                                       'same time; no data moved')
        if failed:
            raise AffineTransferExecutionError('a process could not rebuild the released staging; '
                                               'no data moved')
        if moved:
            raise AffineTransferExecutionError('a buffer or the window options of the prepared transfer moved or '
                                               'changed since prepare_transfers; prepare the batch again. No data '
                                               'moved.')

    def _move(self) -> TransferStats:
        sent, received, copied = _run_rounds(self._rounds,
                                             len(self._rounds),
                                             self._local_copies,
                                             self._group,
                                             self._element_size,
                                             self._stream_ordered,
                                             packs=self._packs,
                                             unpacks=self._unpacks,
                                             local_copy=self._local_copy,
                                             node_group=self._node_group)
        _run_mapped(self._mapped_copies, self._mapped_copy, self._mapped_total, self._group, self._stream_ordered,
                    self._window, self._puts, self._put_counts, self._pack_copy, self._unpack_copy)
        self._runs += 1
        return TransferStats(self._segments, self._chunks, len(self._rounds), copied, sent, received,
                             self._mapped_bytes)


def _run_mapped(mapped_copies,
                mapped_copy: Optional[Callable[[], None]],
                mapped_total: int,
                group: Optional[object],
                stream_ordered: bool,
                window: Optional[TransferWindow] = None,
                puts: Sequence[Tuple[int, object, torch.Tensor]] = (),
                put_counts: Optional[Mapping[int, int]] = None,
                pack=None,
                unpack=None) -> None:
    """This process's puts and window copies, then the barrier that hands every window shard back to its owner."""
    if not mapped_total:
        return
    import deepspeed.comm as dist
    # ``pack`` and ``unpack`` are a copier's callable or ``(destination, source)`` pairs to copy one by one.
    _copy_all(pack)
    # Puts first: the network carries them while the copies below use the links inside the host.
    if puts:
        window.put_all(puts)
    if mapped_copy is not None:
        mapped_copy()
    else:
        for target, source in mapped_copies:
            target.copy_(source)
    # A put's source is free and its target written only once the target has seen its signal.
    for peer, landing in (put_counts or {}).items():
        window.wait(peer, landing)
    _copy_all(unpack)
    if stream_ordered:
        get_accelerator().current_stream().synchronize()
    # A pulled source or pushed target belongs to another process: neither may be reused until every
    # copier is done.
    dist.barrier(group=group)


def _copy_all(copies) -> None:
    if callable(copies):
        copies()
    else:
        for target, source in copies or ():
            target.copy_(source)


def _node_group_fingerprint(node_group: NodeGroup, rank: int) -> Tuple[int, int]:
    """How many processes ``node_group`` has and a digest of which, once it is known to be this process's group."""
    import deepspeed.comm as dist
    processes, group = tuple(node_group.processes), node_group.group
    if callable(getattr(group, 'rank', None)):
        place, size = group.rank(), group.size()
    else:
        place, size = dist.get_rank(group=group), dist.get_world_size(group=group)
    # A process outside the group has rank -1 in it, which names no place in the list.
    if size != len(processes) or processes[place:place + 1] != (rank, ):
        raise AffineTransferExecutionError(f'process {rank} has rank {place} of {size} in its node group, which does '
                                           f'not fit the processes {processes}')
    digest = hashlib.blake2b(repr(processes).encode(), digest_size=8).digest()
    return len(processes), int.from_bytes(digest, 'big', signed=True)


def _run_rounds(rounds,
                round_count: int,
                local_copies,
                group: Optional[object],
                element_size: int,
                stream_ordered: bool,
                packs: Optional[Sequence[Callable[[], None]]] = None,
                unpacks: Optional[Sequence[Callable[[], None]]] = None,
                local_copy: Optional[Callable[[], None]] = None,
                node_group: Optional[NodeGroup] = None) -> Tuple[int, int, int]:
    """Move the rounds in order, then the local copies; returns the bytes sent, received and copied.

    ``packs``, ``unpacks`` and ``local_copy`` are a prepared handle's copier callables; without them,
    each region is copied with ``copy_``.
    """
    import deepspeed.comm as dist
    node_ranks = {} if node_group is None else {process: r for r, process in enumerate(node_group.processes)}

    def message(direction, staged):
        through, peer = group, staged.peer
        if peer in node_ranks:
            through, peer = node_group.group, node_ranks[peer]
        return dist.P2POp(direction,
                          staged.payload,
                          dist.get_global_rank(through, peer) if through is not None else peer,
                          group=through)

    sent = received = copied = 0
    pending = []
    for round_index, (recvs, sends) in enumerate(rounds):
        if packs is not None:
            packs[round_index]()
        else:
            for staged in sends:
                for destination, source in staged.copies:
                    destination.copy_(source)
        p2p = [(dist.irecv, staged) for staged in recvs] + [(dist.isend, staged) for staged in sends]
        # A batch goes through one group. Every process posts those of its node first, so no two wait for each other.
        inside = [message(direction, staged) for direction, staged in p2p if staged.peer in node_ranks]
        outside = [message(direction, staged) for direction, staged in p2p if staged.peer not in node_ranks]
        for operations in (inside, outside):
            for handle in dist.batch_isend_irecv(operations) if operations else ():
                block_stream = getattr(handle, 'block_current_stream', None)
                if stream_ordered and callable(block_stream):
                    # Order arena reuse on the caller stream; transport errors surface at the bounded drain below.
                    block_stream()
                    pending.append(handle)
                else:
                    handle.wait()
        # Stream ordering already protects arena reuse. Bound retained handles while avoiding
        # a host polling delay after every small group of rounds; all errors are observed on return.
        if (round_index + 1) % ROUNDS_PER_WAIT == 0 or round_index + 1 == round_count:
            for handle in pending:
                handle.wait()
            pending.clear()
        sent += sum(staged.payload.numel() for staged in sends) * element_size
        received += sum(staged.payload.numel() for staged in recvs) * element_size
        if unpacks is not None:
            unpacks[round_index]()
        else:
            for staged in recvs:
                for destination, source in staged.copies:
                    destination.copy_(source)

    if local_copy is not None:
        local_copy()
    for target, source, size in local_copies:
        if local_copy is None:
            target.copy_(source)
        copied += size

    if stream_ordered:
        get_accelerator().current_stream().synchronize()
    return sent, received, copied


@contextlib.contextmanager
def _collector_paused():
    """Pause Python's cyclic garbage collector while a batch's views are built.

    Tens of thousands of views and tuples stay alive together there, and every collection their
    allocation triggers walks them all again: at 8 processes on CPU that was a third of a one-shot
    ``execute_transfers``. They hold no reference cycles, so there is nothing for it to collect.
    """
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def _operation_region(requests, item, operation, dtype, source: bool) -> torch.Tensor:
    """One operation's region in its source or target buffer, as a view."""
    segment = operation.segment
    if source:
        flat = _flat(segment.source_rank, requests[item].source_buffers, dtype)
        return _region(flat, operation.source_offset, operation.chunk_shape, segment.source_strides)
    flat = _flat(segment.target_rank, requests[item].target_buffers, dtype)
    return _region(flat, operation.target_offset, operation.chunk_shape, segment.target_strides)


def _mapped_copy_views(mapped, requests, offsets, window, dtype):
    """Each window copy as ``(target, source)`` views; the peer's side is addressed through the window."""
    for item, operation, direction in mapped:
        key, segment = requests[item].key, operation.segment
        if direction == 'pull':
            peer = window.peer(operation.from_process, dtype)
            base = offsets[(key, 'source', segment.source_rank)]
            source = _region(peer, base + operation.source_offset, operation.chunk_shape, segment.source_strides)
            yield _operation_region(requests, item, operation, dtype, source=False), source
        else:
            peer = window.peer(operation.to_process, dtype)
            base = offsets[(key, 'target', segment.target_rank)]
            target = _region(peer, base + operation.target_offset, operation.chunk_shape, segment.target_strides)
            yield target, _operation_region(requests, item, operation, dtype, source=True)


def _round_count(lane: _Lane) -> int:
    return max((len(rounds) for rounds in list(lane.recv_rounds.values()) + list(lane.send_rounds.values())),
               default=0)


def _round_views(lane: _Lane, recv_arenas, send_arenas, requests, dtype):
    """Each round's receives, then its sends, ordered by peer, as wire payloads and the copies around them."""
    for index in range(_round_count(lane)):
        recvs, sends = [], []
        for peer, peer_rounds in sorted(lane.recv_rounds.items()):
            if index < len(peer_rounds):
                direct, arena = lane.recv_direct[peer][index], recv_arenas.get(peer)
                recvs.append(_staged_round(peer, peer_rounds[index], direct, arena, requests, dtype, source=False))
        for peer, peer_rounds in sorted(lane.send_rounds.items()):
            if index < len(peer_rounds):
                direct, arena = lane.send_direct[peer][index], send_arenas.get(peer)
                sends.append(_staged_round(peer, peer_rounds[index], direct, arena, requests, dtype, source=True))
        yield recvs, sends


def _staged_round(peer, peer_round, direct, arena, requests, dtype, source: bool) -> _StagedRound:
    """One peer's message in one direction, resolved to its wire payload and the copies around it."""
    entries, elements = peer_round
    if direct:
        return _StagedRound(peer, _direct_payload(entries, requests, dtype, source), ())
    copies = []
    for item, operation, offset in entries:
        slot = arena[offset:offset + operation.elements].view(operation.chunk_shape)
        region = _operation_region(requests, item, operation, dtype, source)
        copies.append((slot, region) if source else (region, slot))
    return _StagedRound(peer, arena[:elements], tuple(copies))


def _local_copy_views(copies: Sequence[Tuple[int, _Operation]], requests, dtype):
    """``(target region, source region, bytes)`` for each copy that stays on this process."""
    for item, operation in copies:
        target = _operation_region(requests, item, operation, dtype, source=False)
        source = _operation_region(requests, item, operation, dtype, source=True)
        yield target, source, operation.payload_bytes


def _buffer_layout(requests: Sequence[TransferRequest]) -> Tuple:
    """Where each request's local buffers are, and under which plan; a moved buffer changes it."""
    layout = []
    for request in requests:
        for side, buffers in (('source', request.source_buffers), ('target', request.target_buffers)):
            for location in sorted(buffers):
                buffer = buffers[location]
                layout.append((request.key, request.plan, side, location, buffer.data_ptr(), tuple(buffer.shape),
                               buffer.stride(), buffer.dtype, buffer.device, buffer.is_conj(), buffer.is_neg()))
    return tuple(layout)


def _data_range(buffer: torch.Tensor) -> Tuple[torch.device, int, int]:
    """Byte extent a tensor's elements occupy in storage, tagged with its device."""
    start = buffer.data_ptr()
    span = buffer.numel() * buffer.element_size()
    return buffer.device, start, start + span


def _flat(location: int, buffers: Mapping[int, torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
    """The buffer for ``location`` as its own elements, without copying it."""
    try:
        buffer = buffers[location]
    except KeyError:
        raise AffineTransferExecutionError(f'location {location} is bound to this process but holds no buffer')
    if buffer.layout != torch.strided or not buffer.is_contiguous():
        raise AffineTransferExecutionError(f'location {location}: shard is not contiguous in its own storage')
    if buffer.is_conj() or buffer.is_neg():
        # Point-to-point transport does not carry the lazy bit, and such a view of a destination is not
        # the destination itself. Refusing it here refuses it wherever the copy would run.
        raise AffineTransferExecutionError(f'location {location}: shard is a conjugate or negative view; '
                                           'pass it resolved (resolve_conj, resolve_neg)')
    if buffer.dtype != dtype:
        raise AffineTransferExecutionError(f'location {location}: {buffer.dtype} is not {dtype}')
    return buffer.view(-1)


def _region(flat: torch.Tensor, offset: int, shape: Tuple[int, ...], strides: Tuple[int, ...]) -> torch.Tensor:
    """``flat`` viewed as one planned copy region.

    Plan offsets count elements from the first element of the shard; ``as_strided`` counts from the
    start of the storage. Adding the buffer's own storage offset is the explicit form of that, and the
    alternative -- making the buffer contiguous -- would copy the whole shard to fix arithmetic.
    """
    return torch.as_strided(flat, size=shape, stride=strides, storage_offset=flat.storage_offset() + offset)
