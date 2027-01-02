# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Keep an inference copy of a ZeRO model's weights current, with one call per sync.

:class:`~deepspeed.runtime.rollout.affine_weight_sync.AffineWeightSync` plans the copies from two maps, but its caller
still derives the trainer's maps, shares them with the ranks that hold no engine, resolves the trainer's shards before
every sync and decides when a batch is prepared. :func:`weight_sync` takes all of that from the engine, so the caller
passes only the inference layout and, at each sync, the inference shards. From a rollout that generates with an engine
of its own, it takes those too.
"""

import json
import pickle
import socket
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import torch

import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.checkpoint.affine import AffinePiece, ParamAffineMap
from deepspeed.checkpoint.affine_digest import digest_length, stream_digest
from deepspeed.checkpoint.affine_replica_policy import least_time
from deepspeed.checkpoint.affine_streams import BoundStreams, PeerStreams, exchange
from deepspeed.checkpoint.affine_transfer_calibration import INTER_NODE, INTRA_NODE, fit_links
from deepspeed.checkpoint.affine_transfer_cost import TransferCostModel, node_route
from deepspeed.checkpoint.affine_transfer_executor import (AffineTransferExecutionError, PreparedTransfer,
                                                           StagingBudget, TransferRequest, TransferStats)
from deepspeed.checkpoint.zero_affine import autotp_storage_affine_maps, zero_param_storage_shard
from deepspeed.runtime.rollout.affine_weight_sync import (AffineWeightSync, replicated_layout_map,
                                                          zero_param_shaped_storage_map)
from deepspeed.runtime.rollout.zero3_repartition import Zero3Repartition

__all__ = ['weight_sync', 'WeightSync', 'RolloutWeightSync']


def weight_sync(*,
                engine,
                target_layouts: Optional[Mapping[str, ParamAffineMap]] = None,
                replicas: Optional[Sequence[Sequence[int]]] = None,
                rollout=None,
                group=None,
                ranks: str = 'global') -> Union['WeightSync', 'RolloutWeightSync']:
    """Plan the copies of a ZeRO engine's parameters into every replica of an inference copy; move nothing yet.

    The inference copy is described by ``target_layouts`` and ``replicas``, or it is a ``rollout`` that generates with
    an engine of its own, whose layout and ranks are read from that engine. Collective over ``group``: every rank of it
    calls this with the same ``target_layouts`` and ``replicas``, or with neither of them.

    The engine's ``affine_transfer`` config sets the staging budget, whether each sync is verified and the link
    calibration that decides which holder a replicated block is read from, on the ranks without an engine too.

    Args:
        engine: the DeepSpeed engine on the ranks that hold it, ``None`` on the other ranks of ``group``. ZeRO
            partitions its parameters over data parallelism alone, with no tensor or pipeline parallelism. A rank that
            ``Zero3Repartition`` took out of the engine may pass either.
        target_layouts: ``{name: map}``, how one inference replica splits each of the engine's parameters, keyed by
            tensor-parallel rank ``0 .. tp - 1`` as for :func:`replicated_layout_map`. Every parameter must be named,
            so that none is left stale.
        replicas: ``replicas[i][j]`` is the global rank that is tensor-parallel rank ``j`` of replica ``i``, or its
            rank in ``group`` with ``ranks='group'``.
        rollout: a :class:`~deepspeed.runtime.rollout.HybridEngineRollout` whose engine holds the same model in another
            layout, for example split by AutoTP while the trainer is not. ``None`` on ranks that hold none; a rank may
            hold it and the trainer. Parameters are copied, module buffers are not.
        group: the process group the copies cross, the world by default.
        ranks: ``'global'`` (the default), or ``'group'`` when ``group`` spans several torch worlds, such as a
            weight-update group between a trainer and a rollout that each run in their own world. Both worlds number
            their ranks from 0, so ``replicas`` are then ranks of ``group``, and the engine's storage maps are keyed
            by each trainer rank's rank in ``group`` instead of its rank in the trainer's world. Not with a
            ``rollout``.

    Returns:
        A :class:`WeightSync`, or with a ``rollout`` a :class:`RolloutWeightSync`.
    """
    if ranks not in ('global', 'group'):
        raise ValueError(f"ranks must be 'global' or 'group', not {ranks!r}.")
    if ranks == 'group' and group is None:
        raise ValueError("ranks='group' keys the maps by the ranks of group, so it needs a group.")
    if _into_a_rollout(target_layouts, replicas, rollout, group):
        if ranks == 'group':
            raise ValueError("ranks='group' needs target_layouts and replicas; a rollout's engine knows global ranks.")
        return RolloutWeightSync(engine, rollout, group)
    engine, source_maps, dtype, settings = _trainer_side(engine, group, ranks)
    target_maps = {name: replicated_layout_map(layout, replicas) for name, layout in target_layouts.items()}
    sync, verify = _planned(source_maps, target_maps, dtype, settings, group, ranks)
    return WeightSync(engine, sync, verify=verify)


def _into_a_rollout(target_layouts, replicas, rollout, group) -> bool:
    """Whether the ranks of ``group`` passed a rollout and no layouts. The same answer on every rank."""
    passed = [None] * dist.get_world_size(group=group)
    dist.all_gather_object(passed, (target_layouts is not None, replicas is not None, rollout is not None),
                           group=group)
    if set(passed) == {(True, True, False)}:
        return False
    # Only the ranks that hold the rollout can pass it.
    if set(passed) in ({(False, False, True)}, {(False, False, True), (False, False, False)}):
        return True
    raise ValueError('Every rank must pass target_layouts and replicas, or none of them may, and then the ranks that '
                     'hold the rollout pass that.')


def _trainer_side(engine, group, ranks: str):
    """The engine if this rank holds its weights, and on every rank its storage maps, dtype and transfer settings."""
    if not Zero3Repartition.holds_state(engine):
        engine = None  # Zero3Repartition freed the weights of a rank that left the engine.
    described = source_maps = None
    if engine is not None:
        params = dict(engine.module.named_parameters())
        config = engine._config.affine_transfer_config
        capacity, unusable = None, None
        if config.calibration_file is not None:
            try:
                capacity = _link_capacity(config.calibration_file)
            except Exception as error:
                # Whatever is wrong with the file, the ranks without an engine must hear of it too, below.
                reason = f'{type(error).__name__}: {error}'
                unusable = f'calibration_file {config.calibration_file!r} cannot be used: {reason}'
        settings = (config.staging_bytes_per_peer, config.verify, capacity, unusable)
        dtypes = sorted({param.dtype for param in params.values()}, key=str)
        unsupported = None
        try:
            source_maps = {name: zero_param_shaped_storage_map(param) for name, param in params.items()}
        except NotImplementedError as error:
            # Raising on the engine's ranks alone would leave the other ranks waiting in the exchange below.
            unsupported = str(error)
        described = (dtypes, unsupported, dist.get_rank(), settings)
    # Each description also carries its rank's global rank, for ranks='group'.
    gathered = [None] * dist.get_world_size(group=group)
    dist.all_gather_object(gathered, described, group=group)
    engine_ranks = [group_rank for group_rank, entry in enumerate(gathered) if entry is not None]
    if not engine_ranks:
        raise ValueError('No rank of the group passed an engine.')
    dtypes, unsupported, _, settings = gathered[engine_ranks[0]]
    if unsupported is not None:
        raise NotImplementedError(unsupported)
    if settings[-1] is not None:
        raise ValueError(settings[-1])
    if len(dtypes) != 1:
        raise ValueError(f'All parameters must share one dtype to move as one batch, not {dtypes}.')
    # The ranks without an engine plan too, so they need its storage maps. Maps are keyed by global rank, so every
    # rank with the engine describes the same storage, and one of them sends it. A map names every rank that holds a
    # piece, so gathering a copy from each of them would grow with the square of their number.
    source_maps = _broadcast_object(source_maps, engine_ranks[0], group)
    if ranks == 'group':
        # The gather is in group order, so an engine rank's place in it is its rank in the group.
        to_group = {}
        for group_rank, entry in enumerate(gathered):
            if entry is not None:
                _, _, engine_rank, _ = entry
                to_group[engine_rank] = group_rank
        holders = {rank for affine_map in source_maps.values() for rank in affine_map.shard_shapes}
        missing = sorted(holders - set(to_group))
        if missing:
            raise ValueError(
                f"The engine's ranks {missing} hold parameters but did not pass the engine in this group.")
        source_maps = {name: _relabeled(affine_map, to_group) for name, affine_map in source_maps.items()}
    return engine, source_maps, dtypes[0], settings


def _rollout_side(rollout, dtype: torch.dtype, group) -> Dict[str, ParamAffineMap]:
    """What each rank of the rollout's engine stores of every parameter, on every rank of ``group``."""
    described = target_maps = None
    if rollout is not None:
        error, dtypes = None, []
        try:
            engine = rollout.engine
            dtypes = sorted({param.dtype for param in engine.module.parameters()}, key=str)
            tp_group = None if engine.mpu is None else engine.mpu.get_model_parallel_group()
            target_maps = autotp_storage_affine_maps(engine.module,
                                                     tp_group=tp_group,
                                                     dp_group=engine.data_parallel_group)
        except Exception as caught:
            # The ranks without a rollout must hear of it too, below.
            error = f'{type(caught).__name__}: {caught}'
        described = (dtypes, error)
    gathered = [None] * dist.get_world_size(group=group)
    dist.all_gather_object(gathered, described, group=group)
    holders = [group_rank for group_rank, entry in enumerate(gathered) if entry is not None]
    for dtypes, error in (gathered[holder] for holder in holders):
        if error is not None:
            raise ValueError(f"The layout of the rollout's engine cannot be described: {error}")
        if dtypes != [dtype]:
            raise ValueError(f"The rollout's parameters are {dtypes}, but the trainer's are {dtype}.")
    return _broadcast_object(target_maps, holders[0], group)


def _planned(source_maps, target_maps, dtype: torch.dtype, settings, group, ranks: str):
    """The planned copies, and whether each sync is verified."""
    staging_bytes_per_peer, verify, capacity, _ = settings
    replica_policy = None
    if capacity is not None:
        hosts = [None] * dist.get_world_size(group=group)
        dist.all_gather_object(hosts, socket.gethostname(), group=group)
        # A copy runs between processes, which the executor numbers by their place in the group, as this gather does.
        nodes = {process: hosts.index(host) for process, host in enumerate(hosts)}
        replica_policy = least_time(TransferCostModel(node_route(nodes), capacity))
    sync = AffineWeightSync(source_maps,
                            target_maps,
                            dtype,
                            group=group,
                            budget=StagingBudget(staging_bytes_per_peer),
                            replica_policy=replica_policy,
                            ranks=ranks)
    return sync, verify


def _broadcast_object(obj, src: int, group):
    """``obj`` of rank ``src`` of ``group``, on every rank of it."""
    # Not broadcast_object_list: before torch 2.8 it looks for the sender by its rank in the default world, which is
    # not its rank in a group that spans two worlds.
    rank = dist.get_rank() if group is None else group.rank()
    sender = src if group is None else dist.get_global_rank(group, src)
    device = torch.device(get_accelerator().current_device_name())
    payload = torch.empty(0, dtype=torch.uint8, device=device)
    if rank == src:
        payload = torch.frombuffer(bytearray(pickle.dumps(obj)), dtype=torch.uint8).to(device)
    size = torch.tensor([payload.numel()], dtype=torch.int64, device=device)
    dist.broadcast(size, sender, group=group)
    if rank != src:
        payload = torch.empty(int(size.item()), dtype=torch.uint8, device=device)
    dist.broadcast(payload, sender, group=group)
    return obj if rank == src else pickle.loads(payload.cpu().numpy().tobytes())


def _link_capacity(calibration_file: str) -> Dict[str, float]:
    """Bytes per second of each kind of link ``node_route`` names, from a saved ``calibrate_links`` result."""
    with open(calibration_file) as file:
        links = fit_links(json.load(file))['peer']
    capacity = {}
    if INTRA_NODE in links:
        capacity['device_send'] = capacity['device_receive'] = links[INTRA_NODE]['bytes_per_second']
    if INTER_NODE in links:
        capacity['network_send'] = capacity['network_receive'] = links[INTER_NODE]['bytes_per_second']
    if not capacity:
        raise ValueError(f'it has no {INTRA_NODE!r} or {INTER_NODE!r} link; calibrate with path_of=node_path_of(...)')
    return capacity


def _relabeled(affine_map: ParamAffineMap, ranks: Mapping[int, int]) -> ParamAffineMap:
    """``affine_map`` with every rank it names, as a shard's key or as a piece's holder, renamed by ``ranks``."""
    shard_shapes = {ranks[rank]: shape for rank, shape in affine_map.shard_shapes.items()}
    pieces_by_rank = {}
    for rank, pieces in affine_map.pieces_by_rank.items():
        renamed = []
        for piece in pieces:
            locations = [ranks[location] for location in piece.locations]
            renamed.append(
                AffinePiece(piece.shape, piece.source_offset, piece.source_strides, piece.dest_offset,
                            piece.dest_strides, locations, piece.scale))
        pieces_by_rank[ranks[rank]] = renamed
    return ParamAffineMap(affine_map.logical_shape, shard_shapes, pieces_by_rank)


class WeightSync:
    """Copies the engine's current weights into the inference shards at each call; made by :func:`weight_sync`.

    The first call prepares the batch (:func:`~deepspeed.checkpoint.affine_transfer_executor.prepare_transfers`), and
    later calls only move data. Every rank of the group calls it, and :meth:`release`, at the same points.

    With ``verify``, each call ends by comparing a digest of every region a rank received with one of the region it was
    read from, and raises on every rank if any differs.
    """

    def __init__(self, engine, sync: AffineWeightSync, verify: bool = False):
        self._engine = engine
        self._sync = sync
        self._verify = verify
        self._prepared: Optional[PreparedTransfer] = None
        # The plans' regions packed per peer, for the check.
        self._streams: Optional[PeerStreams] = None
        self._bound: Optional[BoundStreams] = None
        if verify:
            endpoints, rank = sync.endpoints, sync.rank
            # None for a rank that holds no part of any parameter.
            process = endpoints.source.get(rank, endpoints.target.get(rank))
            self._streams = PeerStreams(list(sync.plans.values()), endpoints, sync.dtype, process)

    def __call__(self, target_buffers: Mapping[str, torch.Tensor]) -> TransferStats:
        """Copy every parameter. Collective; synchronous on return.

        ``target_buffers[name]`` is this rank's layout shard of ``name``, a contiguous tensor; ranks outside
        ``replicas`` pass ``{}``. Pass the same buffers at every call, such as a ``WeightArena``'s: other buffers make
        the call prepare again.
        """
        return self._run(lambda: target_buffers)

    def _run(self, targets: Callable[[], Mapping[str, torch.Tensor]]) -> TransferStats:
        try:
            sources, target_buffers = self._sources(), targets()
            requests = self._sync.requests(sources, target_buffers)
        except Exception as error:
            # Raising here would leave the other ranks waiting in the batch's preflight, so it raises on all of them.
            reason = f'{type(error).__name__}: {error}'
            requests = [TransferRequest('weight_sync', None, {}, {}, preflight_error=reason)]
        stats = self._copy(requests)
        if self._verify and self._differs(requests):
            names = self._differing_names(sources, target_buffers)
            raise AffineTransferExecutionError(f'the sync left {names} different from the trainer on some rank')
        return stats

    def _copy(self, requests) -> TransferStats:
        if self._prepared is not None:
            try:
                return self._prepared.run(requests)
            except AffineTransferExecutionError:
                # Every rank refused this run before any data moved: a buffer moved or changed since the batch was
                # prepared (ZeRO-3's reload_states() re-points every partition), or a rank could not allocate its
                # released staging again. Preparing again covers both, and raises if it cannot.
                self._prepared = None
        self._prepared = self._sync.prepare(requests)
        return self._prepared.run()

    def _bind(self, requests) -> BoundStreams:
        """The streams over the shards of ``requests``, made again only when a shard moved."""
        if self._bound is None or not self._bound.holds(requests):
            self._bound = BoundStreams(self._streams, requests, get_accelerator().current_device_name())
        return self._bound

    def _differs(self, requests) -> bool:
        """Whether any rank received anything different from what its source holds. The same answer on every rank."""
        bound = self._bind(requests)
        sent = {peer: _digests(windows) for peer, windows in bound.outgoing.items()}
        held = {peer: _digests(windows) for peer, windows in bound.incoming.items()}
        expected = {peer: torch.empty_like(digests) for peer, digests in held.items()}
        exchange(sent, expected, self._sync.group)
        # What stays on a rank has both its ends there.
        sent_here, held_here = (_digests(windows) for windows in bound.local)
        differs = (sent_here != held_here).any().to(torch.int64).view(1)
        for peer, digests in held.items():
            differs |= (digests != expected[peer]).any()
        dist.all_reduce(differs, op=dist.ReduceOp.MAX, group=self._sync.group)
        return bool(differs.item())

    def _differing_names(self, sources: Mapping[str, torch.Tensor], target_buffers: Mapping[str, torch.Tensor]):
        """The parameters behind a difference: every segment is digested on its own, which is slow but names it."""
        rank = self._sync.rank
        device = get_accelerator().current_device_name()
        element_size = torch.empty(0, dtype=self._sync.dtype).element_size()
        segments, length = [], 0
        for name, plan in self._sync.plans.items():
            for segment in plan.segments:
                rows = slice(length, length + digest_length(segment.numel * element_size))
                segments.append((name, segment, rows))
                length = rows.stop

        def digest(shard, offset, shape, strides):
            region = torch.as_strided(shard, shape, strides, shard.storage_offset() + offset)
            return stream_digest(region.reshape(-1).clone())

        # Each segment is read by one rank and written by one, so summing over the group gives every rank both digests.
        digests = torch.zeros(2, length, dtype=torch.int64, device=device)
        sent, received = digests
        for name, segment, rows in segments:
            if segment.source_rank == rank:
                sent[rows] = digest(sources[name], segment.source_offset, segment.shape, segment.source_strides)
            if segment.target_rank == rank:
                received[rows] = digest(target_buffers[name], segment.target_offset, segment.shape,
                                        segment.target_strides)
        dist.all_reduce(digests, group=self._sync.group)
        differs = (sent != received).tolist()
        return sorted({name for name, _, rows in segments if any(differs[rows])})

    def release(self) -> None:
        """Drop the prepared batch, which keeps every buffer it was prepared with allocated; the next call prepares.

        Call it before ``engine.offload_states()``, or the device memory that offloading should free stays allocated.
        """
        self._prepared = None
        self._bound = None

    def release_staging(self) -> None:
        """Free the staging buffers until the next call, which allocates them again."""
        if self._prepared is not None:
            self._prepared.release_staging()

    def _sources(self):
        # Resolved at every call, since offload_states() and reload_states() move the trainer's shards.
        if self._engine is None:
            return {}
        if self._engine.zero_optimization_stage() == 3:
            # zero_param_storage_shard refuses a parameter ZeRO-3 still holds gathered, as it does persistent
            # parameters between forwards. engine.empty_partition_cache() would also run gc.collect() and empty the
            # allocator's cache at every sync, which can take longer than the copies themselves.
            self._engine.optimizer.empty_partition_cache()
        return {name: zero_param_storage_shard(param) for name, param in self._engine.module.named_parameters()}


class RolloutWeightSync:
    """Copies the trainer's current weights into a rollout at each call; made by :func:`weight_sync`.

    Each call works as a :class:`WeightSync`'s, with the shards of the rollout's engine as the targets, and then lets
    the rollout refresh what it derived from the old weights. ``Zero3Repartition`` may move the trainer to other ranks
    between two calls: the copies are planned once for each set of ranks that has held it.
    """

    def __init__(self, engine, rollout, group=None):
        self._engine, self._rollout, self._group = engine, rollout, group
        self._syncs: Dict[Tuple[int, ...], WeightSync] = {}  # by the ranks that hold the trainer
        self._current = self._planned_for_now()

    def __call__(self) -> TransferStats:
        """Copy every parameter. Collective; synchronous on return. Call it between two batches of the rollout."""
        sync = self._planned_for_now()
        if sync is not self._current:
            # It would keep the partitions that the trainer had on the other ranks allocated.
            self._current.release()
            self._current = sync
        stats = sync._run(self._targets)
        if self._rollout is not None:
            self._rollout.refresh_weights()
        return stats

    def release(self) -> None:
        """As :meth:`WeightSync.release`: call it on every rank before the trainer is offloaded or moved."""
        self._current.release()

    def release_staging(self) -> None:
        """As :meth:`WeightSync.release_staging`."""
        self._current.release_staging()

    def _planned_for_now(self) -> WeightSync:
        world_size = dist.get_world_size(group=self._group)
        device = get_accelerator().current_device_name()
        holds = torch.tensor([Zero3Repartition.holds_state(self._engine)], dtype=torch.int64, device=device)
        everyone = torch.empty(world_size, dtype=torch.int64, device=device)
        dist.all_gather_into_tensor(everyone, holds, group=self._group)
        ranks = tuple(everyone.nonzero().view(-1).tolist())
        if ranks not in self._syncs:
            engine, source_maps, dtype, settings = _trainer_side(self._engine, self._group, 'global')
            target_maps = _rollout_side(self._rollout, dtype, self._group)
            sync, verify = _planned(source_maps, target_maps, dtype, settings, self._group, 'global')
            self._syncs[ranks] = WeightSync(engine, sync, verify=verify)
        return self._syncs[ranks]

    def _targets(self) -> Dict[str, torch.Tensor]:
        if self._rollout is None:
            return {}
        params = self._rollout.engine.module.named_parameters()
        return {name: zero_param_storage_shard(param) for name, param in params}


def _digests(windows) -> torch.Tensor:
    empty = torch.empty(0, dtype=torch.int64, device=get_accelerator().current_device_name())
    return torch.cat([empty, *(stream_digest(window.pack()) for window in windows)])
