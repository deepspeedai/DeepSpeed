# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Keep an inference copy of a ZeRO model's weights current, with one call per sync.

:class:`~deepspeed.runtime.rollout.affine_weight_sync.AffineWeightSync` plans the copies from two maps, but its caller
still derives the trainer's maps, shares them with the ranks that hold no engine, resolves the trainer's shards before
every sync and decides when a batch is prepared. :func:`weight_sync` takes all of that from the engine, so the caller
passes only the inference layout and, at each sync, the inference shards.
"""

from typing import Mapping, Optional, Sequence

import torch

import deepspeed.comm as dist
from deepspeed.checkpoint.affine import AffinePiece, ParamAffineMap
from deepspeed.checkpoint.affine_transfer_executor import (AffineTransferExecutionError, PreparedTransfer,
                                                           TransferRequest, TransferStats)
from deepspeed.checkpoint.zero_affine import zero_param_storage_shard
from deepspeed.runtime.rollout.affine_weight_sync import (AffineWeightSync, replicated_layout_map,
                                                          zero_param_shaped_storage_map)
from deepspeed.runtime.rollout.zero3_repartition import Zero3Repartition

__all__ = ['weight_sync', 'WeightSync']


def weight_sync(engine,
                target_layouts: Mapping[str, ParamAffineMap],
                replicas: Sequence[Sequence[int]],
                group=None,
                ranks: str = 'global') -> 'WeightSync':
    """Plan the copies of a ZeRO engine's parameters into every replica of an inference copy; move nothing yet.

    Collective over ``group``: every rank of it calls this with the same ``target_layouts`` and ``replicas``.

    Args:
        engine: the DeepSpeed engine on the ranks that hold it, ``None`` on the other ranks of ``group``. ZeRO
            partitions its parameters over data parallelism alone, with no tensor or pipeline parallelism. A rank that
            ``Zero3Repartition`` took out of the engine may pass either.
        target_layouts: ``{name: map}``, how one inference replica splits each of the engine's parameters, keyed by
            tensor-parallel rank ``0 .. tp - 1`` as for :func:`replicated_layout_map`. Every parameter must be named,
            so that none is left stale.
        replicas: ``replicas[i][j]`` is the global rank that is tensor-parallel rank ``j`` of replica ``i``, or its
            rank in ``group`` with ``ranks='group'``.
        group: the process group the copies cross, the world by default.
        ranks: ``'global'`` (the default), or ``'group'`` when ``group`` spans several torch worlds, such as a
            weight-update group between a trainer and a rollout that each run in their own world. Both worlds number
            their ranks from 0, so ``replicas`` are then ranks of ``group``, and the engine's storage maps are keyed
            by each trainer rank's rank in ``group`` instead of its rank in the trainer's world.
    """
    if ranks not in ('global', 'group'):
        raise ValueError(f"ranks must be 'global' or 'group', not {ranks!r}.")
    if ranks == 'group' and group is None:
        raise ValueError("ranks='group' keys the maps by the ranks of group, so it needs a group.")
    if not Zero3Repartition.holds_state(engine):
        engine = None  # Zero3Repartition freed the weights of a rank that left the engine.
    described = None
    if engine is not None:
        params = dict(engine.module.named_parameters())
        dtypes = sorted({param.dtype for param in params.values()}, key=str)
        try:
            maps = {name: zero_param_shaped_storage_map(param) for name, param in params.items()}
            described = (maps, dtypes, None, dist.get_rank())
        except NotImplementedError as unsupported:
            # Raising on the engine's ranks alone would leave the other ranks waiting in the exchange below.
            described = (None, dtypes, str(unsupported), dist.get_rank())
    # The ranks without an engine plan too, so they need its storage maps. Maps are keyed by global rank, so every
    # rank with the engine describes the same storage. Each description also carries its rank's global rank, for
    # ranks='group'.
    gathered = [None] * dist.get_world_size(group=group)
    dist.all_gather_object(gathered, described, group=group)
    descriptions = [entry for entry in gathered if entry is not None]
    if not descriptions:
        raise ValueError('No rank of the group passed an engine.')
    source_maps, dtypes, unsupported, _ = descriptions[0]
    if unsupported is not None:
        raise NotImplementedError(unsupported)
    if len(dtypes) != 1:
        raise ValueError(f'All parameters must share one dtype to move as one batch, not {dtypes}.')
    if ranks == 'group':
        # The gather is in group order, so an engine rank's place in it is its rank in the group.
        to_group = {}
        for group_rank, entry in enumerate(gathered):
            if entry is not None:
                _, _, _, engine_rank = entry
                to_group[engine_rank] = group_rank
        holders = {rank for affine_map in source_maps.values() for rank in affine_map.shard_shapes}
        missing = sorted(holders - set(to_group))
        if missing:
            raise ValueError(
                f"The engine's ranks {missing} hold parameters but did not pass the engine in this group.")
        source_maps = {name: _relabeled(affine_map, to_group) for name, affine_map in source_maps.items()}
    target_maps = {name: replicated_layout_map(layout, replicas) for name, layout in target_layouts.items()}
    return WeightSync(engine, AffineWeightSync(source_maps, target_maps, dtypes[0], group=group, ranks=ranks))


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
    """

    def __init__(self, engine, sync: AffineWeightSync):
        self._engine = engine
        self._sync = sync
        self._prepared: Optional[PreparedTransfer] = None

    def __call__(self, target_buffers: Mapping[str, torch.Tensor]) -> TransferStats:
        """Copy every parameter. Collective; synchronous on return.

        ``target_buffers[name]`` is this rank's layout shard of ``name``, a contiguous tensor; ranks outside
        ``replicas`` pass ``{}``. Pass the same buffers at every call, such as a ``WeightArena``'s: other buffers make
        the call prepare again.
        """
        try:
            requests = self._sync.requests(self._sources(), target_buffers)
        except Exception as error:
            # Raising here would leave the other ranks waiting in the batch's preflight, so it raises on all of them.
            reason = f'{type(error).__name__}: {error}'
            requests = [TransferRequest('weight_sync', None, {}, {}, preflight_error=reason)]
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

    def release(self) -> None:
        """Drop the prepared batch, which keeps every buffer it was prepared with allocated; the next call prepares.

        Call it before ``engine.offload_states()``, or the device memory that offloading should free stays allocated.
        """
        self._prepared = None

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
