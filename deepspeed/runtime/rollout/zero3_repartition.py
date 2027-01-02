# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Change the data-parallel ranks of one ZeRO-3 engine between optimizer steps, in place.

An RL loop may train on all GPUs during one phase and on half of them during another, while the other half
generates. Rebuilding the engine for each layout, or keeping one engine per layout and moving the state between
them, holds two copies of the training state on the ranks that stay. :class:`Zero3Repartition` keeps one engine
and changes the ranks it is partitioned over: the ranks that leave give their state back, the ranks that join
receive their partitions, and training continues with the same global batch.

Per trainable parameter, the fp32 master partition and every optimizer state tensor of a partition's size (Adam's
moments) move GPU to GPU on the affine transfer IR (:mod:`deepspeed.checkpoint.affine_transfer`): both layouts are
ZeRO-3 storage maps (:func:`~deepspeed.checkpoint.zero_affine.zero_storage_affine_map`), planned once per pair of
layouts with :func:`~deepspeed.checkpoint.affine_transfer.plan_transfers`, without communication. The master and each
optimizer state move in turn, each as one
:func:`~deepspeed.checkpoint.affine_transfer_executor.prepare_transfers` batch of all parameters. No rank gathers a
whole parameter, and none holds both layouts: the old buffers of one state are freed before the next one's new buffers
are allocated. The memory this takes is reserved and the first batch is agreed on before the engine changes, so a
refused move leaves the training state as it was.
"""

from dataclasses import astuple
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

import torch

import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.checkpoint.affine_transfer import PlanBudget, TransferPlan, plan_transfers
from deepspeed.checkpoint.affine_transfer_executor import (PreparedTransfer, StagingBudget, TransferEndpoints,
                                                           TransferRequest, TransferStats, prepare_transfers)
from deepspeed.checkpoint.zero_affine import (_global_ranks, _zero3_bounds, zero_optimizer_storage_shard,
                                              zero_storage_affine_map)
from deepspeed.runtime.zero.offload_states import _make_offload_state_key
from deepspeed.runtime.zero.utils import agreement_ids
from deepspeed.utils.bwc import bwc_pipeline_parallel_world_size, bwc_tensor_model_parallel_world_size

__all__ = ['TrainerMPU', 'Zero3Repartition']

# Host copies that offload_states() makes once, as large as the partitions, and keeps after reload_states(): Adam's in
# the optimizer state beside the moments, the others as attributes of the optimizer.
_HOST_MOMENTS = tuple(_make_offload_state_key(k) for k in ('exp_avg', 'exp_avg_sq'))
_HOST_BUFFERS = ('hp_params_pin_buffers', 'lp_param_contiguous_pin_buffer', 'lp_grad_partitions_flat_pin_buffers')

_ENGINE_COUNTERS = ('global_steps', 'global_samples', 'micro_steps', 'skipped_steps', '_step_applied')


class TrainerMPU:
    """An ``mpu`` for ``deepspeed.initialize`` and :class:`Zero3Repartition`: data parallelism (ZeRO) over ``ranks``,
    no model parallelism.

    Every rank of the world creates it, in the same order, since it makes process groups.
    """

    def __init__(self, ranks: Sequence[int]):
        self.ranks = sorted(ranks)
        self._dp = dist.new_group(self.ranks)
        self._mp = None
        # new_group needs every rank, so each rank's own model-parallel group is made by all of them.
        for rank in range(dist.get_world_size()):
            group = dist.new_group([rank])
            if rank == dist.get_rank():
                self._mp = group

    def get_data_parallel_group(self):
        return self._dp

    def get_data_parallel_world_size(self) -> int:
        return len(self.ranks)

    def get_data_parallel_rank(self) -> int:
        return self.ranks.index(dist.get_rank())

    def get_data_parallel_group_ranks(self) -> List[int]:
        return list(self.ranks)

    def get_model_parallel_group(self):
        return self._mp

    def get_model_parallel_world_size(self) -> int:
        return 1

    def get_model_parallel_rank(self) -> int:
        return 0

    # The newer names, which the checkpoint writer and activation checkpointing use.
    def get_tensor_model_parallel_group(self):
        return self._mp

    def get_tensor_model_parallel_world_size(self) -> int:
        return 1

    def get_tensor_model_parallel_rank(self) -> int:
        return 0

    def get_pipeline_model_parallel_world_size(self) -> int:
        return 1

    def get_pipeline_model_parallel_rank(self) -> int:
        return 0


def _zero3_optimizer(engine):
    opt = engine.optimizer
    if not hasattr(opt, 'fp32_partitioned_groups_flat'):
        raise NotImplementedError('Zero3Repartition needs ZeRO stage 3 with an optimizer')
    if opt.offload_optimizer or opt.offload_param or opt.swap_optimizer:
        raise NotImplementedError('Zero3Repartition does not support offloaded optimizer state or parameters')
    return opt


def _params(engine) -> List[Tuple[str, torch.nn.Parameter]]:
    return [(name, param) for name, param in engine.module.named_parameters() if param.requires_grad]


def _flat_state(opt, flat) -> Tuple[List[str], Dict[str, tuple]]:
    """The keys of ``flat``'s optimizer state of a partition's shape, and its scalar states (e.g. the step) with how
    to rebuild them."""
    moments, scalars = [], {}
    for key, value in opt.optimizer.state.get(flat, {}).items():
        if key in _HOST_MOMENTS:
            continue
        if torch.is_tensor(value) and value.shape == flat.shape:
            moments.append(key)
        elif torch.is_tensor(value) and value.numel() == 1:
            scalars[key] = ('tensor', value.item(), value.dtype, value.device.type)
        elif torch.is_tensor(value):
            raise NotImplementedError(f'Zero3Repartition cannot move the optimizer state {key!r} of shape '
                                      f'{tuple(value.shape)}, which is neither a partition nor a scalar')
        else:
            scalars[key] = ('value', value)
    return sorted(moments), scalars


def _state_kinds(opt) -> Tuple[List[str], Dict[str, tuple]]:
    """:func:`_flat_state` of the first sub-group, which stands for every sub-group (checked in ``_check``)."""
    return _flat_state(opt, opt.fp32_partitioned_groups_flat[0])


def _drop_host_copies(opt) -> None:
    """Forget the host copies of the old layout's sizes; the next offload_states() makes new ones."""
    buffers = [state.pop(k) for state in opt.optimizer.state.values() for k in _HOST_MOMENTS if k in state]
    for name in _HOST_BUFFERS:
        held = opt.__dict__.pop(name, None)
        if held is not None:
            buffers += held if isinstance(held, list) else [held]
    accelerator = get_accelerator()
    for buffer in buffers:
        if accelerator.is_pinned(buffer):  # not after offload_states(pin_memory=False)
            accelerator.unpin_memory(buffer)


def _free(tensors, saved: Optional[List[tuple]] = None) -> None:
    """Free the storage of ``tensors``. They and their views keep their objects and shapes, with no memory behind
    them. Given a list ``saved``, first add a host copy of each storage to it, for :func:`_restore`."""
    get_accelerator().synchronize()
    for tensor in tensors:
        if tensor is not None:
            storage = tensor.untyped_storage()
            if saved is not None and storage.nbytes():
                host_copy = torch.UntypedStorage(storage.nbytes())
                host_copy.copy_(storage)
                saved.append((storage, host_copy))
            storage.resize_(0)


def _error_of(step, *args) -> Optional[Exception]:
    """What ``step(*args)`` raised, or None."""
    try:
        step(*args)
    except Exception as e:
        return e
    return None


def _restore(saved: List[tuple]) -> None:
    """Put the contents back that :func:`_free` saved."""
    for storage, host_copy in saved:
        storage.resize_(host_copy.nbytes())
        storage.copy_(host_copy)


def _nbytes(tensors) -> int:
    """The bytes of ``tensors``, which do not overlap; one whose storage was freed has none."""
    return sum(t.numel() * t.element_size() for t in tensors if t is not None and t.untyped_storage().nbytes())


def _master_or_state(opt, kind: str) -> List[torch.Tensor]:
    """Each sub-group's fp32 master partition (kind ``fp32``) or its optimizer state ``kind``, where it has one."""
    flats = opt.fp32_partitioned_groups_flat
    if kind == 'fp32':
        return list(flats)
    return [opt.optimizer.state[flat][kind] for flat in flats if kind in opt.optimizer.state.get(flat, {})]


def _unmoved_partitions(opt) -> List[torch.Tensor]:
    """The partitions a move makes anew: the gradients', which are zero between steps, and the low-precision ones that
    are refreshed from a separate fp32 master."""
    weights = [flat for i, flat in enumerate(opt.fp16_partitioned_groups_flat) if i not in opt.aliased_fp32_sub_groups]
    return weights + list(opt.grad_partitions_flat_buffers.values())


def _release_training_state(engine) -> None:
    """Free the storage of ``engine``'s partitions, optimizer state, gradient partitions and reduce buckets on this
    rank. Tensors and views keep their objects and shapes, with no memory behind them."""
    opt = _zero3_optimizer(engine)
    tensors = _unmoved_partitions(opt) + list(opt.fp32_partitioned_groups_flat)
    for flat in opt.fp32_partitioned_groups_flat:
        tensors += [
            v for v in opt.optimizer.state.get(flat, {}).values() if torch.is_tensor(v) and v.shape == flat.shape
        ]
    _free(tensors + [bucket.buffer for bucket in opt.ipg_buckets.values()])
    get_accelerator().empty_cache()


def _flat_buffers(params, sizes, dtype_of, device) -> Dict[torch.dtype, torch.Tensor]:
    """One zeroed buffer per dtype (``dtype_of(param)``), as long as the partitions of that dtype together, keyed in
    the order the dtypes first appear."""
    totals = {}
    for param in params:
        dtype = dtype_of(param)
        totals[dtype] = totals.get(dtype, 0) + sizes[param.ds_id]
    return {dtype: torch.zeros(numel, dtype=dtype, device=device) for dtype, numel in totals.items()}


def _padded_partition(numel: int, partitions: int) -> Tuple[int, int]:
    """ZeRO-3's partition of ``numel`` elements over ``partitions`` ranks: (aligned numel, partition numel)."""
    aligned = numel + (-numel % partitions)
    return aligned, aligned // partitions


class _NewLayout(NamedTuple):
    """This rank's buffers in the new layout, which the engine does not use before :meth:`Zero3Repartition._install`.
    The move adds them as it reaches them, see :meth:`Zero3Repartition._allocate`."""
    sizes: Dict[int, int]  # partition numel by ds_id
    lp: Dict[torch.dtype, torch.Tensor]  # low-precision partitions, one buffer per dtype
    grads: Dict[torch.dtype, torch.Tensor]  # gradient partitions, one buffer per accumulation dtype
    masters: List[torch.Tensor]  # fp32 master per sub-group; a view of ``lp`` where the sub-group has no separate one
    moments: List[Dict[str, torch.Tensor]]  # optimizer state of a partition's size, per sub-group
    buckets: Dict[object, torch.Tensor]  # reduce buckets this rank had released, by their key in ``ipg_buckets``

    def buffers(self) -> List[torch.Tensor]:
        moments = [flat for state in self.moments for flat in state.values()]
        return [*self.lp.values(), *self.grads.values(), *self.masters, *moments, *self.buckets.values()]


class Zero3Repartition:
    """Re-partition one ZeRO-3 engine's training state over other data-parallel ranks, in place.

    The engine keeps its module, parameters, optimizer, hooks and every tensor object it holds. What changes is the
    storage behind its partitions and the sizes it cached from the old group: new buffers of the new partition sizes
    are allocated (one per dtype, as ZeRO-3 keeps them) and, once every rank has accepted the transfer, the existing
    tensor objects are pointed at them, so the optimizer state (keyed by them), the hooks and the parameter coordinator
    (which hold them) stay valid. The fp32 master partitions and each of the optimizer's moments move in turn; the
    low-precision partitions are then refreshed from the fp32 master, as after an optimizer step, and the scalar
    optimizer state, the param-group settings, the loss scaler, the engine's step counters, its batch sizes and the LR
    scheduler are taken from the old layout. The global batch is kept: the gradient accumulation steps are recomputed for
    the new data-parallel size, so ``train_batch_size`` must divide over it.

    Every rank of the world builds the object with the same ``mpu`` and calls :meth:`execute` at the same point,
    between optimizer steps. ``engine`` is the same object across changes on every rank that has held or will hold the
    state, and None elsewhere: a rank that leaves keeps the engine with its state released and can come back. Until
    then, do not use the engine there (forward, backward, step, saving or loading a checkpoint): its partitions have no
    memory behind them, and its collectives would wait for the group it left. :meth:`holds_state` tells the two apart.

    A move that cannot run is refused on every rank together, with the engine's state unchanged: an unsupported
    configuration raises a RuntimeError, and what the transfer refuses (a staging budget, a planning limit, a buffer that
    does not fit in memory) an
    :class:`~deepspeed.checkpoint.affine_transfer_executor.AffineTransferExecutionError`.

    A rank that stays does not hold both layouts at once: the old buffers of the master, and then of each moment, are
    freed before the next one's new buffers are allocated. During the move its partitions take the memory of the new
    layout, or of the old one and a new master partition, whichever is more, and the staging. That much must be free
    before the engine changes. It can still run out, because a device gives freed memory back in whole segments, which
    an old buffer may share with something that stays. So if one rank has no room for all of the new layout beside the
    old one, every rank keeps host copies of what it frees until the move is over. A move that runs out of memory then
    puts them back, and every rank raises a RuntimeError with the engine as it was.

    Where every rank has that room, no copies are made. If something else on the device takes the memory while such a
    move runs, the state is lost: every rank raises a RuntimeError that says so, and the engine has to be built again
    and to load a checkpoint. Views of the old partitions held outside the engine have no memory behind them
    afterwards.

    Args:
        engine: the ZeRO-3 engine, or None on a rank that never holds its state.
        mpu: the new layout, for example a :class:`TrainerMPU` over the new data-parallel ranks, made on every rank. The
            ranks of its data-parallel group must be in ascending order.
        budget: bytes staged per peer and direction, see
            :class:`~deepspeed.checkpoint.affine_transfer_executor.StagingBudget`.
        limits: planning limits, see :class:`~deepspeed.checkpoint.affine_transfer.PlanBudget`.

    Plans depend only on the two layouts (ranks and partition sizes), so an object keeps the plans it made: keep one
    object per target layout, and moving back to it from a layout it has moved from before reuses the plan.

    Scope: ZeRO-3 with a device-resident optimizer, fp32 master weights and optimizer states, the same optimizer state
    in every parameter group, every ZeRO-3 parameter trained and partitioned over the engine's data-parallel group,
    and only ranks that held the engine when it was built. Offloaded state, low-precision master weights or optimizer
    states (``bf16_master_weights_and_grads``, ``bf16_optimizer_states``), frozen parameters (e.g. a LoRA base), hpZ,
    MiCS, Muon, ZenFlow, quantized weights or gradients, fp16 ``torch_autocast`` and tensor, pipeline or sequence
    parallelism are refused. An engine can use ``offload_states`` before and after a move, but not across one: a move
    between ``offload_states`` and ``reload_states`` is refused too.

    Not moved, and up to the caller: module buffers (e.g. BatchNorm's running statistics), which a rank that comes back
    has as it left them; and a training loader the engine built, whose sampler still splits the data over the old ranks.

    The engine's references to its data-parallel group (the parameters', the optimizer's, the parameter coordinator's,
    the engine's and ``groups.mpu``) are replaced by the new group, so this sets ZeRO-3 internals directly.
    ``groups.mpu`` is one per process: another engine that looks its data-parallel group up there after the change, for
    instance to clip fp32 gradients without ZeRO, finds the new one.
    """

    def __init__(self, engine, mpu, budget: StagingBudget = StagingBudget(), limits: Optional[PlanBudget] = None):
        self.engine, self.mpu = engine, mpu
        self.budget, self.limits = budget, limits
        self.new_ranks = sorted(mpu.get_data_parallel_group_ranks())
        self.new_group = mpu.get_data_parallel_group()
        # source layout (ranks, partition sizes) -> {name: plan}; the target is this object's layout.
        self._plans = {}
        self.plans: Optional[Dict[str, TransferPlan]] = None
        self.plan_cached = False
        self.trace_restarted = False

    @staticmethod
    def holds_state(engine) -> bool:
        """Whether this rank's ``engine`` holds training state (it is a member of the engine's current layout). Does not
        raise for an engine that cannot be moved; ``execute`` refuses that one on every rank."""
        return engine is not None and getattr(engine.optimizer, '_repartition_member', True)

    def _check(self, engine, rank, new_member) -> None:
        if new_member and engine is None:
            raise ValueError(f'rank {rank} joins the new layout {self.new_ranks} without an engine')
        if engine is None:
            return
        opt = _zero3_optimizer(engine)
        from deepspeed.utils import groups
        mpus = (engine.mpu, self.mpu)
        # groups reads the process's mpu or mesh, which can be another engine's and is not the mpu to move to.
        sequence_sizes = [groups._get_sequence_parallel_world_size()]
        sequence_sizes += [getattr(mpu, 'get_sequence_parallel_world_size', lambda: 1)() for mpu in mpus]
        unsupported = {
            # Every tensor- or pipeline-parallel lane has its own data-parallel group; the move has one.
            'tensor parallelism': any(bwc_tensor_model_parallel_world_size(mpu) > 1 for mpu in mpus),
            'pipeline parallelism': any(bwc_pipeline_parallel_world_size(mpu) > 1 for mpu in mpus),
            'sequence parallelism': max(sequence_sizes) > 1,
            'hpZ': opt.zero_hpz_partition_size > 1,
            'Muon': opt.use_muon,
            # Its selective optimizer keeps state of its own, sized by the partitions.
            'ZenFlow': opt.zenflow,
            'quantized weights': engine.zero_quantized_weights() or engine.zero_quantized_nontrainable_weights(),
            # Reduced over all-to-all groups made once, over the ranks the engine was built with.
            'quantized gradients': engine.zero_quantized_gradients(),
            # Its GradScaler changes at every step, like the loss scaler, but is not moved.
            'fp16 torch_autocast': opt.torch_autocast_gradscaler is not None,
        }
        if any(unsupported.values()):
            raise NotImplementedError('Zero3Repartition does not support '
                                      f'{", ".join(name for name, used in unsupported.items() if used)}')
        if new_member:
            # The plans give the partitions to the new ranks in ascending order, the engine takes its own by its rank in
            # the group. TrainerMPU's group is sorted; another mpu's may not be.
            group_ranks = _global_ranks(self.new_group)
            if group_ranks != self.new_ranks:
                raise ValueError(f'the new data-parallel group has the global ranks {group_ranks}, but '
                                 f'Zero3Repartition needs {self.new_ranks}, in ascending order')
        if opt.offloaded_states:
            # reload_states() would point the engine back at host copies of the old layout.
            raise RuntimeError('Zero3Repartition cannot move states that engine.offload_states() has offloaded; call '
                               'engine.reload_states() first')
        # The optimizer's groups are made once: a parameter frozen since then is still in them, and one that was frozen
        # then is not. Either is partitioned (e.g. a LoRA base) and would need its own move.
        optimized = {id(p) for g in opt.fp16_groups for p in g}
        if any(
                hasattr(p, 'ds_id') and (not p.requires_grad or id(p) not in optimized)
                for p in engine.module.parameters()):
            raise NotImplementedError('Zero3Repartition supports only engines whose ZeRO-3 parameters are all trained')
        group = opt.dp_process_group
        if any(hasattr(p, 'ds_id') and p.ds_process_group is not group for p in engine.module.parameters()):
            # zero.Init partitions over its data_parallel_group (the world when none is given, also with an mpu).
            raise NotImplementedError('Zero3Repartition needs every parameter partitioned over the engine\'s '
                                      'data-parallel group, e.g. '
                                      'zero.Init(data_parallel_group=mpu.get_data_parallel_group())')
        # The move is one batch of fp32 tensors, and every sub-group is moved and rebuilt with the first one's state.
        states = []
        for flat in opt.fp32_partitioned_groups_flat:
            moments, scalars = _flat_state(opt, flat)
            dtypes = {flat.dtype} | {opt.optimizer.state[flat][k].dtype for k in moments}
            if dtypes != {torch.float32}:
                raise NotImplementedError(
                    'Zero3Repartition moves fp32 master weights and optimizer states; this engine '
                    f'keeps them in {sorted(map(str, dtypes))}')
            states.append((moments, scalars))
        if any(state != states[0] for state in states):
            raise NotImplementedError('Zero3Repartition needs the same optimizer state in every parameter group '
                                      '(e.g. not AMSGrad in some groups only); the groups hold '
                                      f'{[sorted(moments + list(scalars)) for moments, scalars in states]}')
        # The micro-step counter moves at the next forward, so after the first backward only the flag shows it.
        if opt.micro_step_id != 0 or opt._epilogue_ran_this_backward:
            raise RuntimeError('Zero3Repartition runs only between optimizer steps (gradients are pending)')
        if not self.holds_state(engine):
            return  # its batch sizes may be out of date; it takes the old layout's
        train_batch = engine.train_batch_size()
        if train_batch % (engine.train_micro_batch_size_per_gpu() * len(self.new_ranks)):
            raise ValueError(f'train_batch_size {train_batch} does not split over {len(self.new_ranks)} ranks '
                             f'of {engine.train_micro_batch_size_per_gpu()} per micro-batch')

    @staticmethod
    def _describe(engine) -> dict:
        """What the other ranks need from the old layout: the parameters, the layout the plans depend on, and the
        optimizer and engine state besides the partitions."""
        opt = _zero3_optimizer(engine)
        moments, scalars = _state_kinds(opt)
        params = _params(engine)
        scheduler = engine.lr_scheduler
        return {
            'params': [(name, p.ds_numel) for name, p in params],
            'layout': (tuple(_global_ranks(opt.dp_process_group)), tuple(p.ds_tensor.ds_numel for _, p in params)),
            'moments': moments,
            'scalars': scalars,
            'groups': [{
                k: v
                for k, v in g.items() if k != 'params'
            } for g in opt.optimizer.param_groups],
            'counters': {
                k: getattr(engine, k)
                for k in _ENGINE_COUNTERS if hasattr(engine, k)
            },
            # The caller may have changed them while some ranks sat out.
            'batch_sizes': (engine.train_batch_size(), engine.train_micro_batch_size_per_gpu()),
            'scheduler': scheduler.state_dict() if scheduler is not None else None,
            # Updated at every optimizer step, as fp16's dynamic loss scale is, so a rank that sat out has an old one.
            'loss_scaler': opt.loss_scaler,
            'loss_scale_override': (opt.custom_loss_scaler, opt.external_loss_scale),
        }

    @staticmethod
    def _trace(engine) -> tuple:
        """The modules of this rank's complete parameter fetch trace, in order, by their positions in the engine (their
        ds_ids can differ between ranks, see ``agreement_ids``); empty without a complete one."""
        offload = engine.optimizer.parameter_offload
        coordinator = offload.get_param_coordinator()
        if not coordinator.is_complete_trace():
            return ()
        return tuple(
            agreement_ids(coordinator._PartitionedParameterCoordinator__submodule_order, offload.module_positions))

    def _plan(self, info, endpoints) -> Dict[str, TransferPlan]:
        """Every parameter's plan from the old layout's storage maps into the new one's. No communication: both maps
        follow from the parameter sizes and the two layouts, which every rank knows."""
        cached = self._plans.get(info['layout'])
        self.plan_cached = cached is not None
        if cached is not None:
            return cached
        old_ranks, old_partitions = info['layout']
        pairs = {}
        for (name, numel), old_partition in zip(info['params'], old_partitions):
            _, new_partition = _padded_partition(numel, len(self.new_ranks))
            pairs[name] = (zero_storage_affine_map(numel, self.new_ranks, new_partition),
                           zero_storage_affine_map(numel, old_ranks, old_partition))
        plans = plan_transfers(pairs,
                               self.limits,
                               source_processes=endpoints.source,
                               target_processes=endpoints.target,
                               element_size=dict.fromkeys(pairs, 4))
        self._plans[info['layout']] = plans
        return plans

    @staticmethod
    def _shards(engine, kinds) -> Dict[Tuple[str, str], torch.Tensor]:
        """This rank's shard of every parameter's fp32 master (kind ``fp32``) and optimizer state, as views."""
        return {
            (kind, name): zero_optimizer_storage_shard(p, None if kind == 'fp32' else kind)
            for name, p in _params(engine)
            for kind in kinds
        }

    def _new_layout(self, opt) -> _NewLayout:
        """The new layout's partition sizes, with no buffers yet."""
        sizes = {
            p.ds_id: _padded_partition(p.ds_numel, len(self.new_ranks))[1]
            for sub_group in opt.fp16_groups
            for p in sub_group
        }
        return _NewLayout(sizes, {}, {}, [], [{} for _ in opt.fp16_groups], {})

    def _allocate(self, engine, new: _NewLayout, kind: str, device) -> List[torch.Tensor]:
        """Add the zeroed buffers that the batch of ``kind`` writes on this rank to ``new``, one per sub-group, and
        return them. The engine keeps its own until ``_install``."""
        opt = _zero3_optimizer(engine)
        aliased = opt.aliased_fp32_sub_groups
        if kind == 'fp32':
            # Weights already in the master dtype (an fp32 model, or parameters kept in fp32) have no separate master:
            # it is their low-precision partition.
            weights = [p for i, sub_group in enumerate(opt.fp16_groups) if i in aliased for p in sub_group]
            new.lp.update(_flat_buffers(weights, new.sizes, lambda p: p.ds_tensor.dtype, device))
        flats, offsets = [], dict.fromkeys(new.lp, 0)
        for i, (sub_group, old) in enumerate(zip(opt.fp16_groups, opt.fp32_partitioned_groups_flat)):
            dtype, numel = sub_group[0].ds_tensor.dtype, sum(new.sizes[p.ds_id] for p in sub_group)
            if kind == 'fp32' and i in aliased:
                flats.append(new.lp[dtype].narrow(0, offsets[dtype], numel))
                offsets[dtype] += numel
            else:
                flats.append(torch.zeros(numel, dtype=old.dtype, device=device))
        if kind == 'fp32':
            new.masters.extend(flats)
        else:
            for state, flat in zip(new.moments, flats):
                state[kind] = flat
        return flats

    def _allocate_rest(self, engine, new: _NewLayout, device) -> List[torch.Tensor]:
        """Add the buffers that no batch writes to ``new`` and return them: the low-precision partitions that have a
        separate master, the gradient partitions and the reduce buckets this rank had released."""
        opt = _zero3_optimizer(engine)
        aliased = opt.aliased_fp32_sub_groups
        # One buffer per partition dtype: ZeRO-3 keeps parameters of keep_in_fp32_modules in fp32 beside the bf16 / fp16
        # ones, each dtype in its own buffer, in the sub-groups' order.
        weights = [p for i, sub_group in enumerate(opt.fp16_groups) if i not in aliased for p in sub_group]
        lp = _flat_buffers(weights, new.sizes, lambda p: p.ds_tensor.dtype, device)
        new.lp.update(lp)
        params = [p for sub_group in opt.fp16_groups for p in sub_group]
        new.grads.update(_flat_buffers(params, new.sizes, opt._grad_accumulation_dtype, device))
        # A released reduce bucket comes back at its own capacity.
        new.buckets.update({
            key: torch.empty(bucket.buffer.numel(), dtype=bucket.buffer.dtype, device=device)
            for key, bucket in opt.ipg_buckets.items()
            if bucket.buffer is not None and bucket.buffer.untyped_storage().nbytes() == 0
        })
        return [*lp.values(), *new.grads.values(), *new.buckets.values()]

    def _reserve(self, engine, info, kinds, device) -> bool:
        """Allocate and free the most memory the move needs at one time beyond what this rank holds now, so that a move
        that cannot fit fails here, before the engine changes. Returns whether there is even room for all of the new
        layout beside the old one, which makes the move independent of the memory it frees."""
        opt = _zero3_optimizer(engine)
        planned = self._new_layout(opt)
        peers = len(set(info['layout'][0]) | set(self.new_ranks)) - 1
        held = most = most_staging = everything = 0
        for kind in kinds:
            old, new = _nbytes(_master_or_state(opt, kind)), _nbytes(self._allocate(engine, planned, kind, 'meta'))
            # A batch stages at most its budget per peer and direction, and never more than it moves.
            staging = min(peers * self.budget.bytes_per_peer, new) + min(peers * self.budget.bytes_per_peer, old)
            held += new
            most = max(most, held + staging)
            most_staging = max(most_staging, staging)
            everything += new
            held -= old + (_nbytes(_unmoved_partitions(opt)) if kind == 'fp32' else 0)
        rest = _nbytes(self._allocate_rest(engine, planned, 'meta'))
        most = max(most, held + rest)
        try:
            torch.empty(everything + rest + most_staging, dtype=torch.uint8, device=device)
            roomy = True
        except RuntimeError:
            torch.empty(most, dtype=torch.uint8, device=device)
            roomy = False
        get_accelerator().empty_cache()
        return roomy

    def _new_shards(self, engine, new, kind) -> Dict[Tuple[str, str], torch.Tensor]:
        """What :meth:`_shards` returns for ``kind`` once the engine uses ``new``: this rank's shards in the new
        layout."""
        index = self.new_ranks.index(dist.get_rank())
        names = {id(p): name for name, p in _params(engine)}
        flats = new.masters if kind == 'fp32' else [state[kind] for state in new.moments]
        shards = {}
        for sub_group, flat in zip(engine.optimizer.fp16_groups, flats):
            offset = 0
            for p in sub_group:
                size = new.sizes[p.ds_id]
                _, numel = _zero3_bounds(p.ds_numel, size, index)  # without the padding
                shards[kind, names[id(p)]] = flat.narrow(0, offset, numel)
                offset += size
        return shards

    def _prepare(self, engine, info, kind, endpoints, sources, new, error) -> PreparedTransfer:
        """Allocate the new buffers of ``kind`` and agree on its batch with every rank. What fails on one rank, here or
        before (``error``), goes to that agreement as a preflight error, so that every rank refuses the batch."""
        rank = dist.get_rank()
        try:
            if error is not None:
                raise error
            targets = {}
            if new is not None:
                self._allocate(engine, new, kind, get_accelerator().current_device_name())
                targets = self._new_shards(engine, new, kind)
            requests = []
            for name, _ in info['params']:
                key = (kind, name)
                requests.append(
                    TransferRequest(':'.join(key), self.plans[name], {rank: sources[key]} if key in sources else {},
                                    {rank: targets[key]} if key in targets else {}))
        except Exception as e:
            requests = [TransferRequest('zero3_repartition', None, {}, {}, preflight_error=f'{type(e).__name__}: {e}')]
        return prepare_transfers(requests, endpoints, torch.float32, self.budget)

    @staticmethod
    def _gathered(value) -> list:
        """Every rank's ``value``."""
        everyone = [None] * dist.get_world_size()
        dist.all_gather_object(everyone, value)
        return everyone

    def _raise_together(self, error: Optional[Exception]) -> None:
        """Raise on every rank if one has an ``error``."""
        mine = None if error is None else f'rank {dist.get_rank()}: {type(error).__name__}: {error}'
        failed = [e for e in self._gathered(mine) if e]
        if failed:
            raise RuntimeError('; '.join(failed)) from error

    @torch.no_grad()
    def execute(self) -> TransferStats:
        """Move the training state to the new layout. Collective over the world; returns this rank's transfer
        statistics, summed over the batches. Raises on every rank, with the training state unchanged, when the move
        cannot run. If the error says that the state is lost, the move failed halfway; see the class."""
        acc = get_accelerator()
        rank = dist.get_rank()
        engine = self.engine
        new_member = rank in self.new_ranks
        # Preconditions are checked on every rank and raised on all of them together: a rank that raised alone, whatever
        # it raised, would leave the others in the collectives below.
        old_member, mine, trace, error = False, None, None, None
        try:
            self._check(engine, rank, new_member)
            old_member = self.holds_state(engine)
            if old_member and dist.get_rank(engine.optimizer.dp_process_group) == 0:
                mine = self._describe(engine)
            if new_member:
                trace = self._trace(engine)
        except Exception as e:
            error = f'rank {rank}: {type(e).__name__}: {e}'
        everyone = [None] * dist.get_world_size()
        dist.all_gather_object(everyone, (mine, error, trace))
        errors = [e for _, e, _ in everyone if e]
        if errors:
            raise RuntimeError('Zero3Repartition: ' + '; '.join(errors))
        info = next((m for m, _, _ in everyone if m is not None), None)
        if info is None:
            raise ValueError('no rank holds the engine\'s state')
        # The trace does not depend on the partition sizes, so members that all have the same complete one keep it. A
        # member without one (it has not stepped in this engine yet) would compare its trace with the others' in a
        # collective that ranks with a complete trace do not join, and members with different ones (the model took another
        # path while some sat out) would fetch in different orders: then every member starts over and records the next
        # step.
        traces = {t for _, _, t in everyone if t is not None}
        self.trace_restarted = len(traces) > 1 or () in traces

        # An optimizer has no moments before its first step; then only the fp32 master moves.
        kinds = ('fp32', ) + tuple(info['moments'])
        # Over the world group, a global rank is its own process.
        endpoints = TransferEndpoints(source={r: r for r in info['layout'][0]}, target={r: r for r in self.new_ranks})
        # Up to the agreement on the first batch the engine is not touched.
        sources, new, error, roomy = {}, None, None, True
        try:
            self.plans = self._plan(info, endpoints)
            if old_member:
                # Release gathered copies (persistent parameters) through the optimizer: the engine's method also runs
                # gc.collect() and empties the cache, which happens once below.
                engine.optimizer.empty_partition_cache()
                sources = self._shards(engine, kinds)
            if new_member:
                roomy = self._reserve(engine, info, kinds, acc.current_device_name())
                new = self._new_layout(engine.optimizer)
        except Exception as e:
            error = e
        # A move fails on all ranks together, so all of them need copies if one can run out of memory.
        saved = None if all(self._gathered(roomy)) else []
        batches = []
        started = installing = False
        try:
            for kind in kinds:
                prepared = self._prepare(engine, info, kind, endpoints, sources, new, error)
                started = True  # every rank has agreed to the move
                if kind == 'fp32' and old_member:
                    # These are not moved, so they need not wait for a batch.
                    _free(_unmoved_partitions(engine.optimizer), saved)
                batches.append(prepared.run())
                del prepared  # its staging buffers, before the next batch's
                if old_member:
                    _free(_master_or_state(engine.optimizer, kind), saved)
            # No transfer follows that would tell the other ranks of a failure.
            if new_member:
                error = _error_of(self._allocate_rest, engine, new, acc.current_device_name())
            self._raise_together(error)
            installing = True
            if new_member:
                error = _error_of(self._install, engine, new, info['batch_sizes'])
                error = error or _error_of(self._finish, engine, info)
            self._raise_together(error)
        except Exception as e:
            if not started:
                raise
            if saved is not None and not installing:
                # The engine still uses the old buffers, which only need their memory and contents back.
                _free(new.buffers() if new is not None else [])
                acc.empty_cache()
                restored = _error_of(_restore, saved) is None
                if all(self._gathered(restored)):
                    raise RuntimeError('Zero3Repartition: the move ran out of memory or failed otherwise, and was '
                                       'undone; the training state is as it was') from (e.__cause__ or e)
            if engine is not None:
                _release_training_state(engine)
                engine.optimizer._repartition_member = False
            # The transfer's own error says that no data moved, which is true of its batch only.
            raise RuntimeError(
                'Zero3Repartition: the move failed after it had freed a part of the old layout, so the '
                'training state is lost on every rank. Build the engine again and load a checkpoint.') from (
                    e.__cause__ or e)
        acc.synchronize()

        # Release what is left of the old layout: on a rank that leaves, its reduce buckets.
        del sources, new
        if old_member or new_member:
            _drop_host_copies(engine.optimizer)
        if old_member and not new_member:
            _release_training_state(engine)
            engine.optimizer._repartition_member = False
        acc.empty_cache()
        return TransferStats(*(sum(counts) for counts in zip(*map(astuple, batches))))

    def _repoint(self, engine) -> None:
        """Give every holder of the engine's data-parallel group the new group."""
        from deepspeed.utils import groups
        opt = _zero3_optimizer(engine)
        group = self.new_group
        for p in engine.module.parameters():
            if hasattr(p, 'ds_id'):  # partitioned over the engine's group (checked in _check)
                p.ds_process_group = group
                p.ds_zero_partition_rank = dist.get_rank(group=group)
                p.ds_zero_partition_world_size = dist.get_world_size(group=group)
        opt.dp_process_group = group
        opt.sub_group_process_groups = [group for _ in opt.sub_group_process_groups]
        offload = opt.parameter_offload
        offload.dp_process_group = group
        coordinator = offload.get_param_coordinator()
        if hasattr(coordinator, '_PartitionedParameterCoordinator__process_group'):
            coordinator._PartitionedParameterCoordinator__process_group = group
        # Every member starts its fetch trace over unless all of them have the same complete one (see execute).
        if self.trace_restarted and not coordinator.is_invalid_trace():
            coordinator._invalidate_trace()
        engine.mpu = self.mpu
        groups.mpu = self.mpu
        engine.data_parallel_group = group
        engine.seq_data_parallel_group = group

    def _install(self, engine, new: _NewLayout, batch_sizes: Tuple[int, int]) -> None:
        """Point the engine at the new layout's buffers. The values come from the transfer and _finish."""
        opt = _zero3_optimizer(engine)
        self._repoint(engine)
        n = len(self.new_ranks)
        last = dist.get_rank(group=self.new_group) == n - 1

        # Low-precision partitions: every ds_tensor keeps its object and views its slice, in the sub-groups' order,
        # which is how the optimizer's flat groups narrow these buffers.
        params = [p for sub_group in opt.fp16_groups for p in sub_group]
        offsets = dict.fromkeys(new.lp, 0)
        for p in params:
            dtype, size = p.ds_tensor.dtype, new.sizes[p.ds_id]
            p.ds_numel_aligned = size * n
            p.ds_tensor.data = new.lp[dtype].narrow(0, offsets[dtype], size)
            p.ds_tensor.ds_numel = size
            offsets[dtype] += size
        opt.lp_param_buffers = new.lp
        opt.lp_param_buffer = new.lp.get(opt.dtype, next(iter(new.lp.values())))
        opt.fp16_partitioned_groups_flat.clear()
        opt._set_fp16_partitioned_groups_flat()

        # Cached sizes.
        opt.partition_count = n
        opt.sub_group_partition_counts = [n for _ in opt.sub_group_partition_counts]
        opt.fp16_partitioned_groups_flat_numel = [sum(new.sizes[p.ds_id] for p in g) for g in opt.fp16_groups]
        opt.groups_padding = [[p.padding_size() if last else 0 for p in g] for g in opt.fp16_groups]
        opt._partition_group_spans_model_parallel.clear()

        # fp32 master partitions and the optimizer's moments: same objects (the optimizer's state is keyed by them). A
        # sub-group without a separate master views its new partition and is again the sub-group's flat, as ZeRO-3 builds
        # it. (ZeRO-3's own _point_aliased_fp32_partitions_at_lp_buffer slices the training dtype's buffer only, which
        # with parameters kept in fp32 would make their master a view of bf16 / fp16 weights.)
        for i, flat in enumerate(opt.fp32_partitioned_groups_flat):
            flat.data = new.masters[i]
            if i in opt.aliased_fp32_sub_groups:
                opt.fp16_partitioned_groups_flat[i] = flat
            state = opt.optimizer.state[flat]
            for k, buffer in new.moments[i].items():
                if k in state:
                    state[k].data = buffer
                else:
                    state[k] = buffer

        # Gradient partitions (one buffer per accumulation dtype) and reduce buckets.
        offsets = dict.fromkeys(new.grads, 0)
        by_id = {}
        for p in params:
            dtype, size = opt._grad_accumulation_dtype(p), new.sizes[p.ds_id]
            by_id[p.ds_id] = new.grads[dtype].narrow(0, offsets[dtype], size)
            offsets[dtype] += size
        opt._DeepSpeedZeroOptimizer_Stage3__param_id_to_grad_partition = by_id
        opt.grad_partitions_flat_buffers = new.grads
        opt.grad_partitions_flat_buffer = new.grads.get(opt.gradient_accumulation_dtype,
                                                        next(iter(new.grads.values())))
        for key, buffer in new.buckets.items():
            opt.ipg_buckets[key].buffer = buffer
        opt.grad_position = {}
        opt.set_grad_positions()
        # The parameters with data in this rank's gradient partition, which ZeRO-3 lists once to zero the ones a window
        # did not reach, depend on the layout: it lists them again at the next boundary.
        opt._params_with_grad_partition = None
        opt.averaged_gradients = {}
        opt._epilogue_ran_this_backward = False
        opt._repartition_member = True

        # The engine's sizes and the batch arithmetic (the old layout's global batch and micro-batch, new accumulation
        # steps).
        engine.dp_world_size = n
        engine.seq_dp_world_size = n
        train_batch, engine._config.train_micro_batch_size_per_gpu = batch_sizes
        engine.set_train_batch_size(train_batch)
        opt.gradient_accumulation_steps = engine.gradient_accumulation_steps()

    def _finish(self, engine, info) -> None:
        """After the transfer: the low-precision partitions from the fp32 master, and the state besides the
        partitions from the old layout."""
        acc = get_accelerator()
        opt = _zero3_optimizer(engine)
        for i, flat in enumerate(opt.fp32_partitioned_groups_flat):
            if i not in opt.aliased_fp32_sub_groups:
                opt.fp16_partitioned_groups_flat[i].data.copy_(flat.data)
            state = opt.optimizer.state[flat]
            for k, saved in info['scalars'].items():
                if saved[0] == 'tensor':
                    device = 'cpu' if saved[3] == 'cpu' else acc.current_device_name()
                    state[k] = torch.tensor(saved[1], dtype=saved[2], device=device)
                else:
                    state[k] = saved[1]
        for group, saved in zip(opt.optimizer.param_groups, info['groups']):
            group.update(saved)
        for k, v in info['counters'].items():
            setattr(engine, k, v)
        # The engine finds the accumulation boundary from micro_steps modulo the accumulation steps (its only use):
        # start the next window on a multiple of the new count.
        gas = engine.gradient_accumulation_steps()
        engine.micro_steps = -(-engine.micro_steps // gas) * gas
        if info['scheduler'] is not None and engine.lr_scheduler is not None:
            engine.lr_scheduler.load_state_dict(info['scheduler'])
        # As a checkpoint load does; every rank receives its own copy.
        opt.loss_scaler = info['loss_scaler']
        opt.custom_loss_scaler, opt.external_loss_scale = info['loss_scale_override']
        opt.invalidate_secondary_tensor()
