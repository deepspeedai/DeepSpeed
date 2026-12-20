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
layouts with :func:`~deepspeed.checkpoint.affine_transfer.plan_transfers`, without communication, and every change
runs all parameters' copies as one
:func:`~deepspeed.checkpoint.affine_transfer_executor.execute_transfers` batch. No rank gathers a whole parameter.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import torch

import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.checkpoint.affine_transfer import PlanBudget, TransferPlan, plan_transfers
from deepspeed.checkpoint.affine_transfer_executor import (StagingBudget, TransferEndpoints, TransferRequest,
                                                           TransferStats, execute_transfers)
from deepspeed.checkpoint.zero_affine import _global_ranks, zero_optimizer_storage_shard, zero_storage_affine_map

__all__ = ['TrainerMPU', 'Zero3Repartition']

_ENGINE_COUNTERS = ('global_steps', 'global_samples', 'micro_steps')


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


def _release_training_state(engine) -> None:
    """Free the storage of ``engine``'s partitions, optimizer state, gradient partitions and reduce buckets on this
    rank. Tensors and views keep their objects and shapes, with no memory behind them."""
    opt = _zero3_optimizer(engine)
    tensors = list(opt.fp16_partitioned_groups_flat) + list(opt.fp32_partitioned_groups_flat)
    for flat in opt.fp32_partitioned_groups_flat:
        tensors += [
            v for v in opt.optimizer.state.get(flat, {}).values() if torch.is_tensor(v) and v.shape == flat.shape
        ]
    tensors.append(opt.grad_partitions_flat_buffer)
    tensors += list(getattr(opt, 'grad_partitions_flat_buffers', {}).values())
    tensors += [bucket.buffer for bucket in opt.ipg_buckets.values()]
    get_accelerator().synchronize()
    for tensor in tensors:
        if tensor is not None:
            tensor.untyped_storage().resize_(0)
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


class Zero3Repartition:
    """Re-partition one ZeRO-3 engine's training state over other data-parallel ranks, in place.

    The engine keeps its module, parameters, optimizer, hooks and every tensor object it holds. What changes is the
    storage behind its partitions and the sizes it cached from the old group: new buffers of the new partition sizes
    are allocated (one per dtype, as ZeRO-3 keeps them) and the existing tensor objects are pointed at them, so the
    optimizer state (keyed by them), the hooks and the parameter coordinator (which hold them) stay valid. The fp32
    master partitions and the optimizer's moments move as one transfer batch; the low-precision partitions are then
    refreshed from the fp32 master, as after an optimizer step, and the scalar optimizer state, the param-group
    settings, the loss scaler, the engine's step counters and the LR scheduler are taken from the old layout. The global batch is
    kept: the gradient accumulation steps are recomputed for the new data-parallel size, so ``train_batch_size`` must
    divide over it.

    Every rank of the world builds the object with the same ``mpu`` and calls :meth:`execute` at the same point,
    between optimizer steps. ``engine`` is the same object across changes on every rank that has held or will hold the
    state, and None elsewhere: a rank that leaves keeps the engine with its state released and can come back.

    Args:
        engine: the ZeRO-3 engine, or None on a rank that never holds its state.
        mpu: the new layout, for example a :class:`TrainerMPU` over the new data-parallel ranks, made on every rank.
        budget: bytes staged per peer and direction, see
            :class:`~deepspeed.checkpoint.affine_transfer_executor.StagingBudget`.
        limits: planning limits, see :class:`~deepspeed.checkpoint.affine_transfer.PlanBudget`.

    Plans depend only on the two layouts (ranks and partition sizes), so an object keeps the plans it made: keep one
    object per target layout, and moving back to it from a layout it has moved from before reuses the plan.

    Scope: ZeRO-3 with a device-resident optimizer, fp32 master weights and optimizer states, the same optimizer state
    in every parameter group, every ZeRO-3 parameter trained and partitioned over the engine's data-parallel group,
    and only ranks that held the engine when it was built. Offloaded state, low-precision master weights or optimizer
    states (``bf16_master_weights_and_grads``, ``bf16_optimizer_states``), frozen parameters (e.g. a LoRA base), hpZ,
    MiCS, Muon, sequence parallelism and quantized weights are not supported. The engine's
    references to its data-parallel group (the parameters', the optimizer's, the parameter coordinator's, the
    engine's and ``groups.mpu``) are replaced by the new group, so this sets ZeRO-3 internals directly.
    """

    def __init__(self, engine, mpu, budget: StagingBudget = StagingBudget(), limits: Optional[PlanBudget] = None):
        self.engine, self.mpu = engine, mpu
        self.budget, self.limits = budget, limits
        self.new_ranks = sorted(mpu.get_data_parallel_group_ranks())
        self.new_group = mpu.get_data_parallel_group()
        # source layout (ranks, partition sizes) -> ({name: plan}, endpoints); the target is this object's layout.
        self._plans = {}
        self.plans: Optional[Dict[str, TransferPlan]] = None
        self.plan_cached = False
        self.trace_restarted = False

    @staticmethod
    def holds_state(engine) -> bool:
        """Whether this rank's ``engine`` holds training state (it is a member of the engine's current layout)."""
        return engine is not None and getattr(_zero3_optimizer(engine), '_repartition_member', True)

    def _check(self, engine, rank, new_member) -> None:
        if new_member and engine is None:
            raise ValueError(f'rank {rank} joins the new layout {self.new_ranks} without an engine')
        if engine is None:
            return
        opt = _zero3_optimizer(engine)
        from deepspeed.utils import groups
        if groups._get_sequence_parallel_world_size() > 1:
            raise NotImplementedError('Zero3Repartition does not support sequence parallelism')
        optimized = {id(p) for g in opt.fp16_groups for p in g}
        if any(hasattr(p, 'ds_id') and id(p) not in optimized for p in engine.module.parameters()):
            # Frozen parameters (e.g. a LoRA base) are partitioned too and would need their own move.
            raise NotImplementedError('Zero3Repartition supports only engines whose ZeRO-3 parameters are all trained')
        if opt.zero_hpz_partition_size > 1 or getattr(opt, 'use_muon', False):
            raise NotImplementedError('Zero3Repartition does not support hpZ or Muon')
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
        if opt.micro_step_id != 0:
            raise RuntimeError('Zero3Repartition runs only between optimizer steps (micro-steps are pending)')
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
            'scheduler': scheduler.state_dict() if scheduler is not None else None,
            # Updated at every optimizer step, as fp16's dynamic loss scale is, so a rank that sat out has an old one.
            'loss_scaler': opt.loss_scaler,
            'loss_scale_override': (opt.custom_loss_scaler, opt.external_loss_scale),
        }

    def _plan(self, info) -> Tuple[Dict[str, TransferPlan], TransferEndpoints]:
        """Every parameter's plan from the old layout's storage maps into the new one's. No communication: both maps
        follow from the parameter sizes and the two layouts, which every rank knows."""
        old_ranks, old_partitions = info['layout']
        pairs = {}
        for (name, numel), old_partition in zip(info['params'], old_partitions):
            _, new_partition = _padded_partition(numel, len(self.new_ranks))
            pairs[name] = (zero_storage_affine_map(numel, self.new_ranks, new_partition),
                           zero_storage_affine_map(numel, old_ranks, old_partition))
        # Over the world group, a global rank is its own process.
        endpoints = TransferEndpoints(source={rank: rank
                                              for rank in old_ranks},
                                      target={rank: rank
                                              for rank in self.new_ranks})
        plans = plan_transfers(pairs,
                               self.limits,
                               source_processes=endpoints.source,
                               target_processes=endpoints.target,
                               element_size=dict.fromkeys(pairs, 4))
        return plans, endpoints

    @staticmethod
    def _shards(engine, kinds) -> Dict[Tuple[str, str], torch.Tensor]:
        """This rank's shard of every parameter's fp32 master (kind ``fp32``) and optimizer state, as views."""
        return {
            (kind, name): zero_optimizer_storage_shard(p, None if kind == 'fp32' else kind)
            for name, p in _params(engine)
            for kind in kinds
        }

    @torch.no_grad()
    def execute(self) -> TransferStats:
        """Move the training state to the new layout. Collective over the world; returns this rank's transfer
        statistics."""
        acc = get_accelerator()
        rank = dist.get_rank()
        engine = self.engine
        old_member = self.holds_state(engine)
        new_member = rank in self.new_ranks
        # Preconditions are checked on every rank and raised on all of them together: a rank that raised alone would
        # leave the others in the collectives below.
        error = None
        try:
            self._check(engine, rank, new_member)
        except (NotImplementedError, RuntimeError, ValueError) as e:
            error = f'rank {rank}: {e}'
        mine = None
        if error is None and old_member and dist.get_rank(_zero3_optimizer(engine).dp_process_group) == 0:
            mine = self._describe(engine)
        # Whether this new member's parameter fetch trace is complete (None on a rank outside the new layout).
        traced = None
        if error is None and new_member:
            traced = _zero3_optimizer(engine).parameter_offload.get_param_coordinator().is_complete_trace()
        everyone = [None] * dist.get_world_size()
        dist.all_gather_object(everyone, (mine, error, traced))
        errors = [e for _, e, _ in everyone if e]
        if errors:
            raise RuntimeError('Zero3Repartition: ' + '; '.join(errors))
        info = next((m for m, _, _ in everyone if m is not None), None)
        if info is None:
            raise ValueError('no rank holds the engine\'s state')
        # The trace does not depend on the partition sizes, so members that all have a complete one keep it. A member
        # without one (it has not stepped in this engine yet) would compare its trace with the others' in a collective
        # that ranks with a complete trace do not join: then every member starts over and records the next step.
        self.trace_restarted = not all(t for _, _, t in everyone if t is not None)

        cached = self._plans.get(info['layout'])
        self.plan_cached = cached is not None
        if cached is None:
            cached = self._plans[info['layout']] = self._plan(info)
        plans, endpoints = cached
        self.plans = plans
        # An optimizer has no moments before its first step; then only the fp32 master moves.
        kinds = ('fp32', ) + tuple(info['moments'])

        # Sources: views of the old partitions, taken before anything changes (they keep the old storage alive).
        sources = {}
        if old_member:
            # Release gathered copies (persistent parameters) through the optimizer: the engine's method also runs
            # gc.collect() and empties the cache, which happens once below.
            _zero3_optimizer(engine).empty_partition_cache()
            sources = self._shards(engine, kinds)
        if new_member:
            self._install(engine, info['moments'])
        targets = self._shards(engine, kinds) if new_member else {}
        requests = []
        for name, _ in info['params']:
            for kind in kinds:
                key = (kind, name)
                requests.append(
                    TransferRequest(f'{kind}:{name}', plans[name], {rank: sources[key]} if key in sources else {},
                                    {rank: targets[key]} if key in targets else {}))
        stats = execute_transfers(requests, endpoints, torch.float32, self.budget)
        if new_member:
            self._finish(engine, info)
        acc.synchronize()

        # Release what the old layout held: the views above on every rank, the whole state on a rank that leaves.
        del sources, targets, requests
        if old_member and not new_member:
            _release_training_state(engine)
            _zero3_optimizer(engine)._repartition_member = False
        acc.empty_cache()
        return stats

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
        # Every member starts its fetch trace over when one of them has no complete trace (see execute).
        if self.trace_restarted and not coordinator.is_invalid_trace():
            coordinator._invalidate_trace()
        engine.mpu = self.mpu
        groups.mpu = self.mpu
        engine.data_parallel_group = group
        engine.seq_data_parallel_group = group

    def _install(self, engine, moments) -> None:
        """Point the engine at buffers of the new layout's sizes. The values come from the transfer and _finish."""
        device = get_accelerator().current_device_name()
        opt = _zero3_optimizer(engine)
        self._repoint(engine)
        n = len(self.new_ranks)
        last = dist.get_rank(group=self.new_group) == n - 1

        # Low-precision partitions: one new buffer per partition dtype (ZeRO-3 keeps parameters of keep_in_fp32_modules
        # in fp32 beside the bf16 / fp16 ones, each dtype in its own buffer); every ds_tensor keeps its object and views
        # its slice, in the sub-groups' order, which is how the optimizer's flat groups narrow these buffers.
        params = [p for sub_group in opt.fp16_groups for p in sub_group]
        sizes = {}
        for p in params:
            aligned, part = _padded_partition(p.ds_numel, n)
            sizes[p.ds_id] = part
            p.ds_numel_aligned = aligned
        lp_buffers = _flat_buffers(params, sizes, lambda p: p.ds_tensor.dtype, device)
        offsets = dict.fromkeys(lp_buffers, 0)
        for p in params:
            dtype = p.ds_tensor.dtype
            p.ds_tensor.data = lp_buffers[dtype].narrow(0, offsets[dtype], sizes[p.ds_id])
            p.ds_tensor.ds_numel = sizes[p.ds_id]
            offsets[dtype] += sizes[p.ds_id]
        if hasattr(opt, 'lp_param_buffers'):
            opt.lp_param_buffers = lp_buffers
            opt.lp_param_buffer = lp_buffers.get(opt.dtype, next(iter(lp_buffers.values())))
        elif len(lp_buffers) == 1:
            opt.lp_param_buffer = next(iter(lp_buffers.values()))
        else:
            raise NotImplementedError('this ZeRO-3 keeps parameter partitions in one dtype')
        opt.fp16_partitioned_groups_flat.clear()
        opt._set_fp16_partitioned_groups_flat()

        # Cached sizes.
        opt.partition_count = n
        opt.sub_group_partition_counts = [n for _ in opt.sub_group_partition_counts]
        opt.fp16_partitioned_groups_flat_numel = [sum(sizes[p.ds_id] for p in g) for g in opt.fp16_groups]
        opt.groups_padding = [[p.padding_size() if last else 0 for p in g] for g in opt.fp16_groups]
        opt._partition_group_spans_model_parallel.clear()

        # fp32 master partitions and the optimizer's moments: same objects (the optimizer's state is keyed by them). A
        # sub-group whose weights are already in the master dtype (an fp32 model, or parameters kept in fp32) has no
        # separate master: it views the sub-group's new partition and is again the sub-group's flat, as ZeRO-3 builds it.
        # (ZeRO-3's own _point_aliased_fp32_partitions_at_lp_buffer slices the training dtype's buffer only, which with
        # parameters kept in fp32 would make their master a view of bf16 / fp16 weights.)
        for i, flat in enumerate(opt.fp32_partitioned_groups_flat):
            numel = opt.fp16_partitioned_groups_flat_numel[i]
            if i in opt.aliased_fp32_sub_groups:
                flat.data = opt.fp16_partitioned_groups_flat[i].data
                opt.fp16_partitioned_groups_flat[i] = flat
            else:
                flat.data = torch.zeros(numel, dtype=flat.dtype, device=device)
            state = opt.optimizer.state[flat]
            for k in moments:
                if k in state:
                    state[k].data = torch.zeros(numel, dtype=state[k].dtype, device=device)
                else:
                    state[k] = torch.zeros(numel, dtype=flat.dtype, device=device)

        # Gradient partitions (one buffer per accumulation dtype, as for the low-precision partitions) and reduce
        # buckets (a released bucket comes back at its own capacity).
        accumulation_dtype = getattr(opt, '_grad_accumulation_dtype', lambda p: opt.grad_partitions_flat_buffer.dtype)
        grad_buffers = _flat_buffers(params, sizes, accumulation_dtype, device)
        offsets = dict.fromkeys(grad_buffers, 0)
        by_id = {}
        for p in params:
            dtype = accumulation_dtype(p)
            by_id[p.ds_id] = grad_buffers[dtype].narrow(0, offsets[dtype], sizes[p.ds_id])
            offsets[dtype] += sizes[p.ds_id]
        opt._DeepSpeedZeroOptimizer_Stage3__param_id_to_grad_partition = by_id
        if hasattr(opt, 'grad_partitions_flat_buffers'):
            opt.grad_partitions_flat_buffers = grad_buffers
            opt.grad_partitions_flat_buffer = grad_buffers.get(opt.gradient_accumulation_dtype,
                                                               next(iter(grad_buffers.values())))
        elif len(grad_buffers) == 1:
            opt.grad_partitions_flat_buffer = next(iter(grad_buffers.values()))
        else:
            raise NotImplementedError('this ZeRO-3 keeps gradient partitions in one dtype')
        for bucket in opt.ipg_buckets.values():
            if bucket.buffer is not None and bucket.buffer.untyped_storage().nbytes() == 0:
                bucket.buffer = torch.empty(bucket.buffer.numel(), dtype=bucket.buffer.dtype, device=device)
        opt.grad_position = {}
        opt.set_grad_positions()
        # The parameters with data in this rank's gradient partition, which ZeRO-3 lists once to zero the ones a window
        # did not reach, depend on the layout: it lists them again at the next boundary.
        if hasattr(opt, '_params_with_grad_partition'):
            opt._params_with_grad_partition = None
        opt.averaged_gradients = {}
        opt._repartition_member = True

        # The engine's sizes and the batch arithmetic (same global batch, new accumulation steps).
        engine.dp_world_size = n
        engine.seq_dp_world_size = n
        engine.set_train_batch_size(engine.train_batch_size())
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
