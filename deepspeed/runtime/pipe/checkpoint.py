# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import torch

from deepspeed.checkpoint.constants import (BASE_OPTIMIZER_STATE, BASE_OPTIMIZER_STATE_STEP, GROUP_PADDINGS,
                                            PARAM_ALIGNMENT_PADDINGS, PARAM_GROUPS, PARAM_SLICE_MAPPINGS,
                                            PARTITION_COUNT, SINGLE_PARTITION_OF_FP32_GROUPS)
from deepspeed.checkpoint.universal_checkpoint import _known_scheduler, reorder_universal_scheduler_state
from .. import lr_schedules
from ..zero.utils import ZERO_SUPPORTED_OPTIMIZERS

# PyTorch keeps these schedule targets on the optimizer, not in scheduler.state_dict().
_GROUP_LR_TARGETS = ('min_lr', 'max_lr', 'swa_lr')


def uses_native_scheduler_step(scheduler):
    # Replay a saved iteration only with the built-in step methods, never a client override.
    for name in lr_schedules.VALID_LR_SCHEDULES:
        cls = getattr(lr_schedules, name)
        if isinstance(scheduler, cls) and type(scheduler).step is cls.step:
            return True
    return False


def scheduled_group_settings(group):
    """Elastic shards omit the optimizer options updated by learning-rate schedulers."""
    keys = ('lr', 'betas', 'momentum', 'initial_lr', 'base_momentum', 'max_momentum') + _GROUP_LR_TARGETS
    return {key: group[key] for key in keys if key in group}


def _cycles_momentum(state):
    return isinstance(state, dict) and (state.get('cycle_momentum', False)
                                        or any(_cycles_momentum(child) for child in state.get('_schedulers', ())))


class PipelineCheckpointGroups:
    """Match a native checkpoint's nonempty groups in order, independently of empty slots."""

    def _remap(self, saved, current):
        if len(saved) != self.saved_size or len(current) != self.size:
            raise ValueError("Pipeline checkpoint parameter group count mismatch")
        groups = list(current)
        for src, dst in self.pairs:
            groups[dst] = saved[src]
        return groups

    def _optimizer_state(self, saved, optimizer, load_optimizer):
        # A flat optimizer assigns a parameter ID even to a zero-length master.
        # Do not let a discarded slot's state overwrite a remapped active ID.
        source = saved[PARAM_GROUPS]
        if len(source) != self.saved_size:
            raise ValueError("Pipeline checkpoint optimizer group count mismatch")
        for src, dst in self.pairs:
            old, new = source[src], optimizer.param_groups[dst]
            if len(old['params']) != len(new['params']):
                raise ValueError("Pipeline checkpoint parameter group size mismatch")
            for key in ('name', 'param_names'):
                if key in old and key in new and old[key] != new[key]:
                    raise ValueError(f"Pipeline checkpoint parameter group {key} mismatch")
        if self.identity or not load_optimizer:
            return saved

        groups = optimizer.state_dict()[PARAM_GROUPS]
        ids = {}
        for src, dst in self.pairs:
            ids.update(zip(source[src]['params'], groups[dst]['params']))
            groups[dst] = dict(source[src], params=groups[dst]['params'])
        old_ids = {pid for group in source for pid in group['params']}
        state = {key: value for key, value in saved['state'].items() if key not in old_ids}
        state.update({ids[key]: value for key, value in saved['state'].items() if key in ids})
        return dict(saved, state=state, param_groups=groups)

    def restore(self, checkpoint, engine, load_optimizer, load_scheduler):
        shapes = checkpoint.get('param_shapes')
        saved = checkpoint.get('optimizer') or {}
        if shapes is not None:
            # A rank's elastic shard may be empty even for an active group.
            # Use names and shapes from the model file, never local shard sizes.
            source = [list(group.items()) for group in shapes]
            target = [list(group.items()) for group in engine._get_zero_param_shapes()]
        elif SINGLE_PARTITION_OF_FP32_GROUPS in saved:
            # Stage-0 BF16 stores equal-sized padded master partitions.
            source = [p.numel() for p in saved[SINGLE_PARTITION_OF_FP32_GROUPS]]
            target = [p.numel() for p in engine.optimizer.fp32_groups_flat_partition]
        elif PARAM_GROUPS in saved:
            source = [len(g['params']) for g in saved[PARAM_GROUPS]]
            target = [len(g['params']) for g in engine.basic_optimizer.param_groups]
        elif engine.zero_optimization():
            raise ValueError("Cannot match pipeline optimizer partitions without checkpoint parameter shapes")
        else:
            return

        self.saved_size, self.size = len(source), len(target)
        src = [i for i, group in enumerate(source) if group]
        dst = [i for i, group in enumerate(target) if group]
        if [source[i] for i in src] != [target[i] for i in dst]:
            raise ValueError("Pipeline checkpoint nonempty parameter groups differ in size, names, shapes or order")
        self.pairs = list(zip(src, dst))
        self.identity = self.saved_size == self.size and src == dst
        # Older pipeline checkpoints may contain explicit empty slots. A custom
        # optimizer can depend on their indices even when its state contains no lists.
        if not self.identity and load_optimizer and self.pairs:
            cls = type(engine.basic_optimizer)
            if cls not in ZERO_SUPPORTED_OPTIMIZERS and getattr(torch.optim, cls.__name__, None) is not cls:
                raise ValueError("Cannot remap a custom optimizer across pipeline group layouts. "
                                 "Use the original layout or load_optimizer_states=False.")
        if PARAM_GROUPS in saved:
            checkpoint['optimizer'] = self._optimizer_state(saved, engine.basic_optimizer, load_optimizer)
        if load_scheduler and not self.identity:
            if not _known_scheduler(engine.lr_scheduler):
                raise ValueError("Cannot remap a custom scheduler across pipeline optimizer group layouts. "
                                 "Use the original group layout or load_lr_scheduler_states=False.")
            order = [None] * self.size
            for src, dst in self.pairs:
                order[dst] = src
            checkpoint['lr_scheduler'] = reorder_universal_scheduler_state(checkpoint['lr_scheduler'],
                                                                           order,
                                                                           self.saved_size,
                                                                           defaults=engine.lr_scheduler.state_dict())

        if load_scheduler and load_optimizer and engine.zero_optimization():
            # load_state_dict may consume entries, and state_dict may report the
            # optimizer's initial rates until the ZeRO shards have been loaded.
            state = checkpoint['lr_scheduler']
            self.scheduler_state = dict(state) if isinstance(state, dict) else {}

    def _restore_partition(self, saved, optimizer, load_optimizer, param_shapes):
        masters = saved[SINGLE_PARTITION_OF_FP32_GROUPS]
        if len(masters) != self.saved_size:
            raise ValueError("Checkpoint master weights do not match the pipeline stage's nonempty groups")
        if PARAM_SLICE_MAPPINGS in saved:
            mappings = self._remap(saved[PARAM_SLICE_MAPPINGS], [{} for _ in range(self.size)])
            for mapping, shapes in zip(mappings, param_shapes):
                if not mapping.keys() <= shapes.keys():
                    raise ValueError("Checkpoint shard does not match the pipeline stage's parameter groups")
            saved[PARAM_SLICE_MAPPINGS] = mappings
        if load_optimizer:
            state = saved[BASE_OPTIMIZER_STATE]
            if isinstance(state, dict):
                saved[BASE_OPTIMIZER_STATE] = self._optimizer_state(state, optimizer, load_optimizer)
            elif not self.identity:
                saved[BASE_OPTIMIZER_STATE] = self._remap(state, [{} for _ in range(self.size)])
        if self.identity:
            return
        # Restore master weights even when the caller skips optimizer state.
        saved[SINGLE_PARTITION_OF_FP32_GROUPS] = self._remap(masters, [masters[0].new_empty(0)] * self.size)
        for key, empty in ((GROUP_PADDINGS, 0), (PARAM_ALIGNMENT_PADDINGS, [])):
            if key in saved:
                saved[key] = self._remap(saved[key], [empty] * self.size)
        if isinstance(saved.get(PARTITION_COUNT), list):
            saved[PARTITION_COUNT] = self._remap(saved[PARTITION_COUNT], [saved[PARTITION_COUNT][0]] * self.size)

    def restore_partitions(self, partitions, optimizer, load_optimizer, scheduler, param_shapes):
        elastic = False
        settings = None
        for saved in partitions:
            if saved is None:
                continue
            self._restore_partition(saved, optimizer, load_optimizer, param_shapes)
            if load_optimizer and isinstance(saved[BASE_OPTIMIZER_STATE], list):
                if scheduler is not None:
                    shard_settings = saved.get(PARAM_GROUPS)
                    if elastic and settings != shard_settings:
                        raise ValueError("Elastic checkpoint shards disagree on optimizer group settings")
                    settings = shard_settings
                elastic = True
                # Older writers omitted the group step for optimizers such as SGD
                # and torch Adam. Per-parameter steps are kept in the state itself.
                saved.setdefault(BASE_OPTIMIZER_STATE_STEP, 0)

        if not elastic or scheduler is None:
            return

        # Restoring scheduler state alone does not apply its current settings to
        # the optimizer. Use the values at save time, without advancing the schedule.
        if settings is not None:
            if len(settings) != self.saved_size:
                raise ValueError("Elastic checkpoint optimizer group count mismatch")
            for src, dst in self.pairs:
                if settings[src].keys() != scheduled_group_settings(optimizer.param_groups[dst]).keys():
                    raise ValueError("Elastic checkpoint has incompatible optimizer group settings")
            for src, dst in self.pairs:
                optimizer.param_groups[dst].update(settings[src])
            return

        # Legacy elastic shards contained only the per-parameter optimizer state.
        if _cycles_momentum(self.scheduler_state):
            raise ValueError("This elastic checkpoint lacks scheduled momentum. "
                             "Use a checkpoint with optimizer group settings or load_lr_scheduler_states=False.")
        # The current rate is not enough to reconstruct a moved group's future schedule.
        if any(src != dst and any(key in optimizer.param_groups[dst] for key in _GROUP_LR_TARGETS)
               for src, dst in self.pairs):
            raise ValueError("This elastic checkpoint lacks learning rate targets for moved parameter groups. "
                             "Use the original group layout or load_lr_scheduler_states=False.")
        last_lr = self.scheduler_state.get('_last_lr')
        if last_lr is not None:
            if len(last_lr) != self.size:
                raise ValueError("Pipeline scheduler and optimizer group counts differ")
            for group, lr in zip(optimizer.param_groups, last_lr):
                group['lr'] = lr
        elif uses_native_scheduler_step(scheduler):
            if scheduler.last_batch_iteration >= 0:
                scheduler.step(scheduler.last_batch_iteration)
        elif self.pairs:
            raise ValueError("This elastic checkpoint lacks the current learning rates. Use a checkpoint with "
                             "optimizer group settings or load_lr_scheduler_states=False and restore them explicitly.")
