# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from deepspeed.checkpoint.constants import (BASE_OPTIMIZER_STATE, BASE_OPTIMIZER_STATE_STEP, GROUP_PADDINGS,
                                            PARAM_ALIGNMENT_PADDINGS, PARAM_GROUPS, PARAM_SLICE_MAPPINGS,
                                            PARTITION_COUNT, SINGLE_PARTITION_OF_FP32_GROUPS)
from deepspeed.checkpoint.universal_checkpoint import SCHEDULER_PER_GROUP_KEYS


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

    def _scheduler_state(self, saved, current):
        # A list can also contain milestones or child schedulers. Only known
        # per-group fields follow the optimizer's permutation.
        result = saved.copy()
        for key in SCHEDULER_PER_GROUP_KEYS:
            values = saved.get(key)
            if isinstance(values, (list, tuple)):
                result[key] = type(values)(self._remap(values, current[key]))
        if '_schedulers' in saved:
            children = current['_schedulers']
            if len(saved['_schedulers']) != len(children):
                raise ValueError("Pipeline checkpoint scheduler count mismatch")
            result['_schedulers'] = [self._scheduler_state(s, c) for s, c in zip(saved['_schedulers'], children)]
        return result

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
        if PARAM_GROUPS in saved:
            checkpoint['optimizer'] = self._optimizer_state(saved, engine.basic_optimizer, load_optimizer)
        if load_scheduler and not self.identity:
            checkpoint['lr_scheduler'] = self._scheduler_state(checkpoint['lr_scheduler'],
                                                               engine.lr_scheduler.state_dict())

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
        for saved in partitions:
            if saved is None:
                continue
            self._restore_partition(saved, optimizer, load_optimizer, param_shapes)
            if load_optimizer and isinstance(saved[BASE_OPTIMIZER_STATE], list):
                elastic = True
                # Older writers omitted the group step for optimizers such as SGD
                # and torch Adam. Per-parameter steps are kept in the state itself.
                saved.setdefault(BASE_OPTIMIZER_STATE_STEP, 0)

        # Elastic checkpoints lack group hyperparameters. PyTorch schedulers
        # restore the last rates but leave the optimizer at its initial rates.
        if not elastic or scheduler is None:
            return
        last_lr = scheduler.state_dict().get('_last_lr')
        if last_lr is not None:
            if len(last_lr) != self.size:
                raise ValueError("Pipeline scheduler and optimizer group counts differ")
            for group, lr in zip(optimizer.param_groups, last_lr):
                group['lr'] = lr
        else:
            # DeepSpeed's own schedulers store only the iteration. Reapply it
            # without advancing the schedule or stepping arbitrary custom schedulers.
            from .. import lr_schedules
            if isinstance(scheduler, tuple(getattr(lr_schedules, name) for name in lr_schedules.VALID_LR_SCHEDULES)):
                if scheduler.last_batch_iteration >= 0:
                    scheduler.step(scheduler.last_batch_iteration)
