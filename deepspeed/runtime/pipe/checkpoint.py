# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from deepspeed.checkpoint.constants import (BASE_OPTIMIZER_STATE, BASE_OPTIMIZER_STATE_STEP, GROUP_PADDINGS,
                                            PARAM_ALIGNMENT_PADDINGS, PARAM_GROUPS, PARAM_SLICE_MAPPINGS,
                                            PARTITION_COUNT, SINGLE_PARTITION_OF_FP32_GROUPS)


class PipelineCheckpointGroups:
    """Reinsert only the empty slots dropped before wrapping the optimizer in older releases."""

    def __init__(self, groups):
        self.size = len(groups)
        self.kept = [i for i, group in enumerate(groups) if group['params']]

    def _expand(self, saved, current):
        if len(saved) != len(self.kept) or len(current) != self.size:
            raise ValueError("Checkpoint parameter groups do not match the pipeline stage's nonempty groups")
        groups = list(current)
        for index, value in zip(self.kept, saved):
            groups[index] = value
        return groups

    def _optimizer_state(self, saved, optimizer):
        # The optimizer assigns its own serialized parameter IDs. In ZeRO and BF16 even
        # an empty slot has a flat parameter, so inserting groups also shifts these IDs.
        current = optimizer.state_dict()[PARAM_GROUPS]
        groups = self._expand(saved[PARAM_GROUPS], current)
        ids = {}
        for index in self.kept:
            source, target = groups[index], current[index]
            if len(source['params']) != len(target['params']):
                raise ValueError("Pipeline checkpoint parameter group size mismatch")
            for key in ('name', 'param_names'):
                if key in source and key in target and source[key] != target[key]:
                    raise ValueError(f"Pipeline checkpoint parameter group {key} mismatch")
            ids.update(zip(source['params'], target['params']))
            groups[index] = dict(source, params=target['params'])
        state = {ids.get(key, key): value for key, value in saved['state'].items()}
        return dict(saved, state=state, param_groups=groups)

    def _scheduler_state(self, saved, current):
        # Only expand fields whose old and new layouts both follow the optimizer.
        # Composed schedulers have one nested state dict per child, not per group.
        result = saved.copy()
        for key, values in saved.items():
            defaults = current.get(key)
            if not isinstance(values, list) or not isinstance(defaults, list):
                continue
            if key == '_schedulers':
                if len(values) != len(defaults):
                    raise ValueError("Pipeline checkpoint scheduler count mismatch")
                result[key] = [self._scheduler_state(s, c) for s, c in zip(values, defaults)]
            elif key in ('base_lrs', '_last_lr') or (len(values) == len(self.kept) and len(defaults) == self.size):
                result[key] = self._expand(values, defaults)
        return result

    def restore(self, checkpoint, engine, load_optimizer, load_scheduler):
        # The model file records groups as parameter shapes (ZeRO), master
        # partitions (BF16), or native optimizer groups (plain PyTorch).
        if len(self.kept) == self.size:
            return
        shapes = checkpoint.get('param_shapes')
        saved = checkpoint.get('optimizer')
        if shapes is not None:
            if len(shapes) == self.size:
                return
            current = engine._get_zero_param_shapes()
            if [list(group.items()) for group in shapes] != [list(current[i].items()) for i in self.kept]:
                raise ValueError("Pipeline checkpoint parameter names, shapes or group order differ")
        elif saved is not None:
            groups = saved.get(SINGLE_PARTITION_OF_FP32_GROUPS, saved.get(PARAM_GROUPS))
            if groups is None or len(groups) == self.size:
                return
            if len(groups) != len(self.kept):
                raise ValueError("Checkpoint group count does not match the pipeline stage's nonempty groups")
            if load_optimizer and PARAM_GROUPS in saved:
                checkpoint['optimizer'] = self._optimizer_state(saved, engine.basic_optimizer)
        else:
            return
        if load_scheduler:
            checkpoint['lr_scheduler'] = self._scheduler_state(checkpoint['lr_scheduler'],
                                                               engine.lr_scheduler.state_dict())

    def _restore_partition(self, saved, optimizer, load_optimizer, param_shapes):
        masters = saved[SINGLE_PARTITION_OF_FP32_GROUPS]
        if len(masters) == self.size:
            return
        if not masters or len(masters) != len(self.kept):
            raise ValueError("Checkpoint master weights do not match the pipeline stage's nonempty groups")
        # BF16 may only have names for the subset of parameters in this shard.
        for index, mapping in zip(self.kept, saved.get(PARAM_SLICE_MAPPINGS, [])):
            if not mapping.keys() <= param_shapes[index].keys():
                raise ValueError("Checkpoint shard does not match the pipeline stage's parameter groups")
        # Restore the master weights even when momentum is explicitly skipped.
        # All active tensors are reused, including the unpadded ZeRO partitions.
        saved[SINGLE_PARTITION_OF_FP32_GROUPS] = self._expand(masters, [masters[0].new_empty(0)] * self.size)
        for key, empty in ((GROUP_PADDINGS, 0), (PARAM_ALIGNMENT_PADDINGS, []), (PARAM_SLICE_MAPPINGS, {})):
            if key in saved:
                saved[key] = self._expand(saved[key], [empty] * self.size)
        if isinstance(saved.get(PARTITION_COUNT), list):
            saved[PARTITION_COUNT] = self._expand(saved[PARTITION_COUNT], [saved[PARTITION_COUNT][0]] * self.size)
        if load_optimizer:
            state = saved[BASE_OPTIMIZER_STATE]
            if isinstance(state, dict):
                saved[BASE_OPTIMIZER_STATE] = self._optimizer_state(state, optimizer)
            else:
                # Elastic checkpoints store state per group rather than per parameter.
                saved[BASE_OPTIMIZER_STATE] = self._expand(state, [{} for _ in range(self.size)])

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
