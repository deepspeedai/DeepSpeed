# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
Copyright NVIDIA/apex
This file is adapted from FP16_Optimizer in NVIDIA/apex
"""

from typing import Callable, Sequence

import torch
from torch._utils import _unflatten_dense_tensors
from deepspeed.runtime.utils import flatten_dense_tensors as _flatten_dense_tensors, set_tensor_data
from deepspeed.runtime.base_optimizer import DeepSpeedOptimizer
from deepspeed.runtime.utils import (CheckOverflow, _get_local_norm_contribution, get_flattened_grad_norm,
                                     get_global_norm, get_global_norm_of_tensors, get_norm_with_moe_layers,
                                     get_tp_replicated_flat_range, is_invalid_grad_norm, is_model_parallel_parameter,
                                     is_optimized_parameter, nonfinite_sentinel_for_slices, split_tp_replicated_tensor)
from deepspeed.runtime.fp16.loss_scaler import LossScaleConfig, LossScaleProfile
from deepspeed.utils import groups, logger
from deepspeed.utils.torch import required_torch_version
from deepspeed.checkpoint.constants import OPTIMIZER_STATE_DICT, CLIP_GRAD
from deepspeed.accelerator import get_accelerator
from deepspeed.moe.utils import is_moe_param_group
from deepspeed.runtime.constants import PIPE_REPLICATED
from deepspeed.utils.bwc import bwc_pipeline_parallel_world_size, bwc_tensor_model_parallel_rank

OVERFLOW_CHECK_TIMER = 'overflow_check'
COMPUTE_NORM_TIMER = 'compute_norm'
UNSCALE_AND_CLIP_TIMER = 'unscale_and_clip'
BASIC_STEP_TIMER = 'basic_step'
UPDATE_FP16_TIMER = 'update_fp16'

OVERFLOW_TIMERS = [COMPUTE_NORM_TIMER, OVERFLOW_CHECK_TIMER]
STEP_TIMERS = OVERFLOW_TIMERS + [UNSCALE_AND_CLIP_TIMER, BASIC_STEP_TIMER, UPDATE_FP16_TIMER]


class FP16_Optimizer(DeepSpeedOptimizer):
    """
   FP16 Optimizer for training fp16 models. Handles loss scaling.

   For usage example please see, TODO:  DeepSpeed V2 Tutorial
    """

    def __init__(self,
                 init_optimizer,
                 deepspeed=None,
                 loss_scale_config=None,
                 low_precision_dtype=torch.float16,
                 static_loss_scale=1.0,
                 dynamic_loss_scale=False,
                 initial_dynamic_scale=2**32,
                 dynamic_loss_args=None,
                 verbose=True,
                 mpu=None,
                 clip_grad=0.0,
                 fused_adam_legacy=False,
                 has_moe_layers=False,
                 timers=None):

        self.fused_adam_legacy = fused_adam_legacy
        self.timers = timers
        self.has_moe_layers = has_moe_layers
        self.deepspeed = deepspeed
        self.using_pipeline = getattr(self.deepspeed, 'pipeline_parallelism', False)
        self.low_precision_dtype = low_precision_dtype
        if loss_scale_config is None:
            loss_scale_config = LossScaleConfig(
                low_precision_dtype=low_precision_dtype,
                dynamic_loss_scale=dynamic_loss_scale,
                static_loss_scale=static_loss_scale,
                dynamic_loss_args=dynamic_loss_args,
                profile=LossScaleProfile.FUSED,
                initial_dynamic_scale=initial_dynamic_scale,
            )
        self.loss_scale_config = loss_scale_config

        if not get_accelerator().is_available():
            raise SystemError("Cannot use {low_precision_dtype} without accelerator.")
        self.optimizer = init_optimizer

        # param flattened by groups
        self.fp16_groups = []
        self.fp16_groups_flat = []
        self.fp32_groups_flat = []

        self.flatten_grad_norm_mask_list = []
        self.has_executed_step = False
        self._global_grad_norm = 0.

        # loop to deal with groups
        for i, param_group in enumerate(self.optimizer.param_groups):
            # push this group to list before modify
            trainable = [p for p in param_group['params'] if is_optimized_parameter(p)]
            self.fp16_groups.append(trainable)
            # init fp16 weight buffer, flattened
            self.fp16_groups_flat.append(_flatten_dense_tensors([p.clone().detach() for p in self.fp16_groups[i]]))
            # set model fp16 weight to slices of flattened buffer
            updated_params = _unflatten_dense_tensors(self.fp16_groups_flat[i], self.fp16_groups[i])
            for p, q in zip(self.fp16_groups[i], updated_params):
                set_tensor_data(p, q)
            # init master weight, flattened
            self.fp32_groups_flat.append(self.fp16_groups_flat[i].clone().float().detach())
            # modify optimizer of have flat master weight
            self.fp32_groups_flat[i].requires_grad = True  # keep this in case internal optimizer uses it
            param_group['params'] = [self.fp32_groups_flat[i]]

        self.verbose = verbose

        self.custom_loss_scaler = False
        self.external_loss_scale = None

        self.clip_grad = clip_grad
        self.norm_type = 2

        if required_torch_version(max_version=0.4):
            self.clip_grad_norm = torch.nn.utils.clip_grad_norm
        else:
            self.clip_grad_norm = torch.nn.utils.clip_grad_norm_

        #model parallel object
        self.mpu = mpu

        self.overflow = False
        self.overflow_checker = CheckOverflow(self.fp16_groups, mpu=self.mpu, deepspeed=deepspeed)
        self.initialize_optimizer_states()

    def initialize_optimizer_states(self):
        for i, group in enumerate(self.fp16_groups):
            self.fp32_groups_flat[i].grad = torch.zeros(self.fp32_groups_flat[i].size(),
                                                        device=self.fp32_groups_flat[i].device)

        self.optimizer.step()

        for i, group in enumerate(self.fp16_groups):
            self.fp32_groups_flat[i].grad = None

        return

    def zero_grad(self, set_to_none=True):
        """
        Zero FP16 parameter grads.
        """
        # For speed, set model fp16 grad to None by default
        for group in self.fp16_groups:
            for p in group:
                if set_to_none:
                    p.grad = None
                else:
                    if p.grad is not None:
                        p.grad.detach_()
                        p.grad.zero_()

    def _skip_invalid_grad_norm(self):
        self.overflow = True
        self._global_grad_norm = float("inf")
        if self.flatten_grad_norm_mask_list:
            self.has_executed_step = True
        if self.loss_scale_config.use_grad_scaling:
            self._update_scale(self.overflow)
        self.zero_grad(set_to_none=True)
        for group in self.fp32_groups_flat:
            group.grad = None
        return self.overflow

    def _group_grad_slices(self, group):
        tensor_mp_rank = bwc_tensor_model_parallel_rank(mpu=self.mpu)
        grads = []
        for p in group:
            if p.grad is None:
                continue
            if self._require_avoid_recompute_norm(p, tensor_mp_rank):
                sentinel = nonfinite_sentinel_for_slices([p.grad], dtype=torch.float32, device=p.grad.device)
                if sentinel is not None:
                    grads.append(sentinel)
                continue
            included, excluded = split_tp_replicated_tensor(p.grad, p, tensor_mp_rank)
            grads.extend(included)
            sentinel = nonfinite_sentinel_for_slices(excluded, dtype=torch.float32, device=p.grad.device)
            if sentinel is not None:
                grads.append(sentinel)
        return grads

    def step_fused_adam(self, closure=None):
        """
        Not supporting closure.
        """

        # First compute norm for all group so we know if there is overflow
        grads_groups_flat = []
        assert len(self.fp16_groups) == len(self.optimizer.param_groups)
        for group in self.fp16_groups:
            grads_groups_flat.append(
                _flatten_dense_tensors([
                    torch.zeros(p.size(), dtype=p.dtype, device=p.device) if p.grad is None else p.grad for p in group
                ]))

        norm_groups = [0.0] * len(self.fp16_groups)
        if bwc_pipeline_parallel_world_size(self.mpu) > 1:
            device = get_accelerator().current_device_name()
            dense_grads = []
            expert_grads_by_name = {}
            for i, group in enumerate(self.fp16_groups):
                param_group = self.optimizer.param_groups[i]
                if self.has_moe_layers and is_moe_param_group(param_group):
                    group_slices = [grads_groups_flat[i]]
                    expert_grads_by_name.setdefault(param_group['name'], []).append(grads_groups_flat[i])
                else:
                    group_slices = self._group_grad_slices(group)
                    dense_grads.extend(group_slices)
                local_norm = _get_local_norm_contribution(group_slices, float(self.norm_type), device)
                norm_groups[i] = (local_norm
                                  if self.norm_type == float("inf") else local_norm.pow(1. / self.norm_type)).item()

            # Pipeline stages may hold different numbers of dense and MoE param groups
            # (including dense-only stages with has_moe_layers=False), so reduce all dense
            # slices once and every registered EP group once in deterministic name order
            # to keep collective calls aligned across ranks.
            overflow_norms = [get_global_norm_of_tensors(dense_grads, norm_type=self.norm_type, mpu=self.mpu).item()]
            ep_registry = groups._get_expert_parallel_group_dict()
            for exp_name in sorted(ep_registry):
                overflow_norms.append(
                    get_global_norm_of_tensors(input_tensors=expert_grads_by_name.get(exp_name, []),
                                               mpu=self.mpu,
                                               norm_type=self.norm_type,
                                               moe_ep_group=ep_registry[exp_name]).item())
        else:
            moe_group_indices = []
            for i, group in enumerate(self.fp16_groups):
                param_group = self.optimizer.param_groups[i]
                if self.has_moe_layers and is_moe_param_group(param_group):
                    moe_group_indices.append((param_group['name'], i))
                else:
                    norm_groups[i] = get_global_norm_of_tensors(self._group_grad_slices(group),
                                                                norm_type=self.norm_type,
                                                                mpu=self.mpu).item()

            # Reduce expert groups in deterministic name order so hash-seeded
            # param_group ordering differences across ranks cannot deadlock EP collectives.
            for exp_name, i in sorted(moe_group_indices):
                norm_groups[i] = get_global_norm_of_tensors(
                    input_tensors=[grads_groups_flat[i]],
                    mpu=self.mpu,
                    norm_type=self.norm_type,
                    moe_ep_group=groups._get_expert_parallel_group(exp_name)).item()
            overflow_norms = norm_groups

        self.overflow = self.overflow_checker.check_using_norm(overflow_norms)
        if self.overflow:
            return self._skip_invalid_grad_norm()

        scaled_grad_norm = get_global_norm(norm_list=overflow_norms)
        if is_invalid_grad_norm(scaled_grad_norm):
            return self._skip_invalid_grad_norm()
        if self.loss_scale_config.use_grad_scaling:
            self._update_scale(False)

        combined_scale = self.unscale_and_clip_grads(grads_groups_flat, scaled_grad_norm, apply_scale=False)

        # Stash unscaled gradient norm
        self._global_grad_norm = scaled_grad_norm / self.loss_scale_config.cur_scale

        # norm is in fact norm*cur_scale
        self.optimizer.step(grads=[[g] for g in grads_groups_flat],
                            output_params=[[p] for p in self.fp16_groups_flat],
                            scale=combined_scale,
                            grad_norms=norm_groups)
        # TODO: we probably don't need this? just to be safe
        for i in range(len(norm_groups)):
            updated_params = _unflatten_dense_tensors(self.fp16_groups_flat[i], self.fp16_groups[i])
            for p, q in zip(self.fp16_groups[i], updated_params):
                set_tensor_data(p, q)
        return self.overflow

    def set_lr(self, lr):
        """Set the learning rate."""
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def get_lr(self):
        """Return the current learning rate."""
        return self.optimizer.param_groups[0]["lr"]

    def override_loss_scale(self, loss_scale):
        assert self.loss_scale_config.use_grad_scaling, f"Loss scale overriding only supported for torch.float16, rather than {self.low_precision_dtype}"

        if loss_scale != self.external_loss_scale:
            logger.info(f'[deepspeed] setting loss scale from {self.external_loss_scale} -> {loss_scale}')
        self.custom_loss_scaler = True
        self.external_loss_scale = loss_scale

    def _require_avoid_recompute_norm(self, p, tensor_model_parallel_rank):
        # for filtering  replicated tensors from tensor
        if hasattr(p, PIPE_REPLICATED) and p.ds_pipe_replicated:
            return True
        if (tensor_model_parallel_rank > 0) and not is_model_parallel_parameter(p):
            return True

    def _get_norm_mask_idx(self, group):
        """The function preserves the parallel information for norm
        from unflattened gradients.

        Args:
            group (Iterable[Tensor] ): params group

        Returns:
            torch.Tensor: A 2D tensor containing index ranges for each group,
                      where each row represents a [start index, end index].
        """
        group_mask_idx_list = []
        grad_flat_st_idx = 0
        grad_flat_en_idx = 0
        tensor_mp_rank = bwc_tensor_model_parallel_rank(self.mpu)

        def append_mask_range(mask_start, mask_end):
            if mask_start >= mask_end:
                return
            if len(group_mask_idx_list) > 0 and mask_start == group_mask_idx_list[-1][-1]:
                group_mask_idx_list[-1][-1] = mask_end
            else:
                group_mask_idx_list.append([mask_start, mask_end])

        for p in group:
            grad_flat_en_idx = grad_flat_st_idx + p.numel()
            if self._require_avoid_recompute_norm(p, tensor_mp_rank):
                append_mask_range(grad_flat_st_idx, grad_flat_en_idx)
            elif tensor_mp_rank > 0:
                rep_range = get_tp_replicated_flat_range(p)
                if rep_range is not None:
                    rep_start, rep_end = rep_range
                    ov_start = max(0, rep_start)
                    ov_end = min(p.numel(), rep_end)
                    append_mask_range(grad_flat_st_idx + ov_start, grad_flat_st_idx + ov_end)
            grad_flat_st_idx = grad_flat_en_idx

        return torch.tensor(group_mask_idx_list, device=get_accelerator().current_device_name())

    def _step_with_mixed_precision_fused_adam(self, grads_groups_flat: Sequence[torch.Tensor],
                                              mixed_precision_step: Callable) -> bool:
        non_experts_grads_for_norm = []
        for i, group in enumerate(self.fp16_groups):
            if not self.has_executed_step:
                self.flatten_grad_norm_mask_list.append(self._get_norm_mask_idx(group))
            self.fp16_groups_flat[i].grad = grads_groups_flat[i]
            non_experts_grads_for_norm.append(self.fp16_groups_flat[i])
            for param in group:
                param.grad = None

        if self.timers:
            self.timers(COMPUTE_NORM_TIMER).start()
        all_groups_norm = get_flattened_grad_norm(non_experts_grads_for_norm,
                                                  mpu=self.mpu,
                                                  grad_norm_mask=self.flatten_grad_norm_mask_list,
                                                  grad_norm_dtype=torch.float32)
        scaled_global_grad_norm = get_global_norm(norm_list=[all_groups_norm])
        if self.timers:
            self.timers(COMPUTE_NORM_TIMER).stop()

        self._global_grad_norm = scaled_global_grad_norm / self.loss_scale_config.cur_scale

        if self.timers:
            self.timers(UNSCALE_AND_CLIP_TIMER).start()
        combined_scale = self.unscale_and_clip_grads(grads_groups_flat, scaled_global_grad_norm, apply_scale=False)
        if self.timers:
            self.timers(UNSCALE_AND_CLIP_TIMER).stop()

        if self.timers:
            self.timers(BASIC_STEP_TIMER).start()
        mixed_precision_step(grads_groups_flat, self.fp16_groups_flat, combined_scale)
        if self.timers:
            self.timers(BASIC_STEP_TIMER).stop()

        for group in self.fp16_groups_flat:
            group.grad = None

        if self.timers:
            self.timers(UPDATE_FP16_TIMER).start()
            self.timers(UPDATE_FP16_TIMER).stop()

        self.has_executed_step = True
        if self.timers:
            self.timers.log(STEP_TIMERS)

        return self.overflow

    def step(self, closure=None):
        """
        Not supporting closure.
        """

        if self.fused_adam_legacy:
            return self.step_fused_adam()

        # First determine if there is overflow.
        if self.timers:
            self.timers(OVERFLOW_CHECK_TIMER).start()
        fp16_params = []
        for i, group in enumerate(self.fp16_groups):
            fp16_params.extend([p for p in group if p.grad is not None])
        self.overflow = self.overflow_checker.has_overflow(fp16_params)
        if self.timers:
            self.timers(OVERFLOW_CHECK_TIMER).stop()

        if self.overflow:
            return self._skip_invalid_grad_norm()

        has_mixed_precision_grad_kernel = getattr(self.optimizer, '_has_mixed_precision_grad_kernel', None)
        can_step_with_mixed_precision_grads = getattr(self.optimizer, '_can_step_with_mixed_precision_grads', None)
        mixed_precision_step = getattr(self.optimizer, '_step_with_mixed_precision_grads', None)
        if (not self.has_moe_layers and callable(has_mixed_precision_grad_kernel)
                and has_mixed_precision_grad_kernel() and callable(can_step_with_mixed_precision_grads)
                and callable(mixed_precision_step)):
            mixed_precision_grads_groups_flat = []
            for group in self.fp16_groups:
                mixed_precision_grads_groups_flat.append(
                    _flatten_dense_tensors(
                        [torch.zeros_like(param) if param.grad is None else param.grad for param in group]))
            if can_step_with_mixed_precision_grads(mixed_precision_grads_groups_flat, self.fp16_groups_flat):
                return self._step_with_mixed_precision_fused_adam(mixed_precision_grads_groups_flat,
                                                                  mixed_precision_step)

        grads_groups_flat = []
        non_experts_grads_for_norm = []
        expert_grads_for_norm = {}
        assert len(self.fp16_groups) == len(self.optimizer.param_groups)

        for i, group in enumerate(self.fp16_groups):
            data_type = self.fp32_groups_flat[i].dtype

            grads_groups_flat.append(
                _flatten_dense_tensors([
                    torch.zeros(p.size(), dtype=data_type, device=p.device) if p.grad is None else p.grad.to(data_type)
                    for p in group
                ]))

            self.fp32_groups_flat[i].grad = grads_groups_flat[i]
            param_group = self.optimizer.param_groups[i]

            # split expert and non_expert grads for norm
            if self.has_moe_layers and is_moe_param_group(param_group):
                if param_group['name'] not in expert_grads_for_norm:
                    expert_grads_for_norm[param_group['name']] = []

                # The expert norm is taken by get_global_norm_of_tensors, which reads
                # each tensor's data rather than its .grad, so it has to be handed the
                # gradient itself. The non-expert list below is consumed by
                # get_flattened_grad_norm, which does read .grad, and keeps the parameter.
                expert_grads_for_norm[param_group['name']].append(grads_groups_flat[i])
            else:
                # retrieves the required mask for calculating the norm of flat_grad
                # perform this collect operation only once
                if not self.has_executed_step:
                    cur_flat_grad_norm_mask = self._get_norm_mask_idx(group)
                    self.flatten_grad_norm_mask_list.append(cur_flat_grad_norm_mask)

                non_experts_grads_for_norm.append(self.fp32_groups_flat[i])

            for p in group:
                p.grad = None

        if self.timers:
            self.timers(COMPUTE_NORM_TIMER).start()

        all_groups_norm = get_flattened_grad_norm(non_experts_grads_for_norm,
                                                  mpu=self.mpu,
                                                  grad_norm_mask=self.flatten_grad_norm_mask_list)

        if self.has_moe_layers:
            all_groups_norm = get_norm_with_moe_layers(all_groups_norm,
                                                       mpu=self.mpu,
                                                       expert_tensors=expert_grads_for_norm,
                                                       norm_type=self.norm_type)

        scaled_global_grad_norm = get_global_norm(norm_list=[all_groups_norm])
        if is_invalid_grad_norm(scaled_global_grad_norm):
            if self.timers:
                self.timers(COMPUTE_NORM_TIMER).stop()
            return self._skip_invalid_grad_norm()
        if self.timers:
            self.timers(COMPUTE_NORM_TIMER).stop()
        if self.loss_scale_config.use_grad_scaling:
            self._update_scale(False)

        # Stash unscaled gradient norm
        self._global_grad_norm = scaled_global_grad_norm / self.loss_scale_config.cur_scale

        if self.timers:
            self.timers(UNSCALE_AND_CLIP_TIMER).start()
        self.unscale_and_clip_grads(grads_groups_flat, scaled_global_grad_norm)
        if self.timers:
            self.timers(UNSCALE_AND_CLIP_TIMER).stop()

        if self.timers:
            self.timers(BASIC_STEP_TIMER).start()
        self.optimizer.step()
        if self.timers:
            self.timers(BASIC_STEP_TIMER).stop()

        #get rid of the fp32 gradients. Not needed anymore
        for group in self.fp32_groups_flat:
            group.grad = None

        if self.timers:
            self.timers(UPDATE_FP16_TIMER).start()

        for i in range(len(self.fp16_groups)):
            updated_params = _unflatten_dense_tensors(self.fp32_groups_flat[i], self.fp16_groups[i])
            for p, q in zip(self.fp16_groups[i], updated_params):
                p.data.copy_(q.data)
        self.has_executed_step = True
        if self.timers:
            self.timers(UPDATE_FP16_TIMER).stop()

        if self.timers:
            self.timers.log(STEP_TIMERS)

        return self.overflow

    def unscale_and_clip_grads(self, grad_groups_flat, total_norm, apply_scale=True):
        # compute combined scale factor for this group
        combined_scale = self.loss_scale_config.cur_scale
        if self.clip_grad > 0.:
            # norm is in fact norm*scale
            clip = ((total_norm / self.loss_scale_config.cur_scale) + 1e-6) / self.clip_grad
            if clip > 1:
                combined_scale = clip * self.loss_scale_config.cur_scale

        if apply_scale:
            for grad in grad_groups_flat:
                grad.data.mul_(1. / combined_scale)

        return combined_scale

    def backward(self, loss, create_graph=False, retain_graph=False):
        """
        :attr:`backward` performs the following steps:

        1. fp32_loss = loss.float()
        2. scaled_loss = fp32_loss*loss_scale
        3. scaled_loss.backward(), which accumulates scaled gradients into the ``.grad`` attributes of the model's fp16 leaves
        """
        if self.custom_loss_scaler:
            scaled_loss = self.external_loss_scale * loss
            scaled_loss.backward()
        else:
            scaled_loss = (loss.float()) * self.loss_scale_config.cur_scale
            scaled_loss.backward(create_graph=create_graph, retain_graph=retain_graph)

    def _update_scale(self, skip):
        if self.loss_scale_config.dynamic_loss_scale:
            prev_scale = self.loss_scale_config.cur_scale
            if skip:
                if self.loss_scale_config.cur_hysteresis > 1:
                    self.loss_scale_config.cur_hysteresis -= 1
                else:
                    self.loss_scale_config.cur_scale = max(
                        self.loss_scale_config.cur_scale / self.loss_scale_config.scale_factor,
                        self.loss_scale_config.min_loss_scale)
                self.loss_scale_config.last_overflow_iter = self.loss_scale_config.cur_iter
                if self.verbose:
                    logger.info(f"\nGrad overflow on iteration {self.loss_scale_config.cur_iter}")
                    if self.loss_scale_config.cur_scale == prev_scale:
                        logger.info(f"Keeping dynamic loss scale at {prev_scale}, "
                                    f"hysteresis now {self.loss_scale_config.cur_hysteresis}")
                    else:
                        logger.info(
                            f"Reducing dynamic loss scale from {prev_scale} to {self.loss_scale_config.cur_scale}")
            else:
                if self.loss_scale_config.consecutive_hysteresis:
                    self.loss_scale_config.cur_hysteresis = self.loss_scale_config.delayed_shift
                # Ensure self.loss_scale_config.scale_window updates since last overflow
                stable_interval = (self.loss_scale_config.cur_iter - self.loss_scale_config.last_overflow_iter) - 1
                if (stable_interval > 0) and (stable_interval % self.loss_scale_config.scale_window == 0):
                    self.loss_scale_config.cur_hysteresis = self.loss_scale_config.delayed_shift
                    self.loss_scale_config.cur_scale *= self.loss_scale_config.scale_factor
                    if self.verbose:
                        logger.info(f"No Grad overflow for {self.loss_scale_config.scale_window} iterations")
                        logger.info(
                            f"Increasing dynamic loss scale from {prev_scale} to {self.loss_scale_config.cur_scale}")
        else:
            if skip:
                logger.info("Grad overflow on iteration: %s", self.loss_scale_config.cur_iter)
                logger.info("Using static loss scale of: %s", self.loss_scale_config.cur_scale)
        self.loss_scale_config.cur_iter += 1
        return

    # Promote state so it can be retrieved or set via "fp16_optimizer_instance.state"
    def _get_state(self):
        return self.optimizer.state

    def _set_state(self, value):
        self.optimizer.state = value

    state = property(_get_state, _set_state)

    # Promote param_groups so it can be retrieved or set via "fp16_optimizer_instance.param_groups"
    # (for example, to adjust the learning rate)
    def _get_param_groups(self):
        return self.optimizer.param_groups

    def _set_param_groups(self, value):
        self.optimizer.param_groups = value

    param_groups = property(_get_param_groups, _set_param_groups)

    def state_dict(self):
        """
        Returns a dict containing the current state of this :class:`FP16_Optimizer` instance.
        This dict contains attributes of :class:`FP16_Optimizer`, as well as the state_dict
        of the contained Pytorch optimizer.
        Example::
            checkpoint = {}
            checkpoint['model'] = model.state_dict()
            checkpoint['optimizer'] = optimizer.state_dict()
            torch.save(checkpoint, "saved.pth")
        """
        state_dict = {}
        if self.loss_scale_config.use_grad_scaling:
            state_dict['dynamic_loss_scale'] = self.loss_scale_config.dynamic_loss_scale
            state_dict['cur_scale'] = self.loss_scale_config.cur_scale
            state_dict['cur_iter'] = self.loss_scale_config.cur_iter
            if state_dict['dynamic_loss_scale']:
                state_dict['last_overflow_iter'] = self.loss_scale_config.last_overflow_iter
                state_dict['scale_factor'] = self.loss_scale_config.scale_factor
                state_dict['scale_window'] = self.loss_scale_config.scale_window
                state_dict['cur_hysteresis'] = self.loss_scale_config.cur_hysteresis
        state_dict[OPTIMIZER_STATE_DICT] = self.optimizer.state_dict()
        state_dict['fp32_groups_flat'] = self.fp32_groups_flat
        state_dict[CLIP_GRAD] = self.clip_grad
        return state_dict

    # Refresh fp32 master params from fp16 copies
    def refresh_fp32_params(self):
        for current, saved in zip(self.fp32_groups_flat, self.fp16_groups_flat):
            current.data.copy_(saved.data)

    def load_state_dict(self, state_dict, load_optimizer_states=True):
        """
        Loads a state_dict created by an earlier call to state_dict().
        If ``fp16_optimizer_instance`` was constructed from some ``init_optimizer``,
        whose parameters in turn came from ``model``, it is expected that the user
        will call ``model.load_state_dict()`` before
        ``fp16_optimizer_instance.load_state_dict()`` is called.
        Example::
            model = torch.nn.Linear(D_in, D_out).to(get_accelerator().device_name()).half()
            optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
            optimizer = FP16_Optimizer(optimizer, static_loss_scale = 128.0)
            ...
            checkpoint = torch.load("saved.pth")
            model.load_state_dict(checkpoint['model'])
            optimizer.load_state_dict(checkpoint['optimizer'])
        """
        # I think it should actually be ok to reload the optimizer before the model.
        if self.loss_scale_config.use_grad_scaling:
            self.loss_scale_config.dynamic_loss_scale = state_dict['dynamic_loss_scale']
            self.loss_scale_config.cur_scale = state_dict['cur_scale']
            self.loss_scale_config.cur_iter = state_dict['cur_iter']
            if state_dict['dynamic_loss_scale']:
                self.loss_scale_config.last_overflow_iter = state_dict['last_overflow_iter']
                self.loss_scale_config.scale_factor = state_dict['scale_factor']
                self.loss_scale_config.scale_window = state_dict['scale_window']
                # Checkpoints written before hysteresis was honored here carry no counter.
                self.loss_scale_config.cur_hysteresis = state_dict.get('cur_hysteresis',
                                                                       self.loss_scale_config.delayed_shift)
        if load_optimizer_states:
            self.optimizer.load_state_dict(state_dict[OPTIMIZER_STATE_DICT])
        self.clip_grad = state_dict[CLIP_GRAD]
        # At this point, the optimizer's references to the model's fp32 parameters are up to date.
        # The optimizer's hyperparameters and internal buffers are also up to date.
        # However, the fp32 master copies of the model's fp16 params stored by the optimizer are still
        # out of date.  There are two options.
        # 1:  Refresh the master params from the model's fp16 params.
        # This requires less storage but incurs precision loss.
        # 2:  Save and restore the fp32 master copies separately.
        # We choose option 2.
        #
        # Pytorch Optimizer.load_state_dict casts saved buffers (e.g. momentum) to the type and device
        # of their associated parameters, because it's possible those buffers might not exist yet in
        # the current optimizer instance.  In our case, as long as the current FP16_Optimizer has been
        # constructed in the same way as the one whose state_dict we are loading, the same master params
        # are guaranteed to exist, so we can just copy_() from the saved master params.
        for current, saved in zip(self.fp32_groups_flat, state_dict['fp32_groups_flat']):
            current.data.copy_(saved.data)

    def __repr__(self):
        return repr(self.optimizer)

    # Promote loss scale so it can be retrieved or set via "fp16_optimizer_instance.loss_scale"
    def _get_loss_scale(self):
        if not self.loss_scale_config.use_grad_scaling:
            return None

        if self.custom_loss_scaler:
            return self.external_loss_scale
        else:
            return self.loss_scale_config.cur_scale

    def _set_loss_scale(self, value):
        if self.loss_scale_config.use_grad_scaling:
            self.loss_scale_config.cur_scale = value

    loss_scale = property(_get_loss_scale, _set_loss_scale)
