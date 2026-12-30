# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import torch
from deepspeed import comm as dist
from deepspeed.comm import pg_utils
from packaging import version as pkg_version
from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from typing import List, Dict, Set

from torch._utils import _unflatten_dense_tensors
from deepspeed.runtime.utils import flatten_dense_tensors as _flatten_dense_tensors, set_tensor_data
from deepspeed.runtime.zenflow import zenflow_utils

import gc
import math
from typing import Container
from deepspeed.runtime.zero.offload_states import (offload_optimizer_states, reload_optimizer_states,
                                                   unpin_offloaded_optimizer_states)
from deepspeed.runtime.base_optimizer import ZeROOptimizer
from deepspeed.runtime.fp16.loss_scaler import CreateLossScaler
from deepspeed.runtime.torch_autocast import get_all_comm_dtypes, sort_dtypes
from deepspeed.runtime.utils import (empty_cache, see_memory_usage, has_inf_or_nan, inf, is_model_parallel_parameter,
                                     align_dense_tensors, all_gather_dp_groups, mask_nan_or_inf_with_val_inplace,
                                     combine_grad_norm_groups, count_used_parameters_in_backward, is_invalid_grad_norm,
                                     is_optimized_parameter, get_tp_replicated_flat_range, iter_tp_replicated_slices,
                                     nonfinite_sentinel_for_slices, validate_muon_tp_replicated_param)
from deepspeed.runtime.zero.config import ZeroStageEnum
from deepspeed.runtime.zero.utils import ZeRORuntimeException, get_norm_dtype
from deepspeed.runtime.zero.offload_config import OffloadDeviceEnum, OffloadStateTypeEnum
from deepspeed.ops.adam import DeepSpeedCPUAdam
from deepspeed.utils import logger
from deepspeed.utils.torch import register_grad_hook
from deepspeed.utils.bwc import bwc_tensor_model_parallel_rank
from deepspeed.utils.param_remainders import rebuild_fp32_master, split_fp32_master
from deepspeed.moe.utils import is_moe_param
from deepspeed.git_version_info import version

from deepspeed.runtime.constants import PIPE_REPLICATED
from deepspeed.accelerator import get_accelerator
from deepspeed.module_inject.auto_ep_folding import apply_folding_correction_to_grad_buffer
from deepspeed.checkpoint.constants import (DS_VERSION, GROUP_PADDINGS, PARAM_ALIGNMENT_PADDINGS, PARTITION_COUNT,
                                            LOSS_SCALER, SINGLE_PARTITION_OF_FP32_GROUPS, BASE_OPTIMIZER_STATE,
                                            BASE_OPTIMIZER_STATE_STEP, CLIP_GRAD, ZERO_STAGE, PARAM_SLICE_MAPPINGS)
from deepspeed.utils import link_hp_params, lazy_init_hp_params_optimizer_state
from deepspeed.checkpoint import enable_universal_checkpoint
from deepspeed.checkpoint.constants import UNIVERSAL_CHECKPOINT_INFO

from deepspeed.utils import groups
from deepspeed.utils.debug import debug_param2name
# Toggle this to true to enable correctness test
# with gradient partitioning and without
pg_correctness_test = False

OPTIMIZER_ALLGATHER_TIMER = 'optimizer_allgather'
OPTIMIZER_GRADIENTS_TIMER = 'optimizer_gradients'
OPTIMIZER_STEP_TIMER = 'optimizer_step'
OPTIMIZER_TIMERS = [OPTIMIZER_ALLGATHER_TIMER, OPTIMIZER_GRADIENTS_TIMER, OPTIMIZER_STEP_TIMER]
INITIAL_MICRO_STEP_ID = -1


def input(msg):
    return


def split_half_float_double(tensors):
    # Legacy type strings omit the device prefix on CPU ("torch.FloatTensor"), so
    # building them from the accelerator device name matches nothing on CPU and
    # silently drops every gradient bucket, skipping the all-reduce entirely.
    # Compare dtypes directly so the buckets are device-independent. Only strided
    # tensors can be flattened into the dense all-reduce buffer, so every sparse
    # layout stays excluded.
    dtypes = [torch.half, torch.float, torch.double, torch.bfloat16]
    buckets = []
    for i, dtype in enumerate(dtypes):
        bucket = [t for t in tensors if t.dtype == dtype and t.layout == torch.strided]
        if bucket:
            buckets.append(bucket)
    return buckets


def isclose(a, b, rtol=1e-09, atol=0.0):
    return abs(a - b) <= max(rtol * max(abs(a), abs(b)), atol)


def lcm(x, y):
    from math import gcd
    return x * y // gcd(x, y)


def get_alignment_padding(tensor_list, alignment):
    num_elements = sum([tensor.numel() for tensor in tensor_list])
    remainder = num_elements % alignment
    return (alignment - remainder) if remainder else remainder


def print_rank_msg(msg):
    print(f"rank {dist.get_rank()} - {msg}")


def _get_padded_tensor(src_tensor, size):
    if src_tensor.numel() >= size:
        return src_tensor
    padded_tensor = torch.zeros(size, dtype=src_tensor.dtype, device=src_tensor.device)
    slice_tensor = torch.narrow(padded_tensor, 0, 0, src_tensor.numel())
    slice_tensor.data.copy_(src_tensor.data)
    return padded_tensor


def _pad_tensor_by_size(src_tensor, pad_size, dtype, device):
    padded_tensor = torch.zeros(src_tensor.numel() + pad_size, dtype=dtype, device=device)
    padded_tensor.data[:src_tensor.numel()].copy_(src_tensor.data)
    return padded_tensor


@dataclass
class IPGBucket:
    buffer: List[torch.Tensor] = field(default_factory=list)
    params: List[torch.Tensor] = field(default_factory=list)
    grads: List[torch.Tensor] = field(default_factory=list)
    elements: int = 0
    index: int = 0
    has_moe_params: bool = False
    ready_events: dict = field(default_factory=dict)
    reuse_events: dict = field(default_factory=dict)
    # Streams that produced the gradients of the current bucket fill, oversized ones included.
    # average_tensor must wait on all of them before reducing the bucket, since the
    # copies can be produced on multiple streams (e.g. under torch.compile gradient
    # hooks run on different autograd streams), not just the current one (#8061).
    copy_streams: set = field(default_factory=set)

    def clear(self):
        self.params.clear()
        self.grads.clear()
        self.elements = 0
        self.has_moe_params = False
        self.ready_events.clear()
        self.copy_streams.clear()


class GradPartitionBufferGroup(list):

    def __init__(self, grad_buffers, flat_partition):
        super().__init__(grad_buffers)
        self.flat_partition = flat_partition
        self._view_specs = [(buffer.storage_offset() - flat_partition.storage_offset(), buffer.shape,
                             getattr(buffer, "_zero_padding", False)) for buffer in grad_buffers]

    def move_flat_partition(self, device, non_blocking=False):
        self.flat_partition.data = self.flat_partition.data.to(device, non_blocking=non_blocking)
        for index, (offset, shape, is_padding) in enumerate(self._view_specs):
            buffer = self.flat_partition.narrow(0, offset, math.prod(shape)).view(shape)
            if is_padding:
                buffer._zero_padding = True
            self[index] = buffer


class DeepSpeedZeroOptimizer(ZeROOptimizer):
    """
    DeepSpeedZeroOptimizer designed to reduce the memory footprint
    required for training large deep learning models.

    For more details please see ZeRO: Memory Optimization Towards Training A Trillion Parameter Models
    https://arxiv.org/abs/1910.02054

    For usage examples, refer to TODO: DeepSpeed Tutorial

    """

    def __init__(self,
                 init_optimizer,
                 param_names,
                 timers,
                 optimizer_params,
                 static_loss_scale=1.0,
                 dynamic_loss_scale=False,
                 dynamic_loss_args=None,
                 verbose=True,
                 contiguous_gradients=True,
                 reduce_bucket_size=500000000,
                 use_multi_rank_bucket_allreduce=True,
                 allgather_bucket_size=5000000000,
                 dp_process_group=None,
                 expert_parallel_group=None,
                 expert_data_parallel_group=None,
                 reduce_scatter=True,
                 overlap_comm=False,
                 offload_optimizer_config=None,
                 zenflow_config=None,
                 mpu=None,
                 clip_grad=0.0,
                 gradient_accumulation_dtype=torch.float32,
                 communication_data_type=torch.float16,
                 postscale_gradients=True,
                 gradient_predivide_factor=1.0,
                 gradient_average=True,
                 gradient_accumulation_steps=1,
                 ignore_unused_parameters=True,
                 partition_grads=True,
                 round_robin_gradients=False,
                 parameter_alignment=False,
                 has_moe_layers=False,
                 fp16_master_weights_and_gradients=False,
                 bf16_master_weights_and_gradients=False,
                 bf16_optimizer_states=False,
                 store_param_remainders=False,
                 elastic_checkpoint=False,
                 check_grad_overflow=True,
                 compute_grad_norm=True,
                 retain_gpu_grad_partition_until_step=False,
                 torch_autocast_enabled=False,
                 torch_autocast_dtype=None):

        super().__init__()

        self.retain_gpu_grad_partition_until_step = retain_gpu_grad_partition_until_step
        if not compute_grad_norm and clip_grad > 0.0:
            raise ValueError("zero_optimization.compute_grad_norm=false requires gradient_clipping=0")
        if not compute_grad_norm and zenflow_config is not None:
            raise ValueError("zero_optimization.compute_grad_norm=false does not support ZenFlow")
        if (not compute_grad_norm and offload_optimizer_config is not None
                and offload_optimizer_config.device != OffloadDeviceEnum.none):
            raise ValueError("zero_optimization.compute_grad_norm=false does not support optimizer offload")

        if offload_optimizer_config is not None and offload_optimizer_config.device != OffloadDeviceEnum.none:
            self.cpu_offload = True
            self.cpu_offload_pin_memory = offload_optimizer_config.pin_memory
        else:
            self.cpu_offload = False
            self.cpu_offload_pin_memory = False

        # TODO: Remove zenflow-specific call from vanilla ZeroOptimizer, try to isolate zenflow-specific code into sub-class zenflow_zero_optimizer
        self.zenflow = True if zenflow_config is not None else False

        # ZeRO-1 and NVMe offload use the same CPU gradient path. ZenFlow overrides reduction
        # and offload copies with its own ordering, so these protections do not apply.
        self._offload_gradient_safety_enabled = self.cpu_offload and not self.zenflow
        self._pending_offload_events = {}

        if dist.get_rank() == 0:
            logger.info(f"Reduce bucket size {reduce_bucket_size}")
            logger.info(f"Allgather bucket size {allgather_bucket_size}")
            logger.info(f"CPU Offload: {self.cpu_offload}")
            logger.info(f"ZeRO offload gradient protections: {self._offload_gradient_safety_enabled}")
            if self.cpu_offload and self.zenflow:
                logger.warning("ZeRO offload gradient protections are not applied with ZenFlow")
            logger.info(f'Round robin gradient partitioning: {round_robin_gradients}')
        # The fused optimizer does all the work. We need this layer for two reason:
        # 1. maintain same user API from apex.fp16_utils
        # 2. keep common stuff here in case we need to add ne552w fused optimizer later

        self.elastic_checkpoint = elastic_checkpoint
        self.parameter_alignment = parameter_alignment
        self.check_grad_overflow = check_grad_overflow
        self.compute_grad_norm = compute_grad_norm
        self.param_names = param_names
        self.mpu = mpu
        # differences from apex.fp16_utils:
        # - assume all model params in fp16
        # - assume all params requires grad
        # - flat by groups, not keeping state. TODO: remove state explicitly?
        # - master grad and unflat master weight never exist. TODO: a way to save out unflat master?
        if not get_accelerator().is_available():
            raise SystemError("Accelerator is not detected, cannot perform low precision training (e.g., fp16, bf16).")
        self.optimizer = init_optimizer

        # Use torch or zenflow (un)flatten ops
        self.flatten = _flatten_dense_tensors if not self.zenflow else zenflow_utils._flatten_dense_tensors
        self.unflatten = _unflatten_dense_tensors if not self.zenflow else zenflow_utils._unflatten_dense_tensors

        # ZeRO stage 1 (False) or 2 (True)
        self.partition_gradients = partition_grads
        self.zero_stage_string = "ZeRO-2" if partition_grads else "ZeRO-1"

        self.timers = timers

        self.reduce_scatter = reduce_scatter

        self.overlap_comm = overlap_comm

        self.deepspeed_adam_offload = self.cpu_offload

        self.device = get_accelerator().current_device_name() if not self.cpu_offload else 'cpu'

        self.dp_process_group = dp_process_group
        self.sequence_parallel_size = (1 if isinstance(mpu, groups.TensorParallelGroups) else
                                       groups._get_sequence_parallel_world_size())
        #expert parallel group
        self.ep_process_group = expert_parallel_group

        #data parallel group for experts
        self.expert_dp_process_group = expert_data_parallel_group

        #data parallel size for non-experts
        dp_size = dist.get_world_size(group=self.dp_process_group)

        #For MoE models this maybe different for different param group
        #It will be modified during MoE setup later in the init
        self.real_dp_process_group = [dp_process_group for i in range(len(self.optimizer.param_groups))]
        self.partition_count = [dp_size for i in range(len(self.optimizer.param_groups))]

        # Toggled by DeepSpeedEngine.coalesce_grad_reduction().
        self._coalesce_grad_reduction = False

        # CPU-Offload requires contiguous gradients
        self.contiguous_gradients = contiguous_gradients or self.cpu_offload

        self.has_moe_layers = has_moe_layers
        self.autoep_folding_tp_group = None
        self.autoep_folding_spec = None
        if self.has_moe_layers:
            self._configure_moe_settings()
        self._global_grad_norm = 0.

        if mpu is None or hasattr(mpu, 'initialize_sequence_parallel'):
            self.model_parallel_group = None
            self.model_parallel_world_size = 1
            self.model_parallel_rank = 0
        else:
            self.model_parallel_group = mpu.get_model_parallel_group()
            self.model_parallel_world_size = mpu.get_model_parallel_world_size()
            self.model_parallel_rank = bwc_tensor_model_parallel_rank(mpu)

        self.overflow = False
        self.clip_grad = clip_grad
        self.communication_data_type = communication_data_type
        # Per-engine torch_autocast settings: engines sharing a process may differ, so the
        # optimizer must not rely on process-wide state to decide about loss scaling and
        # gradient communication dtypes.
        self.torch_autocast_enabled = torch_autocast_enabled
        self.torch_autocast_dtype = torch_autocast_dtype
        self.gradient_predivide_factor = gradient_predivide_factor
        self.postscale_gradients = postscale_gradients
        self.gradient_average = gradient_average
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.micro_step_id = INITIAL_MICRO_STEP_ID
        self.ignore_unused_parameters = ignore_unused_parameters
        self.round_robin_gradients = round_robin_gradients

        self.extra_large_param_to_reduce: Dict[int, torch.Tensor] = {}

        def _enforce_cpu_offload():
            assert self.cpu_offload and type(self.optimizer) in [DeepSpeedCPUAdam], \
                f"Master weights feature requires {self.zero_stage_string} Offload with DeepSpeedCPUAdam. " \
                f"Current ZeRO-Offload:{self.cpu_offload} optimizer type {type(self.optimizer)}."

        self.master_weights_and_grads_dtype = self._configure_master_weights(
            fp16_master_weights_and_gradients=fp16_master_weights_and_gradients,
            bf16_master_weights_and_gradients=bf16_master_weights_and_gradients,
            bf16_optimizer_states=bf16_optimizer_states,
            offload_enabled=self.cpu_offload,
            fp16_offload_validator=_enforce_cpu_offload,
            bf16_offload_validator=_enforce_cpu_offload)

        self.low_precision_master_weights_and_grads = self.master_weights_and_grads_dtype != torch.float32

        self.store_param_remainders = store_param_remainders
        # Chosen here, so the optimizer step has no per-step branch for this opt-in feature.
        self._step_master_partition = self._step_fp32_master_partition
        if self.store_param_remainders:
            self._check_param_remainders_supported()
            self._step_master_partition = self._step_with_param_remainders

        if self.reduce_scatter and self.partition_gradients:
            valid_reduce_scatter_dtypes = (torch.float16, torch.bfloat16, torch.float32)
            assert self.communication_data_type in valid_reduce_scatter_dtypes, f"{self.zero_stage_string} supports {valid_reduce_scatter_dtypes} communication_data_type with reduce scatter enabled. Got: '{self.communication_data_type}'"
            if self.gradient_average:
                assert self.gradient_predivide_factor == 1.0, f"gradient_predivide_factor != 1.0 is not yet supported with {self.zero_stage_string} with reduce scatter enabled"
                assert self.postscale_gradients, f"pre-scale gradients is not yet supported with {self.zero_stage_string} with reduce scatter enabled"

        # param flattened by groups
        self.bit16_groups = []
        self.bit16_groups_flat = []

        # param partitioned by data parallel degree
        # this will contain a list of equal sized tensors
        # each of which will be updated by a different process
        self.parallel_partitioned_bit16_groups = []

        # a single 32-bit partition of the parallel partitioned parameters
        # that this process will update
        self.single_partition_of_fp32_groups = []

        # with store_param_remainders: the lower 16 bits of each fp32 master partition (int16); the upper 16 bits are
        # the bf16 partition itself, which then stands in single_partition_of_fp32_groups
        self.param_remainder_groups = []

        # a 16-bit CPU param buffer for cpu offload
        if self.cpu_offload:
            self.param_buffer_of_bit16_for_cpu_offload_groups = []

        # param partition info

        # These are the parameters in each group that will not be updated by this process directly
        self.params_not_in_partition = []

        # These are the parameters that will be updated by this process directly
        self.params_in_partition = []

        # Offset from the first parameter in the self.params_in_partition
        # the parameter boundaries may not align with partition boundaries
        # so we need to keep track of the offset
        self.first_offset = []

        # number of elements per partition in each group
        self.partition_size = []

        # align nccl all-gather send buffers to 4-byte boundary
        self.nccl_start_alignment_factor = 2  # 4-byte alignment/sizeof(fp16) = 2

        assert (
            allgather_bucket_size % self.nccl_start_alignment_factor == 0
        ), f"allgather_bucket_size must be a multiple of nccl_start_alignment_factor, {self.nccl_start_alignment_factor} "

        self.all_reduce_print = False
        self.dtype = self.optimizer.param_groups[0]['params'][0].dtype
        self.gradient_accumulation_dtype = gradient_accumulation_dtype

        if self.dtype != self.gradient_accumulation_dtype:
            self.use_separate_grad_accum = True
        else:
            self.use_separate_grad_accum = False
        if self.use_separate_grad_accum and not self.partition_gradients:
            self.use_grad_accum_attribute = True
        else:
            self.use_grad_accum_attribute = False

        # Groups whose Muon update was written into the gradient partitions without loss scale.
        self.groups_lacking_loss_scale = set()
        self._muon_allgather_buffers = OrderedDict()
        self._muon_allgather_buffer_bytes = 0
        self._muon_allgather_max_cached_bytes = 256 * 1024 * 1024
        self._muon_allgather_max_buffer_bytes = 64 * 1024 * 1024

        self.round_robin_bit16_groups = []
        self.round_robin_bit16_indices = []
        self.round_robin_bit16_meta = []
        self.round_robin_bit16_padding = []
        self.round_robin_bit16_offsets = []

        # Use different parallel to do all_to_all_reduce related things
        # padding on each partition for alignment purposes
        self.groups_padding = []
        # loop to deal with groups
        for i, param_group in enumerate(self.optimizer.param_groups):
            partition_id = dist.get_rank(group=self.real_dp_process_group[i])

            # push this group to list before modify
            # TODO: Explore simplification that avoids the extra book-keeping by pushing the reordered group
            trainable_parameters = []
            for param in param_group['params']:
                if is_optimized_parameter(param):
                    param.grad_accum = None
                    param.param_idx_in_group = len(trainable_parameters)
                    trainable_parameters.append(param)
            self.bit16_groups.append(trainable_parameters)

            # not sure why apex was cloning the weights before flattening
            # removing cloning here

            # Compute group size for memory check (need 2x model size on accelerator to flatten in place: params + flat copy)
            orig_group_numel = sum(param.numel() for param in self.bit16_groups[i])
            alignment = self.nccl_start_alignment_factor * dist.get_world_size(group=self.real_dp_process_group[i])
            param_dtype = self.bit16_groups[i][0].dtype
            if self.store_param_remainders and param_dtype != torch.bfloat16:
                raise ValueError(
                    f"bf16.store_param_remainders needs bf16 parameters; param group {i} is {param_dtype}")
            element_size = torch.tensor([], dtype=param_dtype).element_size()
            param_alignment = 16 // math.gcd(16, element_size) if self.parameter_alignment else 1
            max_param_padding = sum((-param.numel()) % param_alignment for param in self.bit16_groups[i])
            aligned_numel = int(math.ceil((orig_group_numel + max_param_padding) / alignment)) * alignment
            flat_buffer_bytes = aligned_numel * element_size

            empty_cache()
            accelerator = get_accelerator()
            available_memory = accelerator.available_memory() if accelerator.is_available() else 0
            # Flatten on accelerator device if we have enough memory for the flat buffer
            flatten_on_accelerator = (accelerator.is_available() and (available_memory >= flat_buffer_bytes))

            if not flatten_on_accelerator:
                see_memory_usage(f"Before moving param group {i} to CPU")
                # move all the parameters to cpu to free up accelerator memory for creating flat buffer
                for param in self.bit16_groups[i]:
                    param.cpu_data = param.data.cpu()
                    set_tensor_data(param, torch.empty(1, dtype=param.dtype, device=param.device))

                empty_cache()
                see_memory_usage(f"After moving param group {i} to CPU", force=False)

            # Reorder group parameters for load balancing of gradient partitioning during backward among ranks.
            # This ensures that gradients are reduced in a fashion such that ownership round robins among the ranks.
            # For example, rather than 3 gradients (g_n+2, g_n+1, g_n) that are reduced consecutively belonging
            # to the same rank, instead they will belong to 3 ranks (r_m+2, r_m+1, r_m).
            if self.round_robin_gradients:
                round_robin_tensors, round_robin_indices = self._round_robin_reorder(
                    self.bit16_groups[i], dist.get_world_size(group=self.real_dp_process_group[i]))
            else:
                round_robin_tensors = self.bit16_groups[i]
                round_robin_indices = list(range(len(self.bit16_groups[i])))

            self.round_robin_bit16_groups.append(round_robin_tensors)
            self.round_robin_bit16_indices.append(round_robin_indices)

            # Keep shape/numel metadata independent of param.data. Dynamic state
            # offload temporarily replaces model parameter storage with empty
            # tensors, so reconstructing padded views cannot rely on p.numel().
            meta_tensors = []
            for param in round_robin_tensors:
                if flatten_on_accelerator:
                    meta_tensors.append(torch.zeros_like(param.data, device="meta"))
                else:
                    meta_tensors.append(torch.zeros_like(param.cpu_data, device="meta"))
            self.round_robin_bit16_meta.append(meta_tensors)

            param_padding = []
            param_offsets = []
            current_offset = 0
            for param_index, meta in enumerate(meta_tensors):
                param_offsets.append(current_offset)
                current_offset += meta.numel()
                padding = 0 if param_index == len(meta_tensors) - 1 else (-current_offset) % param_alignment
                param_padding.append(padding)
                current_offset += padding
            padded_group_numel = current_offset
            self.round_robin_bit16_padding.append(param_padding)
            self.round_robin_bit16_offsets.append(param_offsets)

            if flatten_on_accelerator:
                logger.info(f"Flattening param group {i} on {accelerator.device_name()} (sufficient memory)")
                flattened_buffer = self.flatten_dense_tensors_aligned(self.round_robin_bit16_groups[i],
                                                                      alignment,
                                                                      use_cpu_data=False,
                                                                      param_padding=param_padding).detach()
                self.bit16_groups_flat.append(flattened_buffer)
                see_memory_usage(f"After flattening param group {i} on {accelerator.device_name()}", force=False)
            else:
                logger.info(f"Flattening param group {i} on CPU (insufficient memory)")

                flattened_buffer = self.flatten_dense_tensors_aligned(self.round_robin_bit16_groups[i],
                                                                      alignment,
                                                                      use_cpu_data=True,
                                                                      param_padding=param_padding)

                # free temp CPU params
                for param in self.bit16_groups[i]:
                    del param.cpu_data

                # Move CPU flat tensor to the accelerator memory.
                self.bit16_groups_flat.append(flattened_buffer.to(get_accelerator().current_device_name()))
                del flattened_buffer

                see_memory_usage(f"After flattening and moving param group {i} to {get_accelerator().device_name()}",
                                 force=False)

            if dist.get_rank(group=self.real_dp_process_group[i]) == 0:
                see_memory_usage(f"After Flattening and after emptying param group {i} cache", force=False)

            # set model bit16 weight to slices of flattened buffer
            self._update_model_bit16_weights(i)

            # divide the flat weights into near equal partition equal to the data parallel degree
            # each process will compute on a different part of the partition
            data_parallel_partitions = self.get_data_parallel_partitions(self.bit16_groups_flat[i], i)
            self.parallel_partitioned_bit16_groups.append(data_parallel_partitions)

            # Record padding required for alignment
            left_boundary = sum([t.numel() for t in data_parallel_partitions[:partition_id]])
            curr_partition_size = data_parallel_partitions[partition_id].numel()

            if padded_group_numel <= left_boundary:
                padding = curr_partition_size
            elif padded_group_numel < left_boundary + curr_partition_size:
                padding = left_boundary + curr_partition_size - padded_group_numel
            else:
                padding = 0
            self.groups_padding.append(padding)

            # verify that data partition start locations are 4-byte aligned
            for partitioned_data in data_parallel_partitions:
                assert (partitioned_data.data_ptr() % (2 * self.nccl_start_alignment_factor) == 0)

            # A partition of the fp32 master weights that will be updated by this process.
            # Note that the params in single_partition_of_fp32_groups is cloned and detached
            # from the origin params of the model.
            if self.store_param_remainders:
                # The bf16 partition is the upper half of the fp32 master, so no fp32 copy is kept. The master starts
                # equal to the bf16 weights: a zero remainder.
                weights_partition = self.parallel_partitioned_bit16_groups[i][partition_id].detach()
                self.param_remainder_groups.append(torch.zeros_like(weights_partition, dtype=torch.int16))
            else:
                weights_partition = self.parallel_partitioned_bit16_groups[i][partition_id].detach().clone().to(
                    device=self.device, dtype=self.master_weights_and_grads_dtype)

            if self.cpu_offload:
                if self.cpu_offload_pin_memory:
                    weights_partition = get_accelerator().pin_memory(weights_partition)
                temp_dtype = self.parallel_partitioned_bit16_groups[i][partition_id].dtype
                temp_buffer_bit16 = torch.full(weights_partition.shape,
                                               fill_value=0.0,
                                               dtype=temp_dtype,
                                               device=weights_partition.device)
                if self.cpu_offload_pin_memory:
                    temp_pinned = get_accelerator().pin_memory(temp_buffer_bit16)
                    self.param_buffer_of_bit16_for_cpu_offload_groups.append(temp_pinned)
                else:
                    self.param_buffer_of_bit16_for_cpu_offload_groups.append(temp_buffer_bit16)

            self.single_partition_of_fp32_groups.append(weights_partition)

            # Set local optimizer to have flat params of its own partition.
            # After this, the local optimizer will only contain its own partition of params.
            # In that case, the local optimizer only saves the states(momentum, variance, etc.) related to its partition's params(zero stage1).
            self.single_partition_of_fp32_groups[
                i].requires_grad = True  # keep this in case internal optimizer uses it
            param_group['params'] = [self.single_partition_of_fp32_groups[i]]

            partition_size = len(self.bit16_groups_flat[i]) // dist.get_world_size(group=self.real_dp_process_group[i])
            params_in_partition, params_not_in_partition, first_offset = self.get_partition_info(
                self.round_robin_bit16_groups[i], partition_size, partition_id, self.round_robin_bit16_padding[i])

            self.partition_size.append(partition_size)
            self.params_in_partition.append(params_in_partition)
            self.params_not_in_partition.append(params_not_in_partition)
            self.first_offset.append(first_offset)

        self.reduce_bucket_size = int(reduce_bucket_size)
        self.use_multi_rank_bucket_allreduce = use_multi_rank_bucket_allreduce
        self.allgather_bucket_size = int(allgather_bucket_size)

        self.reduction_stream = None if get_accelerator().is_synchronized_device() else get_accelerator().Stream()
        #self.copy_grad_stream = get_accelerator().Stream()
        self.callback_queued = False

        self.param_dict = {}

        # map between param_id and bool to specify if a param is in this partition
        self.is_param_in_current_partition = {}

        self.torch_autocast_gradscaler = None
        if self.torch_autocast_enabled:
            comm_dtypes = get_all_comm_dtypes([p for params in self.bit16_groups for p in params])
            if self.torch_autocast_dtype == torch.float16:
                self.torch_autocast_gradscaler = torch.amp.GradScaler(device=get_accelerator().device_name())
        else:
            comm_dtypes = {self.communication_data_type}

        self.ipg_buckets: Dict[torch.dtype, IPGBucket] = {dtype: IPGBucket() for dtype in comm_dtypes}

        self.params_already_reduced = []
        self._release_ipg_buffers()
        self.previous_reduced_grads: Dict[int, List[torch.Tensor]] = defaultdict(list)

        # simplified param id
        self.param_id = {}

        #interesting code: unique ids being assigned to individual parameters
        largest_param_numel = 0
        count = 0
        for i, params_group in enumerate(self.bit16_groups):
            for param in params_group:
                unique_id = id(param)
                self.param_id[unique_id] = count
                self.param_dict[count] = param
                self.params_already_reduced.append(False)
                if param.numel() > largest_param_numel:
                    largest_param_numel = param.numel()
                count = count + 1

        for param_group in self.params_in_partition:
            for param in param_group:
                self.is_param_in_current_partition[self.get_param_id(param)] = True

        for param_group in self.params_not_in_partition:
            for param in param_group:
                self.is_param_in_current_partition[self.get_param_id(param)] = False

        if self.cpu_offload:
            # Allocated on the first non-boundary accumulation so GAS=1 training pins no extra host memory.
            self.accumulated_grads_in_cpu = [None] * len(self.partition_size)
            self.norm_for_param_grads = {}
            self.local_overflow = torch.zeros(1, dtype=torch.bool, device=get_accelerator().current_device_name())
            self.grad_position = {}
            # Param ids reduced since the last step(); used to finalize only active params in unmanaged mode.
            self._offload_accumulated_param_ids = set()
            # FP32-master gradients first seen at a boundary stay in the partition until another backward.
            self._offload_partition_only_param_ids = set()
            # Host sums updated by a non-boundary backward since they were last published to the FP32 partition.
            self._offload_unpublished_param_ids = set()
            # Compact partitions freed at a boundary; the host gradient holds their running sum.
            self._host_owned_compact_partitions = set()
            self.temp_grad_buffer_for_gpu_offload = torch.zeros(largest_param_numel,
                                                                device=get_accelerator().current_device_name(),
                                                                dtype=self.dtype)
            for i, params_group in enumerate(self.bit16_groups):
                self.get_grad_position(i, self.params_in_partition[i], self.first_offset[i], self.partition_size[i])

        # mapping from parameter to partition that it belongs to
        self.param_to_partition_ids = {}

        # stores if a partition has been reduced in this step
        self.is_partition_reduced = {}

        # number of grads in partition that still need to be computed
        self.remaining_grads_in_partition = {}

        # total number of grads in partition
        self.total_grads_in_partition = {}

        # stores if a grad in a partition has been computed or not
        self.is_grad_computed = {}

        # stores the offset at which a parameter gradient needs to be inserted in a partition
        self.grad_partition_insertion_offset = {}

        # the offset in the gradient at which it must be inserted at the beginning of the partition
        self.grad_start_offset = {}

        # will store the averaged gradients required by this partition
        self.averaged_gradients = {}
        self.all_grad_tensors = {}
        # Muon folds the gradient into its momentum while the partition is filled, which is
        # before the overflow check decides whether the step survives. The new momentum is
        # staged here and committed in `step()` once that is known, so a discarded step
        # leaves the momentum exactly as it was rather than approximately. Kept off
        # `optimizer.state` so it does not travel into checkpoints.
        self._muon_pending_momentum = {}
        # For cpu_offload, will store the averaged gradients required by this partition
        self.offload_gradient_dict = {}

        # store index of first parameter in each partition
        self.first_param_index_in_partition = {}

        # initializes all data structures for implementing gradient partitioning
        self.initialize_gradient_partitioning_data_structures()

        # resets the data structure value for the next backward propagation
        self.reset_partition_gradient_structures()

        # creates backward hooks for the following special handling of gradients
        # 1. upcasting for fp32 gradient accumulation
        # 2. gradient partitioning
        # 3. overlapping backward and reduction
        self._grad_acc_hooks = []

        if (self.partition_gradients or self.overlap_comm or self.use_grad_accum_attribute
                or self.contiguous_gradients):
            self.create_gradient_handling_hooks()

        self.ready_for_gradients = False
        self.custom_loss_scaler = False
        self.external_loss_scale = None

        # we may have a way of fusing dynamic scale. Do not support for now
        self.loss_scaler = CreateLossScaler(dtype=self.dtype,
                                            static_loss_scale=static_loss_scale,
                                            dynamic_scaling=dynamic_loss_scale,
                                            dynamic_loss_args=dynamic_loss_args)
        self.dynamic_loss_scale = self.loss_scaler.dynamic

        if self.dtype != torch.float16:
            # Only fp16 should use dynamic loss scaling
            assert self.loss_scaler.cur_scale == 1.0
            assert not self.dynamic_loss_scale

        see_memory_usage("Before initializing optimizer states", force=False)
        self.initialize_optimizer_states()
        see_memory_usage("After initializing optimizer states", force=False)

        if dist.get_rank() == 0:
            logger.info("optimizer state initialized")

        if dist.get_rank(group=self.dp_process_group) == 0:
            see_memory_usage("After initializing ZeRO optimizer", force=False)

        self._link_all_hp_params()
        self._hp_optimizer_states_linked = False

        self._enable_universal_checkpoint()
        self._param_slice_mappings = self._create_param_mapping()
        if self.cpu_offload:
            self._create_optimizer_mapping()

        self.offloaded_states: Set[OffloadStateTypeEnum] = set()

    def destroy(self):
        self._wait_for_offload_copies()
        for i, _ in enumerate(self.optimizer.param_groups):
            for p in self.bit16_groups[i]:
                if getattr(p, '_hp_mapping', None):
                    p._hp_mapping = None
                if getattr(p, '_zero_optimizer', None) is self:
                    del p._zero_optimizer
        for hook in self._grad_acc_hooks:
            hook.remove()
        self.print_rank_0("Removed grad acc hooks")
        if get_accelerator().is_available():
            get_accelerator().synchronize()
        # Clear after the synchronize above so any in-flight all-gather into these
        # scratch buffers has completed before their references are dropped.
        self._clear_muon_allgather_buffers()
        self._unpin_offload_buffers()

    def _unpin_offload_buffers(self):
        # Release the page-locked host buffers we pinned for CPU offload. unpin_memory is a
        # no-op for the torch backend and only frees under DS_PIN_MEMORY_BACKEND=native,
        # where the mlocked allocation would otherwise persist until garbage collection.
        accelerator = get_accelerator()
        # offload_states(pin_memory=True) pins host buffers regardless of the ZeRO
        # CPU-offload config, and destroy() may run while states are still offloaded.
        for attr in ('hp_params_pin_buffers', 'lp_params_pin_buffers'):
            for buffer in getattr(self, attr, []):
                accelerator.unpin_memory(buffer)
        unpin_offloaded_optimizer_states(self.optimizer)
        if not (self.cpu_offload and self.cpu_offload_pin_memory):
            return
        for fp32_partition in self.single_partition_of_fp32_groups:
            accelerator.unpin_memory(fp32_partition)
            if fp32_partition.grad is not None:
                accelerator.unpin_memory(fp32_partition.grad)
        for buffer in self.param_buffer_of_bit16_for_cpu_offload_groups:
            accelerator.unpin_memory(buffer)
        for buffer in self.accumulated_grads_in_cpu:
            if buffer is not None:
                accelerator.unpin_memory(buffer)

    def _enable_universal_checkpoint(self):
        self._universal_checkpoint_info = None
        for lp_param_group in self.bit16_groups:
            if self._universal_checkpoint_info is None:
                for param in lp_param_group:
                    autotp_uc_info = getattr(param, UNIVERSAL_CHECKPOINT_INFO, None)
                    if autotp_uc_info is not None:
                        self._universal_checkpoint_info = autotp_uc_info
                        break
            enable_universal_checkpoint(param_list=lp_param_group)

    def _get_universal_checkpoint_info(self):
        return getattr(self, '_universal_checkpoint_info', None)

    def _create_param_mapping(self):
        param_mapping = []
        for i, _ in enumerate(self.optimizer.param_groups):
            param_mapping_per_group = OrderedDict()
            for lp in self.bit16_groups[i]:
                if lp._hp_mapping is not None:
                    lp_name = self.param_names[lp]
                    param_mapping_per_group[lp_name] = lp._hp_mapping.get_hp_fragment_address()
            param_mapping.append(param_mapping_per_group)

        return param_mapping

    def _create_optimizer_mapping(self):
        for i, _ in enumerate(self.optimizer.param_groups):
            for lp in self.bit16_groups[i]:
                if lp._hp_mapping is not None:
                    lp._zero_optimizer = self

    def _link_all_hp_params(self):
        if self.cpu_offload:
            self._get_offload_gradient_dict()

        for i, _ in enumerate(self.optimizer.param_groups):
            # Link bit16 and fp32 params in partition
            partition_id = dist.get_rank(group=self.real_dp_process_group[i])
            partition_size = self.bit16_groups_flat[i].numel() // dist.get_world_size(
                group=self.real_dp_process_group[i])
            flat_hp_partition = self.single_partition_of_fp32_groups[i]
            param_offsets = None
            if any(self.round_robin_bit16_padding[i]):
                offset_by_param = {
                    id(param): offset
                    for param, offset in zip(self.round_robin_bit16_groups[i], self.round_robin_bit16_offsets[i])
                }
                param_offsets = [offset_by_param[id(param)] for param in self.bit16_groups[i]]
            link_hp_params(lp_param_list=self.bit16_groups[i],
                           flat_hp_partition=flat_hp_partition,
                           gradient_dict=self.averaged_gradients,
                           offload_gradient_dict=self.offload_gradient_dict,
                           use_offload=self.cpu_offload,
                           param_group_index=i,
                           partition_start=partition_id * partition_size,
                           partition_size=partition_size,
                           dp_group=self.real_dp_process_group[i],
                           param_offsets=param_offsets,
                           flat_hp_remainder=self.param_remainder_groups[i] if self.store_param_remainders else None)

    def _lazy_init_hp_params_optimizer_state(self):
        if not self._hp_optimizer_states_linked:
            for i, _ in enumerate(self.optimizer.param_groups):
                lazy_init_hp_params_optimizer_state(self.bit16_groups[i], self.single_partition_of_fp32_groups[i],
                                                    self.optimizer.state)
            self._hp_optimizer_states_linked = True

    def _relink_hp_params_optimizer_state(self):
        """Link the optimizer state into the params' fragments again: reload_states() moves the state to new tensors,
        and _link_all_hp_params() rebuilds the fragments without it. Before the first step the state is empty (with
        elastic checkpointing, state_dict() adds an empty one per group), and step() links it."""
        self._hp_optimizer_states_linked = False
        if any(self.optimizer.state.values()):
            self._lazy_init_hp_params_optimizer_state()

    def is_moe_group(self, group):
        return 'moe' in group and group['moe']

    def _configure_moe_settings(self):
        # if we're using ZeRO stage 2, ensure contiguous gradients are used
        if self.partition_gradients:
            assert self.contiguous_gradients, "Contiguous Gradients in ZeRO Stage 2 must be set to True for MoE. Other code paths are not tested with MoE"
        # NOTE: To run ZeRO stage 1 with MoE, we need to set self.contiguous_gradients to True or ignore the assertion
        if not self.partition_gradients and not self.contiguous_gradients:
            logger.warning(
                "ZeRO Stage 1 has not been thoroughly tested with MoE. This configuration is still experimental.")
        assert self.reduce_scatter, "Reduce Scatter in ZeRO Stage 2 must be set to True for MoE. Other code paths are not tested with MoE"

        assert any(
            [self.is_moe_group(group) for group in self.optimizer.param_groups]
        ), "The model has moe layers, but None of the param groups are marked as MoE. Create a param group with 'moe' key set to True before creating optimizer"
        self.is_moe_param_group = []
        for i, group in enumerate(self.optimizer.param_groups):
            if self.is_moe_group(group):
                assert all([is_moe_param(param)
                            for param in group['params']]), "All params in MoE group must be MoE params"
                self.real_dp_process_group[i] = self.expert_dp_process_group[group['name']]
                self.partition_count[i] = dist.get_world_size(group=self.expert_dp_process_group[group['name']])
                self.is_moe_param_group.append(True)
            else:
                self.is_moe_param_group.append(False)

        assert self.expert_dp_process_group is not None, "Expert data parallel group should be configured with MoE"
        assert self.ep_process_group is not None, "Expert parallel group should be configured with MoE"

    def _update_model_bit16_weights(self, group_index):
        flat_group = self.bit16_groups_flat[group_index]
        for p, meta, offset in zip(self.round_robin_bit16_groups[group_index],
                                   self.round_robin_bit16_meta[group_index],
                                   self.round_robin_bit16_offsets[group_index]):
            set_tensor_data(p, flat_group.narrow(0, offset, meta.numel()).view(meta.shape))

        # set model fp16 weight to slices of reordered flattened buffer
        for param_index, param in enumerate(self.bit16_groups[group_index]):
            new_index = self.round_robin_bit16_indices[group_index][param_index]
            set_tensor_data(param, self.round_robin_bit16_groups[group_index][new_index].detach())

    def _round_robin_reorder(self, tensor_list, num_partitions):

        # disable round robin if need to debug something
        # return tensor_list, list(range(len(tensor_list)))

        partition_tensors = {}

        for i, tensor in enumerate(tensor_list):
            j = i % num_partitions
            if j not in partition_tensors:
                partition_tensors[j] = []
            partition_tensors[j].append((i, tensor))

        reordered_tensors = []
        reordered_indices = {}

        for partition_index in partition_tensors.keys():
            for i, (original_index, tensor) in enumerate(partition_tensors[partition_index]):
                reordered_indices[original_index] = len(reordered_tensors)
                reordered_tensors.append(tensor)

        return reordered_tensors, reordered_indices

    def _release_ipg_buffers(self):
        if self.contiguous_gradients:
            for bucket in self.ipg_buckets.values():
                bucket.buffer.clear()
                bucket.reuse_events.clear()

            self.grads_in_partition = None
            self.grads_in_partition_offset = 0
        self.ready_for_gradients = False

    def initialize_optimizer_states(self):

        for i, group in enumerate(self.bit16_groups):
            single_grad_partition = torch.zeros(int(self.partition_size[i]),
                                                dtype=self.single_partition_of_fp32_groups[i].dtype,
                                                device=self.device)
            self.single_partition_of_fp32_groups[i].grad = get_accelerator().pin_memory(
                single_grad_partition) if self.cpu_offload_pin_memory else single_grad_partition

        # Initialize the optimizer states with the flattened fp32 partition.
        # State initialization for the Adagrad optimizer occurs at construction as opposed to other optimizers
        # which do lazy initialization of the state at the first call to step.
        if isinstance(self.optimizer, torch.optim.Adagrad):
            self.optimizer = torch.optim.Adagrad(self.optimizer.param_groups, **self.optimizer.defaults)

        if not self.cpu_offload:
            for group in self.single_partition_of_fp32_groups:
                group.grad = None  #class init

        return

    #########################################################################
    #################### ZeRO Stage 1 - reduce gradients ####################
    #########################################################################
    def reduce_gradients(self, pipeline_parallel=False):
        world_size = dist.get_world_size(self.dp_process_group)
        my_rank = dist.get_rank(self.dp_process_group)

        # with PP we must create ipg buffer, since backward is handled outside zero
        if pipeline_parallel and self.contiguous_gradients:
            for dtype, bucket in self.ipg_buckets.items():
                bucket.buffer.append(
                    torch.empty(int(self.reduce_bucket_size),
                                dtype=dtype,
                                device=get_accelerator().current_device_name()))
                bucket.index = 0

        if not self.overlap_comm:
            for i, group in enumerate(self.bit16_groups):
                for param in group:
                    grad_reduc = self.get_gradient_for_reduction(param)
                    if grad_reduc is not None:
                        self.reduce_ready_partitions_and_remove_grads(param, i)
        # reduce any pending grads in either hook/non-hook case
        self.overlapping_partition_gradients_reduce_epilogue()

    #########################################################################
    #########################ZeRO Partition Gradients########################
    #########################################################################

    def get_first_param_index(self, group_id, param_group, partition_id):
        for index, param in enumerate(param_group):
            param_id = self.get_param_id(param)
            if group_id in self.param_to_partition_ids and param_id in self.param_to_partition_ids[group_id]:
                if partition_id in self.param_to_partition_ids[group_id][param_id]:
                    return index
        return None

    def initialize_gradient_partitioning_data_structures(self):

        for i, param_group in enumerate(self.round_robin_bit16_groups):
            total_partitions = dist.get_world_size(group=self.real_dp_process_group[i])

            self.param_to_partition_ids[i] = {}
            self.is_partition_reduced[i] = {}
            self.total_grads_in_partition[i] = {}
            self.remaining_grads_in_partition[i] = {}
            self.is_grad_computed[i] = {}
            self.grad_partition_insertion_offset[i] = {}
            self.grad_start_offset[i] = {}
            self.first_param_index_in_partition[i] = {}

            for partition_id in range(total_partitions):
                self.is_grad_computed[i][partition_id] = {}
                self.grad_partition_insertion_offset[i][partition_id] = {}
                self.grad_start_offset[i][partition_id] = {}
                self.total_grads_in_partition[i][partition_id] = 0
                self.initialize_gradient_partition(i, param_group, partition_id)
                self.is_partition_reduced[i][partition_id] = False
                self.first_param_index_in_partition[i][partition_id] = self.get_first_param_index(
                    i, param_group, partition_id)

    def independent_gradient_partition_epilogue(self):
        self.report_ipg_memory_usage("In ipg_epilogue before reduce_ipg_grads", 0)
        self.reduce_ipg_grads()
        self.report_ipg_memory_usage("In ipg_epilogue after reduce_ipg_grads", 0)

        for i in range(len(self.params_already_reduced)):
            self.params_already_reduced[i] = False

        if self.overlap_comm:
            if not get_accelerator().resolves_data_dependency():
                get_accelerator().synchronize()
            # It is safe to clear previously reduced grads of other partitions
            self._clear_previous_reduced_grads()

        if self.cpu_offload is False:
            for i, _ in enumerate(self.bit16_groups):
                if self._use_compact_grad_partition_buffer(i):
                    if self.is_gradient_accumulation_boundary() and self.averaged_gradients.get(i) is None:
                        self.averaged_gradients[i] = self._build_compact_grad_partition_buffer(i)
                    continue
                if i not in self.all_grad_tensors or self.all_grad_tensors[i] is None:
                    self.all_grad_tensors[i] = self.get_all_grad_tensors(self.params_in_partition[i],
                                                                         dtype=self.gradient_accumulation_dtype)
                else:
                    avg_new = self.get_all_grad_tensors(self.params_in_partition[i],
                                                        dtype=self.gradient_accumulation_dtype)
                    for accumulated_grad, new_avg_grad in zip(self.all_grad_tensors[i], avg_new):
                        accumulated_grad.add_(new_avg_grad)
                if self.is_gradient_accumulation_boundary():
                    self.averaged_gradients[i] = self.get_flat_partition(
                        self.params_in_partition[i],
                        self.first_offset[i],
                        self.partition_size[i],
                        dtype=self.gradient_accumulation_dtype,
                        device=get_accelerator().current_device_name(),
                        param_group_idx=i,
                        return_tensor_list=True)
                    # grad_accum is cumulative across reentrant checkpoint phases, so
                    # reread it rather than adding it twice. Otherwise keep the running
                    # sum until step(): more request boundaries may precede the update.
                    if self.use_grad_accum_attribute:
                        self.all_grad_tensors[i] = None
        elif self.is_gradient_accumulation_boundary():
            self._publish_unpublished_offload_grads()
            self._offload_compact_grad_partitions()

        self._release_ipg_buffers()

        # Clear param.grad so safe_get_full_grad() goes through the proper _hp_mapping
        # path (which does all_reduce for ZeRO-2). Keep grad_accum intact for reentrant
        # checkpointing where gradients need to accumulate across multiple phases.
        # grad_accum is cleared in clear_backward_seen_flag() at the start of next forward.
        self._clear_param_grad_only()
        self._epilogue_ran_this_backward = True

        see_memory_usage("End ipg_epilogue")

    def finalize_gradient_accumulation_boundary(self):
        # Unmanaged mode: grads accumulated each backward; finalize for step() (averaged_gradients or offload fp32 copy).
        # Mirror engine boundary for any managed-style readers during step(); finalize itself does not branch on it.
        self.set_gradient_accumulation_boundary(True)
        if self.cpu_offload:
            self._finalize_cpu_offload_gradient_accumulation()
            return
        for i, _ in enumerate(self.bit16_groups):
            if self._use_compact_grad_partition_buffer(i):
                if self.averaged_gradients.get(i) is None:
                    self.averaged_gradients[i] = self._build_compact_grad_partition_buffer(i)
                self.all_grad_tensors[i] = None
                continue
            self.averaged_gradients[i] = self.get_flat_partition(self.params_in_partition[i],
                                                                 self.first_offset[i],
                                                                 self.partition_size[i],
                                                                 dtype=self.gradient_accumulation_dtype,
                                                                 device=get_accelerator().current_device_name(),
                                                                 param_group_idx=i,
                                                                 return_tensor_list=True)
            self.all_grad_tensors[i] = None

    def _finalize_cpu_offload_gradient_accumulation(self):
        # Deferred boundary work for params reduced this window (matches managed offload; skips inactive params).
        for group_idx, group in enumerate(self.params_in_partition):
            for param in group:
                if not param.requires_grad:
                    continue
                if self.get_param_id(param) not in self._offload_accumulated_param_ids:
                    continue
                if self.get_param_id(param) in self._offload_partition_only_param_ids:
                    continue
                if self._use_compact_grad_partition_buffer(group_idx):
                    self.copy_grads_in_partition(param, group_idx)
                    continue
                self._publish_host_accumulated_grad(param)
        self._offload_unpublished_param_ids.clear()
        self._offload_compact_grad_partitions()

    def _publish_host_accumulated_grad(self, param):
        """Read this parameter's host sum back to the device, then into the FP32 partition.

        The device pass lets the shared norm and overflow helpers see the full accumulated gradient.
        """
        self._restore_cpu_offload_grad_to_gpu(param)
        self.set_norm_for_param_grad_in_gpu(param)
        self.update_offload_overflow_tracker_for_param_grad(param)
        self.async_inplace_copy_grad_to_fp32_buffer_from_gpu(param)

    def _publish_unpublished_offload_grads(self):
        """Bring every host sum a non-boundary backward left behind into the FP32 partition.

        A boundary backward publishes only the parameters it reduced. A parameter whose last
        contribution this window came from a non-boundary backward would otherwise reach step(),
        safe_get_full_grad() and the grad norm as zero.
        """
        for group_idx, group in enumerate(self.params_in_partition):
            if self._use_compact_grad_partition_buffer(group_idx):
                continue
            for param in group:
                if self.get_param_id(param) in self._offload_unpublished_param_ids:
                    self._publish_host_accumulated_grad(param)
        self._offload_unpublished_param_ids.clear()

    def _restore_cpu_offload_grad_to_gpu(self, param):
        # Last non-boundary epilogue cleared param.grad; reload accumulated CPU grads for boundary helpers.
        if self._offload_gradient_safety_enabled:
            self._wait_for_offload_copies()
        param_id = self.get_param_id(param)
        [_, source_offset, _, num_elements] = self.grad_position[param_id]
        dest_buffer = self.temp_grad_buffer_for_gpu_offload.view(-1).narrow(0, 0, param.numel())
        # The overflow scan reads the whole tensor, so scratch data outside this rank's fragment must be cleared.
        dest_buffer.zero_()
        dest_buffer.narrow(0, source_offset, num_elements).copy_(self._get_cpu_offload_accumulator_slice(param),
                                                                 non_blocking=True)
        # Clone so the shared temp buffer can be reused for the next parameter.
        restored = dest_buffer.view_as(param).clone()
        if self.use_grad_accum_attribute:
            param.grad_accum = restored
        else:
            param.grad = restored

    def clear_backward_seen_flag(self):
        """Clear the backward seen flag and do deferred cleanup.

        With reentrant gradient checkpointing, the epilogue may run multiple times
        per backward pass (once per phase). We defer clearing grad_accum until here
        (called at the start of the next forward) to ensure all phases have completed.

        Note: param.grad is cleared in the epilogue via _clear_param_grad_only() to
        ensure safe_get_full_grad() works correctly. Only grad_accum is deferred.
        """
        if self._epilogue_ran_this_backward:
            # Clear grad_accum for next step. param.grad is already cleared in epilogue.
            for group in self.bit16_groups:
                for p in group:
                    p.grad_accum = None

        super().clear_backward_seen_flag()

    # resets all partition to no reduced
    # sets remaining grads to the total number of grads in each partition
    # set is grad computed to false for all grads in partition
    def reset_partition_gradient_structures(self):
        for i, _ in enumerate(self.bit16_groups):
            total_partitions = dist.get_world_size(group=self.real_dp_process_group[i])
            for partition_id in range(total_partitions):
                self.is_partition_reduced[i][partition_id] = False
                self.remaining_grads_in_partition[i][partition_id] = self.total_grads_in_partition[i][partition_id]

                for param_id in self.is_grad_computed[i][partition_id]:
                    self.is_grad_computed[i][partition_id][param_id] = False

    def initialize_gradient_partition(self, i, param_group, partition_id):

        def set_key_value_list(dictionary, key, value):
            if key in dictionary:
                dictionary[key].append(value)
            else:
                dictionary[key] = [value]

        def increment_value(dictionary, key):
            if key in dictionary:
                dictionary[key] += 1
            else:
                dictionary[key] = 1

        partition_size = self.partition_size[i]

        start_index = partition_size * partition_id
        end_index = partition_size * (partition_id + 1)

        current_index = 0
        first_offset = 0

        for param, padding in zip(param_group, self.round_robin_bit16_padding[i]):

            param_size = param.numel()
            param_id = self.get_param_id(param)

            if start_index <= current_index < end_index:
                set_key_value_list(self.param_to_partition_ids[i], param_id, partition_id)
                increment_value(self.total_grads_in_partition[i], partition_id)

                self.is_grad_computed[i][partition_id][param_id] = False

                self.grad_partition_insertion_offset[i][partition_id][param_id] = current_index - start_index
                self.grad_start_offset[i][partition_id][param_id] = 0

            elif current_index < start_index < (current_index + param_size):
                assert (first_offset == 0
                        ), "This can happen either zero or only once as this must be the first tensor in the partition"
                first_offset = start_index - current_index

                set_key_value_list(self.param_to_partition_ids[i], param_id, partition_id)
                increment_value(self.total_grads_in_partition[i], partition_id)

                self.is_grad_computed[i][partition_id][param_id] = False

                self.grad_partition_insertion_offset[i][partition_id][param_id] = 0
                self.grad_start_offset[i][partition_id][param_id] = first_offset

            current_index = current_index + param_size + padding

    def overlapping_partition_gradients_reduce_epilogue(self):
        self.independent_gradient_partition_epilogue()

    def configure_autoep_folding_tp_gradient_reduction(self, folding_spec):
        if folding_spec is None or folding_spec.tp_size <= 1:
            self.autoep_folding_tp_group = None
            self.autoep_folding_spec = None
            return
        self.autoep_folding_tp_group = groups.get_tensor_model_parallel_group()
        self.autoep_folding_spec = folding_spec

    def _maybe_reduce_autoep_folding_tp_gradient(self, param, grad):
        if ((not self.partition_gradients and not self.overlap_comm) or self.autoep_folding_tp_group is None
                or grad is None):
            return
        if not getattr(param, "ds_grad_is_ready", True):
            return
        apply_folding_correction_to_grad_buffer(self.autoep_folding_spec,
                                                param,
                                                grad,
                                                tp_group=self.autoep_folding_tp_group,
                                                use_correction_marker=not self.partition_gradients)

    def _fill_param_grad_accum_attribute(self, param):
        if param.grad is not None:
            if param.grad_accum is None:
                param.grad_accum = param.grad.to(self.gradient_accumulation_dtype)
            else:
                param.grad_accum.add_(param.grad.to(self.gradient_accumulation_dtype).view(param.grad_accum.shape))
            param.grad = None

    def fill_grad_accum_attribute(self):
        for group in self.bit16_groups:
            for param in group:
                self._fill_param_grad_accum_attribute(param)

    def get_gradient_for_reduction(self, param):
        if self.use_grad_accum_attribute:
            return param.grad_accum if param.grad_accum is not None else None
        else:
            return param.grad

    def _gradient_reduction_buffer_dtype(self):
        return self.gradient_accumulation_dtype if self.use_grad_accum_attribute else self.dtype

    def get_param_gradient_attribute(self, param):
        return param.grad_accum if self.use_grad_accum_attribute else param.grad

    def _use_compact_grad_partition_buffer(self, group_idx):
        params_in_partition = self.params_in_partition[group_idx]
        if len(params_in_partition) > 0 and self._is_muon_group(params_in_partition):
            return False
        gradient_accumulation_dtype = getattr(self, "gradient_accumulation_dtype", None)
        if gradient_accumulation_dtype != torch.float32 or gradient_accumulation_dtype == self.dtype:
            return False
        return True

    @staticmethod
    def _host_grad_holds_accum_exactly(host_dtype, accum_dtype):
        # The host gradient may be restored into the device buffer only if no bits are lost:
        # same dtype, or an fp32 host holding bf16/fp16 values that were widened from it.
        if host_dtype == accum_dtype:
            return True
        return host_dtype == torch.float32 and accum_dtype in (torch.bfloat16, torch.float16)

    def _build_compact_grad_partition_buffer(self, group_idx):
        partition_size = int(self.partition_size[group_idx])
        flat_partition = torch.zeros(partition_size,
                                     dtype=self.gradient_accumulation_dtype,
                                     device=get_accelerator().current_device_name())
        partition_id = dist.get_rank(group=self.real_dp_process_group[group_idx])

        grad_buffers = []
        current_size = 0
        for tensor in self.params_in_partition[group_idx]:
            param_id = self.get_param_id(tensor)
            source_offset = int(self.grad_start_offset[group_idx][partition_id][param_id])
            dest_offset = int(self.grad_partition_insertion_offset[group_idx][partition_id][param_id])
            num_elements = int(min(tensor.numel() - source_offset, partition_size - dest_offset))

            if dest_offset > current_size:
                pad = flat_partition.narrow(0, current_size, dest_offset - current_size)
                pad._zero_padding = True
                grad_buffers.append(pad)
                current_size = dest_offset

            if num_elements > 0:
                grad_buffer = flat_partition.narrow(0, dest_offset, num_elements)
                if source_offset == 0 and num_elements == tensor.numel():
                    grad_buffer = grad_buffer.view(tensor.shape)
                grad_buffers.append(grad_buffer)
                current_size = dest_offset + num_elements

        if current_size < partition_size:
            pad = flat_partition.narrow(0, current_size, partition_size - current_size)
            pad._zero_padding = True
            grad_buffers.append(pad)

        return GradPartitionBufferGroup(grad_buffers, flat_partition)

    def _get_compact_grad_partition_buffer(self, group_idx):
        grad_group = self.averaged_gradients.get(group_idx)
        if grad_group is not None and getattr(grad_group, "flat_partition", None) is not None:
            return grad_group

        grad_group = self._build_compact_grad_partition_buffer(group_idx)
        if self.cpu_offload and group_idx in self._host_owned_compact_partitions:
            self._restore_compact_grad_partition(group_idx, grad_group)
        self.averaged_gradients[group_idx] = grad_group
        return grad_group

    def _offload_compact_grad_partitions(self):
        """Copy each compact partition's running sum to the host gradient at a boundary.

        Every parameter accumulated in this window is copied, including one that missed the
        boundary backward. Once the host holds the exact sum, the GPU partition is freed so it
        does not occupy GPU memory between requests; a later backward in the window restores it.
        """
        stream = get_accelerator().current_stream()
        if self.overlap_comm and self.reduction_stream is not None:
            stream.wait_stream(self.reduction_stream)
        for group_idx in range(len(self.bit16_groups)):
            grad_group = self.averaged_gradients.get(group_idx)
            if grad_group is None or not self._use_compact_grad_partition_buffer(group_idx):
                continue
            partition_id = dist.get_rank(group=self.real_dp_process_group[group_idx])
            host_grad = self.single_partition_of_fp32_groups[group_idx].grad.view(-1)
            for param in self.params_in_partition[group_idx]:
                param_id = self.get_param_id(param)
                if param_id not in self._offload_accumulated_param_ids:
                    continue
                [_, source_offset, dest_offset, num_elements] = self.grad_position[param_id]
                source = self._get_compact_grad_partition_slice(group_idx, partition_id, param_id, num_elements)
                self.norm_for_param_grads[param_id] = self._param_norm2(source.data, param, flat_offset=source_offset)
                # Check the value the optimizer will read: an fp32 sum can pass here and become inf in an
                # fp16 host gradient.
                host_value = source.to(host_grad.dtype)
                self.update_offload_overflow_tracker(host_value)
                host_grad.narrow(0, dest_offset, num_elements).copy_(host_value, non_blocking=True)
            self._record_offload_copy()

            # Free only when the host copy can restore the device sum bit for bit. Otherwise the
            # device buffer stays resident until step(), and ZenFlow orders its own copies.
            if not self._host_grad_holds_accum_exactly(host_grad.dtype, grad_group.flat_partition.dtype):
                continue
            if not self._offload_gradient_safety_enabled:
                continue
            if self.retain_gpu_grad_partition_until_step:
                continue
            self._record_gradient_stream(grad_group.flat_partition, stream)
            self.averaged_gradients[group_idx] = None
            self._host_owned_compact_partitions.add(group_idx)

    def _restore_compact_grad_partition(self, group_idx, grad_group):
        self._host_owned_compact_partitions.discard(group_idx)
        # The restore may run on another stream than the boundary copy that filled the host gradient.
        self._wait_for_offload_copies()
        partition_id = dist.get_rank(group=self.real_dp_process_group[group_idx])
        host_grad = self.single_partition_of_fp32_groups[group_idx].grad.view(-1)
        for param in self.params_in_partition[group_idx]:
            param_id = self.get_param_id(param)
            if param_id not in self._offload_accumulated_param_ids:
                continue
            [_, _, dest_offset, num_elements] = self.grad_position[param_id]
            insertion_offset = int(self.grad_partition_insertion_offset[group_idx][partition_id][param_id])
            destination = grad_group.flat_partition.narrow(0, insertion_offset, num_elements)
            destination.copy_(host_grad.narrow(0, dest_offset, num_elements), non_blocking=True)

    def _get_compact_grad_partition_slice(self, group_idx, partition_id, param_id, num_elements):
        if not self._use_compact_grad_partition_buffer(group_idx):
            return None
        local_partition_id = dist.get_rank(group=self.real_dp_process_group[group_idx])
        if partition_id != local_partition_id:
            return None

        dest_offset = int(self.grad_partition_insertion_offset[group_idx][partition_id][param_id])
        grad_group = self._get_compact_grad_partition_buffer(group_idx)
        return grad_group.flat_partition.narrow(0, dest_offset, int(num_elements))

    @staticmethod
    def _add_to_grad_partition_buffer(output, source):
        if output is not None:
            output.add_(source.to(output.dtype))

    def _add_full_reduction_to_compact_grad_partition(self, reduced_tensor, communication_data_type):
        bucket = self.ipg_buckets[communication_data_type]
        bucket_offset = 0
        for group_idx, param_idx_in_group, param_id in bucket.params:
            param = self.bit16_groups[group_idx][param_idx_in_group]
            if self._use_compact_grad_partition_buffer(group_idx):
                partition_id = dist.get_rank(group=self.real_dp_process_group[group_idx])
                if param_id in self.grad_start_offset[group_idx][partition_id]:
                    source_offset = int(self.grad_start_offset[group_idx][partition_id][param_id])
                    dest_offset = int(self.grad_partition_insertion_offset[group_idx][partition_id][param_id])
                    num_elements = int(min(param.numel() - source_offset,
                                           self.partition_size[group_idx] - dest_offset))
                    if num_elements > 0:
                        source = reduced_tensor.narrow(0, bucket_offset + source_offset, num_elements)
                        output = self._get_compact_grad_partition_slice(group_idx, partition_id, param_id,
                                                                        num_elements)
                        self._add_to_grad_partition_buffer(output, source)
            bucket_offset += param.numel()

    # Clear the tensor the reduction gradient attribute is pointing to
    def clear_grad_attribute(self, param):
        if self.use_grad_accum_attribute:
            param.grad_accum = None
        else:
            param.grad = None

    def create_gradient_handling_hooks(self):
        all_params_requiring_grad = []

        for i, param_group in enumerate(self.bit16_groups):
            for param in param_group:
                if param.requires_grad:
                    all_params_requiring_grad.append(param)

        for i, param_group in enumerate(self.bit16_groups):
            for param in param_group:
                if param.requires_grad:

                    def wrapper(param, i):

                        def grad_handling_hook(*notneeded):
                            # Evaluate refresh condition before reenter_backward_if_needed()
                            refresh_expected = self.should_refresh_expected_hook_count()
                            self.reenter_backward_if_needed()
                            self.process_gradients(param, i)
                            if refresh_expected:
                                current_expected = count_used_parameters_in_backward(all_params_requiring_grad)
                            else:
                                current_expected = self._max_expected_hooks_seen
                            self.update_hook_state_and_maybe_run_epilogue(current_expected)

                        self._grad_acc_hooks.append(register_grad_hook(param, grad_handling_hook))

                    wrapper(param, i)

        self._remaining_grad_acc_hooks = 0

    def get_param_id(self, param):
        unique_id = id(param)
        return self.param_id[unique_id]

    # create a flat tensor aligned at the alignment boundary
    def flatten_dense_tensors_aligned(self, tensor_list, alignment, use_cpu_data=False, param_padding=None):
        tensor_list = [param.cpu_data for param in tensor_list] if use_cpu_data else tensor_list
        if param_padding is not None:
            padded_tensor_list = []
            for tensor, padding in zip(tensor_list, param_padding):
                padded_tensor_list.append(tensor)
                if padding:
                    padded_tensor_list.append(torch.zeros(padding, dtype=tensor.dtype, device=tensor.device))
            tensor_list = padded_tensor_list
        return self.flatten(align_dense_tensors(tensor_list, alignment))

    ############### Independent Partition Gradient ########################
    def _record_gradient_stream(self, tensor, stream):
        accelerator = get_accelerator()
        if self._gradient_stream_safety_enabled() and not accelerator.resolves_data_dependency():
            tensor.record_stream(stream)

    def _gradient_stream_safety_enabled(self):
        # Hooks may produce gradients and fill the bucket on several streams. overlap_comm without offload
        # orders the bucket reads with copy_streams instead, and ZenFlow orders its own reduction.
        return self._offload_gradient_safety_enabled or not (self.overlap_comm or self.zenflow)

    def _record_bucket_producer(self, bucket):
        if self._gradient_stream_safety_enabled() and not get_accelerator().resolves_data_dependency():
            stream = get_accelerator().current_stream()
            event = get_accelerator().Event()
            event.record(stream)
            bucket.ready_events[stream] = event

    def reduce_independent_p_g_buckets_and_remove_grads(self, param, i):

        if param.numel() == 0:
            return

        grad_reduc = self.get_gradient_for_reduction(param)
        if grad_reduc is None:
            # The hook also fires when the backward delivered no gradient for a parameter in the graph, as when
            # AutoEP stages an expert weight gradient for a later backward. There is nothing to reduce yet.
            return
        comm_dtype = self.get_param_comm_dtype(param)
        bucket = self.ipg_buckets[comm_dtype]
        if bucket.elements + param.numel() > self.reduce_bucket_size:
            self.report_ipg_memory_usage("In ipg_remove_grads before reduce_ipg_grads", param.numel())
            self.reduce_ipg_grads(comm_dtype=comm_dtype)
            if self.contiguous_gradients and self.overlap_comm:
                # Swap index between 0 and 1
                bucket.index = 1 - bucket.index
            self.report_ipg_memory_usage("In ipg_remove_grads after reduce_ipg_grads", param.numel())

        # deal with a use-case of transient grads that will be generated in a loop for the same computation involving some model params - e.g. when performing a tiled memory calculation that shards the normal single sub-module call into a loop over a shards.
        if not getattr(param, "ds_grad_is_ready", True):
            return

        self._maybe_reduce_autoep_folding_tp_gradient(param, grad_reduc)
        param_id = self.get_param_id(param)
        assert self.params_already_reduced[param_id] == False, \
            f"The parameter {debug_param2name(param)} has already been reduced. \
            Gradient computed twice for this partition. \
            Multiple gradient reductions are currently not supported"

        if self.contiguous_gradients:
            self._record_gradient_stream(grad_reduc, get_accelerator().current_stream())
            if param.numel() > self.reduce_bucket_size:
                if self._offload_gradient_safety_enabled:
                    # Unlike contiguous(), clone guarantees independent storage.
                    grad_reduc.data = grad_reduc.detach().clone(memory_format=torch.contiguous_format)
                # Oversized gradients bypass the contiguous buffer. Producer tracking
                # below covers them too.
                self.extra_large_param_to_reduce[comm_dtype] = param
            else:
                # keeping the gradients contiguous to prevent memory fragmentation, and avoid flattening
                if self._gradient_stream_safety_enabled() and bucket.index in bucket.reuse_events:
                    # Every producer must wait, not only the first writer to this buffer.
                    get_accelerator().current_stream().wait_event(bucket.reuse_events[bucket.index])
                new_grad_tensor = bucket.buffer[bucket.index].narrow(0, bucket.elements, param.numel())
                new_grad_tensor.copy_(
                    grad_reduc.view(-1) if not self.zenflow else grad_reduc.permute(
                        *reversed(range(grad_reduc.ndim))).contiguous().view(-1))
                grad_reduc.data = new_grad_tensor.data.view_as(grad_reduc) if (
                    not self.zenflow or grad_reduc.dim() == 1) else new_grad_tensor.data.view_as(
                        grad_reduc.transpose(0, 1))
            # Record the stream that produced this gradient so average_tensor can wait on
            # every producer of the bucket, not just the current stream (#8061).
            if self.overlap_comm and not get_accelerator().resolves_data_dependency():
                bucket.copy_streams.add(get_accelerator().current_stream())

        self._record_bucket_producer(bucket)
        bucket.elements += param.numel()

        assert grad_reduc is not None, f"rank {dist.get_rank()} - Invalid to reduce Param {param_id} with None gradient"

        bucket.grads.append(grad_reduc)
        bucket.params.append((i, param.param_idx_in_group, param_id))

        #make sure the average tensor function knows how to average the gradients
        if is_moe_param(param):
            bucket.has_moe_params = True

        self.report_ipg_memory_usage("End ipg_remove_grads", 0)

    def print_rank_0(self, message):
        if dist.get_rank() == 0:
            logger.info(message)

    def gradient_reduction_w_predivide(self, tensor, communication_data_type: torch.dtype):
        if tensor.size().numel() == 0:
            return tensor

        dp_world_size = dist.get_world_size(group=self.dp_process_group)

        tensor_to_allreduce = tensor

        if communication_data_type != tensor.dtype:
            tensor_to_allreduce = tensor.to(communication_data_type)

        if not self.gradient_average:
            dist.all_reduce(tensor_to_allreduce, group=self.dp_process_group)
        elif self.postscale_gradients:
            if self.gradient_predivide_factor != 1.0:
                tensor_to_allreduce.mul_(1. / self.gradient_predivide_factor)

            dist.all_reduce(tensor_to_allreduce, group=self.dp_process_group)

            averaging_size = dp_world_size / float(self.sequence_parallel_size)
            if self.gradient_predivide_factor != averaging_size:
                tensor_to_allreduce.mul_(self.gradient_predivide_factor / averaging_size)
        else:
            tensor_to_allreduce.div_(dp_world_size / float(self.sequence_parallel_size))
            dist.all_reduce(tensor_to_allreduce, group=self.dp_process_group)

        if communication_data_type != tensor.dtype and tensor is not tensor_to_allreduce:
            tensor.copy_(tensor_to_allreduce)

        return tensor_to_allreduce

    def allreduce_and_copy_with_multiple_ranks(self,
                                               small_bucket,
                                               communication_data_type: torch.dtype,
                                               log=None,
                                               divide=True,
                                               process_group=None,
                                               bucket_ranks=None,
                                               output_bucket=None):
        process_group = self.dp_process_group if process_group is None else process_group
        allreduced = self.allreduce_bucket(small_bucket,
                                           communication_data_type,
                                           log=log,
                                           divide=divide,
                                           process_group=process_group)
        if self.overlap_comm and not get_accelerator().resolves_data_dependency():
            allreduced.record_stream(self.reduction_stream)
        synced_tensors = self.unflatten(allreduced, small_bucket)
        if output_bucket is None:
            output_bucket = [None] * len(small_bucket)
        local_rank = dist.get_rank(group=process_group)
        for buf, synced, bucket_rank, output in zip(small_bucket, synced_tensors, bucket_ranks, output_bucket):
            copy_to_local_rank = local_rank in bucket_rank if isinstance(bucket_rank,
                                                                         frozenset) else local_rank == bucket_rank
            if copy_to_local_rank:
                self._add_to_grad_partition_buffer(output, synced)
                buf.copy_(synced)
                if self.overlap_comm and not get_accelerator().resolves_data_dependency():
                    buf.record_stream(self.reduction_stream)

    def allreduce_and_scatter(self,
                              bucket,
                              communication_data_type: torch.dtype,
                              numel_per_bucket=500000000,
                              log=None,
                              divide=True,
                              process_group=None):
        small_bucket = []
        small_bucket_ranks = []
        small_bucket_outputs = []
        numel = 0
        allreduce_sizes = []

        for i, bucket_elem in enumerate(bucket):
            if len(bucket_elem) == 2:
                rank, tensor = bucket_elem
                output = None
            else:
                rank, tensor, output = bucket_elem
            small_bucket.append(tensor)
            small_bucket_ranks.append(rank)
            small_bucket_outputs.append(output)
            numel = numel + tensor.numel()
            if numel > numel_per_bucket:
                self.allreduce_and_copy_with_multiple_ranks(small_bucket,
                                                            communication_data_type,
                                                            log=None,
                                                            divide=divide,
                                                            process_group=process_group,
                                                            bucket_ranks=small_bucket_ranks,
                                                            output_bucket=small_bucket_outputs)
                small_bucket = []
                small_bucket_ranks = []
                small_bucket_outputs = []
                numel = 0

        if len(small_bucket) > 0:
            self.allreduce_and_copy_with_multiple_ranks(small_bucket,
                                                        communication_data_type,
                                                        log=None,
                                                        divide=divide,
                                                        process_group=process_group,
                                                        bucket_ranks=small_bucket_ranks,
                                                        output_bucket=small_bucket_outputs)

    def average_tensor(self, tensor: torch.Tensor, communication_data_type: torch.dtype):
        # Imported here because importing Muon compiles its kernels, which slows down import deepspeed.
        from deepspeed.runtime.zero.muon.muon_optimizer import MuonWithAuxAdam
        if self._gradient_stream_safety_enabled():
            stream = self.reduction_stream if self.overlap_comm else get_accelerator().current_stream()
            for event in self.ipg_buckets[communication_data_type].ready_events.values():
                stream.wait_event(event)
            if self.overlap_comm and not get_accelerator().resolves_data_dependency():
                # Keep the existing overlap barrier; events only add ordering on top of it.
                get_accelerator().current_stream().wait_stream(stream)
        elif self.overlap_comm:
            stream = self.reduction_stream
            if not get_accelerator().resolves_data_dependency():
                # The contiguous IPG bucket may have been filled by copies issued on
                # several streams (e.g. under torch.compile, gradient hooks run on
                # different autograd streams). Waiting only on the current stream lets
                # the reduction read the bucket before the other producers finish
                # (#8061), so wait on every stream that produced a copy into it.
                bucket = self.ipg_buckets[communication_data_type]
                producer_streams = bucket.copy_streams or {get_accelerator().current_stream()}
                for producer_stream in producer_streams:
                    stream.wait_stream(producer_stream)
                get_accelerator().current_stream().wait_stream(stream)
        else:
            stream = get_accelerator().current_stream()

        with get_accelerator().stream(stream):
            self._record_gradient_stream(tensor, stream)
            if not self.reduce_scatter:
                reduced_tensor = self.gradient_reduction_w_predivide(tensor, communication_data_type)
                self._add_full_reduction_to_compact_grad_partition(reduced_tensor, communication_data_type)
                return

            # Accumulate destination ranks and bucket offsets for each gradient slice.
            # Note: potential future optimization, record access pattern of parameters
            # in backward pass and partition gradients w.r.t. access pattern so that our
            # bucket is guaranteed to be contiguous w.r.t. ranks
            rank_and_offsets = []
            real_dp_process_group = []
            curr_size = 0
            prev_id, prev_process_group, prev_copy_ranks = -1, None, None

            process_group = self.dp_process_group
            bucket = self.ipg_buckets[communication_data_type]
            for i, param_idx_in_group, param_id in bucket.params:
                param = self.bit16_groups[i][param_idx_in_group]

                process_group = self.dp_process_group

                if bucket.has_moe_params:
                    process_group = self.expert_dp_process_group[param.group_name] if is_moe_param(
                        param) else self.dp_process_group

                partition_ids = self.param_to_partition_ids[i][param_id]
                assert all([p_id < dist.get_world_size(group=process_group) for p_id in partition_ids
                            ]), f"world size {dist.get_world_size(group=process_group)} and p_ids: {partition_ids}"
                muon_copy_ranks = (frozenset(partition_ids) if isinstance(self.optimizer, MuonWithAuxAdam)
                                   and getattr(param, "use_muon", False) and len(partition_ids) > 1 else None)
                partition_size = self.partition_size[i]
                # Get all partition ids + their offsets
                partition_ids_w_offsets = []
                for partition_id in partition_ids:
                    offset = self.grad_start_offset[i][partition_id][param_id]
                    partition_ids_w_offsets.append((partition_id, offset))
                partition_ids_w_offsets.sort(key=lambda t: t[1])

                # Calculate rank and offsets for grad slices
                for idx in range(len(partition_ids_w_offsets)):
                    partition_id, offset = partition_ids_w_offsets[idx]

                    # Calculate numel for grad slice depending on partition location
                    if idx == len(partition_ids_w_offsets) - 1:
                        # Last partition_id uses its own offset
                        numel = param.numel() - offset
                    else:
                        # Set numel to next partition's offset
                        numel = partition_ids_w_offsets[idx + 1][1] - offset

                    copy_ranks = muon_copy_ranks or frozenset((partition_id, ))
                    grad_partition_output = self._get_compact_grad_partition_slice(i, partition_id, param_id, numel)

                    # Merge bucket ranges if they share the same reduction and consumers.
                    if (grad_partition_output is None and partition_id == prev_id
                            and process_group == prev_process_group and copy_ranks == prev_copy_ranks):
                        prev_pid, prev_size, prev_numel, _, _ = rank_and_offsets[-1]
                        rank_and_offsets[-1] = (prev_pid, prev_size, prev_numel + numel, copy_ranks, None)
                    else:
                        rank_and_offsets.append((partition_id, curr_size, numel, copy_ranks, grad_partition_output))
                        real_dp_process_group.append(process_group)
                    curr_size += numel
                    prev_id, prev_process_group, prev_copy_ranks = partition_id, process_group, copy_ranks

            if self.gradient_average:
                tensor.div_(dist.get_world_size(group=self.dp_process_group) / float(self.sequence_parallel_size))

            buckets = {}
            for i, (dst, bucket_offset, numel, copy_ranks, grad_partition_output) in enumerate(rank_and_offsets):
                grad_slice = tensor.narrow(0, int(bucket_offset), int(numel))
                process_group = real_dp_process_group[i]
                # Split Muon matrices require all-reduce even when multi-rank bucket all-reduce is disabled.
                if self.use_multi_rank_bucket_allreduce or len(copy_ranks) > 1:
                    bucket_key = ("allreduce", process_group)
                else:
                    bucket_key = ("reduce", dst, process_group)
                if bucket_key not in buckets:
                    buckets[bucket_key] = []
                if bucket_key[0] == "allreduce":
                    buckets[bucket_key].append((copy_ranks, grad_slice, grad_partition_output))
                else:
                    buckets[bucket_key].append((grad_slice, grad_partition_output))

            for bucket_key in buckets:
                if bucket_key[0] == "allreduce":
                    self.allreduce_and_scatter(buckets[bucket_key],
                                               communication_data_type,
                                               numel_per_bucket=self.reduce_bucket_size,
                                               divide=False,
                                               process_group=bucket_key[1])
                else:
                    _, dst, process_group = bucket_key
                    grad_slices = [item[0] for item in buckets[bucket_key]]
                    grad_partition_outputs = [item[1] for item in buckets[bucket_key]]
                    self.allreduce_no_retain(grad_slices,
                                             communication_data_type,
                                             numel_per_bucket=self.reduce_bucket_size,
                                             rank=dst,
                                             divide=False,
                                             process_group=process_group,
                                             output_bucket=grad_partition_outputs)

    ##############################################################################
    ############################# CPU Offload Methods#############################
    ##############################################################################
    def _record_offload_copy(self):
        if self._offload_gradient_safety_enabled and not get_accelerator().resolves_data_dependency():
            stream = get_accelerator().current_stream()
            event = get_accelerator().Event()
            event.record(stream)
            self._pending_offload_events[stream] = event

    def _wait_for_offload_copies(self):
        for event in self._pending_offload_events.values():
            event.synchronize()
        self._pending_offload_events.clear()

    def _wait_for_offload_copies_on_stream(self):
        if self._offload_gradient_safety_enabled:
            stream = get_accelerator().current_stream()
            # Both the overflow flag and host gradient buffers are shared across backward streams.
            for producer, event in self._pending_offload_events.items():
                if producer != stream:
                    stream.wait_event(event)

    def get_grad_position(self, group_id, tensor_list, first_offset, partition_size):
        if not any(self.round_robin_bit16_padding[group_id]):
            current_offset = 0

            for i, tensor in enumerate(tensor_list):
                param_id = self.get_param_id(tensor)
                param_start_offset = 0

                num_elements = tensor.numel()

                if i == 0 and first_offset > 0:
                    tensor_offset = first_offset
                    num_elements = num_elements - tensor_offset
                    param_start_offset = first_offset

                if num_elements > (partition_size - current_offset):
                    num_elements = partition_size - current_offset

                self.grad_position[param_id] = [
                    int(group_id), int(param_start_offset),
                    int(current_offset),
                    int(num_elements)
                ]
                current_offset += num_elements
            return

        partition_id = dist.get_rank(group=self.real_dp_process_group[group_id])
        partition_start = partition_id * partition_size
        partition_end = partition_start + partition_size
        offset_by_param = {
            id(param): offset
            for param, offset in zip(self.round_robin_bit16_groups[group_id], self.round_robin_bit16_offsets[group_id])
        }

        for tensor in tensor_list:
            param_id = self.get_param_id(tensor)
            param_start = offset_by_param[id(tensor)]
            param_end = param_start + tensor.numel()
            overlap_start = max(param_start, partition_start)
            overlap_end = min(param_end, partition_end)
            assert overlap_start < overlap_end

            param_start_offset = overlap_start - param_start
            dest_offset = overlap_start - partition_start
            num_elements = overlap_end - overlap_start

            self.grad_position[param_id] = [
                int(group_id), int(param_start_offset),
                int(dest_offset), int(num_elements)
            ]

    def update_offload_overflow_tracker(self, grad):
        if grad is not None:
            self._wait_for_offload_copies_on_stream()
            self.local_overflow.logical_or_(self._has_inf_or_nan(grad.data))

    def update_offload_overflow_tracker_for_param_grad(self, param):
        grad_accum = self.get_param_gradient_attribute(param)
        self.update_offload_overflow_tracker(grad_accum)

    def _get_offload_gradient_dict(self):
        for param_group_index, _ in enumerate(self.optimizer.param_groups):
            self.offload_gradient_dict[param_group_index] = []
            for lp_param in self.params_in_partition[param_group_index]:
                param_id = self.get_param_id(lp_param)
                [_, _, dest_offset, num_elements] = self.grad_position[param_id]
                dest_tensor = self.single_partition_of_fp32_groups[param_group_index].grad.view(-1).narrow(
                    0, dest_offset, num_elements)
                self.offload_gradient_dict[param_group_index].append(dest_tensor)

    def async_accumulate_grad_in_cpu_via_gpu(self, param):
        param_id = self.get_param_id(param)

        if self._offload_gradient_safety_enabled:
            # A pageable CPU source may be staged before a GPU wait executes.
            self._wait_for_offload_copies()

        [i, source_offset, dest_offset, num_elements] = self.grad_position[param_id]

        grad_accum = self.get_param_gradient_attribute(param).data.view(-1).narrow(0, source_offset, num_elements)
        accumulated = self._get_cpu_offload_accumulator_slice(param)

        # Other parameters may have run backwards before this parameter's first use.
        # Only its participation in this window makes the persistent host slice current.
        if param_id in self._offload_accumulated_param_ids:
            # copy to a preexisting buffer to avoid memory allocation penalty
            dest_buffer = self.temp_grad_buffer_for_gpu_offload.view(-1).narrow(0, 0, num_elements)
            if param_id in self._offload_partition_only_param_ids:
                # The running sum so far lives only in the optimizer partition.
                previous = self.single_partition_of_fp32_groups[i].grad.view(-1).narrow(0, dest_offset, num_elements)
            else:
                previous = accumulated
            dest_buffer.copy_(previous, non_blocking=True)
            grad_accum.add_(dest_buffer)
        accumulated.copy_(grad_accum, non_blocking=True)
        self._offload_partition_only_param_ids.discard(param_id)
        self._record_offload_copy()

    def _get_cpu_offload_accumulator_slice(self, param):
        """Return the host slice that holds this rank's running sum for ``param``."""
        [group_idx, _, dest_offset, num_elements] = self.grad_position[self.get_param_id(param)]
        if self.low_precision_master_weights_and_grads:
            # Low-precision masters accumulate in the optimizer's partition gradient.
            buffer = self.single_partition_of_fp32_groups[group_idx].grad
        else:
            buffer = self.accumulated_grads_in_cpu[group_idx]
            if buffer is None:
                buffer = torch.zeros(int(self.partition_size[group_idx]),
                                     dtype=self.bit16_groups_flat[group_idx].dtype,
                                     device=self.device)
                if self.cpu_offload_pin_memory:
                    buffer = get_accelerator().pin_memory(buffer)
                self.accumulated_grads_in_cpu[group_idx] = buffer
        return buffer.view(-1).narrow(0, dest_offset, num_elements)

    def set_norm_for_param_grad_in_gpu(self, param):
        param_id = self.get_param_id(param)
        grad_accum = self.get_param_gradient_attribute(param)
        if grad_accum is None:
            accumulated_grad = param.grad
        else:
            accumulated_grad = grad_accum

        [i, source_offset, dest_offset, num_elements] = self.grad_position[param_id]

        start = source_offset
        accumulated_grad = accumulated_grad.view(-1).narrow(0, start, num_elements)

        self.norm_for_param_grads[param_id] = self._param_norm2(accumulated_grad.data,
                                                                param,
                                                                flat_offset=source_offset)

    def async_inplace_copy_grad_to_fp32_buffer_from_gpu(self, param):
        param_id = self.get_param_id(param)

        [i, source_offset, dest_offset, num_elements] = self.grad_position[param_id]

        dest_tensor = self.single_partition_of_fp32_groups[i].grad.view(-1).narrow(0, dest_offset, num_elements)

        grad_accum = self.get_param_gradient_attribute(param)
        assert grad_accum is not None

        src_tensor = grad_accum.view(-1).narrow(0, source_offset, num_elements)
        if src_tensor.dtype != self.master_weights_and_grads_dtype:
            src_tensor = src_tensor.to(self.master_weights_and_grads_dtype)

        dest_tensor.copy_(src_tensor, non_blocking=True)
        self._record_gradient_stream(grad_accum, get_accelerator().current_stream())
        self._record_offload_copy()
        self.clear_grad_attribute(param)  #offload only

    def complete_grad_norm_calculation_for_cpu_offload(self, params):
        total_norm = 0.0
        norm_type = 2.0
        for p in params:
            # Pipeline parallelism may replicate parameters. Avoid multi-counting.
            if hasattr(p, PIPE_REPLICATED) and p.ds_pipe_replicated:
                continue

            if is_model_parallel_parameter(p) or (self.model_parallel_rank == 0):
                param_id = self.get_param_id(p)
                # as some model have trainable parameters but skipped in training,
                # their backward hooks in self.create_gradient_handling_hooks() will not run,
                # so they have no norm_for_param_grads
                if param_id in self.norm_for_param_grads:
                    param_norm = self.norm_for_param_grads[param_id]
                    total_norm += param_norm.item()**2
                else:
                    # As unused parameters in modules may not be expected sometimes,
                    # add an explicit error msg when it occurred and an option to
                    # avoid the error
                    assert self.ignore_unused_parameters, """
                        This assert indicates that your module has parameters that
                        were not used in producing loss.
                        You can avoid this assert by
                        (1) enable ignore_unused_parameters option in zero_optimization config;
                        (2) making sure all trainable parameters and `forward` function
                            outputs participate in calculating loss.
                    """

        # Sum across all model parallel GPUs.
        total_dev_norm = get_accelerator().FloatTensor([float(total_norm)])
        dist.all_reduce(total_dev_norm, op=dist.ReduceOp.SUM, group=self.dp_process_group)

        self._model_parallel_all_reduce(tensor=total_dev_norm, op=dist.ReduceOp.SUM)

        total_norm = total_dev_norm[0].item()**(1. / norm_type)

        if total_norm == float('inf') or total_norm == -float('inf') or total_norm != total_norm:
            total_norm = -1.0

        return torch.tensor(total_norm, device=self.device, dtype=torch.float)

    def _muon_all_gather_partitions(self, params, group_idx, flat_buffers, process_group, device):
        """Gather only the partition slices needed by Muon parameters."""
        world_size = dist.get_world_size(group=process_group)
        rank = dist.get_rank(group=process_group)
        partition_size = int(self.partition_size[group_idx])
        slices = [[] for _ in range(world_size)]
        rank_numels = [0] * world_size
        for param_index, param in enumerate(params):
            param_id = self.get_param_id(param)
            for partition_id in self.param_to_partition_ids[group_idx][param_id]:
                source_offset = int(self.grad_partition_insertion_offset[group_idx][partition_id][param_id])
                param_offset = int(self.grad_start_offset[group_idx][partition_id][param_id])
                numel = min(param.numel() - param_offset, partition_size - source_offset)
                slices[partition_id].append(
                    (param_index, source_offset, param_offset, rank_numels[partition_id], numel))
                rank_numels[partition_id] += numel

        outputs = [[torch.empty(param.shape, dtype=flat_buffers[0].dtype, device=device) for param in params]
                   for _ in flat_buffers]

        if world_size == 1:
            for buffer, full_params in zip(flat_buffers, outputs):
                for param_index, source_offset, param_offset, _, numel in slices[rank]:
                    full_params[param_index].view(-1).narrow(0, param_offset,
                                                             numel).copy_(buffer.narrow(0, source_offset, numel))
            return outputs[0] if len(outputs) == 1 else outputs

        # Pack only owned slices, and chunk even a single large matrix so skewed
        # ownership cannot multiply scratch memory by the process-group size.
        num_buffers = len(flat_buffers)
        bytes_per_element = flat_buffers[0].element_size()
        max_rank_numel = max(rank_numels)
        chunk_numel = min(
            max_rank_numel,
            max(1, self._muon_allgather_max_buffer_bytes // ((world_size + 1) * num_buffers * bytes_per_element)))
        local_numel = chunk_numel * num_buffers
        gathered_numel = local_numel * world_size
        cache_key = (group_idx, world_size, chunk_numel, num_buffers, flat_buffers[0].dtype, device)
        cache = self._muon_allgather_buffers.pop(cache_key, None)
        cache_bytes = (local_numel + gathered_numel) * bytes_per_element
        if cache is None:
            while (self._muon_allgather_buffers
                   and self._muon_allgather_buffer_bytes + cache_bytes > self._muon_allgather_max_cached_bytes):
                _, evicted = self._muon_allgather_buffers.popitem(last=False)
                self._muon_allgather_buffer_bytes -= evicted[2]
                del evicted
            local_buffer = torch.empty(local_numel, dtype=flat_buffers[0].dtype, device=device)
            gathered_buffer = torch.empty(gathered_numel, dtype=flat_buffers[0].dtype, device=device)
            if cache_bytes <= self._muon_allgather_max_cached_bytes:
                self._muon_allgather_buffers[cache_key] = (local_buffer, gathered_buffer, cache_bytes)
                self._muon_allgather_buffer_bytes += cache_bytes
        else:
            local_buffer, gathered_buffer, _ = cache
            self._muon_allgather_buffers[cache_key] = cache

        for chunk_start in range(0, max_rank_numel, chunk_numel):
            chunk_end = chunk_start + chunk_numel
            local_buffer.zero_()
            for _, source_offset, _, packed_offset, numel in slices[rank]:
                start = max(chunk_start, packed_offset)
                end = min(chunk_end, packed_offset + numel)
                if start >= end:
                    continue
                for index, buffer in enumerate(flat_buffers):
                    destination = local_buffer.narrow(0, index * chunk_numel + start - chunk_start, end - start)
                    destination.copy_(buffer.narrow(0, source_offset + start - packed_offset, end - start),
                                      non_blocking=True)

            dist.all_gather_into_tensor(gathered_buffer, local_buffer, group=process_group)
            for partition_id, partition_slices in enumerate(slices):
                for param_index, _, param_offset, packed_offset, numel in partition_slices:
                    start = max(chunk_start, packed_offset)
                    end = min(chunk_end, packed_offset + numel)
                    if start >= end:
                        continue
                    for index, full_params in enumerate(outputs):
                        source_offset = partition_id * local_numel + index * chunk_numel + start - chunk_start
                        destination = full_params[param_index].view(-1).narrow(0, param_offset + start - packed_offset,
                                                                               end - start)
                        destination.copy_(gathered_buffer.narrow(0, source_offset, end - start))
        return outputs[0] if len(outputs) == 1 else outputs

    def _muon_param_batches(self, params, element_size):
        # Full gradients and momentums must coexist for Newton-Schulz. A matrix
        # larger than the budget is processed alone, without splitting its update.
        max_numel = max(1, self._muon_allgather_max_buffer_bytes // (2 * element_size))
        batch = []
        batch_numel = 0
        for param in params:
            if batch and batch_numel + param.numel() > max_numel:
                yield batch
                batch = []
                batch_numel = 0
            batch.append(param)
            batch_numel += param.numel()
        if batch:
            yield batch

    def _clear_muon_allgather_buffers(self):
        self._muon_allgather_buffers.clear()
        self._muon_allgather_buffer_bytes = 0

    @torch.no_grad()
    def _apply_muon_updates_cpu_offload(self):
        """Orthogonalize full Muon gradients before clipping CPU-offloaded updates."""
        from deepspeed.runtime.zero.muon.muon_optimizer import MuonWithAuxAdam
        if not isinstance(self.optimizer, MuonWithAuxAdam):
            return
        from deepspeed.runtime.zero.muon.original_muon import muon_update

        accelerator_device = get_accelerator().current_device_name()
        for group_idx, group in enumerate(self.round_robin_bit16_groups):
            muon_params = [param for param in group if getattr(param, "use_muon", False)]
            if not muon_params:
                continue

            process_group = self.real_dp_process_group[group_idx]
            rank = dist.get_rank(group=process_group)
            partition_size = int(self.partition_size[group_idx])
            local_grad = self.single_partition_of_fp32_groups[group_idx].grad

            flat_param = self.single_partition_of_fp32_groups[group_idx]
            state = self.optimizer.state.setdefault(flat_param, {})
            momentum = state.get("momentum_buffer")
            momentum_was_created = momentum is None or momentum.numel() != local_grad.numel()
            if momentum_was_created:
                # A newly allocated state is zero on every rank, so it needs no all-gather.
                momentum = torch.zeros_like(flat_param)
                state["momentum_buffer"] = momentum
            loss_scale = float(self.loss_scale)
            optimizer_group = self.optimizer.param_groups[group_idx]
            for batch in self._muon_param_batches(muon_params, local_grad.element_size()):
                if momentum_was_created:
                    full_grad = self._muon_all_gather_partitions(batch, group_idx, [local_grad], process_group,
                                                                 accelerator_device)
                    full_momentum = [torch.zeros_like(grad) for grad in full_grad]
                else:
                    full_grad, full_momentum = self._muon_all_gather_partitions(batch, group_idx,
                                                                                [local_grad, momentum], process_group,
                                                                                accelerator_device)

                # Newton-Schulz normalizes spectral norm and loses gradient scale.
                if loss_scale != 1.0:
                    for grad in full_grad:
                        grad.div_(loss_scale)

                for param, grad, param_momentum in zip(batch, full_grad, full_momentum):
                    param_id = self.get_param_id(param)
                    validate_muon_tp_replicated_param(param)
                    update = muon_update(grad,
                                         param_momentum,
                                         optimizer_group["momentum"],
                                         ns_method=optimizer_group.get("ns_method", "gram"),
                                         is_expert_group=getattr(param, "is_expert_group", False),
                                         num_heads=getattr(param, "muon_num_heads", None))

                    if rank not in self.param_to_partition_ids[group_idx][param_id]:
                        continue
                    source_offset = int(self.grad_start_offset[group_idx][rank][param_id])
                    dest_offset = int(self.grad_partition_insertion_offset[group_idx][rank][param_id])
                    num_elements = int(min(param.numel() - source_offset, partition_size - dest_offset))
                    if num_elements > 0:
                        local_update = update.view(-1).narrow(0, source_offset, num_elements)
                        # Rescale so downstream unscale_and_clip_grads cancels it.
                        scaled_local_update = local_update * loss_scale if loss_scale != 1.0 else local_update
                        local_grad.narrow(0, dest_offset, num_elements).copy_(scaled_local_update.to(local_grad.dtype))
                        self.norm_for_param_grads[param_id] = self._param_norm2(scaled_local_update,
                                                                                param,
                                                                                flat_offset=source_offset)
                        momentum_update = param_momentum.view(-1).narrow(0, source_offset, num_elements)
                        momentum.narrow(0, dest_offset, num_elements).copy_(momentum_update.to(momentum.dtype))
                        del local_update, scaled_local_update, momentum_update
                del full_grad, full_momentum, grad, param_momentum, update

    ############################################################################################
    def _get_param_group_idx(self, param):
        param_idx_in_group = getattr(param, "param_idx_in_group", None)
        if param_idx_in_group is not None:
            for group_idx, group in enumerate(self.bit16_groups):
                if param_idx_in_group < len(group) and group[param_idx_in_group] is param:
                    return group_idx

        for group_idx, group in enumerate(self.bit16_groups):
            for group_param in group:
                if group_param is param:
                    return group_idx

        raise RuntimeError(f"Unable to find ZeRO parameter group for {debug_param2name(param)}")

    def copy_grads_in_partition(self, param, group_idx=None):
        if group_idx is None:
            group_idx = self._get_param_group_idx(param)
        if self.cpu_offload and self._use_compact_grad_partition_buffer(group_idx):
            # The boundary copy to the host runs per group, in _offload_compact_grad_partitions().
            self._offload_accumulated_param_ids.add(self.get_param_id(param))
            if self.is_gradient_accumulation_boundary():
                self.clear_grad_attribute(param)
            return
        if self.cpu_offload:
            param_id = self.get_param_id(param)
            first_use = param_id not in self._offload_accumulated_param_ids
            boundary = self.is_gradient_accumulation_boundary()
            if first_use and boundary:
                if not self.low_precision_master_weights_and_grads:
                    # The boundary copy is sufficient unless another backward follows before step().
                    self._offload_partition_only_param_ids.add(param_id)
            else:
                self.async_accumulate_grad_in_cpu_via_gpu(param)

            if boundary:
                self.set_norm_for_param_grad_in_gpu(param)

                self.update_offload_overflow_tracker_for_param_grad(param)

                self.async_inplace_copy_grad_to_fp32_buffer_from_gpu(param)
                self._offload_unpublished_param_ids.discard(param_id)
            else:
                self._offload_unpublished_param_ids.add(param_id)

            # Include the shared-buffer fast path in subsequent accumulation and finalization.
            self._offload_accumulated_param_ids.add(param_id)
            return
        if self._use_compact_grad_partition_buffer(group_idx):
            if self.use_grad_accum_attribute:
                self.clear_grad_attribute(param)
            return
        if self.grads_in_partition is None:
            self.grads_in_partition_offset = 0
            total_size = 0
            for group in self.params_in_partition:
                for param_in_partition in group:
                    total_size += param_in_partition.numel()

            see_memory_usage(f"before copying {total_size} gradients into partition")
            self.grads_in_partition = torch.empty(int(total_size),
                                                  dtype=self.dtype,
                                                  device=get_accelerator().current_device_name())
            see_memory_usage(f"after copying {total_size} gradients into partition")

        grad_reduc = self.get_gradient_for_reduction(param)
        # The allreduce buffer will be rewritten. Copy the gradients in partition to a new buffer
        new_grad_tensor = self.grads_in_partition.view(-1).narrow(0, self.grads_in_partition_offset, param.numel())
        new_grad_tensor.copy_(grad_reduc.view(-1))
        grad_reduc.data = new_grad_tensor.data.view_as(grad_reduc)
        self.grads_in_partition_offset += param.numel()

    def reduce_ipg_grads(self, comm_dtype=None):
        stream = self.reduction_stream if self.overlap_comm else get_accelerator().current_stream()
        dtypes = sort_dtypes(self.ipg_buckets.keys())
        if comm_dtype is not None:
            dtypes = [comm_dtype]
        for comm_dtype in dtypes:
            bucket = self.ipg_buckets[comm_dtype]

            if self.contiguous_gradients:
                if comm_dtype in self.extra_large_param_to_reduce:
                    assert len(bucket.params) == 1, "more than 1 param in ipg bucket, this shouldn't happen"
                    _, _, param_id = bucket.params[0]
                    assert self.get_param_id(self.extra_large_param_to_reduce[comm_dtype]
                                             ) == param_id, "param in ipg bucket does not match extra-large param"
                    extra_large_grad_reduc = self.get_gradient_for_reduction(
                        self.extra_large_param_to_reduce[comm_dtype])

                    extra_large_grad_reduc_for_average = extra_large_grad_reduc.view(-1) if not self.zenflow \
                        else extra_large_grad_reduc.permute(*reversed(range(extra_large_grad_reduc.ndim))).contiguous().view(-1)
                    extra_large_grad_reduc.data = extra_large_grad_reduc_for_average.data.view_as(extra_large_grad_reduc) if (not self.zenflow or self.extra_large_param_to_reduce[comm_dtype].dim() == 1) \
                        else extra_large_grad_reduc_for_average.data.view_as(extra_large_grad_reduc.transpose(0, 1))

                    # Oversized gradients bypass the contiguous IPG buffer, so the
                    # reduction reads the parameter's own storage, which non-owner
                    # ranks release right after the reduction is enqueued.
                    if self.overlap_comm and not get_accelerator().resolves_data_dependency():
                        extra_large_grad_reduc_for_average.record_stream(self.reduction_stream)
                    self.average_tensor(extra_large_grad_reduc_for_average, comm_dtype)
                    del self.extra_large_param_to_reduce[comm_dtype]
                else:
                    self.average_tensor(bucket.buffer[bucket.index].narrow(0, 0, bucket.elements), comm_dtype)
            else:
                # The fallback reads the gradients themselves, which a non-owner frees right after this flush.
                for event in bucket.ready_events.values():
                    stream.wait_event(event)
                for grad in bucket.grads:
                    self._record_gradient_stream(grad, stream)
                if any(self._use_compact_grad_partition_buffer(group_idx) for group_idx, _, _ in bucket.params):
                    self._buffered_reduce_fallback_preserving_fp32(bucket.grads,
                                                                   bucket.params,
                                                                   comm_dtype,
                                                                   elements_per_buffer=bucket.elements)
                else:
                    self.buffered_reduce_fallback(None, bucket.grads, comm_dtype, elements_per_buffer=bucket.elements)

        with get_accelerator().stream(stream):
            for comm_dtype in dtypes:
                bucket = self.ipg_buckets[comm_dtype]

                for group_idx, param_idx_in_group, param_id in bucket.params:
                    param = self.bit16_groups[group_idx][param_idx_in_group]

                    assert self.params_already_reduced[param_id] == False, \
                        f"The parameter {debug_param2name(param)} has already been reduced. \
                        Gradient computed twice for this partition. \
                        Multiple gradient reduction is currently not supported"

                    self.params_already_reduced[param_id] = True
                    if self.partition_gradients:
                        if not self.is_param_in_current_partition[param_id]:
                            if self.overlap_comm and self.contiguous_gradients is False:
                                # Clear grads of other partitions during the next reduction
                                # to avoid clearing them before the reduction is complete.
                                self.previous_reduced_grads[comm_dtype].append(param)
                            else:
                                self.clear_grad_attribute(param)
                        elif self.contiguous_gradients:
                            self.copy_grads_in_partition(param, group_idx)
                    else:  # zero stage 1 - partition only optimizer state
                        if self.contiguous_gradients and self.is_param_in_current_partition[param_id]:
                            self.copy_grads_in_partition(param, group_idx)
                # Empty and oversized reductions do not consume the contiguous buffer.
                if (self._gradient_stream_safety_enabled() and 0 < bucket.elements <= self.reduce_bucket_size
                        and not get_accelerator().resolves_data_dependency()):
                    event = get_accelerator().Event()
                    event.record(stream)
                    bucket.reuse_events[bucket.index] = event
                bucket.clear()
        #####################################################################

    def process_gradients(self, param, i):
        if self._coalesce_grad_reduction:
            return
        self.setup_buckets()
        if self.use_grad_accum_attribute:
            self._fill_param_grad_accum_attribute(param)
        if self.partition_gradients or self.overlap_comm:
            self.reduce_ready_partitions_and_remove_grads(param, i)

    def reduce_ready_partitions_and_remove_grads(self, param, i):
        if self.partition_gradients or self.is_gradient_accumulation_boundary() or self.zenflow:
            self.reduce_independent_p_g_buckets_and_remove_grads(param, i)

    def zero_reduced_gradients(self, partition_id, i):

        def are_all_related_partitions_reduced(params_id):
            for partition_id in self.param_to_partition_ids[i][params_id]:
                if not self.is_partition_reduced[i][partition_id]:
                    return False
            return True

        for params_id in self.is_grad_computed[i][partition_id]:
            if are_all_related_partitions_reduced(params_id):
                self.param_dict[params_id].grad = None  # dead code

    def flatten_and_print(self, message, tensors, start=0, n=5):
        flatten_tensor = self.flatten(tensors)

        def print_func():
            logger.info(flatten_tensor.contiguous().view(-1).narrow(0, start, n))

        self.sequential_execution(print_func, message)

    def get_grads_to_reduce(self, i, partition_id):

        def get_reducible_portion(key):
            grad = self.param_dict[key].grad
            total_elements = grad.numel()
            start = self.grad_start_offset[i][partition_id][key]
            num_elements = min(total_elements - start,
                               self.partition_size[i] - self.grad_partition_insertion_offset[i][partition_id][key])
            if not pg_correctness_test:
                if num_elements == total_elements:
                    return grad
                else:
                    return grad.contiguous().view(-1).narrow(0, int(start), int(num_elements))
            else:
                if num_elements == total_elements:
                    return grad.clone()
                else:
                    return grad.clone().contiguous().view(-1).narrow(0, int(start), int(num_elements))

        grads_to_reduce = []
        for key in self.is_grad_computed[i][partition_id]:
            grad = get_reducible_portion(key)
            grads_to_reduce.append(grad)
        return grads_to_reduce

    def sequential_execution(self, function, message, group=None):
        if group is None:
            group = self.dp_process_group
        if dist.get_rank(group=group) == 0:
            logger.info(message)
        for id in range(dist.get_world_size(group=group)):
            if id == dist.get_rank(group=group):
                function()
            dist.barrier(group=group)

    def set_none_gradients_to_zero(self, i, partition_id):
        for param_id in self.is_grad_computed[i][partition_id]:
            param = self.param_dict[param_id]
            if param.grad is None:
                param.grad = torch.zeros_like(param)

    ######################Reduction Related Methods##############################
    def allreduce_bucket(self,
                         bucket,
                         communication_data_type: torch.dtype,
                         rank=None,
                         log=None,
                         divide=True,
                         process_group=None):

        tensor = self.flatten(bucket)

        process_group = self.dp_process_group if process_group is None else process_group

        tensor_to_allreduce = tensor

        if pg_correctness_test or self.sequence_parallel_size > 1:
            communication_data_type = torch.float32

        if communication_data_type != tensor.dtype:
            tensor_to_allreduce = tensor.to(communication_data_type)

        if divide and self.gradient_average:
            tensor_to_allreduce.div_(dist.get_world_size(group=process_group) / float(self.sequence_parallel_size))

        if rank is None:
            #    "All Reducing"
            dist.all_reduce(tensor_to_allreduce, group=process_group)
        else:
            global_rank = dist.get_global_rank(process_group, rank)
            dist.reduce(tensor_to_allreduce, global_rank, group=process_group)

        if communication_data_type != tensor.dtype and tensor is not tensor_to_allreduce:
            if rank is None or rank == dist.get_rank(group=process_group):
                tensor.copy_(tensor_to_allreduce)

        return tensor_to_allreduce

    def _clear_previous_reduced_grads(self):
        for dtype in self.previous_reduced_grads:
            for param in self.previous_reduced_grads[dtype]:
                self.clear_grad_attribute(param)
            self.previous_reduced_grads[dtype].clear()

    # if rank is specified do a reduction instead of an allreduce
    def allreduce_and_copy(self,
                           small_bucket,
                           communication_data_type: torch.dtype,
                           rank=None,
                           log=None,
                           divide=True,
                           process_group=None,
                           output_bucket=None):
        process_group = self.dp_process_group if process_group is None else process_group
        if self.overlap_comm:
            if not get_accelerator().resolves_data_dependency():
                get_accelerator().synchronize()
            # It is safe to clear the previously reduced grads of other partitions
            self._clear_previous_reduced_grads()
            stream = self.reduction_stream
        else:
            stream = get_accelerator().current_stream()

        with get_accelerator().stream(stream):
            allreduced = self.allreduce_bucket(
                small_bucket,
                communication_data_type,
                rank=rank,
                log=log,
                divide=divide,
                process_group=process_group,
            )
            if self.overlap_comm and not get_accelerator().resolves_data_dependency():
                allreduced.record_stream(stream)
            if rank is None or rank == dist.get_rank(group=process_group):
                synced_tensors = self.unflatten(allreduced, small_bucket)
                if output_bucket is None:
                    output_bucket = [None] * len(small_bucket)
                for buf, synced, output in zip(small_bucket, synced_tensors, output_bucket):
                    self._add_to_grad_partition_buffer(output, synced)
                    buf.copy_(synced)
                    if self.overlap_comm and not get_accelerator().resolves_data_dependency():
                        buf.record_stream(stream)

    def allreduce_no_retain(
        self,
        bucket,
        communication_data_type: torch.dtype,
        numel_per_bucket=500000000,
        rank=None,
        log=None,
        divide=True,
        process_group=None,
        output_bucket=None,
    ):
        small_bucket = []
        small_output_bucket = []
        numel = 0
        if output_bucket is None:
            output_bucket = [None] * len(bucket)
        for tensor, output in zip(bucket, output_bucket):
            small_bucket.append(tensor)
            small_output_bucket.append(output)
            numel = numel + tensor.numel()
            if numel > numel_per_bucket:
                self.allreduce_and_copy(small_bucket,
                                        communication_data_type,
                                        rank=rank,
                                        log=None,
                                        divide=divide,
                                        process_group=process_group,
                                        output_bucket=small_output_bucket)
                small_bucket = []
                small_output_bucket = []
                numel = 0

        if len(small_bucket) > 0:
            self.allreduce_and_copy(small_bucket,
                                    communication_data_type,
                                    rank=rank,
                                    log=log,
                                    divide=divide,
                                    process_group=process_group,
                                    output_bucket=small_output_bucket)

    # allows using reduction of gradients instead of using all_reduce

    def _allreduce_noncontiguous_bucket_preserving_fp32(self, grads, grad_params, communication_data_type):
        if self.overlap_comm:
            if not get_accelerator().resolves_data_dependency():
                get_accelerator().synchronize()
            self._clear_previous_reduced_grads()
            stream = self.reduction_stream
        else:
            stream = get_accelerator().current_stream()

        with get_accelerator().stream(stream):
            allreduced = self.allreduce_bucket(grads, communication_data_type)
            if self.overlap_comm and not get_accelerator().resolves_data_dependency():
                allreduced.record_stream(stream)
            reduced_grads = self.unflatten(allreduced, grads)
            for grad, reduced_grad, (group_idx, _, param_id) in zip(grads, reduced_grads, grad_params):
                partition_id = dist.get_rank(group=self.real_dp_process_group[group_idx])
                if param_id in self.grad_start_offset[group_idx][partition_id]:
                    param = self.param_dict[param_id]
                    source_offset = int(self.grad_start_offset[group_idx][partition_id][param_id])
                    dest_offset = int(self.grad_partition_insertion_offset[group_idx][partition_id][param_id])
                    num_elements = int(min(param.numel() - source_offset,
                                           self.partition_size[group_idx] - dest_offset))
                    output = self._get_compact_grad_partition_slice(group_idx, partition_id, param_id, num_elements)
                    source = reduced_grad.view(-1).narrow(0, source_offset, num_elements)
                    self._add_to_grad_partition_buffer(output, source)
                grad.copy_(reduced_grad)
                if self.overlap_comm and not get_accelerator().resolves_data_dependency():
                    grad.record_stream(stream)

    def _buffered_reduce_fallback_preserving_fp32(self, grads, grad_params, communication_data_type,
                                                  elements_per_buffer):
        buckets = {}
        for grad, grad_param in zip(grads, grad_params):
            dtype_bucket = buckets.setdefault(grad.dtype, [])
            dtype_bucket.append((grad, grad_param))

        for dtype_bucket in buckets.values():
            bucket_grads = []
            bucket_params = []
            numel = 0
            for grad, grad_param in dtype_bucket:
                bucket_grads.append(grad)
                bucket_params.append(grad_param)
                numel += grad.numel()
                if numel > elements_per_buffer:
                    self._allreduce_noncontiguous_bucket_preserving_fp32(bucket_grads, bucket_params,
                                                                         communication_data_type)
                    bucket_grads = []
                    bucket_params = []
                    numel = 0
            if bucket_grads:
                self._allreduce_noncontiguous_bucket_preserving_fp32(bucket_grads, bucket_params,
                                                                     communication_data_type)

    def buffered_reduce_fallback(self,
                                 rank,
                                 grads,
                                 communication_data_type: torch.dtype,
                                 elements_per_buffer=500000000,
                                 log=None):
        split_buckets = split_half_float_double(grads)

        for i, bucket in enumerate(split_buckets):
            self.allreduce_no_retain(bucket,
                                     communication_data_type,
                                     numel_per_bucket=elements_per_buffer,
                                     rank=rank,
                                     log=log)

    #############################################################################
    #############################################################################
    #############################################################################

    # views the tensor as multiple partitions and returns
    # those partitions
    def get_data_parallel_partitions(self, tensor, group_id):
        partitions = []

        dp = dist.get_world_size(group=self.real_dp_process_group[group_id])

        total_num_elements = tensor.numel()

        base_size = total_num_elements // dp
        remaining = total_num_elements % dp

        start = 0
        for id in range(dp):
            partition_size = base_size
            if id < remaining:
                partition_size = partition_size + 1
            partitions.append(tensor.narrow(0, start, partition_size))
            start = start + partition_size
        return partitions

    def get_partition_info(self, tensor_list, partition_size, partition_id, param_padding=None):
        params_in_partition = []
        params_not_in_partition = []

        start_index = partition_size * partition_id
        end_index = partition_size * (partition_id + 1)

        current_index = 0
        first_offset = 0

        if param_padding is None:
            param_padding = [0] * len(tensor_list)

        for tensor, padding in zip(tensor_list, param_padding):

            tensor_size = tensor.numel()

            if start_index <= current_index < end_index:
                params_in_partition.append(tensor)

            elif current_index < start_index < (current_index + tensor_size):
                params_in_partition.append(tensor)

                assert (first_offset == 0
                        ), "This can happen either zero or only once as this must be the first tensor in the partition"
                first_offset = start_index - current_index

            else:
                params_not_in_partition.append(tensor)

            current_index = current_index + tensor_size + padding

        return params_in_partition, params_not_in_partition, first_offset

    def zero_grad(self, set_to_none=True):
        """
        Zero FP16 parameter grads.
        """
        # FP32 grad should never exist.
        # For speed, set model fp16 grad to None by default
        # zero all pointers to grad tensors
        for group in self.bit16_groups:
            for p in group:
                if set_to_none:
                    p.grad = None  # epilogue and in step
                    p.grad_accum = None
                else:
                    if p.grad is not None:
                        p.grad.detach_()
                        p.grad.zero_()

    def _clear_param_grad_only(self):
        """Clear only param.grad but keep grad_accum intact.

        This is used at the end of the epilogue to ensure safe_get_full_grad() goes
        through the proper _hp_mapping path (which does all_reduce for ZeRO-2), while
        preserving grad_accum for reentrant checkpointing where gradients need to
        accumulate across multiple backward phases.
        """
        for group in self.bit16_groups:
            for p in group:
                p.grad = None

    def _model_parallel_all_reduce(self, tensor, op):
        """ Perform all reduce within model parallel group, if any.
        """
        if pg_utils.is_parallel(self.model_parallel_group):
            dist.all_reduce(tensor=tensor, op=op, group=self.model_parallel_group)

    def _zenflow_transposed_shape(self, param):
        if self.zenflow and param.ndim > 1:
            return tuple(reversed(param.shape))
        return None

    def _param_norm2(self, tensor, param, flat_offset=0):
        norm_dtype = get_norm_dtype()
        chunk_norms = []
        for included, excluded in iter_tp_replicated_slices(tensor,
                                                            param,
                                                            self.model_parallel_rank,
                                                            flat_offset=flat_offset,
                                                            transposed_shape=self._zenflow_transposed_shape(param)):
            for sub in included:
                chunk_norms.append(sub.to(norm_dtype).norm(2))
            sentinel = nonfinite_sentinel_for_slices(excluded, dtype=norm_dtype, device=tensor.device)
            if sentinel is not None:
                chunk_norms.append(sentinel.squeeze(0))
        if not chunk_norms:
            return torch.zeros((), dtype=norm_dtype, device=tensor.device)
        if len(chunk_norms) == 1:
            return chunk_norms[0]
        return torch.linalg.vector_norm(torch.stack(chunk_norms), ord=2)

    def get_grad_norm_direct(self,
                             gradients,
                             params,
                             norm_type=2,
                             process_group=None,
                             expert_parallel_group=None,
                             group_idx=None):
        """Clips gradient norm of an iterable of parameters.

        This is adapted from torch.nn.utils.clip_grad.clip_grad_norm_ and
        added functionality to handle model parallel parameters. Note that
        the gradients are modified in place.

        Arguments:
            params (Iterable[Tensor] or Tensor): an iterable of Tensors or a
                single Tensor that will have gradients normalized
            norm_type (float or int): type of the used p-norm. Can be ``'inf'`` for
                infinity norm.

        Returns:
            Total norm of the parameters (viewed as a single vector).
        """
        norm_type = float(norm_type)
        if process_group is None:
            process_group = self.dp_process_group
        partition_id = dist.get_rank(group=self.real_dp_process_group[group_idx]) if group_idx is not None else None
        all_norms = []
        if norm_type == inf:
            for g in gradients:
                all_norms.append(g.data.abs().max().float())
            total_norm = torch.stack(all_norms).max()
            dist.all_reduce(total_norm, op=dist.ReduceOp.MAX, group=process_group)

            # Take max across all GPUs.
            if expert_parallel_group is None:
                self._model_parallel_all_reduce(tensor=total_norm, op=dist.ReduceOp.MAX)
            else:
                dist.all_reduce(total_norm, op=dist.ReduceOp.MAX, group=expert_parallel_group)
        else:
            norm_dtype = get_norm_dtype()
            norm_device = get_accelerator().current_device_name()
            norm_tensors = []
            norm_indices = []
            # Batch only where _foreach_norm is validated: some XPU builds return wrong norms without raising
            # (intel/torch-xpu-ops#6035). ZenFlow can generate masked chunks; keep those streaming rather than
            # retaining a full gradient.
            use_foreach = norm_type == 2.0 and not self.zenflow and get_accelerator()._name in ("cuda", "cpu")
            param_gradients = (g for g in gradients if not getattr(g, "_zero_padding", False))
            for g, p in zip(param_gradients, params):
                # Pipeline parallelism may replicate parameters. Avoid multi-counting.
                if hasattr(p, PIPE_REPLICATED) and p.ds_pipe_replicated:
                    continue
                if expert_parallel_group is not None or is_model_parallel_parameter(
                        p) or self.model_parallel_rank == 0:
                    flat_offset = 0
                    if (expert_parallel_group is None and self.model_parallel_rank > 0
                            and get_tp_replicated_flat_range(p) is not None):
                        if group_idx is not None:
                            flat_offset = int(self.grad_start_offset[group_idx][partition_id][self.get_param_id(p)])
                        elif hasattr(self, "grad_start_offset"):
                            resolved_group_idx = self._get_param_group_idx(p)
                            resolved_partition_id = dist.get_rank(group=self.real_dp_process_group[resolved_group_idx])
                            flat_offset = int(self.grad_start_offset[resolved_group_idx][resolved_partition_id][
                                self.get_param_id(p)])
                    if expert_parallel_group is not None:
                        slice_iter = (([g.data.detach()], []), )
                    else:
                        slice_iter = iter_tp_replicated_slices(g.data.detach(),
                                                               p,
                                                               self.model_parallel_rank,
                                                               flat_offset=flat_offset,
                                                               transposed_shape=self._zenflow_transposed_shape(p))
                    for norm_slices, excluded_slices in slice_iter:
                        for sub in norm_slices:
                            # Before torch 2.6, empty tensors corrupt the other norms on CUDA (pytorch/pytorch#140066).
                            if use_foreach and sub.numel() > 0:
                                norm_indices.append(len(all_norms))
                                norm_tensors.append(sub)
                                all_norms.append(None)
                            else:
                                all_norms.append(
                                    torch.linalg.vector_norm(sub.to(norm_dtype), ord=norm_type).to(norm_device))
                        sentinel = nonfinite_sentinel_for_slices(excluded_slices, dtype=norm_dtype, device=norm_device)
                        if sentinel is not None:
                            all_norms.append(sentinel.squeeze(0))
            if norm_tensors:
                norms = None
                try:
                    norms = torch._foreach_norm(norm_tensors, 2.0, dtype=norm_dtype)
                except (TypeError, NotImplementedError, RuntimeError):
                    # torch < 2.4 has no dtype=; a kernel without this dtype raises RuntimeError before torch 2.8
                    # and NotImplementedError from 2.8.
                    pass
                if norms is None:
                    norms = (torch.linalg.vector_norm(sub.to(norm_dtype), ord=norm_type) for sub in norm_tensors)
                for index, norm in zip(norm_indices, norms):
                    all_norms[index] = norm.to(norm_device)
            if len(all_norms) > 0:
                # Each entry already gives ||g||_norm_type, and the 1/norm_type
                # root is taken below, so the exponent here has to be norm_type too.
                total_norm = torch.stack(all_norms).pow(norm_type).sum().float()
            else:
                total_norm = torch.tensor(0.0, dtype=torch.float32).to(self.device)
            # Sum across all model parallel Device.
            dist.all_reduce(total_norm, op=dist.ReduceOp.SUM, group=process_group)

            if expert_parallel_group is None:
                self._model_parallel_all_reduce(tensor=total_norm, op=dist.ReduceOp.SUM)
            else:
                # Folded EP spans TP peers: each owns different experts. Sum their
                # partitions over expert DP and EP instead of filtering to TP rank zero.
                dist.all_reduce(total_norm, op=dist.ReduceOp.SUM, group=expert_parallel_group)

            total_norm = total_norm.pow(1. / norm_type)

        mask_nan_or_inf_with_val_inplace(total_norm, device=self.device)

        return total_norm

    def get_all_grad_tensors(self, tensor_list, dtype):
        all_grad_tensors = []
        for i, tensor in enumerate(tensor_list):
            grad_accum = self.get_param_gradient_attribute(tensor)
            if grad_accum is None:
                grad_accum = torch.zeros_like(tensor, dtype=dtype)
            all_grad_tensors.append(grad_accum)
        return all_grad_tensors

    # creates a flat fused tensor from the tensor list starting at the first_offset
    # in the first tensor of the list. If there are not enough elements in the tensor
    # list then the flat tensor will be padded with zeros
    def get_flat_partition(self,
                           tensor_list,
                           first_offset,
                           partition_size,
                           dtype,
                           device,
                           param_group_idx,
                           return_tensor_list=False):
        partition_size = int(partition_size)
        if len(tensor_list) == 0:
            # This condition can fire when we have small parameteters and many ranks.
            zero_buffer = torch.zeros(int(partition_size), dtype=dtype, device=device)
            if return_tensor_list:
                return [zero_buffer]
            return zero_buffer

        if not any(self.round_robin_bit16_padding[param_group_idx]):
            return self._get_flat_partition_unpadded(tensor_list, first_offset, partition_size, dtype, device,
                                                     param_group_idx, return_tensor_list)

        flat_tensor_list = []
        current_size = 0
        # find the flatten copy in the optimizer's state
        flatten_copy = self.optimizer.param_groups[param_group_idx]['params'][0]
        staged_momentum = None
        if self._is_muon_group(tensor_list):
            self._muon_momentum_buffer(tensor_list, param_group_idx, dtype, device)
            self.groups_lacking_loss_scale.add(param_group_idx)
            # Staged once for the whole partition: staging copies the committed momentum in, so
            # doing it per parameter would throw away what the parameters before it just wrote.
            staged_momentum = self._muon_staging_momentum(flatten_copy, param_group_idx)

        partition_id = dist.get_rank(group=self.real_dp_process_group[param_group_idx])
        buffer_idx = 0
        from deepspeed.runtime.zero.muon.original_muon import muon_update
        for i, tensor in enumerate(tensor_list):
            grad_accum = self.all_grad_tensors[param_group_idx][i]
            if getattr(tensor, 'use_muon', False) and 'muon' in self.optimizer.__class__.__name__.lower():
                assert tensor.ndim > 1, f"if use muon, then tensor dim > 1, got {tensor.size()}"
                validate_muon_tp_replicated_param(tensor)
                buffer = torch.narrow(staged_momentum, 0, buffer_idx, tensor.numel()).view(tensor.size())
                ns_method = self.optimizer.param_groups[param_group_idx].get('ns_method', 'gram')
                grad_accum = muon_update(grad_accum,
                                         buffer,
                                         self.optimizer.param_groups[param_group_idx]['momentum'],
                                         ns_method=ns_method,
                                         is_expert_group=getattr(tensor, 'is_expert_group', False),
                                         num_heads=getattr(tensor, 'muon_num_heads', None))
            tensor = grad_accum
            buffer_idx += tensor.numel()
            param_id = self.get_param_id(tensor_list[i])
            tensor_offset = self.grad_start_offset[param_group_idx][partition_id][param_id]
            dest_offset = self.grad_partition_insertion_offset[param_group_idx][partition_id][param_id]
            num_elements = min(tensor.numel() - tensor_offset, partition_size - dest_offset)

            if dest_offset > current_size:
                pad = torch.zeros(dest_offset - current_size, dtype=dtype, device=device)
                pad._zero_padding = True
                flat_tensor_list.append(pad)

            # we need a narrow view of the tensor based on the tensor offset and number of elements that
            # we need from this tensor
            if tensor_offset > 0 or num_elements < tensor.numel():
                flat_tensor_list.append(tensor.contiguous().view(-1).narrow(0, int(tensor_offset), int(num_elements)))
            else:
                flat_tensor_list.append(tensor)

            current_size = dest_offset + num_elements

        # this means its the last partition and does not align with the dp boundary. We need to pad before flattening
        if current_size < partition_size:
            pad = torch.zeros(int(partition_size - current_size), dtype=dtype, device=device)
            pad._zero_padding = True
            flat_tensor_list.append(pad)

        if return_tensor_list:
            return flat_tensor_list

        return self.flatten(flat_tensor_list)

    def _is_muon_group(self, tensor_list):
        return getattr(tensor_list[0], 'use_muon', False) and 'muon' in self.optimizer.__class__.__name__.lower()

    def _muon_update_lacks_loss_scale(self, group_index):
        """Whether this group holds a Muon update that has to be scaled like a gradient.

        Newton-Schulz returns the same update at any loss scale, so unlike a gradient it does not
        carry the scale that the norm and unscale_and_clip_grads assume. The path that writes such
        an update marks its group in `groups_lacking_loss_scale`; step() scales the marked ones back.
        """
        return self.loss_scale != 1.0 and group_index in self.groups_lacking_loss_scale

    def _muon_momentum_buffer(self, tensor_list, param_group_idx, dtype, device):
        """The flat momentum buffer for this group, in the dtype `muon_update` needs.

        `muon_update` does `momentum.lerp_(grad)`, which requires both to have the same
        dtype, so the buffer has to follow the gradient rather than the configured
        accumulation dtype. Those are not always the same: gradients only arrive in the
        configured dtype while `use_grad_accum_attribute` is on, and that is off at stage 2
        where `partition_gradients` is true, so `get_param_gradient_attribute` hands back
        `param.grad` in the parameter dtype. Sizing by the configured dtype there gave an
        fp32 buffer against bf16 gradients:

            RuntimeError: expected dtype torch.float32 for `end`, but got dtype torch.bfloat16

        A restored buffer arrives in the dtype the checkpoint holds optimizer state in, which
        is fp32, and is converted rather than reallocated: the momentum a resume just restored
        is the reason the checkpoint carries it.
        """
        flatten_copy = self.optimizer.param_groups[param_group_idx]['params'][0]
        if not self.optimizer.state[flatten_copy]:
            self.optimizer.state[flatten_copy] = {}
        grads = self.all_grad_tensors.get(param_group_idx)
        momentum_dtype = grads[0].dtype if grads else dtype

        state = self.optimizer.state[flatten_copy]
        buffer = state.get("momentum_buffer")
        if buffer is None:
            buffer = torch.zeros(sum(t.numel() for t in tensor_list), dtype=momentum_dtype, device=device)
            state["momentum_buffer"] = buffer
        elif buffer.dtype != momentum_dtype:
            buffer = buffer.to(dtype=momentum_dtype)
            state["momentum_buffer"] = buffer
        return buffer

    def _get_flat_partition_unpadded(self,
                                     tensor_list,
                                     first_offset,
                                     partition_size,
                                     dtype,
                                     device,
                                     param_group_idx,
                                     return_tensor_list=False):
        flat_tensor_list = []
        current_size = 0
        flatten_copy = self.optimizer.param_groups[param_group_idx]['params'][0]
        staged_momentum = None
        if self._is_muon_group(tensor_list):
            self._muon_momentum_buffer(tensor_list, param_group_idx, dtype, device)
            self.groups_lacking_loss_scale.add(param_group_idx)
            # Staged once for the whole partition: staging copies the committed momentum in, so
            # doing it per parameter would throw away what the parameters before it just wrote.
            staged_momentum = self._muon_staging_momentum(flatten_copy, param_group_idx)

        buffer_idx = 0
        from deepspeed.runtime.zero.muon.original_muon import muon_update
        for i, tensor in enumerate(tensor_list):
            grad_accum = self.all_grad_tensors[param_group_idx][i]
            if getattr(tensor, 'use_muon', False) and 'muon' in self.optimizer.__class__.__name__.lower():
                assert tensor.ndim > 1, f"if use muon, then tensor dim > 1, got {tensor.size()}"
                validate_muon_tp_replicated_param(tensor)
                buffer = torch.narrow(staged_momentum, 0, buffer_idx, tensor.numel()).view(tensor.size())
                ns_method = self.optimizer.param_groups[param_group_idx].get('ns_method', 'gram')
                grad_accum = muon_update(grad_accum,
                                         buffer,
                                         self.optimizer.param_groups[param_group_idx]['momentum'],
                                         ns_method=ns_method,
                                         is_expert_group=getattr(tensor, 'is_expert_group', False),
                                         num_heads=getattr(tensor, 'muon_num_heads', None))
            tensor = grad_accum
            num_elements = tensor.numel()
            buffer_idx += num_elements
            tensor_offset = 0

            if i == 0 and first_offset > 0:
                tensor_offset = first_offset
                num_elements = num_elements - tensor_offset

            if num_elements > (partition_size - current_size):
                num_elements = partition_size - current_size

            if tensor_offset > 0 or num_elements < tensor.numel():
                flat_tensor_list.append(tensor.contiguous().view(-1).narrow(0, int(tensor_offset), int(num_elements)))
            else:
                flat_tensor_list.append(tensor)

            current_size = current_size + num_elements

        if current_size < partition_size:
            flat_tensor_list.append(torch.zeros(int(partition_size - current_size), dtype=dtype, device=device))

        if return_tensor_list:
            return flat_tensor_list

        return self.flatten(flat_tensor_list)

    def free_grad_in_param_list(self, param_list):
        for p in param_list:
            p.grad = None  # in step
            p.grad_accum = None

    # DeepCompile passes may provide a gradient group that already owns a flat ZeRO partition.
    def _get_preflattened_grad_partition(self, group_idx):
        grad_group = self.averaged_gradients[group_idx]
        flat_grad_partition = getattr(grad_group, "flat_partition", None)
        if flat_grad_partition is None:
            return None
        return flat_grad_partition.view(-1)

    def _release_preflattened_grad_buffers(self, group_idx=None):
        if group_idx is None:
            group_indices = list(self.averaged_gradients.keys())
        else:
            group_indices = [group_idx]

        for idx in group_indices:
            grad_group = self.averaged_gradients.get(idx)
            release_grad_buffers = getattr(grad_group, "release_grad_buffers", None)
            if callable(release_grad_buffers):
                release_grad_buffers()

    def reset_cpu_buffers(self):
        self._wait_for_offload_copies()
        self.norm_for_param_grads = {}
        self.local_overflow.zero_()
        self._host_owned_compact_partitions.clear()
        # Adam consumes the partition gradient; a parameter idle in the next window must not reuse it.
        for fp32_partition in self.single_partition_of_fp32_groups:
            if fp32_partition.grad is not None:
                fp32_partition.grad.zero_()

    def set_lr(self, lr):
        """Set the learning rate."""
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def get_lr(self):
        """Return the current learning rate."""
        return self.optimizer.param_groups[0]["lr"]

    def override_loss_scale(self, loss_scale):
        if loss_scale != self.external_loss_scale:
            logger.info(f'[deepspeed] setting loss scale from {self.external_loss_scale} -> {loss_scale}')
        self.custom_loss_scaler = True
        self.external_loss_scale = loss_scale

    def _is_folded_expert_group(self, group_index):
        return (self.autoep_folding_spec is not None and self.has_moe_layers and self.is_moe_param_group[group_index]
                and all(
                    getattr(param, "ds_zero_placement_family", None) == "autoep_expert"
                    for param in self.bit16_groups[group_index]))

    def scaled_global_norm(self, norm_type=2):
        assert norm_type == 2, "only L2 norm supported"
        norm_groups = []
        for i, group in enumerate(self.bit16_groups):
            if self.cpu_offload:
                norm = self.complete_grad_norm_calculation_for_cpu_offload(self.params_in_partition[i])
                norm_groups.append(norm)
            else:
                folded_experts = self._is_folded_expert_group(i)
                group_name = self.optimizer.param_groups[i]["name"] if folded_experts else None
                expert_group = self.ep_process_group[group_name] if folded_experts else None
                partition_group = self.real_dp_process_group[i] if folded_experts else None
                norm = self.get_grad_norm_direct(self.averaged_gradients[i],
                                                 self.params_in_partition[i],
                                                 process_group=partition_group,
                                                 expert_parallel_group=expert_group,
                                                 group_idx=i)
                if self._muon_update_lacks_loss_scale(i):
                    # Leave the -1 an invalid norm is masked to as it is.
                    norm = torch.where(norm >= 0, norm * self.loss_scale, norm)
                norm_groups.append(norm)

        if self.has_moe_layers:
            self._average_expert_grad_norms(norm_groups)

        return combine_grad_norm_groups(norm_groups, norm_type=norm_type)

    def get_bit16_param_group(self, group_no):
        bit16_partitions = self.parallel_partitioned_bit16_groups[group_no]
        partition_id = dist.get_rank(group=self.real_dp_process_group[group_no])
        return [bit16_partitions[dist.get_rank(group=self.real_dp_process_group[group_no])]]

    def _optimizer_step(self, group_no):
        original_param_groups = self.optimizer.param_groups
        self.optimizer.param_groups = [original_param_groups[group_no]]
        # Disabling this as the C++ side copy & synchronize is not working correctly
        #from deepspeed.ops.adam import DeepSpeedCPUAdam
        #if type(self.optimizer) == DeepSpeedCPUAdam and self.dtype == torch.half:
        #    self.optimizer.step(fp16_param_groups=[self.get_bit16_param_group(group_no)])
        #else:
        #    self.optimizer.step()
        if self.torch_autocast_gradscaler:
            self.torch_autocast_gradscaler.step(self.optimizer)
            self.torch_autocast_gradscaler.update()
        # TODO: Remove zenflow-specific call from vanilla ZeroOptimizer
        elif self.zenflow:
            self.zenflow_cpu_optimizer_step(group_no)
        else:
            self.optimizer.step()
        self.optimizer.param_groups = original_param_groups

        # We need to link optimizer state after the first step() call
        self._lazy_init_hp_params_optimizer_state()

    def _step_fp32_master_partition(self, group_no, partition_id, grad):
        fp32_partition = self.single_partition_of_fp32_groups[group_no]
        fp32_partition.grad = grad
        self._optimizer_step(group_no)
        # Step 4:- get rid of the fp32 gradients. Not needed anymore
        fp32_partition.grad = None
        bit16_partitions = self.parallel_partitioned_bit16_groups[group_no]
        bit16_partitions[partition_id].data.copy_(fp32_partition.data)

    def _step_with_param_remainders(self, group_no, partition_id, grad):
        # Updates the bf16 partition in place; there is no fp32 copy to write back.
        self.optimizer.step_param_remainders(self.optimizer.param_groups[group_no],
                                             self.single_partition_of_fp32_groups[group_no], grad,
                                             self.param_remainder_groups[group_no])
        self._lazy_init_hp_params_optimizer_state()

    def _check_param_remainders_supported(self):
        from deepspeed.ops.adam import FusedAdam
        unsupported = []
        if not isinstance(self.optimizer, FusedAdam):
            unsupported.append(f"optimizer {type(self.optimizer).__name__} (needs DeepSpeed's FusedAdam)")
        elif self.optimizer.multi_tensor_adam_param_remainder is None:
            unsupported.append(f"the FusedAdam op of accelerator {get_accelerator().device_name()} (it has no "
                               "remainder kernel)")
        if self.cpu_offload:
            unsupported.append("optimizer offload")
        if self.zenflow:
            unsupported.append("ZenFlow")
        if self.low_precision_master_weights_and_grads:
            unsupported.append("fp16 or bf16 master weights")
        if unsupported:
            raise ValueError("bf16.store_param_remainders does not support " + ", ".join(unsupported))

    def _muon_staging_momentum(self, flatten_copy, param_group_idx):
        """The buffer `muon_update` writes this step's momentum into.

        It starts as a copy of the committed momentum, so a step that is later discarded
        simply never reaches `_commit_muon_momentum` and the next step starts from the
        same place. One flat tensor per Muon group, reused across steps.
        """
        committed = self.optimizer.state[flatten_copy]["momentum_buffer"]
        entry = self._muon_pending_momentum.get(param_group_idx)
        staged = entry[0] if entry is not None else None
        if staged is None or staged.shape != committed.shape or staged.dtype != committed.dtype:
            staged = torch.empty_like(committed)
        self._muon_pending_momentum[param_group_idx] = (staged, flatten_copy)
        staged.copy_(committed)
        return staged

    def _commit_muon_momentum(self):
        """Move this step's momentum into the optimizer state, now that the step survived."""
        for staged, flatten_copy in self._muon_pending_momentum.values():
            self.optimizer.state[flatten_copy]["momentum_buffer"].copy_(staged)
        # The buffers are kept rather than dropped: staging re-copies from the committed
        # momentum every step, so a stale one cannot be committed, and reusing them keeps
        # this off the allocator's path on every step.

    def step(self, closure=None):
        """
        Not supporting closure.
        """
        self.micro_step_id = INITIAL_MICRO_STEP_ID
        self._wait_for_offload_copies()
        if self.cpu_offload:
            self._offload_accumulated_param_ids = set()
            self._offload_partition_only_param_ids = set()
            self._offload_unpublished_param_ids = set()

        if not self.compute_grad_norm:
            self._global_grad_norm = None

        see_memory_usage("In step before checking overflow")

        # First compute norm for all group so we know if there is overflow
        self.overflow = False
        if self.check_grad_overflow:
            self.check_overflow(partition_gradients=self.partition_gradients)

        scaled_global_grad_norm = None
        if self.compute_grad_norm and not self.overflow:
            see_memory_usage('Before norm calculation')
            # cpu_offload and compute_grad_norm=False are mutually exclusive, so this
            # Muon update runs before the norm and the clip covers the orthogonalized gradient.
            if self.cpu_offload:
                self._apply_muon_updates_cpu_offload()
            scaled_global_grad_norm = self.scaled_global_norm()
            # Group-norm helpers report inf/NaN as -1; combining that sentinel must
            # not produce a finite 1.0 and then skip overflow / apply an unclipped step.
            if (self.dtype != torch.bfloat16
                    or self.check_grad_overflow) and is_invalid_grad_norm(scaled_global_grad_norm):
                self.overflow = True

        prev_scale = self.loss_scale
        self._update_scale(self.overflow)
        if not self.overflow:
            self._commit_muon_momentum()
        if self.overflow:
            if self.compute_grad_norm:
                self._global_grad_norm = float("inf")
            see_memory_usage('After overflow before clearing gradients')
            self.zero_grad(set_to_none=True)
            self._release_preflattened_grad_buffers()
            if self.cpu_offload:
                self.reset_cpu_buffers()
                # A resident compact partition still holds the skipped window's inf/NaN sum.
                for k in self.averaged_gradients.keys():
                    self.averaged_gradients[k] = None
            else:
                for k in self.averaged_gradients.keys():
                    self.averaged_gradients[k] = None
                    self.all_grad_tensors[k] = None

            see_memory_usage('After overflow after clearing gradients')

            for timer in OPTIMIZER_TIMERS:
                self.timers(timer).start()
                self.timers(timer).stop()
            return

        if scaled_global_grad_norm is not None:
            self._global_grad_norm = scaled_global_grad_norm / prev_scale
            see_memory_usage('After norm before optimizer')

        # Step 2:- run optimizer and upscaling simultaneously
        for i, group in enumerate(self.bit16_groups):
            self.timers(OPTIMIZER_GRADIENTS_TIMER).start()
            partition_id = dist.get_rank(group=self.real_dp_process_group[i])
            if self.cpu_offload:
                single_grad_partition = self.single_partition_of_fp32_groups[i].grad
                self.unscale_and_clip_grads([single_grad_partition], scaled_global_grad_norm)

                self.timers(OPTIMIZER_GRADIENTS_TIMER).stop()
                self.timers(OPTIMIZER_STEP_TIMER).start()
                self._optimizer_step(i)

                # Disabled, this is not currently working
                #from deepspeed.ops.adam import DeepSpeedCPUAdam
                #if not (type(self.optimizer) == DeepSpeedCPUAdam and self.dtype == torch.half):
                #    bit16_partitions = self.parallel_partitioned_bit16_groups[i]
                #    fp32_partition = self.single_partition_of_fp32_groups[i]
                #    bit16_partitions[partition_id].data.copy_(fp32_partition.data)
                bit16_partitions = self.parallel_partitioned_bit16_groups[i]
                fp32_partition = self.single_partition_of_fp32_groups[i]
                bit16_partition_buffer = self.param_buffer_of_bit16_for_cpu_offload_groups[i]
                bit16_partition_buffer.data.copy_(fp32_partition.data)
                bit16_partitions[partition_id].data.copy_(bit16_partition_buffer.data, non_blocking=True)
                self._release_preflattened_grad_buffers(i)
                self.averaged_gradients[i] = None

                self.timers(OPTIMIZER_STEP_TIMER).stop()
            else:
                # free gradients for all the parameters that are not updated by this process(ZeRO stage2)
                self.free_grad_in_param_list(self.params_not_in_partition[i])

                # create a flat gradients for parameters updated by this process
                # If we are last partition, ensure we have same size grads and partition size, if not pad with zero tensors
                flat_grad_partition = self._get_preflattened_grad_partition(i)
                if flat_grad_partition is not None:
                    assert flat_grad_partition.numel() == self.partition_size[i], \
                        "Pre-flattened gradient partition has different number of elements than partition size {} {} {} {}".format(
                            flat_grad_partition.numel(), self.partition_size[i], i, partition_id)
                if flat_grad_partition is None:
                    if partition_id == dist.get_world_size(group=self.real_dp_process_group[i]) - 1:
                        flat_grad_partition = self.flatten_dense_tensors_aligned(self.averaged_gradients[i],
                                                                                 int(self.partition_size[i]))
                    else:
                        flat_grad_partition = self.flatten(self.averaged_gradients[i])
                single_grad_partition = flat_grad_partition.to(self.master_weights_and_grads_dtype)
                del flat_grad_partition
                if self._muon_update_lacks_loss_scale(i):
                    single_grad_partition.mul_(self.loss_scale)
                assert single_grad_partition.numel() == self.partition_size[i], \
                    "averaged gradients have different number of elements that partition size {} {} {} {}".format(
                        single_grad_partition.numel(), self.partition_size[i], i, partition_id)

                # release all the gradient since we have already created a necessary copy in dp_grad_partition(ZeRO stage2)
                self.free_grad_in_param_list(self.params_in_partition[i])

                self._release_preflattened_grad_buffers(i)
                self.averaged_gradients[i] = None
                self.all_grad_tensors[i] = None
                self.unscale_and_clip_grads([single_grad_partition], scaled_global_grad_norm)

                self.timers(OPTIMIZER_GRADIENTS_TIMER).stop()

                # Step 3:- run the optimizer if no offloading
                self.timers(OPTIMIZER_STEP_TIMER).start()
                self._step_master_partition(i, partition_id, single_grad_partition)
                del single_grad_partition
                self.timers(OPTIMIZER_STEP_TIMER).stop()

        see_memory_usage('After optimizer before all-gather')
        if self.cpu_offload:
            self.reset_cpu_buffers()

        self.timers(OPTIMIZER_ALLGATHER_TIMER).start()
        # Gather the updated weights from everyone.
        # Then all partitions of the model parameters are updated and ready for next round forward.
        all_gather_dp_groups(groups_flat=self.bit16_groups_flat,
                             partitioned_param_groups=self.parallel_partitioned_bit16_groups,
                             dp_process_group=self.real_dp_process_group,
                             start_alignment_factor=self.nccl_start_alignment_factor,
                             allgather_bucket_size=self.allgather_bucket_size)
        self.timers(OPTIMIZER_ALLGATHER_TIMER).stop()

        # TODO: we probably don't need this? just to be safe
        for i in range(len(self.bit16_groups)):
            self._update_model_bit16_weights(i)

        self.timers.log(OPTIMIZER_TIMERS)
        see_memory_usage('After zero_optimizer step')

        return

    @torch.no_grad()
    def update_lp_params(self):
        for i, (bit16_partitions, fp32_partition) in enumerate(
                zip(self.parallel_partitioned_bit16_groups, self.single_partition_of_fp32_groups)):
            partition_id = dist.get_rank(group=self.real_dp_process_group[i])
            # With remainders the bf16 partition already is the upper half of the master weights.
            if not self.store_param_remainders:
                bit16_partitions[partition_id].copy_(fp32_partition)

        all_gather_dp_groups(groups_flat=self.bit16_groups_flat,
                             partitioned_param_groups=self.parallel_partitioned_bit16_groups,
                             dp_process_group=self.real_dp_process_group,
                             start_alignment_factor=self.nccl_start_alignment_factor,
                             allgather_bucket_size=self.allgather_bucket_size)

    def _average_expert_grad_norms(self, norm_groups):
        for i, norm in enumerate(norm_groups):
            if self.is_moe_param_group[i] and not self._is_folded_expert_group(i):
                scaled_norm_tensor = norm * 1.0 / dist.get_world_size(group=self.real_dp_process_group[i])
                if self.device == 'cpu':
                    scaled_norm_tensor = scaled_norm_tensor.to(get_accelerator().current_device_name())
                dist.all_reduce(scaled_norm_tensor, group=self.real_dp_process_group[i])
                norm_groups[i] = scaled_norm_tensor.to(self.device)

    def unscale_and_clip_grads(self, grad_groups_flat, total_norm):
        if self.clip_grad == 0.0 and self.loss_scale == 1.0:
            return

        # compute combined scale factor for this group
        combined_scale = self.loss_scale
        if self.clip_grad > 0.:
            clip_norm = total_norm
            # step() rejects invalid norms; keep direct callers from interpreting
            # the negative sentinel as a finite clipping magnitude.
            if is_invalid_grad_norm(clip_norm):
                clip_norm = torch.tensor(float("inf"), dtype=torch.float, device=self.device)
            # norm is in fact norm*scale
            clip = ((clip_norm / self.loss_scale) + 1e-6) / self.clip_grad
            clip = torch.clamp(clip, min=1.0)
            combined_scale = clip * self.loss_scale

        for grad in grad_groups_flat:
            if isinstance(grad, list):
                sub_partitions = grad
                for g in sub_partitions:
                    g.data.mul_(1. / combined_scale)
            else:
                grad.data.mul_(1. / combined_scale)

    def _check_overflow(self, partition_gradients=True):
        self.overflow = self.has_overflow(partition_gradients)

    # `params` is a list / generator of torch.Variable
    def has_overflow_serial(self, params):
        invalid_grad_count = torch.zeros([1], dtype=torch.float, device=get_accelerator().current_device_name())
        for p in params:
            if p.grad is not None:
                invalid_grad_count += self._has_inf_or_nan(p.grad)
        return invalid_grad_count.bool()

    def has_overflow_partitioned_grads_serial(self):
        invalid_grad_count = torch.zeros([1], dtype=torch.float, device=get_accelerator().current_device_name())
        for i in range(len(self.bit16_groups)):
            for j, grad in enumerate(self.averaged_gradients[i]):
                if grad is not None:
                    invalid_grad_count += self._has_inf_or_nan(grad)
        return invalid_grad_count.bool()

    def has_overflow(self, partition_gradients=True):
        overflow = self.local_overflow if self.cpu_offload else self.has_overflow_partitioned_grads_serial()
        overflow_gpu = overflow.byte().to(get_accelerator().current_device_name())

        dist.all_reduce(overflow_gpu, op=dist.ReduceOp.MAX, group=self.dp_process_group)

        # Since each model parallel GPU carries only part of the model,
        # make sure overflow flag is synced across all the model parallel GPUs
        self._model_parallel_all_reduce(tensor=overflow_gpu, op=dist.ReduceOp.MAX)

        overflow = overflow_gpu[0].item()
        return bool(overflow)

    # `x` is a torch.Tensor
    @staticmethod
    def _has_inf_or_nan(x, j=None):
        return has_inf_or_nan(x)

    def setup_buckets(self):
        if not self.ready_for_gradients:
            self.micro_step_id += 1

            if self.contiguous_gradients:
                for _, bucket in self.ipg_buckets.items():
                    bucket.buffer.clear()

                    # ZeRO-1 stages the fp32 accumulator; ZeRO-2 keeps low-precision staging
                    # and stores the fp32 communication result in the owned partition.
                    buf_0 = torch.empty(int(self.reduce_bucket_size),
                                        dtype=self._gradient_reduction_buffer_dtype(),
                                        device=get_accelerator().current_device_name())
                    bucket.buffer.append(buf_0)
                    bucket.index = 0

                # Use double buffers to avoid data access conflict when overlap_comm is enabled.
                if self.overlap_comm:
                    for _, bucket in self.ipg_buckets.items():
                        buf_1 = torch.empty(int(self.reduce_bucket_size),
                                            dtype=self._gradient_reduction_buffer_dtype(),
                                            device=get_accelerator().current_device_name())
                        bucket.buffer.append(buf_1)

                if self._gradient_stream_safety_enabled() and not get_accelerator().resolves_data_dependency():
                    # The allocator may reuse a block that still has work queued on this stream: order first writes.
                    allocated = get_accelerator().Event()
                    allocated.record(get_accelerator().current_stream())
                    for bucket in self.ipg_buckets.values():
                        bucket.reuse_events = dict.fromkeys(range(len(bucket.buffer)), allocated)

            self.ready_for_gradients = True

    def backward_epilogue(self, *args, **kwargs):
        # Only for Stage 1, Mode 2
        if self.use_grad_accum_attribute:
            self.fill_grad_accum_attribute()

    def check_overflow(self, partition_gradients=True):
        self._check_overflow(partition_gradients)

    def _update_scale(self, has_overflow=False):
        self.loss_scaler.update_scale(has_overflow)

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

    # Promote loss scale so it can be retrieved or set via "fp16_optimizer_instance.loss_scale"
    def _get_loss_scale(self):
        if self.custom_loss_scaler:
            return self.external_loss_scale
        else:
            return self.loss_scaler.cur_scale

    def _set_loss_scale(self, value):
        self.loss_scaler.cur_scale = value

    loss_scale = property(_get_loss_scale, _set_loss_scale)
    cur_scale = property(_get_loss_scale, _set_loss_scale)

    def _fp32_master_partitions(self):
        """The fp32 master partitions as checkpoints store them; rebuilt on the CPU when kept as remainders."""
        if not self.store_param_remainders:
            return self.single_partition_of_fp32_groups
        return [
            rebuild_fp32_master(bf16.data,
                                remainder,
                                out=torch.empty(bf16.numel(), dtype=torch.float32, device=torch.device('cpu')))
            for bf16, remainder in zip(self.single_partition_of_fp32_groups, self.param_remainder_groups)
        ]

    def _load_fp32_master_partition(self, group_no, fp32_partition):
        current = self.single_partition_of_fp32_groups[group_no]
        if self.store_param_remainders:
            split_fp32_master(fp32_partition, current.data, self.param_remainder_groups[group_no])
        else:
            current.data.copy_(fp32_partition.data)

    def _restore_param_remainder_optimizer_state_dtypes(self, optimizer_state):
        # Optimizer.load_state_dict casts floating-point state to its parameter's dtype. Here the parameter is the
        # bf16 half of the master weights, while Adam keeps its moments in fp32: put back the saved values.
        for group, saved_group in zip(self.optimizer.param_groups, optimizer_state['param_groups']):
            for param, param_id in zip(group['params'], saved_group['params']):
                for key, value in optimizer_state['state'].get(param_id, {}).items():
                    if torch.is_tensor(value) and value.is_floating_point() and key != 'step':
                        self.optimizer.state[param][key] = value.to(device=param.device, dtype=value.dtype)

    # Return group tensor after removing paddings that are added for alignment to DP world size.
    # This method works on the assumption that each group contains a single flattened tensor.
    def _get_groups_without_padding(self, groups_with_padding):
        groups_without_padding = []
        for i, group in enumerate(groups_with_padding):
            lean_length = group.numel() - self.groups_padding[i]
            groups_without_padding.append(group[:lean_length])

        return groups_without_padding

    # Return optimizer state after removing paddings that are added for alignment.
    def _get_state_without_padding(self, state_with_padding, padding):
        lean_state = {}
        for key, value in state_with_padding.items():
            if torch.is_tensor(value) and value.dim() > 0:
                lean_length = value.numel() - padding
                lean_state[key] = value[:lean_length]
            else:
                lean_state[key] = value

        return lean_state

    # Return base optimizer states.
    # This method assumes that each param group contains a single flattened tensor.
    def _get_base_optimizer_state(self):
        optimizer_groups_state = []
        for i, group in enumerate(self.optimizer.param_groups):
            p = group['params'][0]
            lean_optimizer_state = self._get_state_without_padding(self.optimizer.state[p], self.groups_padding[i])
            optimizer_groups_state.append(lean_optimizer_state)

        return optimizer_groups_state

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
        state_dict[LOSS_SCALER] = self.loss_scaler
        state_dict['dynamic_loss_scale'] = self.dynamic_loss_scale
        state_dict['overflow'] = self.overflow
        state_dict[CLIP_GRAD] = self.clip_grad

        if self.elastic_checkpoint:
            state_dict[BASE_OPTIMIZER_STATE] = self._get_base_optimizer_state()

            if "step" in self.optimizer.param_groups[0]:
                # Assuming "step" is the only item that changes through training iterations
                assert all(group["step"] == self.optimizer.param_groups[0]["step"]
                           for group in self.optimizer.param_groups), "All param groups must have the same step value"
                state_dict[BASE_OPTIMIZER_STATE_STEP] = self.optimizer.param_groups[0]["step"]
        else:
            state_dict[BASE_OPTIMIZER_STATE] = self.optimizer.state_dict()

        # Remove paddings for DP alignment to enable loading for other alignment values
        fp32_groups_without_padding = self._get_groups_without_padding(self._fp32_master_partitions())
        state_dict[SINGLE_PARTITION_OF_FP32_GROUPS] = fp32_groups_without_padding

        state_dict[
            ZERO_STAGE] = ZeroStageEnum.gradients if self.partition_gradients else ZeroStageEnum.optimizer_states
        state_dict[GROUP_PADDINGS] = self.groups_padding
        state_dict[PARAM_ALIGNMENT_PADDINGS] = self.round_robin_bit16_padding
        state_dict[PARTITION_COUNT] = self.partition_count

        state_dict[DS_VERSION] = version
        state_dict[PARAM_SLICE_MAPPINGS] = self._param_slice_mappings

        autotp_uc_info = self._get_universal_checkpoint_info()
        if autotp_uc_info is not None:
            state_dict[UNIVERSAL_CHECKPOINT_INFO] = autotp_uc_info

        return state_dict

    def _checkpoint_group_state_dicts(self, all_state_dict, group_id):
        group_state_dicts = all_state_dict
        if self.is_moe_group(self.optimizer.param_groups[group_id]):
            ranks = self.get_ep_ranks(group_name=self.optimizer.param_groups[group_id]['name'])
            group_state_dicts = [all_state_dict[rank] for rank in ranks]
        return group_state_dicts

    def _expand_unpadded_flat_group(self, compact_group, group_id):
        compact_group = compact_group.view(-1)
        pieces = []
        offset = 0
        for param, padding in zip(self.round_robin_bit16_groups[group_id], self.round_robin_bit16_padding[group_id]):
            numel = param.numel()
            pieces.append(compact_group.narrow(0, offset, numel))
            offset += numel
            if padding:
                pieces.append(torch.zeros(padding, dtype=compact_group.dtype, device=compact_group.device))

        assert offset == sum(param.numel() for param in self.round_robin_bit16_groups[group_id])
        padded_group = self.flatten(pieces)
        target_numel = self.bit16_groups_flat[group_id].numel()
        if padded_group.numel() < target_numel:
            padded_group = self.flatten([
                padded_group,
                torch.zeros(target_numel - padded_group.numel(), dtype=padded_group.dtype, device=padded_group.device)
            ])
        assert padded_group.numel() == target_numel
        return padded_group

    def _redistribute_unpadded_partition(self, local_partition, group_id):
        process_group = self.real_dp_process_group[group_id]
        rank = dist.get_rank(group=process_group)
        world_size = dist.get_world_size(group=process_group)
        old_partition_size = local_partition.numel()
        new_partition_size = self.bit16_groups_flat[group_id].numel() // world_size

        send_layout = [[] for _ in range(world_size)]
        recv_layout = [[] for _ in range(world_size)]
        old_param_offset = 0
        for param, new_param_offset in zip(self.round_robin_bit16_groups[group_id],
                                           self.round_robin_bit16_offsets[group_id]):
            param_offset = 0
            while param_offset < param.numel():
                old_global_offset = old_param_offset + param_offset
                new_global_offset = new_param_offset + param_offset
                src_rank = old_global_offset // old_partition_size
                dst_rank = new_global_offset // new_partition_size
                count = min(param.numel() - param_offset, (src_rank + 1) * old_partition_size - old_global_offset,
                            (dst_rank + 1) * new_partition_size - new_global_offset)

                if src_rank == rank:
                    send_layout[dst_rank].append((old_global_offset - rank * old_partition_size, count))
                if dst_rank == rank:
                    recv_layout[src_rank].append((new_global_offset - rank * new_partition_size, count))
                param_offset += count
            old_param_offset += param.numel()

        source = local_partition.view(-1).to(get_accelerator().current_device_name())
        send_parts = [source.narrow(0, offset, count) for rank_layout in send_layout for offset, count in rank_layout]
        send_buffer = self.flatten(send_parts) if send_parts else source.new_empty(0)
        input_split_sizes = [sum(count for _, count in rank_layout) for rank_layout in send_layout]
        output_split_sizes = [sum(count for _, count in rank_layout) for rank_layout in recv_layout]
        recv_buffer = source.new_empty(sum(output_split_sizes))
        dist.all_to_all_single(recv_buffer,
                               send_buffer,
                               output_split_sizes=output_split_sizes,
                               input_split_sizes=input_split_sizes,
                               group=process_group)

        output = source.new_zeros(new_partition_size)
        recv_offset = 0
        for rank_layout in recv_layout:
            for output_offset, count in rank_layout:
                output.narrow(0, output_offset, count).copy_(recv_buffer.narrow(0, recv_offset, count))
                recv_offset += count
        assert recv_offset == recv_buffer.numel()
        return output.to(local_partition.device)

    def _restore_from_unpadded_local_fp32_weights(self, current_rank_sd):
        for i, current in enumerate(self.single_partition_of_fp32_groups):
            saved = current_rank_sd[SINGLE_PARTITION_OF_FP32_GROUPS][i]
            padding = current_rank_sd[GROUP_PADDINGS][i]
            old_partition = _pad_tensor_by_size(saved, padding, saved.dtype, saved.device)
            self._load_fp32_master_partition(i, self._redistribute_unpadded_partition(old_partition, i))

    def _restore_from_unpadded_fp32_weights(self, all_state_dict):
        for i, current in enumerate(self.single_partition_of_fp32_groups):
            group_state_dicts = self._checkpoint_group_state_dicts(all_state_dict, i)
            compact_group = self.flatten([sd[SINGLE_PARTITION_OF_FP32_GROUPS][i] for sd in group_state_dicts])
            padded_group = self._expand_unpadded_flat_group(compact_group, i)
            partition_id = dist.get_rank(group=self.real_dp_process_group[i])
            self._load_fp32_master_partition(i, self.get_data_parallel_partitions(padded_group, i)[partition_id])

    def _convert_unpadded_rigid_optimizer_state(self, current_rank_sd):
        saved_optimizer_state = current_rank_sd[BASE_OPTIMIZER_STATE]
        converted_state = {
            'state': {},
            'param_groups': [{
                **group, 'params': list(group['params'])
            } for group in saved_optimizer_state['param_groups']]
        }

        for i, param_group in enumerate(saved_optimizer_state['param_groups']):
            param_id = param_group['params'][0]
            saved_state = saved_optimizer_state['state'].get(param_id, {})
            converted_param_state = {}
            saved_partition = current_rank_sd[SINGLE_PARTITION_OF_FP32_GROUPS][i]
            saved_partition_size = saved_partition.numel() + current_rank_sd[GROUP_PADDINGS][i]

            for key, value in saved_state.items():
                if torch.is_tensor(value) and value.shape == torch.Size([saved_partition_size]):
                    converted_param_state[key] = self._redistribute_unpadded_partition(value, i)
                else:
                    converted_param_state[key] = value
            converted_state['state'][param_id] = converted_param_state

        return converted_state

    # Restore base optimizer fp32 weights from elastic checkpoint by:
    # 1) Merging fp32 weights from checkpoints of all partitions
    # 2) Extracting fp32 weights for current partition from merged weights
    # 3) Using extracted weights to update base optimizer weights directly.
    def _restore_from_elastic_fp32_weights(self, all_state_dict, unpadded_layout=False):
        merged_single_partition_of_fp32_groups = []

        for i in range(len(self.single_partition_of_fp32_groups)):
            partition_id = dist.get_rank(group=self.real_dp_process_group[i])
            group_state_dicts = self._checkpoint_group_state_dicts(all_state_dict, i)
            merged_partitions = [sd[SINGLE_PARTITION_OF_FP32_GROUPS][i] for sd in group_state_dicts]
            if unpadded_layout:
                flat_merged_partitions = self._expand_unpadded_flat_group(self.flatten(merged_partitions), i)
            else:
                flat_merged_partitions = self.flatten_dense_tensors_aligned(
                    merged_partitions,
                    self.nccl_start_alignment_factor * dist.get_world_size(group=self.real_dp_process_group[i]))
            dp_partitions = self.get_data_parallel_partitions(flat_merged_partitions, i)
            merged_single_partition_of_fp32_groups.append(dp_partitions[partition_id])

        for i, saved in enumerate(merged_single_partition_of_fp32_groups):
            self._load_fp32_master_partition(i, saved)

    # Restore base optimizer fp32 weights from ZeRO fp16 or bfloat16 weights
    def _restore_from_bit16_weights(self):
        for group_id, (bit16_partitions, fp32_partition) in enumerate(
                zip(self.parallel_partitioned_bit16_groups, self.single_partition_of_fp32_groups)):
            partition_id = dist.get_rank(group=self.real_dp_process_group[group_id])
            if self.store_param_remainders:
                # The bf16 partition already is the upper half; the master becomes exactly the bf16 weights.
                self.param_remainder_groups[group_id].zero_()
            else:
                fp32_partition.data.copy_(bit16_partitions[partition_id].data)

    # Refresh the fp32 master params from the fp16 or bfloat16 copies.
    def refresh_fp32_params(self):
        self._restore_from_bit16_weights()

    # Extract optimizer state for current partition from merged states of all partitions
    def _partition_base_optimizer_state(self,
                                        state_key,
                                        all_partition_states,
                                        group_id,
                                        unpadded_layout=False,
                                        is_partition_state=True):
        partition_id = dist.get_rank(group=self.real_dp_process_group[group_id])
        alignment = self.nccl_start_alignment_factor * dist.get_world_size(group=self.real_dp_process_group[group_id])
        if torch.is_tensor(all_partition_states[0]):
            if not is_partition_state:
                return all_partition_states[0]
            if unpadded_layout:
                flat_merged_partitions = self._expand_unpadded_flat_group(self.flatten(all_partition_states), group_id)
            else:
                flat_merged_partitions = self.flatten_dense_tensors_aligned(all_partition_states, alignment)
            dp_partitions = self.get_data_parallel_partitions(flat_merged_partitions, group_id)
            return dp_partitions[partition_id]
        else:
            # Assume non-tensor states are not partitioned and equal across ranks, so return first one
            return all_partition_states[0]

    def _restore_step_from_elastic_checkpoint(self, all_state_dict):
        assert BASE_OPTIMIZER_STATE_STEP in all_state_dict[0]
        assert all(sd[BASE_OPTIMIZER_STATE_STEP] == all_state_dict[0][BASE_OPTIMIZER_STATE_STEP]
                   for sd in all_state_dict), "State dicts of all partitions must have the same step value"
        return all_state_dict[0][BASE_OPTIMIZER_STATE_STEP]

    def _restore_base_optimizer_state(self, base_optimizer_group_states, base_optimizer_state_step, group_paddings):
        if type(base_optimizer_group_states) == dict:
            base_optimizer_group_states = base_optimizer_group_states['state']

        saved_keys = base_optimizer_group_states[0].keys()

        for i, group in enumerate(self.optimizer.param_groups):
            p = group['params'][0]
            padding = 0 if group_paddings is None else group_paddings[i]
            for key in saved_keys:
                saved = base_optimizer_group_states[i][key]

                if torch.is_tensor(saved):
                    if key in self.optimizer.state[p]:
                        dst_tensor = self.optimizer.state[p][key]
                        src_tensor = _get_padded_tensor(saved, dst_tensor.numel())
                        self.optimizer.state[p][key].data.copy_(src_tensor.data)
                    else:
                        self.optimizer.state[p][key] = _pad_tensor_by_size(
                            saved, padding, torch.float32,
                            torch.device('cpu') if self.cpu_offload else self.device)
                else:
                    self.optimizer.state[p][key] = saved

        for param_group in self.optimizer.param_groups:
            param_group['step'] = base_optimizer_state_step

    def get_ep_ranks(self, rank=0, group_name=None):
        from deepspeed.utils import groups
        expert_parallel_size_ = groups._get_expert_parallel_world_size(group_name)
        world_size = groups._get_data_parallel_world_size()
        rank = groups._get_expert_parallel_rank(group_name)
        ranks = range(rank, world_size, expert_parallel_size_)
        return list(ranks)

    # Restore base optimizer state from elastic checkpoint by
    # 1) Merging optimizer state from checkpoints of all partitions
    # 2) Extracting optimizer state for current partition from the merged state
    # 3) Using the extracted value to directly update the base optimizer.
    def _restore_elastic_base_optimizer_state(self, all_state_dict, unpadded_layout=False):
        base_optimizer_group_states = []
        for i in range(len(self.optimizer.param_groups)):
            partition_states = {}
            group_state_dicts = all_state_dict

            if self.is_moe_group(self.optimizer.param_groups[i]):
                ranks = self.get_ep_ranks(group_name=self.optimizer.param_groups[i]['name'])
                group_state_dicts = [all_state_dict[rank] for rank in ranks]

            all_partition_group_states = [sd[BASE_OPTIMIZER_STATE][i] for sd in group_state_dicts]

            for key in all_partition_group_states[0].keys():
                all_partition_states = [all_states[key] for all_states in all_partition_group_states]
                is_partition_state = all(
                    torch.is_tensor(state) and state.shape == sd[SINGLE_PARTITION_OF_FP32_GROUPS][i].shape
                    for state, sd in zip(all_partition_states, group_state_dicts))
                partition_states[key] = self._partition_base_optimizer_state(key,
                                                                             all_partition_states,
                                                                             i,
                                                                             unpadded_layout=unpadded_layout,
                                                                             is_partition_state=is_partition_state)
            base_optimizer_group_states.append(partition_states)

        self._restore_base_optimizer_state(base_optimizer_group_states,
                                           self._restore_step_from_elastic_checkpoint(all_state_dict), None)

    def load_state_dict(self,
                        state_dict_list,
                        load_optimizer_states=True,
                        load_from_fp32_weights=False,
                        checkpoint_folder=None,
                        load_serial=None,
                        param_shapes=None):
        self._wait_for_offload_copies()
        if checkpoint_folder:
            self._load_universal_checkpoint(checkpoint_folder, load_optimizer_states, load_from_fp32_weights)
        else:
            self._load_legacy_checkpoint(state_dict_list, load_optimizer_states, load_from_fp32_weights)

    def _load_universal_checkpoint(self, checkpoint_folder, load_optimizer_states, load_from_fp32_weights):
        self.load_hp_checkpoint_state_from_checkpoint_dir("bit16_groups",
                                                          checkpoint_folder,
                                                          load_optimizer_states=load_optimizer_states)

    def _load_global_state(self, sd):
        self.loss_scaler = sd.get(LOSS_SCALER, self.loss_scaler)
        self.dynamic_loss_scale = sd.get('dynamic_loss_scale', self.dynamic_loss_scale)
        self.overflow = sd.get('overflow', self.overflow)
        checkpoint_clip_grad = sd.get(CLIP_GRAD, self.clip_grad)
        if not self.compute_grad_norm and checkpoint_clip_grad > 0.0:
            raise ValueError("Cannot load a checkpoint with gradient clipping into "
                             "zero_optimization.compute_grad_norm=false")
        self.clip_grad = checkpoint_clip_grad

        ckpt_version = sd.get(DS_VERSION, False)
        assert ckpt_version, "Empty ds_version in checkpoint, not clear how to proceed"
        ckpt_version = pkg_version.parse(ckpt_version)

        # zero stage 1 mode
        if not self.partition_gradients:
            required_version = pkg_version.parse("0.3.17")
            error_str = f"ZeRO stage 1 changed in {required_version} and is not backwards compatible " \
                "with older stage 1 checkpoints. If you'd like to load an old ZeRO-1 checkpoint " \
                "please use an older version of DeepSpeed (<= 0.5.8) and set 'legacy_stage1': true in your zero config json."
            assert required_version <= ckpt_version, f"Old version: {ckpt_version} {error_str}"

    def _load_legacy_checkpoint(self, state_dict_list, load_optimizer_states=True, load_from_fp32_weights=False):
        r"""Loading ZeRO checkpoint

        Arguments:
            state_dict_list: List of all saved ZeRO checkpoints, one for each saved partition.
                Note that the number of saved partitions may differ from number of loading partitions to support
                changing GPU count, specifically DP world size, between saving and loading checkpoints.
            load_optimizer_states: Boolean indicating whether or not to load base optimizer states
            load_from_fp32_weights: Boolean indicating whether to initialize fp32 master weights from fp32
            copies in checkpoints (no precision loss) or from model's fp16 copies (with precision loss).
        """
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
        dp_rank = dist.get_rank(group=self.dp_process_group)
        dp_size_changed = len(state_dict_list) != dist.get_world_size(group=self.dp_process_group)
        # A resized load reads every saved partition, so this entry only supplies shared metadata.
        current_rank_sd = state_dict_list[0 if dp_size_changed else dp_rank]
        ckpt_is_rigid = isinstance(current_rank_sd[BASE_OPTIMIZER_STATE], dict)
        if dp_size_changed and (load_optimizer_states or ckpt_is_rigid):
            raise ZeRORuntimeException(
                f"The checkpoint being loaded has {len(state_dict_list)} ZeRO partitions but the current DP world "
                f"size is {dist.get_world_size(group=self.dp_process_group)}. Only fp32 weights saved with "
                "zero_optimization.elastic_checkpoint=true can be repartitioned, and only without optimizer states.")
        if load_optimizer_states:
            self._load_global_state(current_rank_sd)

        has_param_alignment_layout = PARAM_ALIGNMENT_PADDINGS in current_rank_sd
        unpadded_layout = (not has_param_alignment_layout
                           and any(any(group_padding) for group_padding in self.round_robin_bit16_padding))
        incompatible_param_layout = (has_param_alignment_layout
                                     and current_rank_sd[PARAM_ALIGNMENT_PADDINGS] != self.round_robin_bit16_padding)
        if incompatible_param_layout and (load_optimizer_states or load_from_fp32_weights):
            raise RuntimeError("The ZeRO checkpoint parameter-alignment layout does not match the current "
                               "zero_optimization.parameter_alignment setting. Load with the setting used to save "
                               "the checkpoint, or use load_module_only=True for a module-only warm start.")

        # padding is always at the last rank/partition
        # if DP=1024 and param-group elems=16 -> padding will be 1024-16 across all but one rank
        # scenario-1 (shrink): saving w. 4 gpus -> loading w. 2 gpus
        # scenario-2 (expand): saving w. 2 gpus -> loading w. 4 gpus
        # if load_optimizer_states:
        #     if new_dp_size:
        #         self.strip_padding()
        #         self.add_padding_w_new_dp_size()
        #     self.optimizer.load_state_dict(current_rank_sd[BASE_OPTIMIZER_STATE])

        if load_optimizer_states:
            if ckpt_is_rigid:
                # loading rigid ckpt into either rigid or elastic exec
                optimizer_state = (self._convert_unpadded_rigid_optimizer_state(current_rank_sd)
                                   if unpadded_layout else current_rank_sd[BASE_OPTIMIZER_STATE])
                self.optimizer.load_state_dict(optimizer_state)
                if self.store_param_remainders:
                    self._restore_param_remainder_optimizer_state_dtypes(optimizer_state)
            elif unpadded_layout:
                self._restore_elastic_base_optimizer_state(state_dict_list, unpadded_layout=True)
            elif self.elastic_checkpoint:
                # loading elastic into elastic exec
                self._restore_elastic_base_optimizer_state(state_dict_list)
            else:
                # loading an elastic checkpoint into rigid exec
                self._restore_base_optimizer_state(current_rank_sd[BASE_OPTIMIZER_STATE],
                                                   current_rank_sd[BASE_OPTIMIZER_STATE_STEP],
                                                   current_rank_sd[GROUP_PADDINGS])

        # At this point, the optimizer's references to the model's fp32 parameters are up to date.
        # The optimizer's hyperparameters and internal buffers are also up to date.
        # However, the fp32 master copies of the model's fp16 params stored by the optimizer are still
        # out of date.  There are two options.
        # 1:  Refresh the master params from the model's fp16 params.
        # This requires less storage but incurs precision loss.
        # 2:  Save and restore the fp32 master copies separately.
        # We choose option 1 if changing DP degree and option 2 otherwise.
        #
        # Pytorch Optimizer.load_state_dict casts saved buffers (e.g. momentum) to the type and device
        # of their associated parameters, because it's possible those buffers might not exist yet in
        # the current optimizer instance.  In our case, as long as the current FP16_Optimizer has been
        # constructed in the same way as the one whose state_dict we are loading, the same master params
        # are guaranteed to exist, so we can just copy_() from the saved master params.

        if load_from_fp32_weights:
            # option 2 from above
            if unpadded_layout and ckpt_is_rigid:
                self._restore_from_unpadded_local_fp32_weights(current_rank_sd)
            elif unpadded_layout:
                self._restore_from_unpadded_fp32_weights(state_dict_list)
            elif not ckpt_is_rigid and (self.elastic_checkpoint or dp_size_changed):
                self._restore_from_elastic_fp32_weights(state_dict_list)
            else:
                # For non-elastic checkpoint, simply copying from saved weights of current rank is sufficient.
                for i, (current, saved) in enumerate(
                        zip(self.single_partition_of_fp32_groups, current_rank_sd[SINGLE_PARTITION_OF_FP32_GROUPS])):
                    src_tensor = _get_padded_tensor(saved, current.numel())
                    self._load_fp32_master_partition(i, src_tensor)
        else:
            # option 1 from above
            self._restore_from_bit16_weights()

        if load_optimizer_states:
            self._link_all_hp_params()
            self._relink_hp_params_optimizer_state()

    def _clear_hp_buffer_references(self):
        """
        Clear all references that might prevent GPU memory release when offloading HP params.
        This includes gradient views, HP mapping fragments, and optimizer state fragments.
        """
        # Clear gradient references in offload_gradient_dict
        if hasattr(self, 'offload_gradient_dict'):
            for param_group_index in self.offload_gradient_dict:
                if self.offload_gradient_dict[param_group_index] is not None:
                    self.offload_gradient_dict[param_group_index].clear()

        # Clear gradient buffers attached to HP params
        for i, buf in enumerate(self.single_partition_of_fp32_groups):
            if hasattr(buf, 'grad') and buf.grad is not None:
                buf.grad = None

        # Clear HP mapping references in model parameters
        for i, param_group in enumerate(self.bit16_groups):
            for param in param_group:
                if hasattr(param, '_hp_mapping') and param._hp_mapping is not None:
                    # Clear the fragment references that point to GPU buffers
                    if hasattr(param._hp_mapping, 'hp_fragment'):
                        param._hp_mapping.hp_fragment = None
                    if hasattr(param._hp_mapping, 'optim_fragment') and param._hp_mapping.optim_fragment is not None:
                        param._hp_mapping.optim_fragment.clear()

        # Force garbage collection to release references
        gc.collect()

    def _clear_lp_params_references(self):
        """
        Clear all references that might prevent GPU memory release when offloading LP params.
        This includes HP mapping lp_fragment references and completely nullifying _hp_mapping.
        """
        # Completely clear HP mapping to break all references to GPU tensors
        for i, param_group in enumerate(self.bit16_groups):
            for param in param_group:
                if hasattr(param, '_hp_mapping') and param._hp_mapping is not None:
                    # Completely nullify _hp_mapping to break all references
                    param._hp_mapping = None

        # Force garbage collection to release references
        gc.collect()

    def offload_states(self,
                       include: Container[OffloadStateTypeEnum] = None,
                       device: OffloadDeviceEnum = OffloadDeviceEnum.cpu,
                       pin_memory: bool = True,
                       non_blocking: bool = False):
        """
        Offload optimizer states from GPU to the specified device (typically CPU).

        Args:
            include (Container[OffloadStateTypeEnum], optional):
                Collection of state types to offload. If None, offloads all supported states.
                Defaults to None.
            device (OffloadDeviceEnum, optional):
                Target device for offloading. Defaults to OffloadDeviceEnum.cpu.
            pin_memory (bool, optional):
                If True, pins data in memory before moving to CPU.
                This can accelerate subsequent CPU-to-GPU transfers. Defaults to True.
            non_blocking (bool, optional):
                If True, attempts to perform offload operations asynchronously. Defaults to False.
        """
        if self.store_param_remainders:
            raise NotImplementedError("offload_states does not support bf16.store_param_remainders")
        device = device.value

        def needs_offload(target):
            return target not in self.offloaded_states and (include is None or target in include)

        # Offload FP32 Master Parameters (HP Params)
        if needs_offload(OffloadStateTypeEnum.hp_params):
            self._clear_hp_buffer_references()
            if pin_memory:
                if not hasattr(self, "hp_params_pin_buffers"):
                    self.hp_params_pin_buffers = [
                        get_accelerator().pin_empty_like(t, device='cpu') for t in self.single_partition_of_fp32_groups
                    ]
                for src_tensor, dest_buf in zip(self.single_partition_of_fp32_groups, self.hp_params_pin_buffers):
                    dest_buf.copy_(src_tensor, non_blocking=non_blocking)
                    src_tensor.data = dest_buf
            else:
                for buf in self.single_partition_of_fp32_groups:
                    buf.data = buf.data.to(device, non_blocking=non_blocking)

            self.offloaded_states.add(OffloadStateTypeEnum.hp_params)

        # Offload FP16/BF16 Model Parameters (LP Params)
        if needs_offload(OffloadStateTypeEnum.lp_params):
            self._clear_lp_params_references()
            for group in self.bit16_groups:
                for param in group:
                    set_tensor_data(param, torch.empty(0, dtype=param.dtype, device=param.device))
            for group_partitions in self.parallel_partitioned_bit16_groups:
                group_partitions.clear()

            if pin_memory:
                if not hasattr(self, "lp_params_pin_buffers"):
                    self.lp_params_pin_buffers = [
                        get_accelerator().pin_empty_like(t, device='cpu') for t in self.bit16_groups_flat
                    ]
                for src_tensor, dest_buf in zip(self.bit16_groups_flat, self.lp_params_pin_buffers):
                    dest_buf.copy_(src_tensor, non_blocking=non_blocking)
                    src_tensor.data = dest_buf
            else:
                for buf in self.bit16_groups_flat:
                    buf.data = buf.data.to(device, non_blocking=non_blocking)
            for i in range(len(self.bit16_groups)):
                self._update_model_bit16_weights(i)

            self.offloaded_states.add(OffloadStateTypeEnum.lp_params)

        # Offload Partitioned Gradients (LP Grads)
        if needs_offload(OffloadStateTypeEnum.lp_grads):
            for group_idx in self.averaged_gradients:
                grad_list = self.averaged_gradients.get(group_idx)
                if grad_list is not None:
                    move_flat_partition = getattr(grad_list, "move_flat_partition", None)
                    if callable(move_flat_partition):
                        move_flat_partition(device, non_blocking=non_blocking)
                    else:
                        for grad_tensor in grad_list:
                            if grad_tensor is not None and grad_tensor.device.type != device:
                                grad_tensor.data = grad_tensor.data.to(device, non_blocking=non_blocking)

            self.offloaded_states.add(OffloadStateTypeEnum.lp_grads)

        # Offload Optimizer States
        if needs_offload(OffloadStateTypeEnum.optim_states):
            # The params' optimizer-state fragments are views of the device tensors and would keep them alive.
            for group in self.bit16_groups:
                for param in group:
                    mapping = getattr(param, '_hp_mapping', None)
                    if mapping is not None and mapping.optim_fragment is not None:
                        mapping.optim_fragment.clear()
            offload_optimizer_states(self.optimizer, device, pin_memory=pin_memory, non_blocking=non_blocking)
            self.offloaded_states.add(OffloadStateTypeEnum.optim_states)

        if not non_blocking:
            if get_accelerator().is_available():
                get_accelerator().synchronize()

        gc.collect()
        if get_accelerator().is_available():
            get_accelerator().empty_cache()

    def reload_states(self, non_blocking: bool = False):
        """
        Reload previously offloaded optimizer states from CPU back to GPU.

        Args:
            non_blocking (bool, optional):
                If True, attempts to perform reload operations asynchronously. Defaults to False.
        """
        device = get_accelerator().current_device_name()
        # Host sources of the copies queued below. The native (mlock) backend has
        # no CUDA stream tracking and frees as soon as the last reference drops,
        # unlike the torch pinned allocator, so hold them until after the
        # synchronize at the end of this method.
        pending_host_buffers = []
        # Reloading these states replaces or rebuilds what the params' optimizer-state fragments point to.
        relink_states = {
            OffloadStateTypeEnum.hp_params, OffloadStateTypeEnum.lp_params, OffloadStateTypeEnum.optim_states
        }
        relink_optimizer_state = bool(relink_states & self.offloaded_states)

        # Reload FP32 Master Parameters (HP Params)
        if OffloadStateTypeEnum.hp_params in self.offloaded_states:
            for buf in self.single_partition_of_fp32_groups:
                buf.data = buf.data.to(device, non_blocking=non_blocking)
            if hasattr(self, "hp_params_pin_buffers"):
                pending_host_buffers.append(self.hp_params_pin_buffers)
                del self.hp_params_pin_buffers
            self._link_all_hp_params()
            self.offloaded_states.remove(OffloadStateTypeEnum.hp_params)

        # Reload FP16/BF16 Model Parameters (LP Params)
        if OffloadStateTypeEnum.lp_params in self.offloaded_states:
            for buf in self.bit16_groups_flat:
                buf.data = buf.data.to(device, non_blocking=non_blocking)

            # Reconstruct the parallel partitions now that the flat buffer is back on GPU.
            self.parallel_partitioned_bit16_groups.clear()
            for i, flat_group in enumerate(self.bit16_groups_flat):
                data_parallel_partitions = self.get_data_parallel_partitions(flat_group, i)
                self.parallel_partitioned_bit16_groups.append(data_parallel_partitions)

            for i in range(len(self.bit16_groups)):
                self._update_model_bit16_weights(i)

            if hasattr(self, "lp_params_pin_buffers"):
                pending_host_buffers.append(self.lp_params_pin_buffers)
                del self.lp_params_pin_buffers
            self._link_all_hp_params()
            self.offloaded_states.remove(OffloadStateTypeEnum.lp_params)

        # Reload Partitioned Gradients (LP Grads)
        if OffloadStateTypeEnum.lp_grads in self.offloaded_states:
            for group_idx in self.averaged_gradients:
                grad_list = self.averaged_gradients.get(group_idx)
                if grad_list is not None:
                    move_flat_partition = getattr(grad_list, "move_flat_partition", None)
                    if callable(move_flat_partition):
                        move_flat_partition(device, non_blocking=non_blocking)
                    else:
                        for grad_tensor in grad_list:
                            if grad_tensor is not None and grad_tensor.device.type != device:
                                grad_tensor.data = grad_tensor.data.to(device, non_blocking=non_blocking)

            self.offloaded_states.remove(OffloadStateTypeEnum.lp_grads)

        # Reload Optimizer States
        if OffloadStateTypeEnum.optim_states in self.offloaded_states:
            pending_host_buffers.append(reload_optimizer_states(self.optimizer, device, non_blocking=non_blocking))
            self.offloaded_states.remove(OffloadStateTypeEnum.optim_states)

        if relink_optimizer_state:
            self._relink_hp_params_optimizer_state()

        if non_blocking:
            get_accelerator().synchronize()
        # The copies have completed, so the host sources can be released.
        del pending_host_buffers


def _handle_overflow(cpu_sum, x, i):
    import math
    rank = dist.get_rank()
    if rank == 0:
        t_i = -1
        for v_i, v in enumerate(x.data.contiguous().view(-1)):
            if not math.isfinite(float(v)):
                t_i = v_i
                break
        logger.info(f"rank {rank} detected overflow {cpu_sum} in tensor {i}:{t_i} shape {x.shape}")


def estimate_zero2_model_states_mem_needs(total_params,
                                          num_gpus_per_node=1,
                                          num_nodes=1,
                                          cpu_offload=True,
                                          additional_buffer_factor=1.5):

    total_gpus = num_nodes * num_gpus_per_node

    if cpu_offload:
        gpu_mem = 2 * total_params
        cpu_mem = total_params * max(4 * total_gpus, 16) * additional_buffer_factor
    else:
        # GPU's total_params multipliers: 2 = params_16bit,
        # 18 = 2_grads_16bit + 4_grads_32bit + 4_params_32bit + 8_optimizer_states_32bit(momentum and variance)
        gpu_mem = 2 * total_params + int(18 * total_params / total_gpus)
        cpu_mem = total_params * 4 * num_gpus_per_node * additional_buffer_factor

    return int(cpu_mem), int(gpu_mem)


def model_to_params(model):
    # shared params calculated only once
    total_params = sum(dict((p.data_ptr(), p.numel()) for p in model.parameters()).values())
    return total_params


def estimate_zero2_model_states_mem_needs_all_live(model,
                                                   num_gpus_per_node=1,
                                                   num_nodes=1,
                                                   additional_buffer_factor=1.5):
    """
    Print out estimates on memory usage requirements for ZeRO 2 params, optim states and gradients
    for a given ``model`` and hardware setup.

    If you have an actual model object, use this function and everything will be derived
    automatically.

    If it's a hypothetical model, use ``estimate_zero2_model_states_mem_needs_all_cold`` where you have to pass
    the ``total_params`` explicitly.

    Args:
        - ``model``: ``nn.Module`` object
        - ``num_gpus_per_node``: how many gpus per node (defaults to 1)
        - ``num_nodes``: how many nodes (defaults to 1),
        - ``additional_buffer_factor``: estimation factor (defaults to 1.5):

    """

    total_params = model_to_params(model)

    estimate_zero2_model_states_mem_needs_all_cold(total_params=total_params,
                                                   num_gpus_per_node=num_gpus_per_node,
                                                   num_nodes=num_nodes,
                                                   additional_buffer_factor=additional_buffer_factor)


def estimate_zero2_model_states_mem_needs_all_cold(total_params,
                                                   num_gpus_per_node=1,
                                                   num_nodes=1,
                                                   additional_buffer_factor=1.5):
    """
    Print out estimates on memory usage requirements for ZeRO 2 params, optim states and gradients
    for a given ``model`` and hardware setup.

    If it's a hypothetical model, use this function where you have to pass
    the ``total_params`` and ``largest_layer_params`` explicitly.

    If you have an actual model object, use ``estimate_zero2_model_states_mem_needs_all_live`` and everything
    will be derived automatically.

    Args:
        - ``total_params``: total  model params
        - ``num_gpus_per_node``: how many gpus per node (defaults to 1)
        - ``num_nodes``: how many nodes (defaults to 1),
        - ``additional_buffer_factor``: estimation factor (defaults to 1.5):

    """

    def format_options(cpu_offload):
        enabled = []
        device = f'{OffloadDeviceEnum.cpu:4}' if cpu_offload else "none"
        enabled.append(f"offload_optimizer={device}")
        return ", ".join(enabled)

    nodes_str = "nodes" if num_nodes > 1 else "node"
    gpus_str = "GPUs" if num_gpus_per_node > 1 else "GPU"
    print("Estimated memory needed for params, optim states and gradients for a:\n"
          f"HW: Setup with {num_nodes} {nodes_str}, {num_gpus_per_node} {gpus_str} per node.\n"
          f"SW: Model with {int(total_params/1e6)}M total params.")
    print("  per CPU  |  per GPU |   Options")
    for cpu_offload in [True, False]:
        cpu_mem, gpu_mem = estimate_zero2_model_states_mem_needs(total_params=total_params,
                                                                 num_gpus_per_node=num_gpus_per_node,
                                                                 num_nodes=num_nodes,
                                                                 cpu_offload=cpu_offload,
                                                                 additional_buffer_factor=additional_buffer_factor)

        options_str = format_options(cpu_offload=cpu_offload)
        print(f" {cpu_mem/2**30:7.2f}GB | {gpu_mem/2**30:6.2f}GB | {options_str}")
