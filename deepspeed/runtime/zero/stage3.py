# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import sys
import gc
import collections
import itertools
import re
import socket
from typing import Deque, Dict, Set, List, Container, Optional, NamedTuple, Union
from contextlib import contextmanager
from dataclasses import dataclass, field

from deepspeed import comm as dist
from deepspeed.comm import pg_utils
from deepspeed.utils import groups, z3_leaf_parameter

from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
from deepspeed.runtime.base_optimizer import ZeROOptimizer, place_restored_optimizer_step
from deepspeed.utils import logger
from deepspeed.utils.torch import register_grad_hook, required_torch_version
from deepspeed.utils.pin_memory_tracker import pinned_memory_summary
from deepspeed.runtime.fp16.loss_scaler import CreateLossScaler
from deepspeed.module_inject.auto_ep_folding import apply_folding_correction_to_grad_buffer
from deepspeed.runtime.torch_autocast import get_all_comm_dtypes, sort_dtypes
from deepspeed.runtime.comm.coalesced_collectives import reduce_scatter_coalesced, all_to_all_quant_reduce
from deepspeed.runtime.utils import (combine_grad_norm_groups, count_used_parameters_in_backward,
                                     get_tp_replicated_flat_range, has_inf_or_nan, inf, is_invalid_grad_norm,
                                     is_model_parallel_parameter, is_optimized_parameter, iter_tp_replicated_slices,
                                     mask_nan_or_inf_with_val_inplace, nonfinite_sentinel_for_slices,
                                     validate_muon_tp_replicated_param)
from deepspeed.runtime.zero.partition_parameters import *
from deepspeed.runtime.zero.weight_quantizer import get_weight_quantizer
from deepspeed.runtime.zero.config import ZeroStageEnum
from deepspeed.runtime.zero.offload_config import OffloadDeviceEnum, OffloadStateTypeEnum
from deepspeed.runtime.zero.parameter_offload import DeepSpeedZeRoOffload
import deepspeed.runtime.zenflow.engine_stage3 as zf_engine_stage3
from deepspeed.runtime.zero.utils import (ZeRORuntimeException, agreement_ids, get_mapping_to_flat_buffer, defragment,
                                          get_norm_dtype, is_quantized_partition,
                                          should_quantize_nontrainable_partition, QUANT_SCALE_ATTR)
from deepspeed.runtime.zero.offload_states import (offload_adam_states, reload_adam_states,
                                                   unpin_offloaded_optimizer_states)
from deepspeed.ops.adam import DeepSpeedCPUAdam, FusedAdam
from deepspeed.runtime.swap_tensor.partitioned_param_swapper import PartitionedParamStatus
from deepspeed.runtime.swap_tensor.optimizer_utils import OptimizerSwapper, SwapTensorContext
from deepspeed.runtime.swap_tensor.partitioned_optimizer_swapper import PartitionedOptimizerSwapper
from deepspeed.runtime.swap_tensor.pipelined_optimizer_swapper import PipelinedOptimizerSwapper
from deepspeed.checkpoint.constants import (
    EP_IS_EXPERT_PARAM,
    EP_NUM_EXPERTS,
    OPTIMIZER_STATE_DICT,
    PARAM_GROUPS,
    FP32_FLAT_GROUPS,
    PARAM,
    PARTITION_COUNT,
    VOCAB_TENSOR,
    ZERO_STAGE,
    LOSS_SCALER,
)
from deepspeed.checkpoint.utils import clone_tensors_for_torch_save
from deepspeed.accelerator import get_accelerator

# Toggle this to true to enable correctness test
# with gradient partitioning and without
pg_correctness_test = False

OPTIMIZER_SWAP_IN_STATE_TIMER = 'optimizer_swap_in_state'
INIT_OPTIMIZER_TIMER = 'init_optimizer_state'
OPTIMIZER_SWAP_OUT_STATE_TIMER = 'optimizer_swap_out_state'
OPTIMIZER_STEP_TIMER = 'optimizer_step'

PARTIAL_OFFLOAD_NO_BIAS_CORRECTION = ("offload_optimizer.ratio < 1 steps the sub-groups kept on the device with torch "
                                      "Adam, which always applies bias correction; bias_correction=False is not "
                                      "supported.")


class HpZAdamState(NamedTuple):
    replica_ranks: tuple
    fp32_master: Tensor
    exp_avg: Tensor
    exp_avg_sq: Tensor
    step: Union[int, Tensor]


def print_rank_0(message, debug=False, force=False):
    rank = dist.get_rank()
    if rank == 0 and (debug or force):
        logger.info(message)


def input(msg):
    return


def isclose(a, b, rtol=1e-09, atol=0.0):
    return abs(a - b) <= max(rtol * max(abs(a), abs(b)), atol)


def lcm(x, y):
    from math import gcd
    return x * y // gcd(x, y)


def move_to_cpu(tensor_list):
    for tensor in tensor_list:
        tensor.data = tensor.data.cpu()


@contextmanager
def unwrap_model_for_generation(model):
    """
    For ZeRO-3 models, we gather the weights once to speed up generation.
    """
    with GatheredParameters(model.parameters()):
        # Removes the optimizer hooks from a DeepSpeed ZeRO-3 model.

        # Remove hooks
        if model.optimizer is not None and hasattr(model.optimizer, "parameter_offload"):
            optimizer_offload = model.optimizer.parameter_offload
        elif model.optimizer is not None:
            optimizer_offload = model.optimizer

        for hook in optimizer_offload.forward_hooks:
            hook.remove()
        for hook in optimizer_offload.backward_hooks:
            hook.remove()

        optimizer_offload.forward_hooks = []
        optimizer_offload.backward_hooks = []

        yield model

        # Adds the optimizer hooks from a DeepSpeed ZeRO-3 model.
        if model.optimizer is not None and hasattr(model.optimizer, "parameter_offload"):
            optimizer_offload = model.optimizer.parameter_offload
        elif model.optimizer is not None:
            optimizer_offload = model.optimizer
        optimizer_offload._register_deepspeed_module(optimizer_offload.module)
    return


@dataclass
class IPGBucketZ3:
    buffer: Optional[torch.Tensor] = None
    buffer_meta: Optional[torch.Tensor] = None
    params: List[torch.Tensor] = field(default_factory=list)
    elements: int = 0
    process_group: Optional[object] = None

    def clear(self):
        self.buffer = None
        self.buffer_meta = None
        self.params.clear()
        self.elements = 0
        self.process_group = None

    def clear_params(self):
        """Clear params and elements but keep buffer for reuse."""
        self.params.clear()
        self.elements = 0
        self.process_group = None


INITIAL_MICRO_STEP_ID = -1


class DeepSpeedZeroOptimizer_Stage3(ZeROOptimizer):
    """
    DeepSpeedZeroOptimizer designed to reduce the memory footprint
    required for training large deep learning models.

    For more details please see ZeRO: Memory Optimization Towards Training A Trillion Parameter Models
    https://arxiv.org/abs/1910.02054

    For usage examples, refer to TODO: DeepSpeed Tutorial

    """

    def __init__(
        self,
        module,
        init_optimizer,
        param_names,
        timers,
        ds_config,
        static_loss_scale=1.0,
        dynamic_loss_scale=False,
        dynamic_loss_args=None,
        verbose=True,
        contiguous_gradients=True,
        reduce_bucket_size=500000000,
        prefetch_bucket_size=50000000,
        max_reuse_distance=1000000000,
        max_live_parameters=1000000000,
        param_persistence_threshold=100000,
        model_persistence_threshold=sys.maxsize,
        dp_process_group=None,
        reduce_scatter=True,
        overlap_comm=False,
        offload_optimizer_config=None,
        offload_param_config=None,
        zenflow_config=None,
        sub_group_size=1000000000000,
        offload_ratio=0.0,
        mpu=None,
        clip_grad=0.0,
        gradient_accumulation_dtype=torch.float32,
        model_dtype=None,
        communication_data_type=torch.float16,
        fp16_master_weights_and_gradients=False,
        bf16_master_weights_and_gradients=False,
        bf16_optimizer_states=False,
        postscale_gradients=True,
        gradient_predivide_factor=1.0,
        gradient_accumulation_steps=1,
        elastic_checkpoint=False,
        aio_config=None,
        all2all_process_group=None,
        zero_hpz_partition_size=1,
        zero_quantized_weights=False,
        zero_quantized_nontrainable_weights=False,
        zero_module_granularity_threshold=0,
        log_trace_cache_warnings=False,
        enable_sanity_checks=False,
        cpuadam_cores_perc=0.8,
        save_muon_momentum_buffer_in_memory=False,
        torch_autocast_enabled=False,
        torch_autocast_dtype=None,
        zero_optimizer_replicas=1,
    ):
        see_memory_usage("Stage 3 initialize beginning", force=False)

        print_rank_0(f"initialized {__class__.__name__} with args: {locals()}", force=False)
        super().__init__()

        # Per-engine torch_autocast settings: engines sharing a process may differ, so the
        # optimizer must not rely on process-wide state to decide about loss scaling and
        # gradient communication dtypes.
        self.torch_autocast_enabled = torch_autocast_enabled
        self.torch_autocast_dtype = torch_autocast_dtype

        if dist.get_rank() == 0:
            logger.info(f"Reduce bucket size {reduce_bucket_size}")
            logger.info(f"Prefetch bucket size {prefetch_bucket_size}")
        # The fused optimizer does all the work. We need this layer for two reason:
        # 1. maintain same user API from apex.fp16_utils
        # 2. keep common stuff here in case we need to add ne552w fused optimizer later

        # differences from apex.fp16_utils:
        # - assume all model params in fp16
        # - assume all params requires grad
        # - flat by groups, not keeping state. TODO: remove state explicitly?
        # - master grad and unflat master weight never exist. TODO: a way to save out unflat master?
        if not get_accelerator().is_available():
            raise SystemError("Cannot use fp16 without accelerator.")

        self.optimizer = init_optimizer
        self.param_names = param_names

        # Use torch (un)flatten ops
        self.flatten = _flatten_dense_tensors
        self.unflatten = _unflatten_dense_tensors
        # The training dtype. Parameters named by data_types.keep_in_fp32_modules stay fp32 next to it, so the
        # optimizer's parameters do not show it when they are all kept ones (for example a frozen bf16 model).
        if model_dtype is None:
            param_dtypes = [p.dtype for group in self.optimizer.param_groups for p in group['params']]
            model_dtype = next((d for d in param_dtypes if d != torch.float32), param_dtypes[0])
        self.dtype = model_dtype
        self.gradient_accumulation_dtype = gradient_accumulation_dtype
        self._global_grad_norm = 0.
        self._muon_allgather_buffers = collections.OrderedDict()
        self._muon_allgather_buffer_bytes = 0
        self._muon_allgather_max_cached_bytes = 256 * 1024 * 1024

        self.custom_loss_scaler = False
        self.external_loss_scale = None

        self.optimizer_swapper = None
        self.swap_optimizer = False

        self.offload_optimizer = False
        self.offload_optimizer_pin_memory = False
        # Fused CPU Adam copy-back (_cpu_adam_step_and_copy_back): two pinned bfloat16 buffers of this many elements, so
        # the kernel writes one piece while the previous one is copied to the device. A power of two, so the pinned
        # allocator does not round the buffers up.
        self._cpu_adam_copy_piece_numel = 2**26
        self._cpu_adam_copy_buffers = None
        # A fused CPU Adam step applies the gradient scale while loading each gradient and leaves the offloaded fp32
        # gradients unscaled: sub_group_id -> that factor, until _apply_deferred_grad_scale multiplies the gradients
        # that were not overwritten since then.
        self._deferred_grad_scale = {}
        # ds_ids whose offloaded fp32 gradient was overwritten since the last step()
        self._offload_grad_written_ids = set()
        self.offload_optimizer_fast_init = False
        self.offload_param = False
        self.offload_param_pin_memory = False
        self.params_in_nvme_and_cpu = False
        self.max_params_in_cpu = 0
        self.partial_offload = offload_ratio
        self.enable_sanity_checks = enable_sanity_checks

        self.create_zenflow_hooks()
        self._initialize_zenflow_stage3_prologue(module, zenflow_config)

        #num of ranks in a ZeRO param partitioning group
        self.zero_hpz_partition_size = zero_hpz_partition_size

        self.zero_optimizer_replicas = zero_optimizer_replicas
        self.optimizer_replication_enabled = zero_optimizer_replicas > 1
        self._hpz_adam_step_complete = False
        if self.optimizer_replication_enabled:
            groups._validate_optimizer_replica_topology(zero_optimizer_replicas, dp_process_group)
            if mpu is not None or all2all_process_group is not None:
                raise ValueError("zero_optimizer_replicas supports only dense, full-world data parallelism.")
            if type(init_optimizer) not in (torch.optim.Adam, torch.optim.AdamW, FusedAdam):
                raise ValueError("zero_optimizer_replicas requires torch Adam, torch AdamW, or DeepSpeed FusedAdam.")
            if init_optimizer.state:
                raise ValueError("zero_optimizer_replicas requires a fresh Adam optimizer.")
            self._validate_hpz_adam_groups(init_optimizer.param_groups)
            if self.dtype not in (torch.float16, torch.bfloat16, torch.float32) or fp16_master_weights_and_gradients \
                    or bf16_master_weights_and_gradients or bf16_optimizer_states:
                raise ValueError("zero_optimizer_replicas requires FP32 master weights and Adam moments.")
            if self.torch_autocast_enabled and self.torch_autocast_dtype == torch.float16:
                raise ValueError("zero_optimizer_replicas does not support torch autocast with an FP16 GradScaler.")
            if any(config is not None and config.device != OffloadDeviceEnum.none
                   for config in (offload_optimizer_config, offload_param_config)):
                raise ValueError("zero_optimizer_replicas does not support optimizer or parameter offload.")

        # Another engine's hpZ group, built for its layout, is not used when hpZ is disabled.
        zero_param_parallel_group = (groups._get_zero_param_intra_parallel_group()
                                     if self.zero_hpz_partition_size > 1 else None)
        print_rank_0(
            f"ZeRO Stage 3 param partitioning group {self.zero_hpz_partition_size} {zero_param_parallel_group}",
            force=False)
        if self.zero_hpz_partition_size > 1 and zero_param_parallel_group is None:
            self._set_zero_group_parallelism()
            zero_param_parallel_group = groups._get_zero_param_intra_parallel_group()

        if self.optimizer_replication_enabled:
            self._initialize_hpz_optimizer_group(module, zero_param_parallel_group)

        self.parameter_offload = self.initialize_ds_offload(
            module=module,
            timers=timers,
            ds_config=ds_config,
            zenflow=self.zenflow,
            overlap_comm=overlap_comm,
            prefetch_bucket_size=prefetch_bucket_size,
            max_reuse_distance=max_reuse_distance,
            max_live_parameters=max_live_parameters,
            param_persistence_threshold=param_persistence_threshold,
            model_persistence_threshold=model_persistence_threshold,
            dp_process_group=dp_process_group,
            offload_param_config=offload_param_config,
            mpu=mpu,
            zero_param_parallel_group=zero_param_parallel_group,
            zero_quantized_weights=zero_quantized_weights,
            zero_quantized_nontrainable_weights=zero_quantized_nontrainable_weights,
            zero_module_granularity_threshold=zero_module_granularity_threshold,
            log_trace_cache_warnings=log_trace_cache_warnings,
        )

        self.persistent_parameters = self.parameter_offload.persistent_parameters
        self._configure_offloading(offload_optimizer_config, offload_param_config)

        def _enforce_optimizer_offload():
            assert self.offload_optimizer and type(self.optimizer) == DeepSpeedCPUAdam, \
                "Master weights feature requires ZeRO-3 Offload with DeepSpeedCPUAdam. " \
                f"Current ZeRO-3 Offload:{self.offload_optimizer} optimizer type {type(self.optimizer)}."

        self.master_weights_and_grads_dtype = self._configure_master_weights(
            fp16_master_weights_and_gradients=fp16_master_weights_and_gradients,
            bf16_master_weights_and_gradients=bf16_master_weights_and_gradients,
            bf16_optimizer_states=bf16_optimizer_states,
            offload_enabled=self.offload_optimizer,
            fp16_offload_validator=_enforce_optimizer_offload,
            bf16_offload_validator=_enforce_optimizer_offload)

        # backup fused_adam optimizer init
        if self.offload_optimizer and self.partial_offload != 1.0:
            backup_gpu_tensor = torch.randn(1, device=get_accelerator().device_name()).to(self.dtype)
            backup_gpu_param = torch.nn.Parameter(backup_gpu_tensor)
            assert type(init_optimizer) == DeepSpeedCPUAdam, 'Hybrid Optimizer Only Supports DeepSpeedCPUAdam'
            if not all(group.get("bias_correction", True) for group in self.optimizer.param_groups):
                raise ValueError(PARTIAL_OFFLOAD_NO_BIAS_CORRECTION)
            # The same update as DeepSpeedCPUAdam: decoupled weight decay, or L2 when adam_w_mode is off.
            backup_optimizer_class = torch.optim.AdamW if init_optimizer.adam_w_mode else torch.optim.Adam
            self.backup_optimizer = backup_optimizer_class([backup_gpu_param],
                                                           lr=self.optimizer.param_groups[0]["lr"],
                                                           betas=self.optimizer.param_groups[0]["betas"],
                                                           eps=self.optimizer.param_groups[0]["eps"],
                                                           weight_decay=self.optimizer.param_groups[0]["weight_decay"],
                                                           amsgrad=self.optimizer.param_groups[0]["amsgrad"])
            # Each param group gets its own dict; _sync_backup_optimizer_group copies the hyperparameters before a
            # step. A dict shared with self.optimizer would also get the CPU sub-groups that
            # _set_fp32_optimizer_param_groups adds for a checkpoint, and keep them after a load replaces
            # self.optimizer's dicts.
            for group in self.optimizer.param_groups[1:]:
                backup_group = {key: value for key, value in group.items() if key != "params"}
                self.backup_optimizer.add_param_group(dict(backup_group, params=[]))

        self._initialize_zenflow_stage3_epilogue(zenflow_config, overlap_comm)

        self.module = module
        self.elastic_checkpoint = elastic_checkpoint

        self.device = get_accelerator().current_device_name() if not self.offload_optimizer else OffloadDeviceEnum.cpu

        self.inf_or_nan_tracker: Tensor = torch.zeros(1, dtype=torch.bool, device=self.device, requires_grad=False)

        self.deepspeed_adam_offload = (self.offload_optimizer and type(init_optimizer) == DeepSpeedCPUAdam)

        ### streams used for overlapping computation with communication
        self.reduce_and_partition_stream = None if get_accelerator().is_synchronized_device() else get_accelerator(
        ).Stream() if overlap_comm else get_accelerator().default_stream()

        ############################################################################

        self.n_caching_allocator_flushes = 0

        #-------------Stage 3 Setup-------------------#

        self.timers = timers

        self.all2all_process_group = all2all_process_group

        self.reduce_scatter = reduce_scatter
        # Imported here because importing Muon compiles its kernels, which slows down import deepspeed.
        from deepspeed.runtime.zero.muon.muon_optimizer import MuonWithAuxAdam
        self.use_muon = isinstance(self.optimizer, MuonWithAuxAdam)
        # Sub-groups whose Muon update was written into the gradient partitions without loss scale.
        self.sub_groups_lacking_loss_scale = set()
        self.save_muon_momentum_buffer_in_memory = save_muon_momentum_buffer_in_memory
        if self.use_muon and self.reduce_scatter:
            raise ValueError("Muon and reduce scatter cannot be used together")
        if self.use_muon and self.all2all_process_group is not None:
            raise ValueError("Muon and all2all process group cannot be used together")
        self.dp_process_group = self.parameter_offload.dp_process_group
        # An engine with TP/DP groups of its own passes them as its mpu (#9081).
        self.sequence_parallel_size = (1 if isinstance(mpu, groups.TensorParallelGroups) else
                                       groups._get_sequence_parallel_world_size())
        # A universal checkpoint is restored onto the tensor parallel group of the engine's own or explicit mpu.
        self._tensor_parallel_mpu = None if hasattr(mpu, 'initialize_sequence_parallel') else mpu

        self.zero_quantized_nontrainable_weights = zero_quantized_nontrainable_weights

        self.partition_count = dist.get_world_size(group=self.dp_process_group)

        if mpu is None or hasattr(mpu, 'initialize_sequence_parallel'):
            self.model_parallel_group = None
            self.model_parallel_rank = 0
        else:
            self.model_parallel_group = mpu.get_model_parallel_group()
            self.model_parallel_rank = mpu.get_model_parallel_rank()

        self.overflow = False
        self.clip_grad = clip_grad
        self.communication_data_type = communication_data_type
        self.gradient_predivide_factor = gradient_predivide_factor
        self.postscale_gradients = postscale_gradients
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.micro_step_id = 0
        # ds_ids whose gradient partition was written since the last step() or zero_grad(): a param's first gradient
        # in that window overwrites its partition, later ones add to it. Unmanaged offload finalize copies only these.
        self._offload_boundary_param_ids = set()
        # ds_ids whose partition was copied to the offloaded fp32 gradient after their last gradient.
        self._offload_copied_param_ids = set()
        # ds_ids whose offloaded fp32 gradient a safe_set API wrote after their last gradient: step() applies it, so
        # the copies at the boundary leave it as it is.
        self._offload_grad_set_param_ids = set()
        # Params with gradient elements on this rank (see partition_grads); set at the first accumulation boundary.
        self._params_with_grad_partition = None
        self.reduce_bucket_size = int(reduce_bucket_size)

        if self.all2all_process_group is not None:
            assert self.all2all_process_group is not None and self.reduce_scatter == True, "when enable all_to_all_reduce, reduce_scatter should also be enabled for data type checks."

        if self.reduce_scatter:
            valid_reduce_scatter_dtypes = (torch.float16, torch.bfloat16, torch.float32)
            assert self.communication_data_type in valid_reduce_scatter_dtypes, f"ZeRO-3 supports {valid_reduce_scatter_dtypes} communication_data_type with reduce scatter enabled. Got: '{self.communication_data_type}'"
            assert self.gradient_predivide_factor == 1.0, "gradient_predivide_factor != 1.0 is not yet supported with ZeRO-3 with reduce scatter enabled"
            assert self.postscale_gradients, "pre-scale gradients is not yet supported with ZeRO-3 with reduce scatter enabled"

        # Holds the mode parameter
        # The param.data may not hold any meaningful data
        # when param's status is NOT_AVAILABLE or IN_FLGHT
        self.fp16_groups = []

        # Hold partitioned parameters
        self.fp16_partitioned_groups = []

        # Holds a fused and flattened copy of the parameters
        self.fp16_partitioned_groups_flat = []
        self.fp16_partitioned_groups_flat_numel = []
        self.fp16_partitioned_groups_flat_id = []

        #defragmented pinned memory
        self.param_groups_fp16_flat_cpu_memory = []

        #a single 32-bit partition of the parallel partitioned parameters
        #that this process will update
        self.fp32_partitioned_groups_flat = []
        if self.use_muon and self.save_muon_momentum_buffer_in_memory:
            self.muon_momentum_buffer_partitioned_groups_flat = {}
        self.next_swappable_fp32_partitioned_groups = []

        # number of elements per partition in each group
        self.partition_size = []

        self.all_reduce_print = False

        self.prefetch_elements = int(prefetch_bucket_size)

        self.contiguous_gradients = contiguous_gradients

        # padding on each partition for alignment purposes
        self.groups_padding = []

        self.sub_group_size = sub_group_size

        self.sub_group_to_group_id = {}
        self.sub_group_process_groups = []
        self.sub_group_partition_counts = []

        # Trainable parameters
        self.trainable_param_groups = self._get_trainable_parameter_groups()

        see_memory_usage("Before creating fp16 partitions", force=False)
        self._create_fp16_partitions_with_defragmentation(self.trainable_param_groups)
        num_fp16_subgroups = len(self.fp16_partitioned_groups_flat)
        see_memory_usage(f"After creating fp16 partitions: {num_fp16_subgroups}", force=False)

        # Optimizer tensor swapping
        if self.swap_optimizer:
            self._configure_tensor_swapping(offload_optimizer_config, aio_config)

        # Toggled by DeepSpeedEngine.coalesce_grad_reduction().
        self._coalesce_grad_reduction = False

        # Set by DeepSpeedEngine through configure_autoep_folding_tp_gradient_reduction when AutoEP
        # and AutoTP share the ranks.
        self.autoep_folding_tp_group = None
        self.autoep_folding_spec = None
        self._partition_group_spans_model_parallel = {}

        self.param_reduce_events: Deque[get_accelerator().Event] = collections.deque()
        # TODO. make this configurable via JSON
        self.max_param_reduce_events: int = 2

        self.param_dict = {}

        # map between param_id and bool to specify if a param is in this partition
        self.is_param_in_current_partition = {}

        self.torch_autocast_gradscaler = None
        if self.torch_autocast_enabled:
            comm_dtypes = get_all_comm_dtypes([p for params in self.fp16_groups for p in params])
            if self.torch_autocast_dtype == torch.float16:
                self.torch_autocast_gradscaler = torch.amp.GradScaler(device=get_accelerator().device_name())
        else:
            comm_dtypes = {self.communication_data_type}
        comm_dtypes |= {self.get_param_comm_dtype(p) for params in self.fp16_groups for p in params}

        self.ipg_buckets: Dict[torch.dtype, IPGBucketZ3] = {dtype: IPGBucketZ3() for dtype in comm_dtypes}

        self.params_already_reduced = {}
        self.previous_reduced_grads = None

        # model parameter traversal-based param id that's stable across runs
        for params_group in self.fp16_groups:
            for param in params_group:
                param_id = self.get_param_id(param)
                self.param_dict[param_id] = param
                self.params_already_reduced[param_id] = False

        #Largest partitioned param
        largest_partitioned_param_numel = 0
        for fp16_partitioned_group in self.fp16_partitioned_groups:
            if len(fp16_partitioned_group) > 0:
                largest_partitioned_param_numel = max(
                    largest_partitioned_param_numel,
                    max([max(tensor.numel(), tensor.ds_numel) for tensor in fp16_partitioned_group]))

        print_rank_0(f'Largest partitioned param numel = {largest_partitioned_param_numel}', force=False)

        self._setup_for_real_optimizer()
        self.grad_position = {}
        self.set_grad_positions()

        if self.offload_optimizer:
            self.norm_for_param_grads = {}

        # stores if a partition has been reduced in this step
        self.is_partition_reduced = {}

        # stores if a grad in a partition has been computed or not
        self.is_grad_computed = {}

        # will store the averaged gradients required by this partition
        self.averaged_gradients = {}

        #creates backward hooks for gradient partitioning
        ###Calls all gather param
        self._grad_acc_hooks = []
        self._leaf_module_hooks = []
        self.create_reduce_and_remove_grad_hooks()

        # we may have a way of fusing dynamic scale. Do not support for now
        self.loss_scaler = CreateLossScaler(dtype=self.dtype,
                                            static_loss_scale=static_loss_scale,
                                            dynamic_scaling=dynamic_loss_scale,
                                            dynamic_loss_args=dynamic_loss_args)
        self.dynamic_loss_scale = self.loss_scaler.dynamic

        self.debug_fp16_grads = [{} for _ in self.fp16_groups]

        self._link_all_hp_params()

        self.offloaded_states: Set[OffloadDeviceEnum] = set()

        if dist.get_rank(group=self.dp_process_group) == 0:
            see_memory_usage("After initializing ZeRO optimizer", force=False)

    def destroy(self):
        self.parameter_offload.destroy()
        for p in self.module.parameters():
            if getattr(p, '_z3_optimizer', None) is self:
                p._z3_optimizer = None
        self._clear_muon_allgather_buffers()
        for hook in self._grad_acc_hooks:
            hook.remove()
        for hook in self._leaf_module_hooks:
            hook.remove()
        print_rank_0("Removed grad acc hooks", force=False)
        self.ipg_buckets.clear()
        if get_accelerator().is_available():
            get_accelerator().synchronize()
        self._unpin_offload_buffers()

    def _unpin_offload_buffers(self):
        # Release the page-locked host buffers we pinned for parameter/optimizer offload.
        # unpin_memory is a no-op for the torch backend and only frees under
        # DS_PIN_MEMORY_BACKEND=native, where these would otherwise persist until GC.
        accelerator = get_accelerator()
        for buffer in getattr(self, 'param_groups_fp16_flat_cpu_memory', []):
            accelerator.unpin_memory(buffer)
        main_grad_buffer = getattr(self, 'grad_partitions_flat_buffer', None)
        for buffer in getattr(self, 'grad_partitions_flat_buffers', {}).values():
            if buffer is not main_grad_buffer:
                accelerator.unpin_memory(buffer)
        for attr in ('grad_partitions_flat_buffer', 'lp_param_contiguous_pin_buffer',
                     'lp_grad_partitions_flat_pin_buffers'):
            buffer = getattr(self, attr, None)
            if buffer is not None:
                accelerator.unpin_memory(buffer)
        for buffer in getattr(self, 'hp_params_pin_buffers', []):
            accelerator.unpin_memory(buffer)
        for buffer in getattr(self, '_cpu_adam_copy_buffers', None) or []:
            accelerator.unpin_memory(buffer)
        unpin_offloaded_optimizer_states(self.optimizer)
        if self.offload_optimizer_pin_memory:
            for sub_group_id, fp32_partition in enumerate(self.fp32_partitioned_groups_flat):
                if fp32_partition.grad is not None:
                    accelerator.unpin_memory(fp32_partition.grad)
                if self._master_pinned_at_construction(sub_group_id):
                    accelerator.unpin_memory(fp32_partition)
        if self.zenflow:
            # ZenFlow keeps per-parameter selective-optimizer state and per-subgroup
            # overlap-grad buffers pinned on the host.
            for param in self.module.parameters():
                for attr in ('exp_avg_cpu_data', 'exp_avg_sq_cpu_data'):
                    buffer = getattr(param, attr, None)
                    if buffer is not None:
                        accelerator.unpin_memory(buffer)
            for fp32_partition in getattr(self, 'fp32_partitioned_groups_flat', []):
                for buffer in getattr(fp32_partition, 'overlap_grad', None) or []:
                    accelerator.unpin_memory(buffer)

    def create_zenflow_hooks(self):
        from functools import partial
        hook_names = [
            "_initialize_zenflow_stage3_prologue",
            "_initialize_zenflow_stage3_epilogue",
            "zenflow_cpu_optimizer_step",
            "_sync_selective_optimizer_lr",
            "selective_optimizer_step",
            "is_zenflow_select_boundary",
            "update_selected_channels",
            "_process_selected_fp32_groups_grad",
            "zenflow_backward_prologue",
            "zenflow_backward_epilogue",
            "log_selective_optimizer_timers",
        ]

        for name in hook_names:
            fn = getattr(zf_engine_stage3, name)
            setattr(self, name, partial(fn, self))

    def initialize_ds_offload(
        self,
        module,
        timers,
        ds_config,
        zenflow,
        overlap_comm,
        prefetch_bucket_size,
        max_reuse_distance,
        max_live_parameters,
        param_persistence_threshold,
        model_persistence_threshold,
        dp_process_group,
        offload_param_config,
        mpu,
        zero_param_parallel_group,
        zero_quantized_weights,
        zero_quantized_nontrainable_weights,
        zero_module_granularity_threshold,
        log_trace_cache_warnings,
    ):
        return DeepSpeedZeRoOffload(module=module,
                                    timers=timers,
                                    ds_config=ds_config,
                                    zenflow=zenflow,
                                    overlap_comm=overlap_comm,
                                    prefetch_bucket_size=prefetch_bucket_size,
                                    max_reuse_distance=max_reuse_distance,
                                    max_live_parameters=max_live_parameters,
                                    param_persistence_threshold=param_persistence_threshold,
                                    model_persistence_threshold=model_persistence_threshold,
                                    dp_process_group=dp_process_group,
                                    offload_param_config=offload_param_config,
                                    mpu=mpu,
                                    zero_param_parallel_group=zero_param_parallel_group,
                                    zero_quantized_weights=zero_quantized_weights,
                                    zero_quantized_nontrainable_weights=zero_quantized_nontrainable_weights,
                                    zero_module_granularity_threshold=zero_module_granularity_threshold,
                                    log_trace_cache_warnings=log_trace_cache_warnings)

    def _get_param_partition_group(self, param):
        return getattr(param, "ds_process_group", self.dp_process_group)

    def _get_param_partition_rank(self, param):
        return dist.get_rank(group=self._get_param_partition_group(param))

    def _get_param_partition_world_size(self, param):
        return dist.get_world_size(group=self._get_param_partition_group(param))

    def _get_sub_group_process_group(self, sub_group_id):
        return self.sub_group_process_groups[sub_group_id]

    def _get_sub_group_partition_count(self, sub_group_id):
        return self.sub_group_partition_counts[sub_group_id]

    def _get_sub_group_partition_rank(self, sub_group_id):
        return dist.get_rank(group=self._get_sub_group_process_group(sub_group_id))

    def _get_sub_group_partition_ranks(self, sub_group_id):
        process_group = self._get_sub_group_process_group(sub_group_id)
        world_size = dist.get_world_size(group=process_group)
        if process_group == dist.get_world_group():
            return list(range(world_size))
        return [dist.get_global_rank(process_group, rank) for rank in range(world_size)]

    def _assert_same_partition_group(self, params):
        if not params:
            return
        process_group = self._get_param_partition_group(params[0])
        if any(self._get_param_partition_group(param) != process_group for param in params):
            raise RuntimeError("ZeRO Stage 3 parameter bucket mixes partition process groups.")

    def _autoep_expert_parallel_group(self, params):
        families = set(getattr(param, "ds_zero_placement_family", "replicated") for param in params)
        if families != {"autoep_expert"}:
            return None

        group_names = set(getattr(param, "ds_zero_partition_group_name", None) for param in params)
        if len(group_names) != 1:
            raise RuntimeError("AutoEP expert ZeRO Stage 3 subgroup mixes expert-parallel group names.")

        group_name = next(iter(group_names))
        if group_name is None:
            raise RuntimeError("AutoEP expert ZeRO Stage 3 subgroup is missing an expert-parallel group name.")
        return groups._get_expert_parallel_group(group_name)

    def _gradient_averaging_world_size(self, params, partition_world_size):
        if self._autoep_expert_parallel_group(params) is None:
            return partition_world_size
        return dist.get_world_size(group=self.dp_process_group)

    def _grad_norm_counts_every_rank(self, params, process_group):
        """Whether every rank holds a different gradient partition of ``params``, so each rank
        adds its own to the norm and the model-parallel all-reduce must not add them again.

        The default counts a parameter that is not tensor-parallel only on model-parallel rank 0,
        because each tensor-parallel rank normally holds its own copy of it, partitioned over the
        data-parallel group. That does not hold for:

        * routed experts under AutoEP + AutoTP folding: their expert-parallel group spans the
          tensor-parallel ranks, so the expert-data-parallel and expert-parallel groups already
          cover every rank;
        * parameters partitioned over a group that contains the model-parallel peers, as
          ``deepspeed.zero.Init`` partitions every parameter over all ranks before AutoTP creates
          the data-parallel group.
        """
        if self.model_parallel_group is None:
            return False
        if self._autoep_expert_parallel_group(params) is not None:
            return True
        key = id(process_group)
        if key not in self._partition_group_spans_model_parallel:
            partition_ranks = set(self._global_ranks(process_group))
            model_parallel_ranks = self._global_ranks(self.model_parallel_group)
            self._partition_group_spans_model_parallel[key] = partition_ranks.issuperset(model_parallel_ranks)
        return self._partition_group_spans_model_parallel[key]

    @staticmethod
    def _global_ranks(group):
        # Bounded by the group size: dist.get_all_ranks_from_group stops only when get_global_rank
        # raises, which it never does for the world group, so it never returns for that group.
        return [dist.get_global_rank(group, rank) for rank in range(dist.get_world_size(group=group))]

    def _get_trainable_parameter_groups(self):
        param_groups = []
        PARAMS_KEY = "params"
        for source_param_group_id, param_group in enumerate(self.optimizer.param_groups):
            trainable_params_by_group = collections.OrderedDict()
            for param in param_group[PARAMS_KEY]:
                if not is_optimized_parameter(param):
                    continue
                process_group = getattr(param, "ds_process_group", self.dp_process_group)
                trainable_params_by_group.setdefault(id(process_group), (process_group, []))[1].append(param)

            if len(trainable_params_by_group) == 0:
                continue

            for _, trainable_params in trainable_params_by_group.values():
                trainable_param_group = {}
                for key in param_group.keys():
                    if key == PARAMS_KEY:
                        trainable_param_group[PARAMS_KEY] = trainable_params
                    else:
                        trainable_param_group[key] = param_group[key]
                trainable_param_group["_ds_source_param_group_id"] = source_param_group_id
                param_groups.append(trainable_param_group)

        return param_groups

    def _set_zero_group_parallelism(self):
        groups._create_zero_param_parallel_group(self.zero_hpz_partition_size)

    @staticmethod
    def _validate_hpz_adam_groups(param_groups):
        if any(group.get("amsgrad") or group.get("differentiable") for group in param_groups):
            raise ValueError("zero_optimizer_replicas does not support AMSGrad or differentiable steps.")

    def _initialize_hpz_optimizer_group(self, module, hpz_group):
        rank = dist.get_rank()
        # Clamp like groups._create_zero_param_parallel_group, so an hpZ size above the world size still works.
        # The config also allows hpZ size 0, which disables hpZ like 1.
        group_size = max(1, min(self.zero_hpz_partition_size, dist.get_world_size()))
        first_rank = rank - rank % group_size
        expected_ranks = tuple(range(first_rank, first_rank + group_size))
        device = torch.device(get_accelerator().current_device_name())
        world_size = dist.get_world_size()
        # Without hpZ the secondary layout spans the whole world; replicas sit world_size / R ranks apart.
        secondary_size = group_size if group_size > 1 else world_size
        stride = world_size // self.zero_optimizer_replicas
        hpz_groups = {hpz_group}
        valid_layout = True
        for param in module.parameters():
            if is_model_parallel_parameter(param) or param.layout != torch.strided:
                valid_layout = False
                break
            if not is_zero_param(param):
                continue
            hpz_groups.add(param.ds_zero_param_process_group)
            if (param.ds_zero_partition_world_size != world_size or param.ds_zero_partition_rank != rank
                    or param.ds_secondary_tensor_group_size != secondary_size
                    or param.ds_secondary_tensor_num_of_groups != world_size // secondary_size
                    or param.ds_tensor.device != device):
                valid_layout = False
                break

        valid_groups = group_size == 1 or all(group is not None and tuple(self._global_ranks(group)) == expected_ranks
                                              for group in hpz_groups)
        sparse_grads = any(
            isinstance(layer, (torch.nn.Embedding, torch.nn.EmbeddingBag)) and layer.sparse
            for layer in module.modules())
        invalid_layout = torch.tensor(int(not valid_layout or not valid_groups or sparse_grads), device=device)
        dist.all_reduce(invalid_layout, op=dist.ReduceOp.MAX)
        if invalid_layout.item():
            raise ValueError("zero_optimizer_replicas requires resident, dense ZeRO-3 parameters with the "
                             "configured hpZ layout and full-world data parallelism.")

        hostnames = [None] * world_size
        dist.all_gather_object(hostnames, socket.gethostname())

        accelerator = get_accelerator()
        self._hpz_adam_step_event = None if accelerator.is_synchronized_device() else accelerator.Event()

        # Create the process groups in the same order on all ranks.
        same_host_ranks = None
        for column in range(stride):
            ranks = tuple(range(column, world_size, stride))
            group = dist.new_group(ranks)
            if rank == 0 and same_host_ranks is None and len({hostnames[peer] for peer in ranks}) == 1:
                same_host_ranks = ranks
            if column == rank % stride:
                self._hpz_optimizer_group = group
                self._hpz_replica_ranks = ranks
                self._hpz_lane = ranks.index(rank)

        if same_host_ranks is not None:
            logger.warning(
                "With zero_optimizer_replicas, all ranks in replica group %s report the same hostname. "
                "If that host fails, you can lose all copies of the shard. Spread replica ranks across hosts.",
                same_host_ranks)

    def _hpz_primary_lane(self, tensor):
        return tensor.detach().view(len(self._hpz_replica_ranks), -1)[self._hpz_lane]

    def _gather_hpz_optimizer_lanes(self, primary):
        flat = primary.new_empty(len(self._hpz_replica_ranks) * primary.numel())
        dist.allgather_fn(flat, primary, group=self._hpz_optimizer_group)
        return flat

    def _gather_hpz_master(self, sub_group_id):
        primary = self.fp16_partitioned_groups_flat[sub_group_id]
        rank = self._get_sub_group_partition_rank(sub_group_id)
        offset = 0
        for param in self.fp16_groups[sub_group_id]:
            width = param.partition_numel()
            valid = max(0, min(width, param.ds_numel - rank * width))
            if valid < width:
                primary.narrow(0, offset + valid, width - valid).zero_()
            offset += width
        return self._gather_hpz_optimizer_lanes(primary.float())

    def invalidate_secondary_tensor(self):
        for fpg in self.fp16_groups:
            for param in fpg:
                if param.ds_secondary_tensor is not None:
                    param.ds_secondary_tensor = None

    def _setup_for_real_optimizer(self, *, allocate_grad_partitions=True):
        see_memory_usage("Before creating fp32 partitions", force=False)
        self._create_fp32_partitions()
        see_memory_usage("After creating fp32 partitions", force=False)
        # Over the ranks of the partitions: a trainer on a subset of the world must not wait for the other ranks.
        dist.barrier(group=self.dp_process_group)

        # To support pipelined optimizer swapping
        self._create_next_swappable_fp32_groups()

        see_memory_usage("Before initializing optimizer states", force=False)

        self.initialize_optimizer_states()
        see_memory_usage("After initializing optimizer states", force=False)
        dist.barrier(group=self.dp_process_group)

        if dist.get_rank() == 0:
            logger.info("optimizer state initialized")

        # IPG
        all_params = list(itertools.chain.from_iterable(self.fp16_groups))

        if self.contiguous_gradients:
            for dtype, bucket in self.ipg_buckets.items():
                # A bucket of only parameters kept in fp32 needs only their total size. Other buckets keep
                # reduce_bucket_size: a backward that raised leaves its gradients in the bucket until step(), so a
                # retried backward adds those parameters again, and a bucket sized to the parameters would fill
                # and reduce with a parameter in it twice.
                bucket_params = [p for p in all_params if self.get_param_comm_dtype(p) == dtype]
                bucket_numel = self.reduce_bucket_size
                if bucket_params and all(self._is_kept_in_fp32(p) for p in bucket_params):
                    bucket_numel = min(self.reduce_bucket_size, sum(p.ds_numel for p in bucket_params))
                bucket.buffer = torch.empty(bucket_numel, dtype=dtype, device=get_accelerator().current_device_name())

        self.grad_partitions_flat_buffer = None
        self.__param_id_to_grad_partition: Dict[int, Tensor] = {}

        # One flat gradient buffer per accumulation dtype: parameters kept in fp32 accumulate in fp32.
        params_by_grad_dtype = collections.defaultdict(list)
        if allocate_grad_partitions:
            for param in all_params:
                params_by_grad_dtype[self._grad_accumulation_dtype(param)].append(param)
        self.grad_partitions_flat_buffers: Dict[torch.dtype, Tensor] = {}
        for dtype, params in params_by_grad_dtype.items():
            flat_buffer = torch.zeros(sum(p.partition_numel() for p in params), dtype=dtype, device=self.device)
            if self.offload_optimizer_pin_memory:
                flat_buffer = get_accelerator().pin_memory(flat_buffer)
            self.grad_partitions_flat_buffers[dtype] = flat_buffer

            offset = 0
            for param in params:
                self.__param_id_to_grad_partition[param.ds_id] = flat_buffer.narrow(0, offset, param.partition_numel())
                offset += param.partition_numel()
        self.grad_partitions_flat_buffer = self.grad_partitions_flat_buffers.get(
            self.gradient_accumulation_dtype, next(iter(self.grad_partitions_flat_buffers.values()), None))

        pinned_memory_summary("ZeRO-3 optimizer init")

    def _link_all_hp_params(self):
        for p in self.module.parameters():
            p._z3_optimizer = self

    def set_lr(self, lr):
        """Set the learning rate."""
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

    def get_lr(self):
        """Return the current learning rate."""
        return self.optimizer.param_groups[0]["lr"]

    def _get_param_coordinator(self):
        return self.parameter_offload.get_param_coordinator()

    def _configure_offloading(self, offload_optimizer_config, offload_param_config):
        ###################### offload optimizer setup ##################################
        if offload_optimizer_config is not None and offload_optimizer_config.device != OffloadDeviceEnum.none:
            self.offload_optimizer = True
            self.offload_optimizer_pin_memory = offload_optimizer_config.pin_memory
            self.swap_optimizer = offload_optimizer_config.device == OffloadDeviceEnum.nvme
            self.offload_optimizer_fast_init = offload_optimizer_config.fast_init

        ###################### offload param setup ##################################
        if offload_param_config is not None and offload_param_config.device != OffloadDeviceEnum.none:
            self.offload_param = True
            self.offload_param_pin_memory = offload_param_config.pin_memory
            self.params_in_nvme_and_cpu = offload_param_config.device == OffloadDeviceEnum.nvme
            self.max_params_in_cpu = offload_param_config.max_in_cpu
            print_rank_0(
                f"FP16 params swapping is {self.params_in_nvme_and_cpu}, Max params in CPU is {self.max_params_in_cpu}",
                force=False)

    def _configure_tensor_swapping(self, offload_optimizer_config, aio_config):
        nvme_swap_folder = os.path.join(offload_optimizer_config.nvme_path, 'zero_stage_3')
        os.makedirs(nvme_swap_folder, exist_ok=True)
        if dist.get_rank() == 0:
            logger.info('Tensor Swapping: Adding optimizer tensors')

        swapper_type = PipelinedOptimizerSwapper if offload_optimizer_config.pipeline else PartitionedOptimizerSwapper

        self.optimizer_swapper = swapper_type(swap_config=offload_optimizer_config,
                                              aio_config=aio_config,
                                              base_folder=nvme_swap_folder,
                                              optimizer=self.optimizer,
                                              largest_numel=max(self.fp16_partitioned_groups_flat_numel),
                                              device=self.device,
                                              dtype=self.master_weights_and_grads_dtype,
                                              timers=self.timers)

    def _move_to_flat_buffer(self, param_list, flat_buffer, avoid_copy=False):
        '''If flat buffer is None then the parameters in the param_list are
        not copied to the flat buffer. This is because they exceed the number of max_params_in_cpu
        Some of these parameters may already be in CPU in unflattened buffers
        or they maybe in GPU, or they maybe in NVME. If they are in NVME, then
        they will be marked as NOT_AVAILABLE, and will be moved to CPU when they are
        needed during training.'''
        if flat_buffer is None:
            # this dst buffer is on NVMe, so skip this
            return

        start = 0
        for param in param_list:
            src = param.ds_tensor
            dest = flat_buffer.narrow(0, start, src.ds_numel)
            start = start + src.ds_numel
            '''if the parameter was initialized in nvme then bring it to the destination buffer directly'''
            if src.status == PartitionedParamStatus.NOT_AVAILABLE:
                print_rank_0(
                    f"Swapping in {param.ds_id} with partition size {param.partition_numel()} permanently to CPU")
                param.nvme_swapper.swap_into_buffer(param, dest)
                src.data = dest.data
                src.status = PartitionedParamStatus.AVAILABLE
            else:
                assert src.status == PartitionedParamStatus.AVAILABLE, "Partitioned Param must be available here"
                if not avoid_copy:
                    dest.data.copy_(src.data)
                src.data = dest.data

            # Final location must be gpu/cpu in this case
            param.ds_tensor.final_location = 'not-nvme'

    def _create_param_groups_fp16_flat_cpu_memory(self):

        aggregate_params_count = 0

        for j, param_group in enumerate(self.trainable_param_groups):
            params_in_group = sum([p.partition_numel() for p in param_group['params']])

            flat_buffer_size = params_in_group

            if self.params_in_nvme_and_cpu and \
                aggregate_params_count + params_in_group > self.max_params_in_cpu:

                flat_buffer_size = max(0, self.max_params_in_cpu - aggregate_params_count)

            aggregate_params_count += params_in_group

            if flat_buffer_size > 0:
                print_rank_0(f"group {j} flat buffer size {flat_buffer_size}", force=False)
                self.param_groups_fp16_flat_cpu_memory.append(get_accelerator().pin_memory(
                    torch.empty(int(flat_buffer_size), dtype=self.dtype)))
            else:
                print_rank_0(f"No flat buffer size. Param group size was  {params_in_group}", force=False)

                self.param_groups_fp16_flat_cpu_memory.append(torch.empty(1, dtype=self.dtype))

    def _create_fp16_partitions_with_defragmentation(self, fp16_param_groups):
        dist.barrier(group=self.dp_process_group)

        param_groups: List[List[Parameter]] = tuple(
            self._create_fp16_sub_groups(param_group["params"]) for param_group in fp16_param_groups)

        if self.use_muon:
            self.sub_groups_using_muon = []
            self.muon_beta = None
            self.muon_ns_method = None
            for idx, param_group in enumerate(fp16_param_groups):
                if getattr(param_group['params'][0], 'use_muon', False):
                    self.sub_groups_using_muon.extend([True] * len(param_groups[idx]))
                    group_beta = param_group['momentum']
                    if self.muon_beta is not None and self.muon_beta != group_beta:
                        raise ValueError(f"All Muon parameter groups must have the same momentum (beta). "
                                         f"Found {self.muon_beta} and {group_beta}.")
                    self.muon_beta = group_beta
                    self.muon_ns_method = param_group.get('ns_method', 'gram')
                else:
                    self.sub_groups_using_muon.extend([False] * len(param_groups[idx]))
        # bookkeeping related to param groups
        for param_group_idx, param_group in enumerate(param_groups):
            for sub_group in param_group:
                sub_group_idx = len(self.fp16_groups)
                self._assert_same_partition_group(sub_group)
                sub_group_process_group = self._get_param_partition_group(sub_group[0])
                sub_group_partition_count = dist.get_world_size(group=sub_group_process_group)

                # record sub group and partitions
                self.fp16_groups.append(sub_group)
                self.fp16_partitioned_groups.append([param.ds_tensor for param in sub_group])
                self.sub_group_process_groups.append(sub_group_process_group)
                self.sub_group_partition_counts.append(sub_group_partition_count)

                if self.zenflow:
                    for param in sub_group:
                        param.group_id = param_group_idx

                # record sub group -> group mapping
                self.sub_group_to_group_id[sub_group_idx] = fp16_param_groups[param_group_idx].get(
                    "_ds_source_param_group_id", param_group_idx)

                # record total elements of parameter partitions in sub group
                self.fp16_partitioned_groups_flat_numel.append(sum(p.partition_numel() for p in sub_group))

                # record ds_ids of parameter partitions in sub group
                self.fp16_partitioned_groups_flat_id.append([p.ds_id for p in sub_group])

                # record padding required to align group to world size (only applies to last rank)
                rank_requires_padding = dist.get_rank(sub_group_process_group) == sub_group_partition_count - 1
                self.groups_padding.append([p.padding_size() if rank_requires_padding else 0 for p in sub_group])

        # move parameters to flattened buffer
        if not self.offload_param:  # partitioned params remain in GPU during training
            # move parameter partitions into a single contiguous flat buffer
            parameter_partitions = self._get_parameter_partitions()

            # We need to keep the reference to this buffer to make sure you can free it in `offload_states`.
            # defragment needs one dtype, so parameters kept in fp32 get a buffer of their own.
            self.lp_param_buffers: Dict[torch.dtype, Tensor] = {}
            for dtype in self._partition_dtypes():
                self.lp_param_buffers[dtype] = defragment([t for t in parameter_partitions if t.dtype == dtype])
            self.lp_param_buffer = self.lp_param_buffers.get(self.dtype, next(iter(self.lp_param_buffers.values())))
            self._set_fp16_partitioned_groups_flat()

        else:  # partitioned params offloaded to CPU when not in use
            if len(self._partition_dtypes()) > 1:
                raise NotImplementedError("ZeRO-3 parameter offload keeps parameter partitions in one dtype; "
                                          f"found {self._partition_dtypes()}")
            # create a flat CPU memory allocation for each param group
            self._create_param_groups_fp16_flat_cpu_memory()
            for param_group_idx, param_group in enumerate(param_groups):
                flat_offset = 0
                for i, sub_group in enumerate(param_group):
                    total_elements = sum(p.partition_numel() for p in sub_group)
                    print_rank_0(f"Params in nvme and cpu {self.params_in_nvme_and_cpu}")
                    #Flat buffer may not be available for parameters that reside in NVME
                    if not self.params_in_nvme_and_cpu or flat_offset + total_elements <= self.param_groups_fp16_flat_cpu_memory[
                            param_group_idx].numel():
                        fp16_partitioned_group_flat = self.param_groups_fp16_flat_cpu_memory[param_group_idx].narrow(
                            0, flat_offset, total_elements)
                        print_rank_0(
                            f"Creating a flat buffer for subgroup {i} requiring {total_elements} elements, and cumulative CPU elements {flat_offset + total_elements}",
                            force=False)

                    elif self.params_in_nvme_and_cpu:
                        fp16_partitioned_group_flat = None
                        print_rank_0(f"No flat buffer for sub group {i} of {total_elements} elements", force=False)
                    else:
                        assert False, "Either params are in nvme, or they are in CPU memory. This code path should not be triggered. Please see you max_params_in_cpu and params_in_nvme configs"

                    self.fp16_partitioned_groups_flat.append(fp16_partitioned_group_flat)
                    flat_offset += total_elements

                    self._move_to_flat_buffer(sub_group,
                                              fp16_partitioned_group_flat,
                                              avoid_copy=not self.offload_param)

        # if necessary, create a pinned memory buffer to be used for swapping out
        # params to NVME after optimizer step
        should_create_fp16_flat_reuse_buffer = any(flattened_partition_group is None
                                                   for flattened_partition_group in self.fp16_partitioned_groups_flat)
        if should_create_fp16_flat_reuse_buffer:
            max_partition_numel, largest_partition_numel = 0, None
            for sub_group in self.fp16_groups:
                total_elements = sum(t.partition_numel() for t in sub_group)
                if total_elements > max_partition_numel:
                    largest_partition_numel = [t.ds_numel for t in sub_group]
                    max_partition_numel = total_elements

            assert len(largest_partition_numel) > 0, 'Unexpected that largest partition is empty'
            self.fp16_groups[0][0].nvme_swapper.reserve_partitioned_swap_space(largest_partition_numel)

    def _get_parameter_partitions(self) -> List[Tensor]:
        return [param.ds_tensor for sub_group in self.fp16_groups for param in sub_group]

    def _swap_in_sub_group_to_flat_buffer(self, flat_buffer, sub_group_id):
        offset = 0
        elements_in_sub_group = sum([t.ds_numel for t in self.fp16_partitioned_groups[sub_group_id]])
        assert (flat_buffer.numel() == elements_in_sub_group)
        for param, partitioned_param in zip(self.fp16_groups[sub_group_id],
                                            self.fp16_partitioned_groups[sub_group_id]):
            dest = flat_buffer.narrow(0, offset, partitioned_param.ds_numel)
            if partitioned_param.status == PartitionedParamStatus.NOT_AVAILABLE:
                print_rank_0(
                    f"Swapping in {param.ds_id} with elements {param.ds_numel} and partition {param.partition_numel()}"
                )
                param.nvme_swapper.swap_in([param], async_op=False)
                dest.data.copy_(partitioned_param.data)
                param.nvme_swapper.remove_partition_and_release_buffers([param])
                print_rank_0(f"Swapping in {param.ds_id} done")
            else:
                dest.data.copy_(partitioned_param.data)
            offset += partitioned_param.ds_numel

    def _create_next_swappable_fp32_groups(self):
        reverse_order_indices = [i for i in range(len(self.fp32_partitioned_groups_flat))]
        reverse_order_indices.reverse()

        next_group = None
        for i in reverse_order_indices:
            self.next_swappable_fp32_partitioned_groups.append(next_group)
            if self._swappable_optimizer_subgroup(i):
                next_group = self.fp32_partitioned_groups_flat[i]

        self.next_swappable_fp32_partitioned_groups.reverse()

    def _get_sub_group_partitions(self, sub_group_id):
        sub_group_partitions = []
        for param, partitioned_param in zip(self.fp16_groups[sub_group_id],
                                            self.fp16_partitioned_groups[sub_group_id]):
            if partitioned_param.status == PartitionedParamStatus.NOT_AVAILABLE:
                swap_path = param.nvme_swapper.get_path(param, True)
                sub_group_partitions.append((partitioned_param, param.partition_numel(), swap_path))
            else:
                sub_group_partitions.append((partitioned_param, partitioned_param.ds_numel, None))

        return sub_group_partitions

    def _create_momentum_buffer(self, num_elements, i, ds_id):
        if self.use_muon and self.sub_groups_using_muon[i]:
            unpinned_fp32_buffer_momentum = torch.zeros(num_elements,
                                                        device=self.device,
                                                        dtype=self.communication_data_type)
            unpinned_fp32_buffer_momentum.requires_grad = False
            if self.save_muon_momentum_buffer_in_memory:
                unpinned_fp32_buffer_momentum.swappable = False
                self.muon_momentum_buffer_partitioned_groups_flat[i] = unpinned_fp32_buffer_momentum
                self.muon_momentum_buffer_partitioned_groups_flat[i].ds_id = ds_id
            if self.fp32_partitioned_groups_flat[i] not in self.optimizer.state:
                self.optimizer.state[self.fp32_partitioned_groups_flat[i]] = {}
            self.optimizer.state[
                self.fp32_partitioned_groups_flat[i]]["momentum_buffer"] = unpinned_fp32_buffer_momentum

    def _create_fp32_partitions(self, *, create_offloaded_master=None):
        cpu_memory_usage = 0
        cpu_memory_sub_groups = 0
        nvme_memory_usage = 0
        num_swappable_partitions = 0
        num_swap_from_nvme_partitions = 0
        num_swap_from_cpu_partitions = 0
        swap_from_nvme_memory_usage = 0
        swap_from_cpu_memory_usage = 0
        GIGA_BYTES = (1024**3)

        swappable_fp32_tensors = []
        swappable_fp16_src_tensors = []
        nvme_fp16_partitions_info = []
        nvme_fp16_num_elems = []
        nvme_fp32_dest_tensors = []
        fp32_element_size = torch.tensor([], dtype=self.master_weights_and_grads_dtype).element_size()
        # Sub-groups whose master partition is the weight partition itself (no second copy); offload_states and
        # reload_states move those with lp_params.
        self.aliased_fp32_sub_groups = set()

        # Assign portion of subgroup to cpu, the other to gpu.
        if self.offload_optimizer:
            self.subgroup_to_device = {}
            sub_group_size = len(self.fp16_partitioned_groups_flat)
            for i in range(sub_group_size):
                if i >= int((1 - self.partial_offload) * sub_group_size):
                    self.subgroup_to_device[i] = 'cpu'
                else:
                    self.subgroup_to_device[i] = get_accelerator().device_name()

        for i, tensor in enumerate(self.fp16_partitioned_groups_flat):
            num_elements = self.fp16_partitioned_groups_flat_numel[i]
            ds_id_begin = str(self.fp16_partitioned_groups_flat_id[i][0])
            ds_id_end = str(self.fp16_partitioned_groups_flat_id[i][-1])
            ds_id = ds_id_begin + '_' + ds_id_end

            # a partition of the fp32 master weights that will be updated by this process
            if self.optimizer_replication_enabled:
                master = self._gather_hpz_master(i)
                master.ds_id = ds_id
                self.fp32_partitioned_groups_flat.append(master)
            elif self._swappable_optimizer_subgroup(i):
                self.fp32_partitioned_groups_flat.append(torch.empty(0, dtype=self.master_weights_and_grads_dtype))
                self.fp32_partitioned_groups_flat[i].ds_id = ds_id
                nvme_memory_usage += (fp32_element_size * num_elements)
                num_swappable_partitions += 1
                if not (self.use_muon and self.sub_groups_using_muon[i]
                        and not self.save_muon_momentum_buffer_in_memory):
                    self._create_momentum_buffer(num_elements, i, ds_id)

                if self.params_in_nvme_and_cpu and tensor is None:
                    num_swap_from_nvme_partitions += 1
                    swap_from_nvme_memory_usage += (fp32_element_size * num_elements)
                    if self.offload_optimizer_fast_init:
                        sub_group_partitions = self._get_sub_group_partitions(i)
                        nvme_fp16_partitions_info.append(sub_group_partitions)
                        nvme_fp16_num_elems.append(num_elements)
                        nvme_fp32_dest_tensors.append(self.fp32_partitioned_groups_flat[i])
                    else:
                        unpinned_fp32_buffer = torch.empty(num_elements,
                                                           device=self.device,
                                                           dtype=self.master_weights_and_grads_dtype)
                        self._swap_in_sub_group_to_flat_buffer(unpinned_fp32_buffer, i)
                        self.optimizer_swapper.initialize_parameters(parameters=[self.fp32_partitioned_groups_flat[i]],
                                                                     src_tensors=[unpinned_fp32_buffer])
                else:
                    num_swap_from_cpu_partitions += 1
                    swap_from_cpu_memory_usage += (fp32_element_size * num_elements)
                    swappable_fp32_tensors.append(self.fp32_partitioned_groups_flat[i])
                    swappable_fp16_src_tensors.append(self.fp16_partitioned_groups_flat[i])
            else:
                cpu_memory_usage += (fp32_element_size * num_elements)
                cpu_memory_sub_groups += 1

                if self.params_in_nvme_and_cpu and tensor is None:
                    unpinned_fp32_buffer = torch.empty(num_elements,
                                                       device=self.device,
                                                       dtype=self.master_weights_and_grads_dtype)
                    self._swap_in_sub_group_to_flat_buffer(unpinned_fp32_buffer, i)
                    self.fp32_partitioned_groups_flat.append(unpinned_fp32_buffer)
                    self._create_momentum_buffer(num_elements, i, ds_id)
                elif self.offload_optimizer:
                    if create_offloaded_master is None:
                        converted = self.fp16_partitioned_groups_flat[i].to(self.subgroup_to_device[i],
                                                                            dtype=self.master_weights_and_grads_dtype)
                        master = converted.clone().detach()
                        if self.offload_optimizer_pin_memory and master.device.type == "cpu":
                            # As ZeRO-1/2 does: the master is copied to the device after every step, which is fast only
                            # from pinned memory (_copy_pinned_master_to_device).
                            master = get_accelerator().pin_memory(master)
                    else:
                        master = create_offloaded_master(tensor, self.subgroup_to_device[i])
                    self.fp32_partitioned_groups_flat.append(master)
                    self._create_momentum_buffer(num_elements, i, ds_id)
                elif self.fp16_partitioned_groups_flat[i].dtype == self.master_weights_and_grads_dtype and \
                        self.fp16_partitioned_groups_flat[i].device == torch.device(self.device):
                    # When the weights are already in the master dtype (a float32 model, with or without torch
                    # autocast), the groups in the so-called "fp16" partitioned groups are updated in place and we
                    # don't need another copy of the weights.
                    self.fp32_partitioned_groups_flat.append(self.fp16_partitioned_groups_flat[i])
                    self.aliased_fp32_sub_groups.add(i)
                    self._create_momentum_buffer(num_elements, i, ds_id)
                else:
                    converted = self.fp16_partitioned_groups_flat[i].to(self.device,
                                                                        dtype=self.master_weights_and_grads_dtype)
                    self.fp32_partitioned_groups_flat.append(converted.clone().detach())
                    self._create_momentum_buffer(num_elements, i, ds_id)
                self.fp32_partitioned_groups_flat[i].ds_id = ds_id

            self.fp32_partitioned_groups_flat[i].requires_grad = True  # keep this in case internal optimizer uses it

        if len(swappable_fp32_tensors) > 0:
            self.optimizer_swapper.initialize_parameters(parameters=swappable_fp32_tensors,
                                                         src_tensors=swappable_fp16_src_tensors)

        if len(nvme_fp32_dest_tensors) > 0:
            fp16_pinned_buffers = self.fp16_groups[0][0].nvme_swapper.reserve_available_buffers()
            assert len(fp16_pinned_buffers) > 0
            self.optimizer_swapper.initialize_from_swapped_fp16_params(fp16_partitions_info=nvme_fp16_partitions_info,
                                                                       fp16_num_elems=nvme_fp16_num_elems,
                                                                       fp16_pinned_buffers=fp16_pinned_buffers,
                                                                       fp32_parameters=nvme_fp32_dest_tensors)
            self.fp16_groups[0][0].nvme_swapper.release_reserved_buffers()

        nvme_gigabytes = nvme_memory_usage / GIGA_BYTES
        print_rank_0(f'Swappable FP32 Partitions: count={num_swappable_partitions} size={nvme_gigabytes:5.2f} GB',
                     force=False)
        if self.params_in_nvme_and_cpu:
            print_rank_0(
                f'Swap from NVMe Partitions: count = {num_swap_from_nvme_partitions}, size = {swap_from_nvme_memory_usage/GIGA_BYTES:5.2f}GB',
                force=False)
            print_rank_0(
                f'Swap from CPU Partitions: count = {num_swap_from_cpu_partitions}, size = {swap_from_cpu_memory_usage/GIGA_BYTES:5.2f}GB',
                force=False)

        cpu_memory_gigabytes = cpu_memory_usage / GIGA_BYTES
        print_rank_0(f'In-Memory FP32 Partitions: count={cpu_memory_sub_groups} size={cpu_memory_gigabytes:5.2f} GB',
                     force=False)

        # Clear for on-the-fly population before the optimizer step
        for param_group in self.optimizer.param_groups:
            param_group['params'] = []

    def _split_by_partition_dtype(self, params_group):
        # A sub group is flattened into one buffer, so it must hold one dtype. Parameters kept in fp32
        # next to bf16/fp16 ones (data_types.keep_in_fp32_modules) form sub groups of their own.
        params_by_dtype = collections.defaultdict(list)
        for param in params_group:
            params_by_dtype[param.ds_tensor.dtype].append(param)
        return [params_by_dtype[dtype] for dtype in sort_dtypes(params_by_dtype.keys())]

    def _create_fp16_sub_groups(self, params_group):
        dtype_groups = self._split_by_partition_dtype(params_group)
        if len(dtype_groups) > 1:
            return [sub_group for params in dtype_groups for sub_group in self._create_fp16_sub_groups(params)]

        params_group_numel = sum([param.partition_numel() for param in params_group])
        sub_group_size = self.sub_group_size

        if sub_group_size is None or sub_group_size >= params_group_numel:
            return [params_group]

        sub_groups = []
        sub_group = []
        local_sub_group_size = 0
        for param in params_group:

            sub_group.append(param)
            local_sub_group_size += param.partition_numel()

            if local_sub_group_size >= sub_group_size or id(param) == id(params_group[-1]):

                sub_groups.append(sub_group)

                sub_group = []
                local_sub_group_size = 0

        return sub_groups

    def _sync_backup_optimizer_group(self, param_group_id):
        """Copy the hyperparameters of a param group to the optimizer of the sub-groups kept on the device.

        LR, momentum and weight decay schedules, set_lr() and checkpoint loads change self.optimizer's groups only.
        """
        backup_group = self.backup_optimizer.param_groups[param_group_id]
        main_group = self.optimizer.param_groups[param_group_id]
        # __init__ rejects bias_correction=False, but a checkpoint load can restore it.
        if not main_group.get("bias_correction", True):
            raise ValueError(PARTIAL_OFFLOAD_NO_BIAS_CORRECTION)
        for key in ("lr", "betas", "eps", "weight_decay"):
            backup_group[key] = main_group[key]

    def _sub_group_optimizer(self, sub_group_id):
        """The optimizer that steps a sub-group and holds its state."""
        if (self.offload_optimizer and self.subgroup_to_device[sub_group_id] != 'cpu'
                and not (self.use_muon and self.sub_groups_using_muon[sub_group_id])):
            return self.backup_optimizer
        return self.optimizer

    def _optimizer_step(self, sub_group_id, grad_scale=None):
        """grad_scale: the factor from _grad_scale_for_cpu_adam, which DeepSpeedCPUAdam applies to each gradient as it
        loads it (the sub-group's gradients were not scaled in place); None when they were."""
        param_group_id = self.sub_group_to_group_id[sub_group_id]
        fp32_param = self.fp32_partitioned_groups_flat[sub_group_id]

        def step_with_gradscaler(optimizer):
            if self.torch_autocast_gradscaler:
                self.torch_autocast_gradscaler.step(optimizer)
                self.torch_autocast_gradscaler.update()
            else:
                if not self.zenflow:
                    optimizer.step()
                else:
                    self.zenflow_cpu_optimizer_step()

        if self.offload_optimizer:
            cur_device = self.subgroup_to_device[sub_group_id]
            if cur_device == 'cpu' or (self.use_muon and self.sub_groups_using_muon[sub_group_id]):
                self.optimizer.param_groups[param_group_id]['params'] = [fp32_param]
                if grad_scale is None:
                    step_with_gradscaler(self.optimizer)
                else:
                    self.optimizer.step(grad_scale=grad_scale)
                self.optimizer.param_groups[param_group_id]['params'] = []
            else:
                self._sync_backup_optimizer_group(param_group_id)
                self.backup_optimizer.param_groups[param_group_id]['params'] = [fp32_param]
                step_with_gradscaler(self.backup_optimizer)
                self.backup_optimizer.param_groups[param_group_id]['params'] = []
        else:
            self.optimizer.param_groups[param_group_id]['params'] = [fp32_param]
            step_with_gradscaler(self.optimizer)
            self.optimizer.param_groups[param_group_id]['params'] = []

    def _swappable_optimizer_subgroup(self, sub_group_id):
        if not self.swap_optimizer:
            return False

        return self.optimizer_swapper.is_swappable_tensor(None,
                                                          numel=self.fp16_partitioned_groups_flat_numel[sub_group_id])

    def _partitioned_params_swap_out(self, i, source=None):
        if source is None:
            source = self.fp32_partitioned_groups_flat[i]
            assert source is not None, f'fp32 parameters of sub_group {i} is None'

        offset = 0
        swap_fp16_params = []
        swap_sources = []
        for param, partitioned_param in zip(self.fp16_groups[i], self.fp16_partitioned_groups[i]):
            src = source.narrow(0, offset, partitioned_param.ds_numel)
            if partitioned_param.status == PartitionedParamStatus.AVAILABLE:
                partitioned_param.data.copy_(src.data)
            else:
                swap_sources.append(src)
                swap_fp16_params.append(param)
            offset += partitioned_param.ds_numel

        if len(swap_fp16_params):
            swap_fp16_params[0].nvme_swapper.swap_out_partitioned_params(dst_fp16_params=swap_fp16_params,
                                                                         src_fp32_params=swap_sources)

    def _set_fp16_partitioned_groups_flat(self):
        # setup flat buffers per subgroup, these are each just sections of the
        # contiguous flat buffer for all parameters that we created earlier.
        # A sub group holds one dtype and lies in that dtype's buffer.
        offsets = collections.defaultdict(int)
        for sub_group in self.fp16_groups:
            dtype = sub_group[0].ds_tensor.dtype
            sub_group_numel = sum(param.partition_numel() for param in sub_group)
            self.fp16_partitioned_groups_flat.append(self.lp_param_buffers[dtype].narrow(
                0, offsets[dtype], sub_group_numel))
            offsets[dtype] += sub_group_numel

    def initialize_optimizer_states(self):
        num_subgroups = len(self.fp16_groups)

        largest_numel = max([sum([p.ds_numel for p in psg]) for psg in self.fp16_partitioned_groups])
        if self.optimizer_replication_enabled:
            largest_numel *= len(self._hpz_replica_ranks)
        gradient_dtype = self.fp32_partitioned_groups_flat[0].dtype
        gradient_buffer = torch.zeros(int(largest_numel), dtype=gradient_dtype, device=self.device)

        timer_names = set()

        # State initialization for the Adagrad optimizer occurs at construction as opposed to other optimizers
        # which do lazy initialization of the state at the first call to step.
        is_adagrad = isinstance(self.optimizer, torch.optim.Adagrad)

        if self.swap_optimizer:
            self.optimizer_swapper.init_timers()

        timer_names.add(INIT_OPTIMIZER_TIMER)
        self.timers(INIT_OPTIMIZER_TIMER).start()

        for i, group in enumerate(self.fp16_groups):
            swappable_optimizer_subgroup = self._swappable_optimizer_subgroup(i)
            swappable_param_subgroup = self.fp16_partitioned_groups_flat[i] is None

            num_elements = int(self.fp16_partitioned_groups_flat_numel[i])

            see_memory_usage(
                f'[Begin] Initialize optimizer states {i} / {num_subgroups} subgroups, num_elems: {num_elements}, swappable opt/param:{swappable_optimizer_subgroup}/{swappable_param_subgroup}',
                force=False)

            if swappable_optimizer_subgroup:
                self._optimizer_states_and_gradient_swap_in(i, timer_names)
                if self.use_muon and self.sub_groups_using_muon[i] and not self.save_muon_momentum_buffer_in_memory:
                    # Create momentum buffer after swap-in so swap files can be created on swap-out.
                    if "momentum_buffer" not in self.optimizer.state.get(self.fp32_partitioned_groups_flat[i], {}):
                        self._create_momentum_buffer(num_elements, i, self.fp32_partitioned_groups_flat[i].ds_id)

            if self.offload_optimizer and not swappable_optimizer_subgroup:
                subgroup_gradient_buffer = torch.zeros(num_elements, dtype=gradient_dtype, device=self.device)
                if self.offload_optimizer_pin_memory:
                    subgroup_gradient_buffer = get_accelerator().pin_memory(subgroup_gradient_buffer)

                self.fp32_partitioned_groups_flat[i].grad = subgroup_gradient_buffer.to(self.subgroup_to_device[i])
            else:
                if self.optimizer_replication_enabled:
                    num_elements *= len(self._hpz_replica_ranks)
                self.fp32_partitioned_groups_flat[i].grad = gradient_buffer.narrow(0, 0, num_elements)

            if swappable_param_subgroup:
                self._partitioned_params_swap_out(i)

            if swappable_optimizer_subgroup:
                self._optimizer_states_and_gradient_swap_out(i, timer_names)

            see_memory_usage(
                f'[End] Initialize optimizer states {i} / {num_subgroups} subgroups, num_elems: {num_elements}, swappable opt/param:{swappable_optimizer_subgroup}/{swappable_param_subgroup}',
                force=False)

        # Initialize the optimizer states with the flattened fp32 partition.
        if is_adagrad:
            self._set_fp32_optimizer_param_groups()
            self.optimizer = torch.optim.Adagrad(self.optimizer.param_groups, **self.optimizer.defaults)
            self._clear_fp32_optimizer_param_groups()

        self.timers(INIT_OPTIMIZER_TIMER).stop()
        self.timers.log(timer_names)

        if self.swap_optimizer:
            self.optimizer_swapper.log_timers()

        if not self.offload_optimizer:
            for group in self.fp32_partitioned_groups_flat:
                group.grad = None

        # Reset steps
        return

    #########################################################################
    #########################ZeRO Partition Gradients########################
    #########################################################################

    def get_first_param_index(self, group_id, param_group, partition_id):
        for index, param in enumerate(param_group):
            param_id = self.get_param_id(param)
            if partition_id in self.param_to_partition_ids[group_id][param_id]:
                return index
        return None

    def initialize_gradient_partitioning_data_structures(self):
        for i, param_group in enumerate(self.fp16_groups):
            total_partitions = self._get_sub_group_partition_count(i)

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
                self.initialize_gradient_partition(i, param_group, partition_id)
                self.is_partition_reduced[i][partition_id] = False
                self.first_param_index_in_partition[i][partition_id] = self.get_first_param_index(
                    i, param_group, partition_id)

    @instrument_w_nvtx
    def independent_gradient_partition_epilogue(self):
        self.report_ipg_memory_usage("In ipg_epilogue before reduce_ipg_grads", 0)
        for comm_dtype in sort_dtypes(self.ipg_buckets.keys()):
            self.__reduce_and_partition_ipg_grads(comm_dtype)
        self.report_ipg_memory_usage("In ipg_epilogue after reduce_ipg_grads", 0)

        if not get_accelerator().resolves_data_dependency():
            self.reduce_and_partition_stream.synchronize()

        for param_id in self.params_already_reduced.keys():
            self.params_already_reduced[param_id] = False

        if self.is_gradient_accumulation_boundary():
            self._fill_missing_grad_partitions()

        #in case of cpu offload, averaged gradients are already in fp32_partitioned_groups_flat.grad
        #TODO: use a similar code path for both cpu_offload and non-cpu offload
        if not self.offload_optimizer:
            for i, sub_group in enumerate(self.fp16_groups):
                #TODO: This is redundant
                self.averaged_gradients[i] = [
                    self.__param_id_to_grad_partition[param.ds_id]
                    if param.requires_grad else torch.zeros_like(param.ds_tensor) for param in sub_group
                ]
        # This method gets called after every backward. With reentrant gradient
        # checkpointing, it may be called multiple times per backward pass (once per phase).
        # We track that the epilogue ran this backward so we can increment micro_step_id
        # at the start of the NEXT forward pass. This ensures all phases within a backward
        # use the same micro_step_id value (copy semantics for all, not accumulate).
        # The increment is deferred to clear_backward_seen_flag() which runs in forward().
        self._epilogue_ran_this_backward = True

    def finalize_gradient_accumulation_boundary(self):
        # Unmanaged mode: partitions already accumulate in __param_id_to_grad_partition; offload still needs deferred boundary copy.
        # Mirror engine boundary for any managed-style readers during step(); finalize itself does not branch on it.
        self.set_gradient_accumulation_boundary(True)
        if self.offload_optimizer:
            self._finalize_offload_gradient_accumulation()

    def _offload_grad_partition_at_boundary(self, param, grad_buffer, offload_fp32_gradients, offload_fp32_offsets):
        # Boundary-only: record grad norm and copy/swap into optimizer FP32 or NVMe buffers.
        i, dest_offset, _ = self.grad_position[self.get_param_id(param)]
        self.norm_for_param_grads[self.get_param_id(param)] = self._param_partition_norm2(param, grad_buffer)
        self._offload_copied_param_ids.add(param.ds_id)

        if self._swappable_optimizer_subgroup(i):
            if i not in offload_fp32_gradients.keys():
                offload_fp32_gradients[i] = []
                offload_fp32_offsets[i] = []

            offload_fp32_gradients[i].append(grad_buffer.to(dtype=self.master_weights_and_grads_dtype))
            offload_fp32_offsets[i].append(dest_offset)
        else:
            fp32_grad_tensor = self.fp32_partitioned_groups_flat[i].grad.narrow(0, dest_offset, grad_buffer.numel())
            fp32_grad_tensor.copy_(grad_buffer.to(dtype=self.master_weights_and_grads_dtype), non_blocking=True)
            self._offload_grad_written_ids.add(param.ds_id)

    def _swap_out_offload_fp32_gradients(self, offload_fp32_gradients, offload_fp32_offsets):
        if not (self.offload_optimizer and self.swap_optimizer):
            return
        for i in offload_fp32_gradients.keys():
            self.optimizer_swapper.swap_out_gradients(parameter=self.fp32_partitioned_groups_flat[i],
                                                      gradient_offsets=offload_fp32_offsets[i],
                                                      gradient_tensors=offload_fp32_gradients[i])

    def _offload_grad_partitions_at_boundary(self, params):
        """Copy the gradient partitions of params to the offloaded fp32 gradients.

        For NVMe-swapped sub-groups, the fp32 copies on the device are swapped out for every reduce_bucket_size param
        elements, as partition_grads does for each gradient bucket, instead of once for the whole model.
        """
        offload_fp32_gradients = {}
        offload_fp32_offsets = {}
        pending_numel = 0
        for param in params:
            grad_buffer = self.__param_id_to_grad_partition[param.ds_id]
            if not get_accelerator().on_accelerator(grad_buffer):
                grad_buffer = grad_buffer.to(get_accelerator().current_device_name(), non_blocking=True)
            self._offload_grad_partition_at_boundary(param, grad_buffer, offload_fp32_gradients, offload_fp32_offsets)
            pending_numel += param.ds_numel
            if pending_numel >= self.reduce_bucket_size:
                self._swap_out_offload_fp32_gradients(offload_fp32_gradients, offload_fp32_offsets)
                offload_fp32_gradients = {}
                offload_fp32_offsets = {}
                pending_numel = 0
        self._swap_out_offload_fp32_gradients(offload_fp32_gradients, offload_fp32_offsets)

    def _finalize_offload_gradient_accumulation(self):
        # Deferred boundary work for params reduced this window (matches managed offload; skips inactive params and
        # those whose gradient was set with the safe_set APIs after their last gradient).
        self._offload_grad_partitions_at_boundary([
            param for param_group in self.fp16_groups for param in param_group
            if param.ds_id in self._offload_boundary_param_ids and param.ds_id not in self._offload_grad_set_param_ids
            and param.ds_id in self.__param_id_to_grad_partition
        ])

    @instrument_w_nvtx
    def _fill_missing_grad_partitions(self):
        """Fill the gradient partitions that the accumulation window ending here did not write.

        A param that got no gradient in the window still has the gradient (or an inf) of the last window it got one
        in; it gets a zero gradient instead, as in ZeRO-1/2. With optimizer offload, partition_grads copies a
        partition to the fp32 gradient only in the boundary micro-step, so the partition of a param last reduced in
        an earlier micro-step is copied here.
        """
        # Only partition_grads of this class records the partitions it writes; SuperOffload and ZenFlow's overlap step
        # replace it.
        if getattr(self.partition_grads, "__func__", None) is not DeepSpeedZeroOptimizer_Stage3.partition_grads:
            return
        # partition_grads gets the gradients only through the IPG buckets. DeepCompile clears them and writes the
        # partitions itself, so they are left as they are.
        if not self.ipg_buckets:
            return
        written = self._offload_boundary_param_ids
        copied = self._offload_copied_param_ids
        if self._params_with_grad_partition is None:
            # As in partition_grads: a param whose partition on this rank is only padding gets no gradient.
            self._params_with_grad_partition = [
                param for group in self.fp16_groups for param in group
                if param.partition_numel() * self._get_param_partition_rank(param) < param.ds_numel
            ]
        all_written = len(written) == len(self._params_with_grad_partition)
        all_copied = not self.offload_optimizer or len(copied) == len(written)
        if all_written and all_copied:
            return

        to_offload = []
        with get_accelerator().stream(self.reduce_and_partition_stream):
            for param in self._params_with_grad_partition:
                if param.ds_id not in written:
                    self.__param_id_to_grad_partition[param.ds_id].zero_()
                    # A later gradient in this window adds to the zeros.
                    written.add(param.ds_id)
                elif not self.offload_optimizer or param.ds_id in copied:
                    continue
                if self.offload_optimizer and param.ds_id not in self._offload_grad_set_param_ids:
                    to_offload.append(param)
            self._offload_grad_partitions_at_boundary(to_offload)
        if not get_accelerator().resolves_data_dependency():
            self.reduce_and_partition_stream.synchronize()

    def _record_grad_set(self, param, value):
        """Record that the safe_set APIs set param's gradient partition to value, so that the boundary keeps it.

        Without optimizer offload they write the gradient partition, which then counts as written. With offload they
        write the fp32 gradient that step() applies: the copies at the boundary must not overwrite it, and the norm
        for clipping is value's, as without offload.
        """
        # As in partition_grads: a param whose partition on this rank is only padding has no gradient here.
        if param.partition_numel() * self._get_param_partition_rank(param) >= param.ds_numel:
            if self.offload_optimizer:
                self.norm_for_param_grads[self.get_param_id(param)] = torch.zeros((),
                                                                                  dtype=get_norm_dtype(),
                                                                                  device=value.device)
            return
        if self.offload_optimizer:
            self._offload_grad_set_param_ids.add(param.ds_id)
            self.norm_for_param_grads[self.get_param_id(param)] = self._param_partition_norm2(param, value)
        else:
            self._offload_boundary_param_ids.add(param.ds_id)

    def overlapping_partition_gradients_reduce_epilogue(self):
        self.independent_gradient_partition_epilogue()

    def create_reduce_and_remove_grad_hooks(self):
        print_rank_0('[Begin] Create gradient reduction hooks')
        self.leaf_parameters = defaultdict(list)
        non_leaf_params_requiring_grad = []

        for i, param_group in enumerate(self.fp16_groups):
            for param in param_group:
                if z3_leaf_parameter(param):
                    self.leaf_parameters[param.ds_z3_leaf_module].append(param)
                elif param.requires_grad:
                    non_leaf_params_requiring_grad.append(param)

        leaf_module_count = len(self.leaf_parameters)

        for i, param_group in enumerate(self.fp16_groups):
            for param in param_group:
                if param.requires_grad:
                    param.all_gather()

                    def wrapper(param):

                        @instrument_w_nvtx
                        def reduce_partition_and_remove_grads(*notneeded):
                            # Evaluate refresh condition before reenter_backward_if_needed()
                            refresh_expected = self.should_refresh_expected_hook_count()
                            # Re-enter backward for subsequent phases in reentrant checkpointing
                            self.reenter_backward_if_needed()

                            self.reduce_ready_partitions_and_remove_grads(param)

                            # Update hook state and run epilogue if all expected hooks have fired
                            if refresh_expected:
                                current_expected = count_used_parameters_in_backward(
                                    non_leaf_params_requiring_grad) + leaf_module_count
                            else:
                                current_expected = self._max_expected_hooks_seen
                            self.update_hook_state_and_maybe_run_epilogue(current_expected)

                        self._grad_acc_hooks.append(register_grad_hook(param, reduce_partition_and_remove_grads))

                    if not z3_leaf_parameter(param):
                        wrapper(param)

                    # Partition the parameter after creating the hook
                    param.partition()

        # We delay reduce for all gradients in the leaf modules until the backward pass of the leaf module is done
        for leaf_module, leaf_parameters in self.leaf_parameters.items():

            def make_hook(params):

                def reduce_leaf_module_grads(module, grad_input, grad_output):
                    # Evaluate refresh condition before reenter_backward_if_needed()
                    refresh_expected = self.should_refresh_expected_hook_count()
                    self.reenter_backward_if_needed()

                    for param in params:
                        # this takes care of grads for MoE experts that didn't participate in the current iteration/layer
                        if param.grad is None:
                            param.grad = torch.zeros_like(param)
                        self.reduce_ready_partitions_and_remove_grads(param)

                    if refresh_expected:
                        current_expected = count_used_parameters_in_backward(
                            non_leaf_params_requiring_grad) + leaf_module_count
                    else:
                        current_expected = self._max_expected_hooks_seen
                    self.update_hook_state_and_maybe_run_epilogue(current_expected)

                return reduce_leaf_module_grads

            assert required_torch_version(min_version=1.8), "Leaf module requires PyTorch >= 1.8"
            self._leaf_module_hooks.append(leaf_module.register_full_backward_hook(make_hook(leaf_parameters)))

        self._remaining_grad_acc_hooks = 0

        print_rank_0('[End] Create gradient reduction hooks')

    def get_param_id(self, param):
        return OptimizerSwapper.parameter_id(param)

    ###############Independent Partition Gradient ########################
    def _is_kept_in_fp32(self, param):
        """A parameter stored in fp32 while the model trains in bf16/fp16 (data_types.keep_in_fp32_modules)."""
        return self.dtype != torch.float32 and param.ds_tensor.dtype == torch.float32

    def get_param_comm_dtype(self, param):
        # A parameter kept in fp32 reduces its gradient in fp32; rounding it to bf16 for the reduction
        # would undo the point of keeping it.
        if self._is_kept_in_fp32(param):
            return torch.float32
        return super().get_param_comm_dtype(param)

    def _grad_accumulation_dtype(self, param):
        if self._is_kept_in_fp32(param):
            return torch.float32
        return self.gradient_accumulation_dtype

    def _partition_dtypes(self):
        return sort_dtypes({param.ds_tensor.dtype for sub_group in self.fp16_groups for param in sub_group})

    def _ipg_bucket_capacity(self, bucket):
        return bucket.buffer.numel() if bucket.buffer is not None else self.reduce_bucket_size

    def reduce_independent_p_g_buckets_and_remove_grads(self, param):
        # Because the ipg bucket is initialized with a random place holder tensor, we must
        # explicitly check that the bucket has any real data in it (self.elements_in_ipg_bucket >
        # 0). Otherwise if the incoming param.ds_numel is large, this branch may get triggered on a
        # garbage data and `self.average_tensor()` will crash because its params_to_reduce will be
        # empty, while reduction_list will have that garbage data.
        if param.grad is None:
            # The hook also fires when the backward delivered no gradient for a parameter in the graph, as when
            # AutoEP stages an expert weight gradient for a later backward. There is nothing to reduce yet.
            return
        comm_dtype = self.get_param_comm_dtype(param)
        bucket = self.ipg_buckets[comm_dtype]
        param_process_group = self._get_param_partition_group(param)
        if bucket.params and bucket.process_group != param_process_group:
            self.report_ipg_memory_usage("In ipg_remove_grads before cross-group reduce_ipg_grads", param.ds_numel)
            self.__reduce_and_partition_ipg_grads(comm_dtype)
        if bucket.elements + param.ds_numel > self._ipg_bucket_capacity(bucket) and bucket.elements > 0:
            self.report_ipg_memory_usage("In ipg_remove_grads before reduce_ipg_grads", param.ds_numel)
            self.__reduce_and_partition_ipg_grads(comm_dtype)

        # deal with a use-case of transient grads that will be generated in a loop for the same computation involving some model params - e.g. when performing a tiled memory calculation that shards the normal single sub-module call into a loop over a shards.
        if getattr(param, "ds_grad_is_ready", True):
            self._apply_autoep_folding_tp_correction(param)
            self._add_grad_to_ipg_bucket(param)

    def configure_autoep_folding_tp_gradient_reduction(self, folding_spec):
        if folding_spec is None or folding_spec.tp_size <= 1:
            self.autoep_folding_tp_group = None
            self.autoep_folding_spec = None
            return
        if self.offload_optimizer and self.use_muon:
            # The offloaded Muon update gathers each parameter's full gradient on its own path, which
            # has not been checked against the folded gradient families.
            raise ValueError("Muon with ZeRO optimizer offload is not supported with AutoEP+AutoTP folding yet.")
        self.autoep_folding_tp_group = groups.get_tensor_model_parallel_group()
        self.autoep_folding_spec = folding_spec

    def _apply_autoep_folding_tp_correction(self, param):
        """Correct one micro-batch gradient for AutoEP + AutoTP folding before it is reduce-scattered.

        The folded MoE layer runs the router on every TP rank and all-gathers the expert outputs
        across the TP group, so the router's gradient needs an average over the TP group and the
        routed experts' a division by the TP size (see ``autoep_folding_gradient_reduction_strategy``).
        Other replicated parameters get the same average, which leaves their already identical
        gradients unchanged. This is the correction the ZeRO-1/2 optimizer applies in its reduce
        hook; it runs on every micro-batch because each one is reduce-scattered and added to the
        partitions separately.
        """
        if self.autoep_folding_tp_group is None or param.grad is None:
            return
        apply_folding_correction_to_grad_buffer(self.autoep_folding_spec,
                                                param,
                                                param.grad,
                                                tp_group=self.autoep_folding_tp_group,
                                                use_correction_marker=False)

    @instrument_w_nvtx
    @torch.no_grad()
    def __add_grad_to_ipg_bucket(self, param: Parameter) -> None:
        if not get_accelerator().resolves_data_dependency():
            self.reduce_and_partition_stream.wait_stream(get_accelerator().current_stream())

        bucket = self.ipg_buckets[self.get_param_comm_dtype(param)]
        if self.contiguous_gradients and bucket.elements + param.grad.numel() <= self._ipg_bucket_capacity(bucket):
            # move the gradient to a contiguous buffer
            with get_accelerator().stream(self.reduce_and_partition_stream):
                # move the parameter's gradient to the contiguous flat buffer
                if self.zenflow and len(param.ds_shape) != 1:
                    transposed_shape = param.grad.t().shape
                    new_grad_tensor = bucket.buffer.narrow(0, bucket.elements,
                                                           param.grad.numel()).view(transposed_shape)
                    new_grad_tensor.copy_(param.grad.t().contiguous(), non_blocking=True)
                else:
                    new_grad_tensor = bucket.buffer.narrow(0, bucket.elements, param.grad.numel()).view_as(param.grad)
                    new_grad_tensor.copy_(param.grad, non_blocking=True)
                if not get_accelerator().is_synchronized_device():
                    param.grad.record_stream(get_accelerator().current_stream())
                param.grad.data = new_grad_tensor

        bucket.params.append(param)
        bucket.process_group = self._get_param_partition_group(param)
        bucket.elements += param.grad.numel()

    # Subclasses can guard writes here. The standard writer keeps its original NVTX range.
    _add_grad_to_ipg_bucket = __add_grad_to_ipg_bucket

    @instrument_w_nvtx
    @torch.no_grad()
    def __reduce_and_partition_ipg_grads(self, communication_data_type: torch.dtype) -> None:
        bucket = self.ipg_buckets[communication_data_type]
        params_in_bucket = bucket.params

        if not params_in_bucket:
            return

        self._assert_same_partition_group(params_in_bucket)

        for param in params_in_bucket:
            if param.grad.numel() != param.ds_numel:
                raise RuntimeError(f"{param.grad.numel()} != {param.ds_numel} Cannot reduce scatter "
                                   f"gradients whose size is not same as the params")

        assert len(set(p.ds_id for p in params_in_bucket)) == len(params_in_bucket)

        while self.param_reduce_events and self.param_reduce_events[0].query():
            self.param_reduce_events.popleft()
        if len(self.param_reduce_events) > self.max_param_reduce_events:
            self.param_reduce_events.popleft().synchronize()

        with get_accelerator().stream(self.reduce_and_partition_stream):
            if self.enable_sanity_checks:
                # Over the ranks that reduce this bucket (its parameters' partition group, as the reduction below).
                # Positions can agree while ranks number the same parameters in another order, and the
                # reduce-scatter below sorts the bucket by ds_id, so ranks compare that order too.
                positions = self.parameter_offload.param_positions
                by_ds_id = sorted(params_in_bucket, key=lambda p: p.ds_id)
                assert_ints_same_as_other_ranks(
                    agreement_ids(params_in_bucket, positions) + agreement_ids(by_ds_id, positions),
                    self._get_param_partition_group(params_in_bucket[0]))

            if self.contiguous_gradients and bucket.elements <= self._ipg_bucket_capacity(
                    bucket) and not self.reduce_scatter:
                grad_bucket = bucket.buffer.narrow(0, 0, bucket.elements)
                grad_partitions = self.__avg_scatter_contiguous_grads(grad_bucket, communication_data_type)
            else:
                params_in_bucket.sort(key=lambda p: p.ds_id)
                grad_partitions = self.__avg_scatter_grads(params_in_bucket, communication_data_type)

            if self.is_zenflow_select_boundary():
                self.update_selected_channels(params_in_bucket, grad_partitions)

            if self.zenflow and self.micro_step >= self.full_warm_up_rounds:
                self._process_selected_fp32_groups_grad(params_in_bucket, grad_partitions)

            self.partition_grads(params_in_bucket, grad_partitions)

            params_in_bucket.clear()
            bucket.elements = 0
            bucket.process_group = None

            if not get_accelerator().handles_memory_backpressure():
                event = get_accelerator().Event()
                event.record()
                self.param_reduce_events.append(event)

    def _muon_update_sub_group(self, i, group_items, communication_data_type: torch.dtype):
        """Run Muon in place on full gradients, for part of sub-group `i`.

        `group_items` holds `(param, dest_offset, grad)`: `dest_offset` is the parameter's offset
        in the sub-group's partitioned momentum and `grad` its full-shape gradient. Each rank
        orthogonalizes a round-robin share of the parameters, then the updates and momentums are
        all-gathered, so every rank ends with the full update in `grad` and its own momentum
        partition written back.
        """
        from deepspeed.runtime.zero.muon.original_muon import muon_update
        params = [param for param, _, _ in group_items]
        grads = [grad for _, _, grad in group_items]
        if not params:
            return
        for param in params:
            if getattr(param, "use_muon", False):
                validate_muon_tp_replicated_param(param)

        momentum_buffer = []
        if self._swappable_optimizer_subgroup(i) and not self.save_muon_momentum_buffer_in_memory:
            # swap-in once, keep resident through update + writeback
            self.optimizer_swapper.swap_in_optimizer_state(parameter=self.fp32_partitioned_groups_flat[i])
            if "momentum_buffer" not in self.optimizer.state.get(self.fp32_partitioned_groups_flat[i], {}):
                self._create_momentum_buffer(self.fp16_partitioned_groups_flat_numel[i], i,
                                             self.fp32_partitioned_groups_flat[i].ds_id)
            state_buffer = self.optimizer.state[self.fp32_partitioned_groups_flat[i]]["momentum_buffer"]
            for param, dest_offset, _ in group_items:
                momentum_buffer.append(state_buffer.narrow(0, dest_offset, param.partition_numel()).clone())
        elif self.save_muon_momentum_buffer_in_memory:
            state_buffer = self.muon_momentum_buffer_partitioned_groups_flat[i]
            for param, dest_offset, _ in group_items:
                momentum_buffer.append(state_buffer.narrow(0, dest_offset, param.partition_numel()).clone())
        else:
            # Non-swappable optimizer (GPU/CPU): momentum buffer lives in optimizer state
            if "momentum_buffer" not in self.optimizer.state.get(self.fp32_partitioned_groups_flat[i], {}):
                self._create_momentum_buffer(self.fp16_partitioned_groups_flat_numel[i], i,
                                             self.fp32_partitioned_groups_flat[i].ds_id)
            state_buffer = self.optimizer.state[self.fp32_partitioned_groups_flat[i]]["momentum_buffer"]
            for param, dest_offset, _ in group_items:
                momentum_buffer.append(state_buffer.narrow(0, dest_offset, param.partition_numel()).clone())

        gathered_params_momentums = self._partitioned_buffers_all_gather(params, momentum_buffer,
                                                                         communication_data_type)

        process_group = self._get_sub_group_process_group(i)
        world_sz = dist.get_world_size(process_group)
        rank = dist.get_rank(process_group)
        # A round can mix projection shapes under GQA, so use padded flat tensors when ranks do not
        # contribute equally sized grads. Process one round at a time to bound temporary memory.
        for base_i in range(0, len(params), world_sz):
            round_params = params[base_i:base_i + world_sz]
            round_grads = grads[base_i:base_i + world_sz]
            round_momentums = gathered_params_momentums[base_i:base_i + world_sz]
            round_count = len(round_grads)
            numels = [g.numel() for g in round_grads]
            uniform_shape = round_count == world_sz and all(g.shape == round_grads[0].shape for g in round_grads)

            if rank < round_count:
                param = round_params[rank]
                g = round_grads[rank]
                m = round_momentums[rank]
                update = muon_update(g,
                                     m,
                                     beta=self.muon_beta,
                                     ns_method=getattr(self, 'muon_ns_method', 'gram'),
                                     num_heads=getattr(param, 'muon_num_heads', None))
                g.data.copy_(update, non_blocking=False)

            if uniform_shape:
                local_grad = round_grads[rank]
                local_momentum = round_momentums[rank]
                grad_out = round_grads
                momentum_out = round_momentums
            else:
                max_numel = max(numels)
                if rank < round_count:
                    local_grad = torch.zeros(max_numel, dtype=g.dtype, device=g.device)
                    local_grad[:g.numel()] = g.view(-1)
                    local_momentum = torch.zeros(max_numel, dtype=m.dtype, device=m.device)
                    local_momentum[:m.numel()] = m.view(-1)
                else:
                    # This rank has no grad to contribute in this round; participate with a dummy
                    # tensor of the agreed-upon shape so the collective still completes.
                    ref_grad = round_grads[0]
                    ref_momentum = round_momentums[0]
                    local_grad = torch.zeros(max_numel, dtype=ref_grad.dtype, device=ref_grad.device)
                    local_momentum = torch.zeros(max_numel, dtype=ref_momentum.dtype, device=ref_momentum.device)
                grad_out = [torch.empty_like(local_grad) for _ in range(world_sz)]
                momentum_out = [torch.empty_like(local_momentum) for _ in range(world_sz)]

            grad_handle = dist.all_gather(grad_out, local_grad, group=process_group, async_op=True)
            momentum_handle = dist.all_gather(momentum_out, local_momentum, group=process_group, async_op=True)
            momentum_handle.wait()
            grad_handle.wait()
            if not uniform_shape:
                for grad, momentum, gathered_grad, gathered_momentum in zip(round_grads, round_momentums, grad_out,
                                                                            momentum_out):
                    grad.data.copy_(gathered_grad[:grad.numel()].view_as(grad), non_blocking=False)
                    momentum.view(-1).data.copy_(gathered_momentum[:momentum.numel()], non_blocking=False)

        for idx, (param, dest_offset, grad) in enumerate(group_items):
            gathered_momentum = gathered_params_momentums[idx]
            chunk_sz = math.ceil(grad.numel() / world_sz)
            start_offset = rank * chunk_sz
            end_offset = start_offset + chunk_sz
            if end_offset > grad.numel():
                buffer_to_update = torch.zeros(chunk_sz,
                                               device=grad.device,
                                               dtype=self._grad_accumulation_dtype(param))
                buffer_to_update[:grad.numel() -
                                 start_offset] = gathered_momentum.view(-1).data[start_offset:grad.numel()]
            else:
                buffer_to_update = gathered_momentum.view(-1).data[start_offset:end_offset]
            if self._swappable_optimizer_subgroup(i) and not self.save_muon_momentum_buffer_in_memory:
                self.optimizer.state[self.fp32_partitioned_groups_flat[i]]["momentum_buffer"].narrow(
                    0, dest_offset, param.partition_numel()).data.copy_(buffer_to_update, non_blocking=False)
            elif self.save_muon_momentum_buffer_in_memory:
                self.muon_momentum_buffer_partitioned_groups_flat[i].narrow(
                    0, dest_offset, param.partition_numel()).data.copy_(buffer_to_update, non_blocking=False)
                # update the momentum buffer in the optimizer state
                self.optimizer.state[self.fp32_partitioned_groups_flat[i]][
                    "momentum_buffer"] = self.muon_momentum_buffer_partitioned_groups_flat[i]
            else:
                # Non-swappable optimizer (GPU/CPU): write directly to optimizer state
                self.optimizer.state[self.fp32_partitioned_groups_flat[i]]["momentum_buffer"].narrow(
                    0, dest_offset, param.partition_numel()).data.copy_(buffer_to_update, non_blocking=False)
        if self._swappable_optimizer_subgroup(i) and not self.save_muon_momentum_buffer_in_memory:
            self.optimizer_swapper.swap_out_optimizer_state(parameter=self.fp32_partitioned_groups_flat[i])

    def _apply_muon_to_accumulated_grads(self):
        """Orthogonalize each Muon parameter's accumulated gradient once per optimizer step.

        Without optimizer offload the reduce path leaves Muon out, so the partitions hold the
        gradient summed over every micro-batch of the step, as they do for any other optimizer.
        Running Muon there instead, once per bucket per micro-batch, advanced the momentum
        `gradient_accumulation_steps` times per step and orthogonalized partial gradients
        (#8443). Called after the overflow check, so a step the loss scaler discards leaves the
        momentum alone, and before the norm, which keeps being taken over the Muon update.
        CPU/NVMe offload dispatches to its storage-aware update using the same step boundary.
        """
        if not self.use_muon:
            return
        if self.offload_optimizer:
            self._apply_muon_updates_cpu_offload()
            return
        for i, group in enumerate(self.fp16_groups):
            if not self.sub_groups_using_muon[i] or not group:
                continue
            self.sub_groups_lacking_loss_scale.add(i)
            rank = dist.get_rank(group=self._get_sub_group_process_group(i))
            partitions = self.averaged_gradients[i]
            # Bound what is materialized at once, as the reduce path's buckets did.
            start = 0
            while start < len(group):
                end, numel = start, 0
                while end < len(group) and (end == start or numel + group[end].ds_numel <= self.reduce_bucket_size):
                    numel += group[end].ds_numel
                    end += 1
                params, chunk = group[start:end], partitions[start:end]
                full_grads = self._partitioned_buffers_all_gather(params, chunk, self.communication_data_type)
                group_items = [(param, self.grad_position[self.get_param_id(param)][1], full_grad)
                               for param, full_grad in zip(params, full_grads)]
                self._muon_update_sub_group(i, group_items, self.communication_data_type)
                for param, partition, update in zip(params, chunk, full_grads):
                    offset = rank * param.partition_numel()
                    num_elements = max(0, min(param.partition_numel(), param.ds_numel - offset))
                    if num_elements > 0:
                        partition.narrow(0, 0, num_elements).copy_(update.view(-1).narrow(0, offset, num_elements))
                start = end

    @instrument_w_nvtx
    def __avg_scatter_contiguous_grads(self, buffer_to_reduce: Tensor,
                                       communication_data_type: torch.dtype) -> List[Tensor]:
        bucket = self.ipg_buckets[communication_data_type]
        params_in_bucket = bucket.params
        self._assert_same_partition_group(params_in_bucket)
        process_group = bucket.process_group
        dtype = buffer_to_reduce.dtype
        if communication_data_type != dtype:
            buffer_to_reduce = buffer_to_reduce.to(communication_data_type)
        if self.postscale_gradients and self.gradient_predivide_factor != 1.0:
            buffer_to_reduce = buffer_to_reduce.div_(self.gradient_predivide_factor)

        world_sz = dist.get_world_size(process_group)
        rank = dist.get_rank(process_group)
        averaging_world_sz = self._gradient_averaging_world_size(params_in_bucket, world_sz)
        buffer_to_reduce.div_(averaging_world_sz / float(self.sequence_parallel_size))

        dist.all_reduce(buffer_to_reduce, group=process_group)

        if self.postscale_gradients and self.gradient_predivide_factor != 1.0:
            buffer_to_reduce = buffer_to_reduce.mul(self.gradient_predivide_factor)

        # Parameters kept in fp32 accumulate in fp32; they share a bucket with the others only when the
        # communication dtype is fp32 too, and then each partition is converted on its own.
        accumulation_dtypes = {self._grad_accumulation_dtype(p) for p in params_in_bucket}
        if len(accumulation_dtypes) == 1 and communication_data_type != next(iter(accumulation_dtypes)):
            buffer_to_reduce = buffer_to_reduce.to(next(iter(accumulation_dtypes)))

        grad_partitions = []
        grad_offset_in_buffer = 0
        for param in params_in_bucket:
            grad = param.grad
            chunk_sz = math.ceil(grad.numel() / world_sz)

            start_offset = grad_offset_in_buffer + min(rank * chunk_sz, grad.numel())
            end_offset = grad_offset_in_buffer + min(rank * chunk_sz + chunk_sz, grad.numel())

            accumulation_dtype = self._grad_accumulation_dtype(param)
            partition = buffer_to_reduce[start_offset:end_offset].to(accumulation_dtype)
            if param.partition_numel() != partition.numel():
                padded_partition = torch.zeros(param.partition_numel(), device=grad.device, dtype=accumulation_dtype)
                if partition.numel() > 0:
                    padded_partition[:partition.numel()] = partition
                grad_partitions.append(padded_partition)
            else:
                grad_partitions.append(partition)
            grad_offset_in_buffer += grad.numel()

        return grad_partitions

    @instrument_w_nvtx
    def __avg_scatter_grads(self, params_to_reduce: List[Parameter],
                            communication_data_type: torch.dtype) -> List[Tensor]:
        """average gradients and scatter partitions across ranks"""
        self._assert_same_partition_group(params_to_reduce)
        process_group = self._get_param_partition_group(params_to_reduce[0])

        full_grads_for_rank = [p.grad for p in params_to_reduce]
        if communication_data_type != self.dtype:
            full_grads_for_rank = [g.to(communication_data_type) for g in full_grads_for_rank]

        if self.postscale_gradients and self.gradient_predivide_factor != 1.0:
            full_grads_for_rank = [g.div(self.gradient_predivide_factor) for g in full_grads_for_rank]

        local_world_size = get_accelerator().device_count()
        global_world_size = dist.get_world_size()
        num_nodes = global_world_size // local_world_size
        if self.all2all_process_group is not None and num_nodes > 1:
            grad_partitions_for_rank = all_to_all_quant_reduce(full_grads_for_rank, self.all2all_process_group)
        else:
            grad_partitions_for_rank = reduce_scatter_coalesced(full_grads_for_rank, process_group)

        if self.postscale_gradients and self.gradient_predivide_factor != 1.0:
            grad_partitions_for_rank = [g.mul(self.gradient_predivide_factor) for g in grad_partitions_for_rank]

        partition_world_size = dist.get_world_size(group=process_group)
        averaging_world_size = self._gradient_averaging_world_size(params_to_reduce, partition_world_size) / float(
            self.sequence_parallel_size)
        if averaging_world_size != partition_world_size:
            scale = partition_world_size / float(averaging_world_size)
            grad_partitions_for_rank = [g.mul(scale) for g in grad_partitions_for_rank]

        grad_partitions_for_rank = [
            g.to(self._grad_accumulation_dtype(p)) for g, p in zip(grad_partitions_for_rank, params_to_reduce)
        ]

        return grad_partitions_for_rank

    def set_grad_positions(self):
        for i, group in enumerate(self.fp16_groups):
            current_offset = 0
            for param in group:
                param_id = self.get_param_id(param)
                num_elements = param.partition_numel()

                self.grad_position[param_id] = [int(i), int(current_offset), int(num_elements)]
                current_offset += num_elements
        see_memory_usage("After Set Grad positions", force=False)

    def _constant_buffered_norm2(self, input, buffer_size=250000000):
        norm = None
        for part in input.view(-1).split(buffer_size):
            if norm is None:
                norm = part.data.to(get_norm_dtype()).norm(2)**2.0
            else:
                norm += part.data.to(get_norm_dtype()).norm(2)**2.0
        return norm**0.5

    def _zenflow_transposed_shape(self, param):
        if self.zenflow and len(param.ds_shape) > 1:
            return tuple(param.ds_shape)
        return None

    def _valid_param_grad_partition(self, param, grad_partition):
        flat_offset = param.partition_numel() * self._get_param_partition_rank(param)
        valid_numel = min(grad_partition.numel(), max(0, param.ds_numel - flat_offset))
        if valid_numel <= 0:
            return None, flat_offset
        if valid_numel < grad_partition.numel():
            return grad_partition.reshape(-1).narrow(0, 0, valid_numel), flat_offset
        return grad_partition, flat_offset

    def _param_partition_norm2(self, param, grad_partition, counts_every_rank=None):
        valid_grad, flat_offset = self._valid_param_grad_partition(param, grad_partition)
        if valid_grad is None:
            return torch.zeros((), dtype=get_norm_dtype(), device=grad_partition.device)
        if counts_every_rank is None:
            counts_every_rank = self._grad_norm_counts_every_rank([param], self._get_param_partition_group(param))
        if counts_every_rank or get_tp_replicated_flat_range(param) is None or self.model_parallel_rank == 0:
            return self._constant_buffered_norm2(valid_grad)
        norm_dtype = get_norm_dtype()
        chunk_norms = []
        for included, excluded in iter_tp_replicated_slices(valid_grad,
                                                            param,
                                                            self.model_parallel_rank,
                                                            flat_offset=flat_offset,
                                                            transposed_shape=self._zenflow_transposed_shape(param)):
            for sub in included:
                chunk_norms.append(self._constant_buffered_norm2(sub))
            sentinel = nonfinite_sentinel_for_slices(excluded, dtype=norm_dtype, device=grad_partition.device)
            if sentinel is not None:
                chunk_norms.append(sentinel.squeeze(0))
        if not chunk_norms:
            return torch.zeros((), dtype=norm_dtype, device=grad_partition.device)
        if len(chunk_norms) == 1:
            return chunk_norms[0]
        return torch.linalg.vector_norm(torch.stack(chunk_norms), ord=2)

    def set_norm_for_param_grad_in_gpu(self, param):
        param_id = self.get_param_id(param)
        self.norm_for_param_grads[param_id] = self._param_partition_norm2(param, param.grad)

    def _local_grad_norm_squared(self, params, counts_every_rank):
        total = 0.0
        for param in params:
            if counts_every_rank or is_model_parallel_parameter(param) or self.model_parallel_rank == 0:
                param_id = self.get_param_id(param)
                if param_id in self.norm_for_param_grads:
                    total += self.norm_for_param_grads[param_id]**2
        return total

    def complete_grad_norm_calculation_for_cpu_offload(self, params):
        self._assert_same_partition_group(params)
        process_group = self._get_param_partition_group(params[0])
        counts_every_rank = self._grad_norm_counts_every_rank(params, process_group)
        total_norm = self._local_grad_norm_squared(params, counts_every_rank)
        norm_type = 2.0

        # Sum across all model parallel GPUs.
        total_norm_cuda = get_accelerator().FloatTensor([float(total_norm)])

        dist.all_reduce(total_norm_cuda, op=dist.ReduceOp.SUM, group=process_group)

        if not counts_every_rank:
            self._model_parallel_all_reduce(tensor=total_norm_cuda, op=dist.ReduceOp.SUM)
        autoep_ep_group = self._autoep_expert_parallel_group(params)
        if pg_utils.is_parallel(autoep_ep_group):
            dist.all_reduce(total_norm_cuda, op=dist.ReduceOp.SUM, group=autoep_ep_group)

        total_norm = total_norm_cuda[0]**(1. / norm_type)

        mask_nan_or_inf_with_val_inplace(total_norm, device=total_norm.device)

        return total_norm.cpu()

    @instrument_w_nvtx
    def partition_grads(self, params_to_release: List[Parameter], grad_partitions: List[Tensor]) -> None:
        offload_fp32_gradients = {}
        offload_fp32_offsets = {}
        buffers = []
        for param, grad_partition in zip(params_to_release, grad_partitions):

            contains_real_data = param.partition_numel() * self._get_param_partition_rank(param) < param.ds_numel
            if not contains_real_data:
                # this grad partition is empty - don't need to do anything
                param.grad = None
                continue

            # The param's first gradient of the window replaces what its partition holds from an earlier window; later
            # ones, including one from another reentrant checkpoint segment of the same backward, add to it.
            first_grad = param.ds_id not in self._offload_boundary_param_ids
            self._offload_boundary_param_ids.add(param.ds_id)
            # With offload, the boundary copies a gradient that comes after a safe_set call over the value set.
            self._offload_grad_set_param_ids.discard(param.ds_id)

            # move or accumulate gradient partition to target buffer
            grad_buffer = self.__param_id_to_grad_partition[param.ds_id].narrow(0, 0, grad_partition.numel())
            buffers.append(grad_buffer)
            if first_grad:  # don't accumulate
                grad_buffer.copy_(grad_partition, non_blocking=True)
                # ensure grad buffer is a CUDA buffer to speed up the next few
                # operations and so it can be used asynchronously
                grad_buffer = grad_buffer.to(grad_partition.device, non_blocking=True)
            elif get_accelerator().on_accelerator(grad_buffer):
                grad_buffer.add_(grad_partition.to(grad_buffer.dtype).view(grad_buffer.shape))
            else:
                # if dst is CPU, copy first to src device, do the addition
                # there, then move back to dst. adding directly to cpu is very slow
                cuda_grad_buffer = grad_buffer.to(grad_partition.device, non_blocking=True)
                cuda_grad_buffer.add_(grad_partition.to(grad_buffer.dtype).view(cuda_grad_buffer.shape))
                grad_buffer.copy_(cuda_grad_buffer, non_blocking=True)
                # ensure grad buffer is a CUDA buffer to speed up the next few
                # operations and so it can be used asynchronously
                grad_buffer = cuda_grad_buffer

            # offload the gradient partition if applicable
            if self.offload_optimizer:
                if self.is_gradient_accumulation_boundary():
                    self._offload_grad_partition_at_boundary(param, grad_buffer, offload_fp32_gradients,
                                                             offload_fp32_offsets)
                else:
                    self._offload_copied_param_ids.discard(param.ds_id)

            # free the gradient
            if not get_accelerator().is_synchronized_device():
                if param.grad is not None:
                    param.grad.record_stream(get_accelerator().current_stream())
            param.grad = None

        self._swap_out_offload_fp32_gradients(offload_fp32_gradients, offload_fp32_offsets)
        return buffers

    def _partitioned_buffers_all_gather(self,
                                        params: List[Parameter],
                                        buffers_to_allgather: List[Tensor],
                                        communication_data_type: torch.dtype,
                                        additional_buffers_to_allgather: List[Tensor] = None):
        """
        Allgather the partitioned buffers of the parameters to the global buffer.
        Args:
            params: List[Parameter]
            buffers_to_allgather: List[Tensor]
            communication_data_type: torch.dtype
            additional_buffers_to_allgather: Optional second buffer list to gather in the same collective.
        Returns:
            List[Tensor], or one list per buffer list when an additional list is provided.
        """

        buffer_lists = [buffers_to_allgather]
        if additional_buffers_to_allgather is not None:
            buffer_lists.append(additional_buffers_to_allgather)
        assert all(len(params) == len(buffers) for buffers in buffer_lists), \
            "params and buffers_to_allgather must have the same length"
        assert all(param.partition_numel() == buffer.numel() for buffers in buffer_lists for param, buffer in zip(params,
                                                                                                                     buffers)), \
            "params and buffers_to_allgather must have the same numel"
        self._assert_same_partition_group(params)
        process_group = self._get_param_partition_group(params[0])
        partition_count = dist.get_world_size(group=process_group)
        if partition_count == 1:
            outputs = []
            for buffers in buffer_lists:
                list_outputs = []
                for param, buffer in zip(params, buffers):
                    full_numel = getattr(param, "ds_numel", param.numel())
                    full_shape = getattr(param, "ds_shape", param.shape)
                    list_outputs.append(
                        buffer.to(communication_data_type).view(-1).narrow(0, 0, full_numel).view(full_shape))
                outputs.append(list_outputs)
            return outputs[0] if additional_buffers_to_allgather is None else outputs

        buffer_numels = [sum(buffer.numel() for buffer in buffers) for buffers in buffer_lists]
        local_numel = sum(buffer_numels)
        output_numel = sum(numel * partition_count for numel in buffer_numels)
        device = buffers_to_allgather[0].device
        cache_key = (id(process_group), partition_count, local_numel, output_numel, communication_data_type, device)
        cache = self._muon_allgather_buffers.pop(cache_key, None)
        if cache is None:
            reduce_buffer = torch.empty(partition_count * local_numel, dtype=communication_data_type, device=device)
            local_buffer = torch.empty(local_numel, dtype=communication_data_type, device=device)
            cache_bytes = (local_buffer.numel() + reduce_buffer.numel()) * communication_data_type.itemsize
            if cache_bytes <= self._muon_allgather_max_cached_bytes:
                while (self._muon_allgather_buffers
                       and self._muon_allgather_buffer_bytes + cache_bytes > self._muon_allgather_max_cached_bytes):
                    _, evicted = self._muon_allgather_buffers.popitem(last=False)
                    self._muon_allgather_buffer_bytes -= evicted[2]
                self._muon_allgather_buffers[cache_key] = (local_buffer, reduce_buffer, cache_bytes)
                self._muon_allgather_buffer_bytes += cache_bytes
        else:
            local_buffer, reduce_buffer, cache_bytes = cache
            self._muon_allgather_buffers[cache_key] = cache

        # Returned tensors remain live through the Muon update; don't recycle their storage
        # as scratch for the next all-gather (e.g. the momentum gather that follows the grad gather).
        rearrange_buffer = torch.empty(output_numel, dtype=communication_data_type, device=device)
        buffer_offsets = [0]
        for buffer_numel in buffer_numels:
            buffer_offsets.append(buffer_offsets[-1] + buffer_numel)
        for list_idx, buffers in enumerate(buffer_lists):
            offset = buffer_offsets[list_idx]
            copy_offset = offset
            for buffer in buffers:
                numel = buffer.numel()
                local_buffer.narrow(0, copy_offset, numel).copy_(buffer, non_blocking=True)
                copy_offset += numel
        my_rank = dist.get_rank(group=process_group)
        partition = reduce_buffer.narrow(0, local_numel * my_rank, local_numel)
        partition.copy_(local_buffer, non_blocking=False)
        dist.all_gather_into_tensor(reduce_buffer, partition, group=process_group)
        outputs = []
        rearranged_offset = 0
        for list_idx, buffers in enumerate(buffer_lists):
            param_partition_offsets = [0]
            for buffer in buffers:
                param_partition_offsets.append(param_partition_offsets[-1] + buffer.numel())
            list_outputs = []
            for idx, param in enumerate(params):
                num_elements = buffers[idx].numel()
                for partition_idx in range(partition_count):
                    source_offset = (local_numel * partition_idx + buffer_offsets[list_idx] +
                                     param_partition_offsets[idx])
                    sliced = reduce_buffer.narrow(0, source_offset, num_elements)
                    rearrange_buffer.narrow(0, rearranged_offset, num_elements).copy_(sliced, non_blocking=False)
                    rearranged_offset += num_elements
                full_numel = getattr(param, "ds_numel", param.numel())
                full_shape = getattr(param, "ds_shape", param.shape)
                list_outputs.append(
                    rearrange_buffer.narrow(0, rearranged_offset - num_elements * partition_count,
                                            full_numel).view(full_shape))
            outputs.append(list_outputs)
        return outputs[0] if additional_buffers_to_allgather is None else outputs

    def _clear_muon_allgather_buffers(self):
        self._muon_allgather_buffers.clear()
        self._muon_allgather_buffer_bytes = 0

    def reduce_ready_partitions_and_remove_grads(self, param):
        if self._coalesce_grad_reduction:
            return
        self.reduce_independent_p_g_buckets_and_remove_grads(param)

    def zero_reduced_gradients(self, partition_id, i):

        def are_all_related_partitions_reduced(params_id):
            for partition_id in self.param_to_partition_ids[i][params_id]:
                if not self.is_partition_reduced[i][partition_id]:
                    return False
            return True

        for params_id in self.is_grad_computed[i][partition_id]:
            if are_all_related_partitions_reduced(params_id):
                self.param_dict[params_id].grad = None

    def quantize_nontrainable_params(self):
        """ In ZeRO-3, when the zero_quantized_nontrainable_weights flag is set, we quantize the non-trainable weights and also store them in quantized format. However, this check for trainable/non-trainable is done when deepspeed initializes the partitioning. So, if the user changes the trainable/non-trainable status of a parameter after the partitioning is done (e.g. LoRA), the user needs to re-quantize the non-trainable weights by calling this function.
        """
        if not self.zero_quantized_nontrainable_weights:
            print_rank_0(
                "Warning: quantize_nontrainable_params() called with zero_quantized_nontrainable_weights disabled, return without doing anything",
                force=True)
            return
        quantizer_module = get_weight_quantizer()

        def quantize_dstensor(tensor):
            assert tensor.dtype == torch.float16, (
                f"zero_quantized_nontrainable_weights requires fp16 partitions, got {tensor.dtype}")
            partition_size = tensor.ds_numel
            ds_status = tensor.status
            final_location = tensor.final_location
            tensor, scale = quantizer_module.quantize(tensor)
            setattr(tensor, QUANT_SCALE_ATTR, scale)
            tensor.ds_numel = partition_size
            tensor.status = ds_status
            tensor.final_location = final_location
            tensor.requires_grad = False
            return tensor

        for param in self.module.parameters():
            if hasattr(param, "ds_tensor") and (param.ds_tensor.numel() <= 2048 or param.ds_numel <= 500000):
                # skip small parameters
                continue
            ds_tensor = getattr(param, "ds_tensor", None)
            if not is_quantized_partition(ds_tensor) and should_quantize_nontrainable_partition(
                    param, ds_tensor, True):
                param.ds_tensor = quantize_dstensor(ds_tensor)
            secondary_tensor = getattr(param, "ds_secondary_tensor", None)
            if not is_quantized_partition(secondary_tensor) and should_quantize_nontrainable_partition(
                    param, secondary_tensor, True):
                param.ds_secondary_tensor = quantize_dstensor(secondary_tensor)
        get_accelerator().synchronize()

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

    def allreduce_bucket(self, bucket, rank=None, log=None, group=None):
        rank = None
        if group is None:
            group = self.dp_process_group
        tensor = self.flatten(bucket)

        tensor_to_allreduce = tensor

        if pg_correctness_test:
            communication_data_type = torch.float32
        else:
            communication_data_type = self.communication_data_type

        if communication_data_type != tensor.dtype:
            tensor_to_allreduce = tensor.to(communication_data_type)

        tensor_to_allreduce.div_(dist.get_world_size(group=group) / float(self.sequence_parallel_size))

        #    "All Reducing"
        dist.all_reduce(tensor_to_allreduce, group=group)

        if communication_data_type != tensor.dtype and tensor is not tensor_to_allreduce:
            tensor.copy_(tensor_to_allreduce)

        return tensor

    # if rank is specified do a reduction instead of an allreduce
    def allreduce_and_copy(self, small_bucket, rank=None, log=None, group=None):
        if group is None:
            group = self.dp_process_group
        with get_accelerator().stream(self.reduction_stream):
            allreduced = self.allreduce_bucket(small_bucket, rank=rank, log=log, group=group)
            if rank is None or rank == dist.get_rank(group=group):
                for buf, synced in zip(small_bucket, self.unflatten(allreduced, small_bucket)):
                    buf.copy_(synced)

    def allreduce_no_retain(self, bucket, numel_per_bucket=500000000, rank=None, log=None, group=None):
        small_bucket = []
        numel = 0
        for tensor in bucket:
            small_bucket.append(tensor)
            numel = numel + tensor.numel()
            if numel > numel_per_bucket:
                self.allreduce_and_copy(small_bucket, rank=rank, log=None, group=group)
                small_bucket = []
        if len(small_bucket) > 0:
            self.allreduce_and_copy(small_bucket, rank=rank, log=log, group=group)

    #############################################################################
    #############################################################################
    #############################################################################

    # views the tensor as multiple partitions and returns
    # those partitions
    def get_data_parallel_partitions(self, tensor, group=None):
        if group is None:
            group = self.dp_process_group
        partitions = []

        dp = dist.get_world_size(group=group)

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

    def get_partition_info(self, tensor_list, partition_size, partition_id):
        params_in_partition = []
        params_not_in_partition = []

        start_index = partition_size * partition_id
        end_index = partition_size * (partition_id + 1)

        current_index = 0
        first_offset = 0

        for tensor in tensor_list:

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

            current_index = current_index + tensor_size

        return params_in_partition, params_not_in_partition, first_offset

    @instrument_w_nvtx
    def zero_grad(self, set_to_none=True):
        """
        Zero FP16 parameter grads.
        """
        self.micro_step_id = 0
        # The next gradient of each param starts a new window (see partition_grads).
        self._offload_boundary_param_ids = set()
        self._offload_copied_param_ids = set()
        self._offload_grad_set_param_ids = set()
        # Reset the epilogue flag so the next forward doesn't increment micro_step_id.
        # Without this, calling zero_grad() between backward and forward would cause
        # micro_step_id to be incremented at the next forward, leading to incorrect
        # gradient accumulation behavior.
        self._epilogue_ran_this_backward = False

        # FP32 grad should never exist.
        # For speed, set model fp16 grad to None by default
        for group in self.fp16_groups:
            for p in group:
                if set_to_none:
                    if p.grad is not None and get_accelerator().on_accelerator(p.grad):
                        p.grad.record_stream(get_accelerator().current_stream())
                    p.grad = None
                else:
                    if p.grad is not None:
                        p.grad.detach_()
                        p.grad.zero_()

    def clear_backward_seen_flag(self):
        """Clear the backward seen flag and increment micro_step_id if epilogue ran.

        This override defers the micro_step_id increment from the epilogue to here.
        With reentrant gradient checkpointing, the epilogue may be called multiple
        times per backward pass, but we only want to increment micro_step_id once
        after the backward is complete. By incrementing here at the start of the
        NEXT forward, all phases within a backward use the same micro_step_id value.
        """
        # Increment micro_step_id if the epilogue ran during the previous backward.
        # This is deferred from independent_gradient_partition_epilogue() to ensure
        # all phases within a backward use the same micro_step_id (copy semantics).
        if self._epilogue_ran_this_backward:
            self.micro_step_id += 1

        # Call base class to reset flags (including _epilogue_ran_this_backward)
        super().clear_backward_seen_flag()

    def _model_parallel_all_reduce(self, tensor, op):
        """ Perform all reduce within model parallel group, if any.
        """
        if pg_utils.is_parallel(self.model_parallel_group):
            dist.all_reduce(tensor=tensor, op=op, group=self.model_parallel_group)

    @instrument_w_nvtx
    def get_grad_norm_direct(self, gradients, params, norm_type=2):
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
        self._assert_same_partition_group(params)
        process_group = self._get_param_partition_group(params[0])
        norm_type = float(norm_type)
        if norm_type == inf:
            device = get_accelerator().current_device_name()
            local_maxes = []
            for g, p in zip(gradients, params):
                valid_grad, _ = self._valid_param_grad_partition(p, g)
                if valid_grad is not None:
                    local_maxes.append(valid_grad.data.abs().max().to(device=device, dtype=torch.float32))
            if local_maxes:
                local_max = torch.stack(local_maxes).max()
                total_norm_cuda = torch.where(torch.isnan(local_max), torch.full_like(local_max, float('inf')),
                                              local_max).reshape(1)
            else:
                total_norm_cuda = torch.zeros((1, ), dtype=torch.float32, device=device)
            dist.all_reduce(total_norm_cuda, op=dist.ReduceOp.MAX, group=process_group)

            # Take max across all GPUs.
            self._model_parallel_all_reduce(tensor=total_norm_cuda, op=dist.ReduceOp.MAX)
            autoep_ep_group = self._autoep_expert_parallel_group(params)
            if pg_utils.is_parallel(autoep_ep_group):
                dist.all_reduce(total_norm_cuda, op=dist.ReduceOp.MAX, group=autoep_ep_group)
            total_norm = total_norm_cuda[0]
        else:
            counts_every_rank = self._grad_norm_counts_every_rank(params, process_group)
            grad_norms = []
            for g, p in zip(gradients, params):
                if counts_every_rank or is_model_parallel_parameter(p) or (self.model_parallel_rank == 0):
                    valid_grad, flat_offset = self._valid_param_grad_partition(p, g)
                    if valid_grad is None:
                        continue
                    if counts_every_rank:
                        slice_iter = (([valid_grad], []), )
                    else:
                        slice_iter = iter_tp_replicated_slices(valid_grad,
                                                               p,
                                                               self.model_parallel_rank,
                                                               flat_offset=flat_offset,
                                                               transposed_shape=self._zenflow_transposed_shape(p))
                    for included, excluded in slice_iter:
                        for sub in included:
                            grad_norms.append(
                                sub.to(get_accelerator().device_name(),
                                       non_blocking=True).to(get_norm_dtype()).norm(norm_type))
                        sentinel = nonfinite_sentinel_for_slices(excluded,
                                                                 dtype=get_norm_dtype(),
                                                                 device=get_accelerator().device_name())
                        if sentinel is not None:
                            grad_norms.append(sentinel.squeeze(0))

            # Sum across all model parallel GPUs.
            if len(grad_norms) == 0:
                # FIX https://github.com/deepspeedai/DeepSpeed/issues/3564
                total_norm_cuda = torch.tensor(0, dtype=gradients[0].dtype).to(get_accelerator().device_name()).to(
                    get_norm_dtype())
            else:
                # Each entry is ||g||_norm_type and the 1/norm_type root is taken below, so
                # both the per-tensor norm above and this exponent follow norm_type.
                total_norm_cuda = torch.sum(torch.pow(torch.stack(grad_norms), norm_type))

            dist.all_reduce(total_norm_cuda, op=dist.ReduceOp.SUM, group=process_group)

            if not counts_every_rank:
                self._model_parallel_all_reduce(tensor=total_norm_cuda, op=dist.ReduceOp.SUM)
            autoep_ep_group = self._autoep_expert_parallel_group(params)
            if pg_utils.is_parallel(autoep_ep_group):
                dist.all_reduce(total_norm_cuda, op=dist.ReduceOp.SUM, group=autoep_ep_group)

            total_norm = total_norm_cuda**(1. / norm_type)

        norm_is_inf = total_norm.isinf()
        norm_is_nan = total_norm.isnan()
        inf_or_nan = norm_is_nan.logical_or(norm_is_inf)

        err = torch.tensor(-1.0, device=self.device, dtype=torch.float)
        total_norm = torch.where(inf_or_nan, err, total_norm)

        return total_norm

    # creates a flat fused tensor from the tensor list starting at the first_offset
    # in the first tensor of the list. If there are not enough elements in the tensor
    # list then the flat tensor will be padded with zeros
    def get_flat_partition(self, tensor_list, first_offset, partition_size, return_tensor_list=False):
        flat_tensor_list = []
        current_size = 0
        for i, tensor in enumerate(tensor_list):
            if tensor.grad is None:
                tensor.grad = torch.zeros_like(tensor)

            tensor = tensor.grad
            num_elements = tensor.numel()
            tensor_offset = 0

            # we need to offset to get to the right element
            if i == 0 and first_offset > 0:
                tensor_offset = first_offset
                num_elements = num_elements - tensor_offset

            # we dont need all elements of the tensor
            if num_elements > (partition_size - current_size):
                num_elements = partition_size - current_size

            # we need a narrow view of the tensor based on the tensor offset and number of elements that
            # we need from this tensor
            if tensor_offset > 0 or num_elements < tensor.numel():
                flat_tensor_list.append(tensor.contiguous().view(-1).narrow(0, int(tensor_offset), int(num_elements)))
            else:
                flat_tensor_list.append(tensor)

            current_size = current_size + num_elements

        # this means its the last partition and does not align with the dp boundary. We need to pad before flattening
        if current_size < partition_size:
            flat_tensor_list.append(
                torch.zeros(int(partition_size - current_size),
                            dtype=tensor_list[0].dtype,
                            device=tensor_list[0].device))

        if return_tensor_list:
            return flat_tensor_list

        return self.flatten(flat_tensor_list)

    def free_grad_in_param_list(self, param_list):
        for p in param_list:
            p.grad = None

    def reset_cpu_buffers(self):
        self.norm_for_param_grads = {}

    def _pre_step(self):
        # Normally done at the end of the boundary backward already; unmanaged mode has no boundary backward.
        self._fill_missing_grad_partitions()
        self.micro_step_id = 0
        self._offload_boundary_param_ids = set()
        self._offload_copied_param_ids = set()
        self._offload_grad_set_param_ids = set()
        # Before the overflow check, so that a skipped step also leaves the gradients as the in-place scaling would; it
        # reads which gradients the window ending here overwrote.
        self._apply_all_deferred_grad_scales()
        self._offload_grad_written_ids = set()
        # Also reset the epilogue flag so the next iteration starts fresh.
        # Without this, the flag from the last backward before step() would cause
        # an increment in the next forward(), which is wrong.
        self._epilogue_ran_this_backward = False

        print_rank_0("Inside Step function")
        see_memory_usage("In step before checking overflow", force=False)

        print_rank_0("Finished Tracing at Beginning of Step")
        self._get_param_coordinator().hierarchy = 0

        print_rank_0("Finished Tracing at Beginning of Step")

        # Clear any stale params from ipg_buckets. This is needed because with
        # reentrant checkpointing (use_reentrant=True), the backward pass can
        # leave params in the buckets that weren't properly processed, causing
        # errors in the next iteration.
        for bucket in self.ipg_buckets.values():
            bucket.clear_params()

    def _muon_update_lacks_loss_scale(self, sub_group_id):
        """Whether this sub-group holds a Muon update that has to be scaled like a gradient.

        Newton-Schulz returns the same update at any loss scale, so unlike a gradient it does not
        carry the scale that the norm and unscale_and_clip_grads assume. The path that writes
        such an update marks its sub-group in `sub_groups_lacking_loss_scale`; step() scales
        the marked ones back.
        """
        return self.loss_scale != 1.0 and sub_group_id in self.sub_groups_lacking_loss_scale

    @instrument_w_nvtx
    def _get_norm_groups(self):
        norm_groups = []
        for i, group in enumerate(self.fp16_groups):
            if self.offload_optimizer:
                norm_groups.append(self.complete_grad_norm_calculation_for_cpu_offload(self.fp16_groups[i]))
            else:
                norm = self.get_grad_norm_direct(self.averaged_gradients[i], self.fp16_groups[i])
                if self._muon_update_lacks_loss_scale(i):
                    # Leave the -1 an invalid norm is masked to as it is.
                    norm = torch.where(norm >= 0, norm * self.loss_scale, norm)
                norm_groups.append(norm)
        return norm_groups

    @instrument_w_nvtx
    @torch.no_grad()
    def _apply_muon_updates_cpu_offload(self):
        """Orthogonalize full logical gradients before clipping CPU-offloaded updates."""
        if not self.use_muon:
            return
        from deepspeed.runtime.zero.muon.original_muon import muon_update

        accelerator_device = get_accelerator().current_device_name()
        for sub_group_id, params in enumerate(self.fp16_groups):
            muon_params = [param for param in params if getattr(param, "use_muon", False)]
            if not muon_params:
                continue

            if self._swappable_optimizer_subgroup(sub_group_id):
                self._optimizer_states_and_gradient_swap_in(sub_group_id)

            fp32_param = self.fp32_partitioned_groups_flat[sub_group_id]
            subgroup_numel = int(self.fp16_partitioned_groups_flat_numel[sub_group_id])
            if self.save_muon_momentum_buffer_in_memory:
                momentum = self.muon_momentum_buffer_partitioned_groups_flat.get(sub_group_id)
                momentum_was_created = momentum is None or momentum.numel() != subgroup_numel
                if momentum_was_created:
                    self._create_momentum_buffer(subgroup_numel, sub_group_id, fp32_param.ds_id)
                    momentum = self.muon_momentum_buffer_partitioned_groups_flat[sub_group_id]
            else:
                state = self.optimizer.state.setdefault(fp32_param, {})
                momentum = state.get("momentum_buffer")
                momentum_was_created = momentum is None or momentum.numel() != subgroup_numel
                if momentum_was_created:
                    # A newly allocated state is zero on every rank, so it needs no all-gather.
                    self._create_momentum_buffer(subgroup_numel, sub_group_id, fp32_param.ds_id)
                    momentum = state["momentum_buffer"]

            local_grad_parts = []
            local_momentum_parts = []
            for param in muon_params:
                _, dest_offset, _ = self.grad_position[self.get_param_id(param)]
                numel = param.partition_numel()
                local_grad_parts.append(fp32_param.grad.narrow(0, dest_offset, numel).to(accelerator_device))
                if not momentum_was_created:
                    local_momentum_parts.append(momentum.narrow(0, dest_offset, numel).to(accelerator_device))

            if momentum_was_created:
                full_grads = self._partitioned_buffers_all_gather(muon_params, local_grad_parts,
                                                                  self.gradient_accumulation_dtype)
                full_momentums = [torch.zeros_like(full_grad) for full_grad in full_grads]
            else:
                full_grads, full_momentums = self._partitioned_buffers_all_gather(
                    muon_params,
                    local_grad_parts,
                    self.gradient_accumulation_dtype,
                    additional_buffers_to_allgather=local_momentum_parts)

            # Unscale gathered gradients prior to Newton-Schulz and momentum tracking,
            # since Newton-Schulz normalizes spectral norm and loses gradient scale.
            loss_scale = float(self.loss_scale)
            if loss_scale != 1.0:
                for grad in full_grads:
                    grad.div_(loss_scale)

            optimizer_group = self.optimizer.param_groups[self.sub_group_to_group_id[sub_group_id]]

            for param, full_grad, full_momentum in zip(muon_params, full_grads, full_momentums):
                validate_muon_tp_replicated_param(param)
                update = muon_update(full_grad,
                                     full_momentum,
                                     beta=optimizer_group["momentum"],
                                     ns_method=optimizer_group.get("ns_method", "gram"),
                                     is_expert_group=getattr(param, "is_expert_group", False),
                                     num_heads=getattr(param, "muon_num_heads", None))
                partition_numel = param.partition_numel()
                partition_rank = self._get_param_partition_rank(param)
                start = partition_rank * partition_numel
                real_numel = min(partition_numel, max(0, param.ds_numel - start))
                local_update = torch.zeros(partition_numel, dtype=update.dtype, device=accelerator_device)
                if real_numel > 0:
                    local_update[:real_numel].copy_(update.view(-1).narrow(0, start, real_numel))
                _, dest_offset, _ = self.grad_position[self.get_param_id(param)]
                # Rescale by loss_scale so downstream unscale_and_clip_grads cancels it cleanly
                scaled_local_update = local_update * loss_scale if loss_scale != 1.0 else local_update
                fp32_param.grad.narrow(0, dest_offset,
                                       partition_numel).copy_(scaled_local_update.to(fp32_param.grad.dtype))
                local_momentum = torch.zeros(partition_numel, dtype=full_momentum.dtype, device=accelerator_device)
                if real_numel > 0:
                    local_momentum[:real_numel].copy_(full_momentum.view(-1).narrow(0, start, real_numel))
                momentum.narrow(0, dest_offset, partition_numel).copy_(local_momentum.to(momentum.dtype))
                self.norm_for_param_grads[self.get_param_id(param)] = self._param_partition_norm2(
                    param, scaled_local_update)

            if self.save_muon_momentum_buffer_in_memory and fp32_param in self.optimizer.state:
                self.optimizer.state[fp32_param]["momentum_buffer"] = momentum

            if self._swappable_optimizer_subgroup(sub_group_id):
                self._writeback_swap_state(sub_group_id,
                                           write_opt_state=not self.save_muon_momentum_buffer_in_memory,
                                           write_gradients=True)

    @instrument_w_nvtx
    def _prepare_fp32_grad_for_sub_group(self, sub_group_id):
        partition_id = dist.get_rank(group=self._get_sub_group_process_group(sub_group_id))

        single_grad_partition = self.flatten(self.averaged_gradients[sub_group_id]).to(
            self.fp32_partitioned_groups_flat[sub_group_id].dtype)

        if self.optimizer_replication_enabled:
            single_grad_partition = self._gather_hpz_optimizer_lanes(single_grad_partition)

        assert single_grad_partition.numel() == self.fp32_partitioned_groups_flat[sub_group_id].numel(), \
            "averaged gradients have different number of elements that partition size {} {} {} {}".format(
                single_grad_partition.numel(), self.fp32_partitioned_groups_flat[sub_group_id].numel(), sub_group_id, partition_id)

        self.fp32_partitioned_groups_flat[sub_group_id].grad = single_grad_partition

        if not get_accelerator().is_synchronized_device():
            for grad in filter(lambda g: get_accelerator().on_accelerator(g), self.averaged_gradients[sub_group_id]):
                grad.record_stream(get_accelerator().current_stream())

        self.averaged_gradients[sub_group_id] = None

    @instrument_w_nvtx
    def _prepare_sub_group(self, sub_group_id, timer_names):
        see_memory_usage(f'Before prepare optimizer sub group {sub_group_id}', force=False)
        if self._swappable_optimizer_subgroup(sub_group_id):
            self._optimizer_states_and_gradient_swap_in(sub_group_id, timer_names)
        elif not self.offload_optimizer:
            self._prepare_fp32_grad_for_sub_group(sub_group_id)
        see_memory_usage(f'After prepare optimizer sub group {sub_group_id}', force=False)

    def _optimizer_states_and_gradient_swap_in(self, sub_group_id, timer_names=None):
        param_length = self.fp16_partitioned_groups_flat_numel[sub_group_id]
        fp32_param_id = self.get_param_id(self.fp32_partitioned_groups_flat[sub_group_id])
        assert self._swappable_optimizer_subgroup(sub_group_id), \
            f'Parameter {fp32_param_id} of numel={param_length} is not swappable'

        see_memory_usage(f'pre-step Before swapping in optimizer tensors {sub_group_id}', force=False)
        if timer_names is not None:
            timer_names.add(OPTIMIZER_SWAP_IN_STATE_TIMER)
            self.timers(OPTIMIZER_SWAP_IN_STATE_TIMER).start()

        self.optimizer_swapper.swap_in_optimizer_state(
            parameter=self.fp32_partitioned_groups_flat[sub_group_id],
            async_parameter=self.next_swappable_fp32_partitioned_groups[sub_group_id]
            if timer_names is not None else None)

        if timer_names is not None:
            self.timers(OPTIMIZER_SWAP_IN_STATE_TIMER).stop()
        see_memory_usage(f'pre-step After swapping in optimizer tensors {sub_group_id}', force=False)

    @instrument_w_nvtx
    def _release_sub_group(self, sub_group_id, timer_names):
        see_memory_usage(f'Before release optimizer sub group {sub_group_id}', force=False)
        # get rid of the fp32 gradients. Not needed anymore
        if not self.offload_optimizer:
            self.fp32_partitioned_groups_flat[sub_group_id].grad = None

        if self._swappable_optimizer_subgroup(sub_group_id):
            self._optimizer_states_and_gradient_swap_out(sub_group_id, timer_names)
        see_memory_usage(f'After release optimizer sub group {sub_group_id}', force=False)

    # create a flat tensor aligned at the alignment boundary
    @instrument_w_nvtx
    def flatten_dense_tensors_aligned(self, tensor_list, alignment):
        num_elements = 0
        for tens in tensor_list:
            num_elements = num_elements + tens.numel()

        remaining = num_elements % alignment

        if remaining:
            elements_to_add = alignment - remaining
            pad_tensor = torch.zeros(elements_to_add, device=tensor_list[0].device, dtype=tensor_list[0].dtype)
            padded_tensor_list = tensor_list + [pad_tensor]

            num_elements = num_elements + elements_to_add
        else:
            padded_tensor_list = tensor_list

        return self.flatten(padded_tensor_list)

    def _optimizer_states_and_gradient_swap_out(self, sub_group_id, timer_names=None):
        param_length = self.fp16_partitioned_groups_flat_numel[sub_group_id]
        fp32_param_id = self.get_param_id(self.fp32_partitioned_groups_flat[sub_group_id])
        assert self._swappable_optimizer_subgroup(sub_group_id), \
            f'Parameter {fp32_param_id} of numel={param_length} is not swappable'

        see_memory_usage(f'post-step Before swapping out optimizer tensors {sub_group_id}', force=False)
        if timer_names is not None:
            timer_names.add(OPTIMIZER_SWAP_OUT_STATE_TIMER)
            self.timers(OPTIMIZER_SWAP_OUT_STATE_TIMER).start()

        self.optimizer_swapper.swap_out_optimizer_state(
            parameter=self.fp32_partitioned_groups_flat[sub_group_id],
            async_swap=self.next_swappable_fp32_partitioned_groups[sub_group_id] is not None)

        if timer_names is not None:
            self.timers(OPTIMIZER_SWAP_OUT_STATE_TIMER).stop()
        see_memory_usage(f'post-step After swapping out optimizer tensors {sub_group_id}', force=False)

        # get rid of the fp32 gradients. Not needed anymore
        self.fp32_partitioned_groups_flat[sub_group_id].grad = None

    def _release_swap_buffers(self, sub_group_id):
        self.optimizer_swapper.release_swap_buffers(parameter=self.fp32_partitioned_groups_flat[sub_group_id])
        self.fp32_partitioned_groups_flat[sub_group_id].grad = None

    def _writeback_swap_state(self, sub_group_id, write_opt_state, write_gradients):
        self.optimizer_swapper.writeback_optimizer_state_and_gradients(self.fp32_partitioned_groups_flat[sub_group_id],
                                                                       write_opt_state, write_gradients)
        self.fp32_partitioned_groups_flat[sub_group_id].grad = None

    def _unflatten_partitioned_parameters(self, sub_group_id):
        updated_params = self.unflatten(self.fp16_partitioned_groups_flat[sub_group_id],
                                        self.fp16_partitioned_groups[sub_group_id])

        for partitioned_param, q in zip(self.fp16_partitioned_groups[sub_group_id], updated_params):
            partitioned_param.data = q.data

    def _overflow_clean_up(self, prev_scale):
        see_memory_usage('After overflow before clearing gradients', force=False)
        self.zero_grad(set_to_none=True)

        if self.offload_optimizer:
            self.reset_cpu_buffers()
        else:
            self.averaged_gradients = {}

        see_memory_usage('After overflow after clearing gradients', force=False)

    @instrument_w_nvtx
    def _overflow_check_and_loss_scale_update(self, update_scale=True):

        # First compute norm for all group so we know if there is overflow
        self.overflow = False
        if self.dtype == torch.float16:
            self.check_overflow()

        if not update_scale:
            return self.overflow

        return self._loss_scale_update_and_overflow_cleanup()

    def _loss_scale_update_and_overflow_cleanup(self):
        #loss scaling related computation
        prev_scale = self.loss_scale
        self._update_scale(self.overflow)

        if self.overflow:
            self._global_grad_norm = float("inf")
            self._overflow_clean_up(prev_scale)

        return self.overflow

    @instrument_w_nvtx
    def _post_step(self, timer_names):
        if self.offload_optimizer:
            self.reset_cpu_buffers()

        #Gathering persisting parameters
        if len(self.persistent_parameters) > 0:
            self.persistent_parameters[0].all_gather(self.persistent_parameters)

        if self.swap_optimizer:
            self.optimizer_swapper.log_timers()

        self.invalidate_secondary_tensor()

        self.timers.log(timer_names)

        see_memory_usage('After zero_optimizer step', force=False)
        print_rank_0("------------------Finishing Step-----------------------")

    def _master_pinned_at_construction(self, sub_group_id):
        """Whether _create_fp32_partitions pinned this sub-group's CPU master partition (offload_optimizer.pin_memory;
        NVMe-swapped sub-groups are managed by the optimizer swapper)."""
        master = self.fp32_partitioned_groups_flat[sub_group_id]
        return (not self._swappable_optimizer_subgroup(sub_group_id) and get_accelerator().is_pinned(master))

    @instrument_w_nvtx
    def _copy_pinned_master_to_device(self, dst, src):
        """Copy the pinned CPU master partition ``src`` into the low-precision device partition ``dst``.

        The master goes to the device in its own dtype and is cast there, the form #5301 introduced in ZeRO-1/2:
        ``dst.copy_(src)`` would cast on the CPU into a pageable temporary and copy from that at a few GB/s."""
        dst.copy_(src.to(dst.device, non_blocking=True))
        # Callers expect the partition on the device when this returns: the parameter all-gathers of the next forward
        # run on a stream that does not wait for this one.
        event = get_accelerator().Event()
        event.record()
        event.synchronize()

    def _can_copy_back_from_cpu_adam(self, sub_group_id):
        """Whether _cpu_adam_step_and_copy_back can replace _optimizer_step + _reassign_or_swap_out_partitioned_parameters
        for this CPU sub-group (asked only when _grad_scale_for_cpu_adam returned a factor): the device partition is
        bfloat16, offload_optimizer.pin_memory is set, and the CPU Adam build can write the bfloat16 copy."""
        dst = self.fp16_partitioned_groups_flat[sub_group_id]
        if dst is None or not self.offload_optimizer_pin_memory:
            return False
        if dst.dtype != torch.bfloat16 or dst.device.type == "cpu":
            return False
        return self.optimizer.copy_supported()

    @instrument_w_nvtx
    def _cpu_adam_step_and_copy_back(self, sub_group_id, grad_scale):
        """CPU Adam on this sub-group in pieces: for each piece the kernel updates the fp32 parameters and writes them in
        bfloat16 into one of two pinned buffers, which is copied to the device partition while the next piece is
        updated. Replaces _optimizer_step followed by _copy_pinned_master_to_device, which reads the fp32 master again
        and copies twice the bytes to a float32 device temporary of the whole sub-group; same values, same rounding."""
        param_group_id = self.sub_group_to_group_id[sub_group_id]
        fp32_param = self.fp32_partitioned_groups_flat[sub_group_id]
        dst = self.fp16_partitioned_groups_flat[sub_group_id].data.view(-1)
        piece_numel = self._cpu_adam_copy_piece_numel
        if self._cpu_adam_copy_buffers is None:
            self._cpu_adam_copy_buffers = [
                get_accelerator().pin_empty(piece_numel, dtype=torch.bfloat16) for _ in range(2)
            ]
        buffers = self._cpu_adam_copy_buffers
        copy_events = [None, None]
        piece_id = 0

        def before_piece(param, start, count):
            event = copy_events[piece_id % 2]
            if event is not None:
                # The copy out of this buffer, two pieces ago, must finish before the kernel writes it again.
                event.synchronize()
            return buffers[piece_id % 2][:count]

        def after_piece(param, start, count, out):
            nonlocal piece_id
            dst[start:start + count].copy_(out, non_blocking=True)
            event = get_accelerator().Event()
            event.record()
            copy_events[piece_id % 2] = event
            piece_id += 1

        self.optimizer.param_groups[param_group_id]['params'] = [fp32_param]
        self.optimizer.step(grad_scale=grad_scale, bf16_copy=(piece_numel, before_piece, after_piece))
        self.optimizer.param_groups[param_group_id]['params'] = []
        # As _copy_pinned_master_to_device: the partition must be on the device when this returns (the next forward's
        # parameter all-gathers run on a stream that does not wait for this one).
        last_event = copy_events[(piece_id - 1) % 2] if piece_id > 0 else None
        if last_event is not None:
            last_event.synchronize()
        self._unflatten_partitioned_parameters(sub_group_id)

    @instrument_w_nvtx
    def _reassign_or_swap_out_partitioned_parameters(self, sub_group_id):
        if self.fp16_partitioned_groups_flat[sub_group_id] is not None:
            # When torch autocast is enabled, groups in fp16_partitioned_groups are in fp32 already and those in
            # fp32_partitioned_groups are aliases. Calling tensor.data.copy_ will not trigger any copy in that case.
            dst = self.fp16_partitioned_groups_flat[sub_group_id].data
            src = self.fp32_partitioned_groups_flat[sub_group_id].data
            if self.optimizer_replication_enabled:
                src = self._hpz_primary_lane(src)
            if self._master_pinned_at_construction(sub_group_id) and dst.device.type != "cpu":
                self._copy_pinned_master_to_device(dst, src)
            else:
                dst.copy_(src)

            #unflatten fp16 parameter subgroup
            self._unflatten_partitioned_parameters(sub_group_id)
        else:
            self._partitioned_params_swap_out(sub_group_id)

    def override_loss_scale(self, loss_scale):
        if loss_scale != self.external_loss_scale:
            logger.info(f'[deepspeed] setting loss scale from {self.external_loss_scale} -> {loss_scale}')
        self.custom_loss_scaler = True
        self.external_loss_scale = loss_scale

    @instrument_w_nvtx
    def step(self, closure=None):
        """
            Not supporting closure.
        """
        self._pre_step()
        self._partition_all_parameters()

        # Raw overflow discards the step before Muon. The norm is taken over the Muon
        # update, and an invalid group-norm sentinel shares that same loss-scale update.
        self._overflow_check_and_loss_scale_update(update_scale=False)
        scaled_global_grad_norm = None
        if not self.overflow:
            self._apply_muon_to_accumulated_grads()
            norm_groups = self._get_norm_groups()
            scaled_global_grad_norm = combine_grad_norm_groups(norm_groups)
            if self.optimizer_replication_enabled:
                dist.broadcast(scaled_global_grad_norm, src=0, group=self.dp_process_group)
            if is_invalid_grad_norm(scaled_global_grad_norm):
                self.overflow = True

        if self._loss_scale_update_and_overflow_cleanup():
            if self.swap_optimizer:
                self.optimizer_swapper.log_timers()
            return

        # Stash unscaled gradient norm
        self._global_grad_norm = scaled_global_grad_norm / self.loss_scale

        timer_names = set()

        timer_names.add(OPTIMIZER_STEP_TIMER)
        self.timers(OPTIMIZER_STEP_TIMER).start()

        if not self.offload_optimizer:
            # The epilogue has copied all gradients into the partition buffers. Clear the
            # model gradients once, rather than visiting every parameter for each sub-group.
            self.zero_grad(set_to_none=True)

        if self.optimizer_replication_enabled:
            self._hpz_adam_step_complete = False

        #update parameters one sub group at a time
        for sub_group_id, group in enumerate(self.fp16_groups):

            #prepare optimizer states, gradients and fp32 parameters for update
            self._prepare_sub_group(sub_group_id, timer_names)
            if self._muon_update_lacks_loss_scale(sub_group_id):
                self.fp32_partitioned_groups_flat[sub_group_id].grad.mul_(self.loss_scale)

            #scale the fp32 gradients; DeepSpeedCPUAdam applies the factor as it loads each gradient instead
            grad_scale = self._grad_scale_for_cpu_adam(sub_group_id, scaled_global_grad_norm)
            if grad_scale is None:
                self.unscale_and_clip_grads(sub_group_id, scaled_global_grad_norm)
            elif grad_scale != 1.0:
                self._deferred_grad_scale[sub_group_id] = grad_scale

            if grad_scale is not None and self._can_copy_back_from_cpu_adam(sub_group_id):
                #one kernel pass updates the fp32 parameters and writes their bf16 copy, piece by piece
                self._cpu_adam_step_and_copy_back(sub_group_id, grad_scale)
            else:
                #apply the optimizer step on the sub group and copy fp32 parameters to fp16
                if grad_scale is None:
                    self._optimizer_step(sub_group_id)
                else:
                    self._optimizer_step(sub_group_id, grad_scale=grad_scale)

                #put fp16 parameters in appropriate location
                self._reassign_or_swap_out_partitioned_parameters(sub_group_id)

            #release memory or swap out optimizer states of fp32 parameters
            self._release_sub_group(sub_group_id, timer_names)

        self.timers(OPTIMIZER_STEP_TIMER).stop()

        self._post_step(timer_names)
        if self.optimizer_replication_enabled:
            if self._hpz_adam_step_event is not None:
                self._hpz_adam_step_event.record()
            self._hpz_adam_step_complete = True

        # warn user about caching allocator flushes
        memory_stats = get_accelerator().memory_stats()
        alloc_retries = memory_stats.get("num_alloc_retries")
        if alloc_retries is None:
            alloc_retries = 0
        if alloc_retries > self.n_caching_allocator_flushes:
            if dist.get_rank() == 0:
                logger.warning(
                    "%d pytorch allocator cache flushes since last step. this happens "
                    "when there is high memory pressure and is detrimental to "
                    "performance. if this is happening frequently consider adjusting "
                    "settings to reduce memory consumption. If you are unable to "
                    "make the cache flushes go away consider adding "
                    "get_accelerator().empty_cache() calls in your training loop to ensure "
                    "that all ranks flush their caches at the same time",
                    alloc_retries - self.n_caching_allocator_flushes)
            self.n_caching_allocator_flushes = alloc_retries

    def dump_pre_step_gradients(self, debug_fp32_grads):
        # Dump gradient norms for debugging
        for i, _ in enumerate(self.fp16_groups):
            print(f'Pre-Step Dump Norms for Group {i} FP16P, FP16G, FP32G, FP32GUC')
            for fp16_param, fp32_grad in zip(self.fp16_groups[i], debug_fp32_grads[i]):
                param_id = self.get_param_id(fp16_param)
                fp16_grad_norm = self.debug_fp16_grads[i][param_id]

                fp32_grad_norm = [float(t.data.float().norm(2)) for t in fp32_grad]
                norm_list = [fp16_grad_norm, fp32_grad_norm]
                print(f'Pre-Step Norms {i} {param_id} = {norm_list}')

    def dump_post_step_gradients(self):
        # Dump gradient norms for debugging
        for i, group in enumerate(self.fp16_groups):
            print(f'Post-Step Dump Norms for Group {i} FP16P, FP16DS, FP16FLAT, FP32FLAT')
            unflat_fp16 = self.unflatten(self.fp16_groups_flat[i], self.fp16_groups[i])
            unflat_fp32 = self.unflatten(self.fp32_partitioned_groups_flat[i], self.fp16_groups[i])
            for j, p in enumerate(self.fp16_groups[i]):
                param_id = self.get_param_id(p)
                param_norm = float(p.data.float().norm(2))
                ds_norm = float(p.ds_tensor.data.float().norm(2))

                unflat_norm = [float(t.data.float().norm(2)) for t in [unflat_fp16[j], unflat_fp32[j]]]
                norm_list = [param_norm, ds_norm] + unflat_norm
                print(f'Post-Step Norms {i} {param_id} = {norm_list}')

    def _combined_grad_scale(self, total_norm):
        # compute combined scale factor for this group
        combined_scale = self.loss_scale
        if self.clip_grad > 0.:
            # norm is in fact norm*scale
            clip = ((total_norm / self.loss_scale) + 1e-6) / self.clip_grad
            clip = torch.clamp(clip, min=1.0)
            combined_scale = clip * self.loss_scale
        return combined_scale

    @instrument_w_nvtx
    def unscale_and_clip_grads(self, sub_group_id, total_norm):
        combined_scale = self._combined_grad_scale(total_norm)
        self.fp32_partitioned_groups_flat[sub_group_id].grad.mul_(1. / combined_scale)

    def _grad_scale_for_cpu_adam(self, sub_group_id, total_norm):
        """The factor unscale_and_clip_grads would multiply this sub-group's gradients by, when DeepSpeedCPUAdam can
        apply it while loading each gradient instead; None otherwise.

        Scaling the CPU gradients in place is a separate pass over every offloaded gradient (read and write), done even
        when the factor is 1. DeepSpeedCPUAdam.step(grad_scale=...) does the same float multiply on each loaded
        gradient, so the update is unchanged. The gradients themselves are multiplied later, and only where the next
        accumulation window did not overwrite them (_apply_deferred_grad_scale). Only for float32 gradients and master
        weights on the CPU, without a GradScaler, ZenFlow, NVMe swapping or Muon.
        """
        if not self.deepspeed_adam_offload or self.subgroup_to_device[sub_group_id] != 'cpu':
            return None
        if self.torch_autocast_gradscaler or self.zenflow or self.swap_optimizer or self.use_muon:
            return None
        fp32_param = self.fp32_partitioned_groups_flat[sub_group_id]
        grad = fp32_param.grad
        if grad is None or grad.dtype != torch.float32 or fp32_param.dtype != torch.float32 or grad.device.type != 'cpu':
            return None
        if not self.optimizer.grad_scale_supported():
            return None
        return float(1. / self._combined_grad_scale(total_norm))

    def _apply_deferred_grad_scale(self, sub_group_id):
        """Multiply the gradients that a fused CPU Adam step left unscaled by its factor, except the ones overwritten
        since then. A parameter that is not reduced in a window keeps its older gradient, and the next step reads it
        again; the in-place path has multiplied it by every step's factor, so it must hold the same value here."""
        factor = self._deferred_grad_scale.pop(sub_group_id, None)
        if factor is None:
            return
        fp32_grad = self.fp32_partitioned_groups_flat[sub_group_id].grad
        for param in self.fp16_groups[sub_group_id]:
            if param.ds_id in self._offload_grad_written_ids:
                continue
            _, dest_offset, num_elements = self.grad_position[self.get_param_id(param)]
            fp32_grad.narrow(0, dest_offset, num_elements).mul_(factor)

    def _apply_all_deferred_grad_scales(self):
        for sub_group_id in list(self._deferred_grad_scale):
            self._apply_deferred_grad_scale(sub_group_id)

    def _check_overflow(self, partition_gradients=True):
        self.overflow = self.has_overflow(partition_gradients)

    # `params` is a list / generator of torch.Variable
    def has_overflow_serial(self, params, is_grad_list=False):
        for p in params:
            if p.grad is not None and self._has_inf_or_nan(p.grad.data):
                return True

        return False

    def has_overflow_partitioned_grads_serial(self):
        for i in range(len(self.fp16_groups)):
            for j, grad in enumerate(self.averaged_gradients[i]):
                if grad is not None and self._has_inf_or_nan(grad.data, j):
                    return True
        return False

    @instrument_w_nvtx
    def has_overflow(self, partition_gradients=True):
        if partition_gradients:
            with get_accelerator().stream(self.reduce_and_partition_stream):
                # One buffer per gradient dtype: parameters kept in fp32 have their own.
                for grad_buffer in self.grad_partitions_flat_buffers.values():
                    self.inf_or_nan_tracker.logical_or_(has_inf_or_nan(grad_buffer))

                overflow_gpu = self.inf_or_nan_tracker.clone().to(get_accelerator().current_device_name()).to(
                    torch.uint8)
                self.inf_or_nan_tracker.zero_()

            if not get_accelerator().resolves_data_dependency():
                get_accelerator().default_stream().wait_stream(self.reduce_and_partition_stream)
            dist.all_reduce(overflow_gpu, op=dist.ReduceOp.MAX, group=self.dp_process_group)

        else:
            params = []
            for group in self.fp16_groups:
                for param in group:
                    params.append(param)

            overflow = self.has_overflow_serial(params, is_grad_list=partition_gradients)
            overflow_gpu = get_accelerator().ByteTensor([overflow])

        # Since each model parallel GPU carries only part of the model,
        # make sure overflow flag is synced across all the model parallel GPUs
        self._model_parallel_all_reduce(tensor=overflow_gpu, op=dist.ReduceOp.MAX)

        overflow = overflow_gpu[0].item()
        return bool(overflow)

    # `x` is a torch.Tensor
    @staticmethod
    def _has_inf_or_nan(x, j=None):
        return has_inf_or_nan(x)

    def backward_prologue(self):
        if self.swap_optimizer:
            self.optimizer_swapper.pre_backward()

        if self.zenflow:
            self.zenflow_backward_prologue()

        see_memory_usage("Before backward", force=False)

    def backward_epilogue(self):
        if self.zenflow:
            self.zenflow_backward_epilogue()

        if self.swap_optimizer:
            self.optimizer_swapper.post_backward()

        # Release params of submodules whose post-backward hook never fired this microbatch
        # (e.g. a checkpointed block fed a no-grad input). No-op when the backward stack is empty.
        self.parameter_offload.release_backward_leftovers()

    def get_fp32_grad_partitions(self) -> Dict[int, Dict[int, Tensor]]:
        """get fp32 gradient partition dictionary
        accessed as grad_dict[parameter_group_index][parameter_index]
        """
        if not get_accelerator().resolves_data_dependency():
            self.reduce_and_partition_stream.synchronize()
        grad_dict = collections.defaultdict(dict)
        if self.offload_optimizer:
            self._apply_all_deferred_grad_scales()
            for group in self.fp16_groups:
                for param_idx, param in enumerate(group):
                    group_idx, dest_offset, num_elements = self.grad_position[self.get_param_id(param)]
                    fp32_grad = self.fp32_partitioned_groups_flat[group_idx].grad.narrow(0, dest_offset, num_elements)
                    grad_dict[group_idx][param_idx] = fp32_grad
        else:
            for group_idx, group in self.averaged_gradients.items():
                for param_idx, gradient in enumerate(group):
                    grad_dict[group_idx][param_idx] = gradient.float()

        return grad_dict

    def _fp32_state_allgather(self, param, fp32_state_partition):
        process_group = self._get_param_partition_group(param)
        partition_count = dist.get_world_size(group=process_group)
        reduce_buffer = torch.empty(partition_count * fp32_state_partition.numel(),
                                    dtype=self.master_weights_and_grads_dtype,
                                    device=param.device)
        my_rank = dist.get_rank(group=process_group)
        partition = reduce_buffer.narrow(0, fp32_state_partition.numel() * my_rank, fp32_state_partition.numel())
        partition.data.copy_(fp32_state_partition.data, non_blocking=False)
        dist.all_gather_into_tensor(reduce_buffer, partition, group=process_group)
        return reduce_buffer.narrow(0, 0, param.ds_numel).view(param.ds_shape)

    def _partition_full_value(self, param, value, partition_numel):
        """Return this rank's partition of value, a tensor with all of param's elements.

        ds_numel need not be divisible by the number of partitions, so the last ones may hold fewer elements than
        partition_numel, or none. They are padded with zeros, as _fp32_state_allgather expects.
        """
        assert value.numel(
        ) == param.ds_numel, f" Number of elements do not match: {value.numel()} != {param.ds_numel}"

        start = min(partition_numel * self._get_param_partition_rank(param), param.ds_numel)
        numel = min(partition_numel, param.ds_numel - start)
        value_partition = value.flatten().narrow(0, start, numel)
        if numel < partition_numel:
            value_partition = torch.nn.functional.pad(value_partition, (0, partition_numel - numel))
        return value_partition

    def _get_fp32_grad_state_partition(self, param, release_swap_buffers):
        if not get_accelerator().resolves_data_dependency():
            self.reduce_and_partition_stream.synchronize()

        group_idx, dest_offset, num_elements = self.grad_position[self.get_param_id(param)]
        if self.offload_optimizer:
            if self._swappable_optimizer_subgroup(group_idx):
                self._optimizer_states_and_gradient_swap_in(group_idx)

            self._apply_deferred_grad_scale(group_idx)
            fp32_grad = self.fp32_partitioned_groups_flat[group_idx].grad.narrow(0, dest_offset, num_elements)

            if self._swappable_optimizer_subgroup(group_idx) and release_swap_buffers:
                self._release_swap_buffers(group_idx)
        else:
            fp32_grad = self.__param_id_to_grad_partition[param.ds_id]

        return fp32_grad, group_idx

    def get_fp32_grad_for_param(self, param) -> Tensor:
        if not param.requires_grad:
            return None

        fp32_grad, _ = self._get_fp32_grad_state_partition(param=param, release_swap_buffers=True)
        fp32_grad = fp32_grad.to(get_accelerator().current_device_name()).float()
        return self._fp32_state_allgather(param, fp32_grad)

    def set_fp32_grad_for_param(self, value, param):
        if not param.requires_grad:
            return

        fp32_grad, group_idx = self._get_fp32_grad_state_partition(param=param, release_swap_buffers=False)
        value_partition = self._partition_full_value(param, value, fp32_grad.numel())
        fp32_grad.data.copy_(value_partition.data)
        self._record_grad_set(param, value_partition)

        if self._swappable_optimizer_subgroup(group_idx):
            self._writeback_swap_state(group_idx, write_opt_state=False, write_gradients=True)

    def _get_fp32_opt_state_partition(self, param, release_swap_buffers, optim_state_key=None):
        if not get_accelerator().resolves_data_dependency():
            self.reduce_and_partition_stream.synchronize()

        group_idx, dest_offset, num_elements = self.grad_position[self.get_param_id(param)]

        if self._swappable_optimizer_subgroup(group_idx):
            self._optimizer_states_and_gradient_swap_in(group_idx)

        fp32_param = self.fp32_partitioned_groups_flat[group_idx]
        if self.optimizer_replication_enabled:
            dest_offset += self._hpz_lane * self.fp16_partitioned_groups_flat_numel[group_idx]
        if optim_state_key is None:
            fp32_opt_state = fp32_param.narrow(0, dest_offset, num_elements)
        else:
            optimizer = self._sub_group_optimizer(group_idx)
            fp32_opt_state = optimizer.state[fp32_param][optim_state_key].narrow(0, dest_offset, num_elements)

        if self._swappable_optimizer_subgroup(group_idx) and release_swap_buffers:
            self._release_swap_buffers(group_idx)

        return fp32_opt_state, group_idx

    def get_full_hp_param(self, param, optim_state_key=None) -> Tensor:
        if not param.requires_grad:
            return None

        fp32_opt_state, group_idx = self._get_fp32_opt_state_partition(param,
                                                                       release_swap_buffers=True,
                                                                       optim_state_key=optim_state_key)
        fp32_opt_state = fp32_opt_state.to(get_accelerator().current_device_name())
        hp_param = self._fp32_state_allgather(param, fp32_opt_state)

        return hp_param

    def set_full_hp_param(self, value, param, optim_state_key=None):
        if self.optimizer_replication_enabled:
            raise NotImplementedError("zero_optimizer_replicas does not support manual optimizer state mutation.")
        if not param.requires_grad:
            return

        fp32_opt_state_partition, group_idx = self._get_fp32_opt_state_partition(param,
                                                                                 release_swap_buffers=False,
                                                                                 optim_state_key=optim_state_key)
        value_partition = self._partition_full_value(param, value, fp32_opt_state_partition.numel())
        fp32_opt_state_partition.data.copy_(value_partition.data)

        if self._swappable_optimizer_subgroup(group_idx):
            self._optimizer_states_and_gradient_swap_out(group_idx)

    ### Local API START ###
    def get_local_fp32_grad_for_param(self, param) -> Tensor:
        if not param.requires_grad:
            return None

        fp32_grad, _ = self._get_fp32_grad_state_partition(param=param, release_swap_buffers=True)
        fp32_grad = fp32_grad.to(get_accelerator().current_device_name()).float()
        return fp32_grad

    def set_local_grad_for_param(self, value, param):
        if not param.requires_grad:
            return

        assert value.numel() == param.ds_tensor.numel(
        ), f" Number of elements do not match: {value.numel()} != {param.ds_tensor.ds_numel}"

        # if not get_accelerator().resolves_data_dependency():
        #     self.reduce_and_partition_stream.synchronize()

        # if self.offload_optimizer:
        #     group_idx, dest_offset, num_elements = self.grad_position[self.get_param_id(param)]
        #     fp32_grad = self.fp32_partitioned_groups_flat[group_idx].grad.narrow(0, dest_offset, num_elements)
        # else:
        #     fp32_grad = self.__param_id_to_grad_partition[param.ds_id]
        fp32_grad, group_idx = self._get_fp32_grad_state_partition(param=param, release_swap_buffers=False)
        fp32_grad.data.copy_(value.flatten().data)
        self._record_grad_set(param, value)

        if self._swappable_optimizer_subgroup(group_idx):
            self._writeback_swap_state(group_idx, write_opt_state=False, write_gradients=True)

    def get_local_hpz_adam_state(self, param) -> HpZAdamState:
        """Copy the parameter's local Adam lanes after a completed step without communicating.

        Each tensor has shape (len(replica_ranks), primary_partition_width), including any
        primary partition padding. Rows are ordered by the corresponding global rank.
        """
        if not self.optimizer_replication_enabled:
            raise RuntimeError("get_local_hpz_adam_state requires zero_optimizer_replicas > 1.")
        if not self._hpz_adam_step_complete:
            raise RuntimeError("get_local_hpz_adam_state requires a completed optimizer step.")
        if getattr(param, "_z3_optimizer", None) is not self or self.get_param_id(param) not in self.grad_position:
            raise ValueError("get_local_hpz_adam_state requires a parameter managed by this optimizer.")

        if self._hpz_adam_step_event is not None:
            get_accelerator().current_stream().wait_event(self._hpz_adam_step_event)

        group_idx, offset, width = self.grad_position[self.get_param_id(param)]
        master = self.fp32_partitioned_groups_flat[group_idx]
        state = self.optimizer.state[master]
        lane_width = self.fp16_partitioned_groups_flat_numel[group_idx]

        def snapshot(tensor):
            lanes = tensor.detach().view(len(self._hpz_replica_ranks), lane_width)
            return lanes.narrow(1, offset, width).clone()

        step = state["step"]
        return HpZAdamState(self._hpz_replica_ranks, snapshot(master), snapshot(state["exp_avg"]),
                            snapshot(state["exp_avg_sq"]),
                            step.detach().clone() if torch.is_tensor(step) else step)

    def get_local_fp32_param(self, param, optim_state_key=None) -> Tensor:
        if not param.requires_grad:
            return None
        fp32_opt_state, group_idx = self._get_fp32_opt_state_partition(param,
                                                                       release_swap_buffers=True,
                                                                       optim_state_key=optim_state_key)
        fp32_opt_state = fp32_opt_state.to(get_accelerator().current_device_name())
        if self.optimizer_replication_enabled:
            return fp32_opt_state.detach().clone()
        return fp32_opt_state

    def set_local_hp_param(self, value, param, optim_state_key=None):
        if self.optimizer_replication_enabled:
            raise NotImplementedError("zero_optimizer_replicas does not support manual optimizer state mutation.")
        if not param.requires_grad:
            return

        assert hasattr(param, "ds_tensor"), " The parameter does not contain the partitioned copy of the tensor."
        assert value.numel() == param.ds_tensor.numel(
        ), f" Number of elements do not match: {value.numel()} != {param.ds_tensor.ds_numel}"

        fp32_opt_state_partition, group_idx = self._get_fp32_opt_state_partition(param,
                                                                                 release_swap_buffers=False,
                                                                                 optim_state_key=optim_state_key)
        value_partition = value.flatten()
        fp32_opt_state_partition.data.copy_(value_partition.data)

        if self._swappable_optimizer_subgroup(group_idx):
            self._optimizer_states_and_gradient_swap_out(group_idx)

    ### Local API END ###

    ### Vectorized API BEGIN ###
    def update_fp32_grad_for_param_vectorized(self, update_func, param_list):
        params_with_grad = [p for p in param_list if p.requires_grad]
        if not params_with_grad:
            return

        if not get_accelerator().resolves_data_dependency():
            self.reduce_and_partition_stream.synchronize()

        subgroups = {}
        for p in params_with_grad:
            group_idx, dest_offset, num_elements = self.grad_position[self.get_param_id(p)]
            param_entry = (p, dest_offset, num_elements)
            if group_idx in subgroups.keys():
                subgroups[group_idx].append(param_entry)
            else:
                subgroups[group_idx] = [param_entry]

        for group_idx, group_params in subgroups.items():
            if self._swappable_optimizer_subgroup(group_idx):
                self._optimizer_states_and_gradient_swap_in(group_idx)
            self._apply_deferred_grad_scale(group_idx)

            for param, dest_offset, num_elements in group_params:
                if self.offload_optimizer:
                    fp32_grad_part = self.fp32_partitioned_groups_flat[group_idx].grad.narrow(
                        0, dest_offset, num_elements)
                else:
                    fp32_grad_part = self.__param_id_to_grad_partition[param.ds_id]

                fp32_grad_full = self._fp32_state_allgather(param, fp32_grad_part)
                new_fp32_grad_full = update_func(fp32_grad_full, param)
                value_partition = self._partition_full_value(param, new_fp32_grad_full, fp32_grad_part.numel())
                fp32_grad_part.data.copy_(value_partition.data)
                self._record_grad_set(param, value_partition)

            if self._swappable_optimizer_subgroup(group_idx):
                self._writeback_swap_state(sub_group_id=group_idx, write_opt_state=False, write_gradients=True)

    ### Vectorized API END ###

    ### Device API BEGIN ###
    def get_hp_param_device(self, param, optim_state_key=None) -> torch.device:
        if not param.requires_grad:
            return None

        fp32_opt_state, _ = self._get_fp32_opt_state_partition(param,
                                                               release_swap_buffers=True,
                                                               optim_state_key=optim_state_key)
        return fp32_opt_state.device

    ### Device API END ###

    @instrument_w_nvtx
    def _partition_all_parameters(self):
        self.parameter_offload.partition_all_parameters()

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
        self.trainable_param_groups = self._get_trainable_parameter_groups()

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

    def _get_lean_tensors(self, padded_flattened_tensor, group_tensors, paddings):
        # Remove paddings from flattened tensor
        individual_tensors = self.unflatten(padded_flattened_tensor, group_tensors)
        lean_lengths = [t.numel() - pad for t, pad in zip(group_tensors, paddings)]
        lean_tensors = [t[:len] for t, len in zip(individual_tensors, lean_lengths)]
        return lean_tensors

    #TODO REVISIT this for stage 3
    def get_lean_optimizer_state(self):
        # Return optimizer states after removing paddings.
        # This method assumes that each param group contains a single flattened tensor.
        optimizer_groups_state = []

        for i, group in enumerate(self.optimizer.param_groups):
            p = group['params'][0]
            lean_state = {}
            for key, value in self.optimizer.state[p].items():
                if torch.is_tensor(value):
                    padded_lens = [t.numel() for t in self.fp16_partitioned_groups[i]]
                    lean_state[key] = self._get_lean_tensors(value, self.fp16_partitioned_groups[i],
                                                             self.groups_padding[i])
                    lean_flat_len = sum([t.numel() for t in lean_state[key]])
                else:
                    lean_state[key] = value

            optimizer_groups_state.append(lean_state)

        return optimizer_groups_state

    def get_groups_without_padding(self, groups_with_padding):
        # Return group tensor after removing paddings added for alignment to DP world size.
        groups_without_padding = []
        for i, group in enumerate(groups_with_padding):
            lean_group = self._get_lean_tensors(group, self.fp16_partitioned_groups[i], self.groups_padding[i])
            groups_without_padding.append(lean_group)

        return groups_without_padding

    def _set_fp32_optimizer_param_groups(self):
        for sub_group_id, _ in enumerate(self.fp16_groups):
            param_group_id = self.sub_group_to_group_id[sub_group_id]
            self.optimizer.param_groups[param_group_id]['params'].append(
                self.fp32_partitioned_groups_flat[sub_group_id])

    def _clear_fp32_optimizer_param_groups(self):
        for param_group in self.optimizer.param_groups:
            param_group['params'] = []

    def _zero3_partition_group_metadata(self):
        metadata = []
        has_autoep_expert_group = False
        for i, group in enumerate(self.fp16_groups):
            families = sorted(set(getattr(param, "ds_zero_placement_family", "replicated") for param in group))
            group_names = sorted(
                set(getattr(param, "ds_zero_partition_group_name", None) or "replicated" for param in group))
            has_autoep_expert_group = has_autoep_expert_group or "autoep_expert" in families
            metadata.append({
                "sub_group": i,
                "partition_count": self._get_sub_group_partition_count(i),
                "partition_rank": self._get_sub_group_partition_rank(i),
                "partition_ranks": self._get_sub_group_partition_ranks(i),
                "families": families,
                "group_names": group_names,
            })
        return metadata if has_autoep_expert_group else None

    def _rigid_state_dict(self):
        state_dict = {}
        state_dict[ZERO_STAGE] = ZeroStageEnum.weights
        state_dict[LOSS_SCALER] = self.loss_scaler
        state_dict['dynamic_loss_scale'] = self.dynamic_loss_scale
        state_dict['overflow'] = self.overflow
        state_dict[PARTITION_COUNT] = self.partition_count
        zero3_partition_group_metadata = self._zero3_partition_group_metadata()
        if zero3_partition_group_metadata is not None:
            state_dict['ds_zero_partition_groups'] = zero3_partition_group_metadata

        self._set_fp32_optimizer_param_groups()
        # The sub-groups kept on the device have their state in the backup optimizer. Save it with the other
        # sub-groups', as DeepSpeedCPUAdam keeps it, so that the checkpoint does not depend on offload_optimizer.ratio.
        backup_state_params = self._add_backup_optimizer_state()
        try:
            state_dict[OPTIMIZER_STATE_DICT] = self.optimizer.state_dict()
        finally:
            for fp32_param in backup_state_params:
                del self.optimizer.state[fp32_param]
        state_dict[FP32_FLAT_GROUPS] = self.fp32_partitioned_groups_flat
        self._clear_fp32_optimizer_param_groups()

        if self.optimizer_replication_enabled:
            # torch.save serializes a view's entire backing storage. Give each rank its own compact tensors.
            def checkpoint_partition(tensor):
                return clone_tensors_for_torch_save(self._hpz_primary_lane(tensor))

            state_dict[FP32_FLAT_GROUPS] = [checkpoint_partition(p) for p in self.fp32_partitioned_groups_flat]
            optimizer_state = state_dict[OPTIMIZER_STATE_DICT]
            optimizer_state['state'] = {
                index: {
                    key: checkpoint_partition(value) if key != 'step' else value
                    for key, value in state.items()
                }
                for index, state in optimizer_state['state'].items()
            }
        return state_dict

    def _add_backup_optimizer_state(self):
        """Put the Adam state of the sub-groups kept on the device into self.optimizer.state; return their params."""
        added = []
        if getattr(self, "backup_optimizer", None) is None:
            return added
        for sub_group_id, fp32_param in enumerate(self.fp32_partitioned_groups_flat):
            state = self.backup_optimizer.state.get(fp32_param)
            if state and self._sub_group_optimizer(sub_group_id) is self.backup_optimizer:
                self.optimizer.state[fp32_param] = {
                    "step": int(state["step"]),
                    "exp_avg": state["exp_avg"],
                    "exp_avg_sq": state["exp_avg_sq"],
                }
                added.append(fp32_param)
        return added

    def _move_state_to_backup_optimizer(self):
        """Move the loaded Adam state of the sub-groups kept on the device to the backup optimizer."""
        if getattr(self, "backup_optimizer", None) is None:
            return
        for sub_group_id, fp32_param in enumerate(self.fp32_partitioned_groups_flat):
            if self._sub_group_optimizer(sub_group_id) is not self.backup_optimizer:
                continue
            state = self.optimizer.state.pop(fp32_param, None)
            self.backup_optimizer.state.pop(fp32_param, None)
            if state:
                # torch Adam keeps the moments in the param dtype and the step count as a float32 tensor;
                # DeepSpeedCPUAdam keeps an int step and, with fp32_optimizer_states, fp32 moments for bf16 params.
                self.backup_optimizer.state[fp32_param] = {
                    "step": torch.tensor(float(state["step"])),
                    "exp_avg": state["exp_avg"].to(fp32_param.dtype),
                    "exp_avg_sq": state["exp_avg_sq"].to(fp32_param.dtype),
                }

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
        if self.elastic_checkpoint:
            raise NotImplementedError(
                "ZeRO-3 elastic checkpointing is deprecated and unsupported. Use Universal Checkpointing instead.")

        return self._rigid_state_dict()


# Restore base optimizer fp32 weights from checkpoint by:
# 1) Merging fp32 weights from checkpoints of all partitions
# 2) Extracting fp32 weights for current partition from merged weights
# 3) Using extracted weights to update base optimizer weights directly.

    def _restore_from_fp32_weights(self, all_state_dict):

        flat_local_partition = []
        for i in range(len(self.fp32_partitioned_groups_flat)):
            merged_partitions = [sd['fp32_groups'][i] for sd in all_state_dict]
            flat_local_partition.append(
                self._get_flattened_partition(merged_partitions, group=self._get_sub_group_process_group(i)))

        for current, saved in zip(self.fp32_partitioned_groups_flat, flat_local_partition):
            current.data.copy_(saved.data)

    # Restore base optimizer fp32 weights from ZeRO fp16 weights
    def _restore_from_bit16_weights(self):
        for sub_group_id, fp32_partition in enumerate(self.fp32_partitioned_groups_flat):
            swappable = self._swappable_optimizer_subgroup(sub_group_id)
            if swappable:
                self._optimizer_states_and_gradient_swap_in(sub_group_id)
            try:
                fp16_partitions = self.fp16_partitioned_groups_flat[sub_group_id]
                if fp16_partitions is None:
                    self._swap_in_sub_group_to_flat_buffer(fp32_partition, sub_group_id)
                else:
                    fp32_partition.data.copy_(fp16_partitions.data)
                if swappable:
                    self.optimizer_swapper.swap_out_optimizer_state(parameter=fp32_partition, async_swap=False)
            finally:
                if swappable:
                    self.optimizer_swapper.release_swap_buffers(parameter=fp32_partition)
                    fp32_partition.grad = None

    def load_module_only_nvme_checkpoint(self, state_dict, checkpoint_swap_folder):
        from shutil import copyfile

        saved_groups = state_dict[FP32_FLAT_GROUPS]
        if len(saved_groups) != len(self.fp32_partitioned_groups_flat):
            raise RuntimeError("NVMe module-only checkpoint load requires matching optimizer subgroups")
        # The engine has matched the ordered parameter names and shapes. IDs address each engine's own swap files.
        source_paths = {}
        for sub_group_id, (current, saved) in enumerate(zip(self.fp32_partitioned_groups_flat, saved_groups)):
            saved_id = getattr(saved, 'ds_id', None)
            if (not isinstance(saved_id, str) or not re.fullmatch(r'[0-9]+_[0-9]+', saved_id)
                    or saved_id in source_paths or saved.dtype != current.dtype):
                raise RuntimeError("NVMe module-only checkpoint load requires matching optimizer subgroup layout")
            source_path = SwapTensorContext(saved, checkpoint_swap_folder).swap_path
            swappable = self._swappable_optimizer_subgroup(sub_group_id)
            if swappable != os.path.isfile(source_path):
                raise RuntimeError("NVMe module-only checkpoint load requires matching optimizer subgroup storage")
            numel = self.fp16_partitioned_groups_flat_numel[sub_group_id]
            if swappable:
                swap_numel = self.optimizer_swapper._io_aligned_numel(numel)
                if os.path.getsize(source_path) != swap_numel * current.element_size():
                    raise RuntimeError("NVMe module-only checkpoint load requires matching swap file sizes")
            elif saved.numel() != numel:
                raise RuntimeError("NVMe module-only checkpoint load requires matching optimizer subgroup sizes")
            source_paths[saved_id] = source_path

        for sub_group_id, (current, saved) in enumerate(zip(self.fp32_partitioned_groups_flat, saved_groups)):
            if self._swappable_optimizer_subgroup(sub_group_id):
                swap_info = self.optimizer_swapper.swap_params_info[self.optimizer_swapper.parameter_id(current)]
                copyfile(source_paths[saved.ds_id], swap_info.get_swap_paths()[0])
            else:
                current.data.copy_(saved.data)

        # Materialize the model weights from the restored masters.
        self.reset_swap_buffers()

    # Refresh the fp32 master params from the fp16 copies.
    def refresh_fp32_params(self):
        if self.optimizer_replication_enabled:
            self._hpz_adam_step_complete = False
            for i, master in enumerate(self.fp32_partitioned_groups_flat):
                master.data.copy_(self._gather_hpz_master(i))
        else:
            self._restore_from_bit16_weights()

    # Extract flattened partition for current rank from all partitions
    def _get_flattened_partition(self, all_partition_states, group=None):
        if group is None:
            group = self.dp_process_group
        partition_id = dist.get_rank(group=group)
        alignment = dist.get_world_size(group=group)

        param_partitions = [[] for _ in range(len(all_partition_states[0]))]
        for i, partition in enumerate(all_partition_states):
            for j, param in enumerate(partition):
                param_partitions[j].append(param)

        local_state_partitions = []
        for param_index, param_slices in enumerate(param_partitions):
            flattened_merged_tensor = self.flatten_dense_tensors_aligned(param_slices, alignment)
            new_partitions = self.get_data_parallel_partitions(flattened_merged_tensor, group=group)
            local_state_partitions.append(new_partitions[partition_id])

        if torch.is_tensor(local_state_partitions[0]):
            return self.flatten_dense_tensors_aligned(local_state_partitions, alignment)

        # Assume non-tensor states are not partitioned and equal across ranks, so return first one
        return local_state_partitions[0]

    # Restore base optimizer state from checkpoint by
    # 1) Merging optimizer state from checkpoints of all partitions
    # 2) Extracting optimizer state for current partition from the merged state
    # 3) Using the extracted value to directly update the base optimizer.
    def _restore_base_optimizer_state(self, all_state_dict):
        base_optimizer_group_states = []
        for i in range(len(self.optimizer.param_groups)):
            partition_states = {}
            all_partition_group_states = [sd['base_optimizer_state'][i] for sd in all_state_dict]
            for key in all_partition_group_states[0].keys():
                all_partition_states = [all_states[key] for all_states in all_partition_group_states]
                partition_states[key] = self._get_flattened_partition(all_partition_states,
                                                                      group=self._get_sub_group_process_group(i))
            base_optimizer_group_states.append(partition_states)

        for i, group in enumerate(self.optimizer.param_groups):
            p = group['params'][0]
            for key, saved in base_optimizer_group_states[i].items():
                if torch.is_tensor(self.optimizer.state[p][key]):
                    self.optimizer.state[p][key].data.copy_(saved.data)
                else:
                    self.optimizer.state[p][key] = saved

    def _rigid_load_state_dict(self, state_dict, load_optimizer_states=True, load_from_fp32_weights=True):
        # I think it should actually be ok to reload the optimizer before the model.
        if load_optimizer_states:
            if self.optimizer_replication_enabled:
                self._validate_hpz_adam_groups(state_dict[OPTIMIZER_STATE_DICT]['param_groups'])
            self.loss_scaler = state_dict[LOSS_SCALER]
            self.dynamic_loss_scale = state_dict['dynamic_loss_scale']
            self.overflow = state_dict['overflow']
        saved_partition_groups = state_dict.get('ds_zero_partition_groups')
        if saved_partition_groups is not None and saved_partition_groups != self._zero3_partition_group_metadata():
            raise RuntimeError("AutoEP ZeRO-3 checkpoints can only be loaded with the same parameter placement "
                               "topology in this release.")

        if load_optimizer_states:
            self._set_fp32_optimizer_param_groups()
            self.optimizer.load_state_dict(state_dict[OPTIMIZER_STATE_DICT])
            self._clear_fp32_optimizer_param_groups()
            self._move_state_to_backup_optimizer()

        if self.swap_optimizer:
            # Purge the swapped optimizer state, it was initialized to the freshly created model and not the checkpoint
            self.optimizer_swapper.purge_state()

        if self.swap_optimizer:
            # Touch all parameters to synchronize all buffers
            timer_names = set()
            self._partition_all_parameters()
            for sub_group_id, group in enumerate(self.fp16_groups):
                self._prepare_sub_group(sub_group_id, timer_names)
                self._reassign_or_swap_out_partitioned_parameters(sub_group_id)
                self._release_sub_group(sub_group_id, timer_names)
            self._post_step(timer_names)

        # restore fp32 partitions
        local_masters = self.fp32_partitioned_groups_flat
        if self.optimizer_replication_enabled:
            local_masters = [self._hpz_primary_lane(p) for p in local_masters]
        for curr_param, saved_param in zip(local_masters, state_dict[FP32_FLAT_GROUPS]):
            curr_param.data.copy_(saved_param.data)

        # restore fp16 partitions from fp32
        for sub_group_id, fp32_param in enumerate(local_masters):
            if sum(fp32_param.size()) > 0:
                fp16_param = self.fp16_partitioned_groups_flat[sub_group_id]
                fp16_param.data.copy_(fp32_param.data)

        # update fp16 unflattened params
        for sub_group_id in range(len(self.fp16_partitioned_groups_flat)):
            updated_params = self.unflatten(self.fp16_partitioned_groups_flat[sub_group_id],
                                            self.fp16_partitioned_groups[sub_group_id])

            for partitioned_param, q in zip(self.fp16_partitioned_groups[sub_group_id], updated_params):
                partitioned_param.data = q.data

        if not load_from_fp32_weights:
            for master, weights in zip(local_masters, self.fp16_partitioned_groups_flat):
                master.data.copy_(weights.data)

    def _restore_hpz_optimizer_lanes(self, load_optimizer_states):
        completed = load_optimizer_states
        for master in self.fp32_partitioned_groups_flat:
            master.data.copy_(self._gather_hpz_optimizer_lanes(self._hpz_primary_lane(master)))
            if load_optimizer_states:
                state = self.optimizer.state.get(master, {})
                for key, value in state.items():
                    if key != 'step':
                        state[key] = self._gather_hpz_optimizer_lanes(value)
                completed = completed and 'step' in state
        if completed and self._hpz_adam_step_event is not None:
            self._hpz_adam_step_event.record()
        self._hpz_adam_step_complete = completed

    # TODO: Support different/changing load/save DP degree.
    def load_state_dict(self,
                        state_dict_list,
                        load_optimizer_states=True,
                        load_from_fp32_weights=False,
                        checkpoint_folder=None,
                        load_serial=None,
                        param_shapes=None):
        r"""Loading a ZeRO checkpoint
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

        if self.elastic_checkpoint:
            raise NotImplementedError(
                "ZeRO-3 elastic checkpointing is deprecated and unsupported. Use Universal Checkpointing instead.")

        if checkpoint_folder:
            self._load_universal_checkpoint(checkpoint_folder, load_optimizer_states, load_from_fp32_weights)
        else:
            if self.optimizer_replication_enabled:
                self._hpz_adam_step_complete = False
            self._rigid_load_state_dict(state_dict_list[dist.get_rank(group=self.dp_process_group)],
                                        load_optimizer_states=load_optimizer_states,
                                        load_from_fp32_weights=load_from_fp32_weights)

            # when use loading checkpoint serial, after finish loading, we need to
            # delete the temp state_dict_list variable to save memory, then trigger
            # the next rank's loading
            if load_serial is not None:
                load_serial += 1
                rank = dist.get_rank(group=self.dp_process_group)
                local_rank = dist.get_local_rank()
                del state_dict_list[rank]
                local_size = int(
                    os.environ.get("LOCAL_SIZE") or os.environ.get("LOCAL_WORLD_SIZE")
                    or os.environ.get("OMPI_COMM_WORLD_LOCAL_SIZE") or dist.get_world_size())
                if local_rank + 1 < local_size and rank + 1 < dist.get_world_size():
                    dist.send(tensor=load_serial, dst=rank + 1)

            if self.optimizer_replication_enabled:
                # Release the next serial reader before waiting for its partition.
                self._restore_hpz_optimizer_lanes(load_optimizer_states)
            if len(self.persistent_parameters) > 0:
                self.persistent_parameters[0].partition(self.persistent_parameters)
                # self.persistent_parameters[0].all_gather(self.persistent_parameters) # this will be done in checkpoint_event_epilogue() so remove it to prevent double all_gather

    def _load_universal_checkpoint(self, checkpoint_folder, load_optimizer_states, load_from_fp32_weights):
        if load_optimizer_states:
            self.load_hp_checkpoint_state_from_checkpoint_dir_stage3(checkpoint_folder)
            if not load_from_fp32_weights:
                self.refresh_fp32_params()
        else:
            self.load_module_checkpoint_state_from_checkpoint_dir_stage3(checkpoint_folder, True)

    def load_hp_checkpoint_state_from_checkpoint_dir_stage3(self, checkpoint_dir):
        """ Load optimizer and model states from the checkpoint directory. """
        checkpoint_dir = os.path.join(checkpoint_dir, "zero")
        optim_state_path = os.path.join(checkpoint_dir, "optimizer_state.pt")
        assert os.path.isfile(
            optim_state_path), f'{optim_state_path} containing optimizer global state is missing! Cannot proceed.'

        optim_sd = torch.load(optim_state_path, weights_only=False)

        from deepspeed.checkpoint.universal_checkpoint import (load_universal_optimizer_step,
                                                               match_universal_param_groups,
                                                               resolve_universal_optimizer_step,
                                                               universal_groups_without_moments)

        # A ZeRO-1/2 source has no OPTIMIZER_STATE_DICT, only the top-level PARAM_GROUPS. Both list the
        # optimizer's own parameter groups in order; when ZERO3_SUB_GROUP_PARAMS is present, match by
        # parameter membership so reordered groups keep their own hyperparameters.
        saved_param_groups = optim_sd.get(PARAM_GROUPS) or optim_sd[OPTIMIZER_STATE_DICT][PARAM_GROUPS]
        sub_group_param_names = []
        target_group_param_names = [set() for _ in self.optimizer.param_groups]
        for sub_group_id, fp16_group in enumerate(self.fp16_groups):
            group_id = self.sub_group_to_group_id[sub_group_id]
            names = []
            for param in fp16_group:
                if param not in self.param_names:
                    raise ValueError("failed to find optimizer param in named params")
                names.append(self.param_names[param])
            sub_group_param_names.append(names)
            target_group_param_names[group_id].update(names)
        matched_param_groups, group_order = match_universal_param_groups(target_group_param_names, saved_param_groups,
                                                                         optim_sd, checkpoint_dir)

        # The source advanced each optimizer group's step independently, so each target sub-group must be restored to
        # its own group's step, not one shared step broadcast to all. The mapping is keyed by parameter name
        # (a ZeRO-1/2 source writes step.pt per parameter; a ZeRO-3 source's converter re-keys its sub-group
        # steps by the names each sub-group holds).
        source_steps = load_universal_optimizer_step(optim_sd, checkpoint_dir, self.param_names.values())
        sub_groups_without_moments = universal_groups_without_moments(checkpoint_dir, sub_group_param_names,
                                                                      source_steps)
        # A later sub-group can reject the checkpoint, so validate all counters before the first write.
        sub_group_steps = [resolve_universal_optimizer_step(source_steps, names) for names in sub_group_param_names]

        self._load_global_state_stage3(optim_sd)
        self.universal_param_group_order = group_order
        self.universal_saved_param_group_count = len(saved_param_groups)
        for key in ["fp32", "exp_avg", "exp_avg_sq"]:
            for sub_group_id, fp16_group in enumerate(self.fp16_groups):
                fp32_param = self.fp32_partitioned_groups_flat[sub_group_id]
                if sub_group_id in sub_groups_without_moments:
                    if key != "fp32":
                        continue
                    # The source never stepped this group, so it starts without Adam state, as when fresh.
                    self.optimizer.state.pop(fp32_param, None)
                elif key == "fp32":
                    step = sub_group_steps[sub_group_id]
                    if step is not None:
                        # Each sub-group's optimizer advances its step in place, so give it its own copy.
                        self.optimizer.state[fp32_param]['step'] = step.clone() if torch.is_tensor(step) else step
                key_tensor = torch.zeros_like(fp32_param)
                offset = 0
                for param, param_name in zip(fp16_group, sub_group_param_names[sub_group_id]):
                    key_layer_state_partition = self.load_hp_checkpoint_state(os.path.join(checkpoint_dir, param_name),
                                                                              key,
                                                                              param=param)
                    key_tensor.narrow(0, offset, key_layer_state_partition.numel()).copy_(key_layer_state_partition)
                    offset += key_layer_state_partition.numel()
                if key == "fp32":
                    self.fp32_partitioned_groups_flat[sub_group_id].data.copy_(key_tensor)
                else:
                    self.optimizer.state[fp32_param][key] = key_tensor
        self._move_state_to_backup_optimizer()

        for param_group, saved_param_group in zip(self.optimizer.param_groups, matched_param_groups):
            for key, value in saved_param_group.items():
                if key == 'params':
                    param_group['params'] = []
                else:
                    param_group[key] = value

        # The restored group settings decide where step belongs, so place it after them.
        for sub_group_id, fp32_param in enumerate(self.fp32_partitioned_groups_flat):
            # A sub-group without a stored step was already popped from the state, and indexing would
            # re-create the empty entry it replaced, so look the state up instead.
            state = self.optimizer.state.get(fp32_param)
            if state is None:
                continue
            param_group = self.optimizer.param_groups[self.sub_group_to_group_id[sub_group_id]]
            place_restored_optimizer_step(state, fp32_param, param_group)

        if self.swap_optimizer:
            # Purge the swapped optimizer state, it was initialized to the freshly created model and not the checkpoint
            self.optimizer_swapper.purge_state()

        if self.swap_optimizer:
            # Touch all parameters to synchronize all buffers
            timer_names = set()
            self._partition_all_parameters()
            for sub_group_id, group in enumerate(self.fp16_groups):
                self._prepare_sub_group(sub_group_id, timer_names)
                self._reassign_or_swap_out_partitioned_parameters(sub_group_id)
                self._release_sub_group(sub_group_id, timer_names)
            self._post_step(timer_names)

        for sub_group_id in range(len(self.fp32_partitioned_groups_flat)):
            fp32_param = self.fp32_partitioned_groups_flat[sub_group_id]
            if sum(fp32_param.size()) > 0:
                fp16_param = self.fp16_partitioned_groups_flat[sub_group_id]
                fp16_param.data.copy_(fp32_param.data)

        for sub_group_id in range(len(self.fp16_partitioned_groups_flat)):
            updated_params = self.unflatten(self.fp16_partitioned_groups_flat[sub_group_id],
                                            self.fp16_partitioned_groups[sub_group_id])

            for partitioned_param, q in zip(self.fp16_partitioned_groups[sub_group_id], updated_params):
                partitioned_param.data = q.data

    def load_module_checkpoint_state_from_checkpoint_dir_stage3(self, checkpoint_dir, load_from_fp32_weights):
        """Load module parameter partitions from a ZeRO-3 universal checkpoint."""
        checkpoint_dir = os.path.join(checkpoint_dir, "zero")
        for sub_group_id, fp16_group in enumerate(self.fp16_groups):
            fp16_param = self.fp16_partitioned_groups_flat[sub_group_id]
            if fp16_param is None:
                raise RuntimeError("ZeRO-3 universal module-only checkpoint load requires available parameter "
                                   f"partitions for subgroup {sub_group_id}.")
            fp32_param = self.fp32_partitioned_groups_flat[sub_group_id]
            module_param_partition = torch.zeros_like(fp16_param)
            fp32_param_partition = torch.zeros_like(fp32_param) if load_from_fp32_weights else None
            offset = 0
            for param in fp16_group:
                if param not in self.param_names:
                    raise ValueError("failed to find optimizer param in named params")
                param_name = self.param_names[param]
                param_partition = self.load_hp_checkpoint_state(os.path.join(checkpoint_dir, param_name),
                                                                "fp32",
                                                                param=param)
                numel = param_partition.numel()
                module_param_partition.narrow(0, offset, numel).copy_(
                    param_partition.to(device=module_param_partition.device, dtype=module_param_partition.dtype))
                if load_from_fp32_weights:
                    fp32_param_partition.narrow(0, offset, numel).copy_(
                        param_partition.to(device=fp32_param_partition.device, dtype=fp32_param_partition.dtype))
                offset += numel
            fp16_param.data.copy_(module_param_partition)
            if load_from_fp32_weights:
                fp32_param.data.copy_(fp32_param_partition)

        if not load_from_fp32_weights:
            self.refresh_fp32_params()

        for sub_group_id in range(len(self.fp16_partitioned_groups_flat)):
            updated_params = self.unflatten(self.fp16_partitioned_groups_flat[sub_group_id],
                                            self.fp16_partitioned_groups[sub_group_id])

            for partitioned_param, q in zip(self.fp16_partitioned_groups[sub_group_id], updated_params):
                partitioned_param.data = q.data

    def _load_global_state_stage3(self, sd):
        self.loss_scaler = sd.get(LOSS_SCALER, self.loss_scaler)
        self.dynamic_loss_scale = sd.get('dynamic_loss_scale', self.dynamic_loss_scale)
        self.overflow = sd.get('overflow', self.overflow)

    def load_hp_checkpoint_state(self, folder, key, param=None):
        partition_group = self._get_param_partition_group(param) if param is not None else self.dp_process_group
        rank = dist.get_rank(group=partition_group)

        # Load tensors from files and reshape them to flat vectors
        ckpt_path = os.path.join(folder, f"{key}.pt")
        if not os.path.isfile(ckpt_path):
            if key == "fp32":
                raise ZeRORuntimeException(f"Saved fp32 weights are required but {ckpt_path} is missing.")
            raise ZeRORuntimeException(f"Universal checkpoint state {ckpt_path} is missing.")
        ckpt_dict = torch.load(ckpt_path, weights_only=False)
        loaded_checkpoint_state = ckpt_dict
        if isinstance(ckpt_dict, dict):
            if ckpt_dict.get(EP_IS_EXPERT_PARAM, False):
                if param is None:
                    raise ValueError(f"AutoEP universal expert checkpoint state in {folder} requires a target param")
                loaded_checkpoint_state = self._slice_autoep_universal_expert_param(ckpt_dict, param)
            else:
                loaded_checkpoint_state = ckpt_dict[PARAM]
                if ckpt_dict.get(VOCAB_TENSOR, False) and param is not None and len(param.ds_shape) > 0:
                    from deepspeed.checkpoint.universal_checkpoint import _get_param_uc_restore_meta
                    rows = param.ds_shape[0]
                    if not _get_param_uc_restore_meta(param) and loaded_checkpoint_state.shape[0] < rows:
                        # ds_to_universal strips the vocabulary padding; pad to this run's vocabulary, as the
                        # ZeRO-1/2 loader does.
                        padding = rows - loaded_checkpoint_state.shape[0]
                        loaded_checkpoint_state = torch.nn.functional.pad(
                            loaded_checkpoint_state, (0, 0) * (loaded_checkpoint_state.dim() - 1) + (0, padding))
        loaded_checkpoint_state = loaded_checkpoint_state.view(-1)

        # AutoTP + ZeRO-3: the universal tensor is the FULL weight, but each tensor-parallel
        # rank only owns its TP shard, and ZeRO then partitions that shard across the DP group.
        # Resolve the TP shard first so the DP partition below operates on the per-rank shard.
        # A checkpoint converted from ZeRO-3 without TP stores a bare tensor, so the target's
        # metadata, not the file format, decides whether to slice.
        if param is not None:
            from deepspeed.checkpoint.universal_checkpoint import _get_param_uc_restore_meta, _resolve_autotp_partition
            from deepspeed.utils.bwc import bwc_tensor_model_parallel_group
            if _get_param_uc_restore_meta(param):
                if self._tensor_parallel_mpu is None:
                    # No tensor-parallel mpu: this engine's parameters are TP1, whatever another engine published.
                    tp_rank, tp_world_size = 0, 1
                else:
                    tp_group = bwc_tensor_model_parallel_group(self._tensor_parallel_mpu)
                    tp_rank, tp_world_size = dist.get_rank(tp_group), dist.get_world_size(tp_group)
                tp_shard = _resolve_autotp_partition(param,
                                                     ckpt_dict,
                                                     loaded_checkpoint_state,
                                                     tp_rank,
                                                     tp_world_size,
                                                     state_key=key)
                if tp_shard is not None:
                    loaded_checkpoint_state = tp_shard
            if loaded_checkpoint_state.numel() != param.ds_numel:
                raise ZeRORuntimeException(f"{ckpt_path} holds {loaded_checkpoint_state.numel()} elements, but the "
                                           f"parameter loading it has {param.ds_numel}.")

        # Partition the loaded data according to the local rank
        world_size = dist.get_world_size(group=partition_group)
        unpartitioned_numel = loaded_checkpoint_state.numel()
        partitioned_numel = math.ceil(unpartitioned_numel / world_size)

        if world_size * partitioned_numel != unpartitioned_numel:
            padding_size = world_size * partitioned_numel - unpartitioned_numel
            padding_tensor = torch.zeros(padding_size, dtype=loaded_checkpoint_state.dtype)
            loaded_checkpoint_state = torch.cat([loaded_checkpoint_state, padding_tensor])
        checkpoint_state_partition = loaded_checkpoint_state.narrow(0, rank * partitioned_numel, partitioned_numel)

        return checkpoint_state_partition

    def _slice_autoep_universal_expert_param(self, checkpoint_state, param):
        full_expert_tensor = checkpoint_state[PARAM]
        group_name = getattr(param, "ds_zero_partition_group_name", None)
        if group_name is None:
            raise ValueError("AutoEP universal expert checkpoint target parameter is missing its EP group name")
        ep_rank = groups._get_expert_parallel_rank(group_name)

        from deepspeed.checkpoint.universal_checkpoint import _resolve_autoep_partition
        affine_partition = _resolve_autoep_partition(param, checkpoint_state, full_expert_tensor, ep_rank)
        if affine_partition is not None:
            return affine_partition

        checkpoint_num_experts = checkpoint_state.get(EP_NUM_EXPERTS, full_expert_tensor.shape[0])
        ep_world_size = groups._get_expert_parallel_world_size(group_name)
        if checkpoint_num_experts % ep_world_size != 0:
            raise ValueError("AutoEP universal expert checkpoint tensor cannot be evenly split across the target "
                             f"EP topology: checkpoint_num_experts={checkpoint_num_experts}, "
                             f"target_ep_size={ep_world_size}")
        local_expert_count = param.ds_shape[0] if hasattr(param, "ds_shape") else param.shape[0]
        expected_local_expert_count = checkpoint_num_experts // ep_world_size
        if local_expert_count != expected_local_expert_count:
            raise ValueError("AutoEP universal expert checkpoint tensor is incompatible with target parameter "
                             f"shape: target_local_experts={local_expert_count}, "
                             f"checkpoint_local_experts={expected_local_expert_count}")
        expert_offset = ep_rank * local_expert_count
        if expert_offset + local_expert_count > full_expert_tensor.shape[0]:
            raise ValueError("AutoEP universal expert checkpoint tensor is incompatible with target EP topology: "
                             f"ep_rank={ep_rank}, local_experts={local_expert_count}, "
                             f"checkpoint_shape={tuple(full_expert_tensor.shape)}")
        return full_expert_tensor.narrow(0, expert_offset, local_expert_count).contiguous()

    def reset_swap_buffers(self):
        timer_names = set()
        for sub_group_id, group in enumerate(self.fp16_groups):
            self._prepare_sub_group(sub_group_id, timer_names)
            self._reassign_or_swap_out_partitioned_parameters(sub_group_id)
            self._release_sub_group(sub_group_id, timer_names)

    def checkpoint_event_prologue(self):
        self._partition_all_parameters()

    def checkpoint_event_epilogue(self):
        self.invalidate_secondary_tensor()
        if len(self.persistent_parameters) > 0:
            self.persistent_parameters[0].all_gather(self.persistent_parameters)

    def empty_partition_cache(self):
        self.parameter_offload.empty_partition_cache()

    def _fp32_partitions_with_own_storage(self):
        """The master partitions that are not also a weight partition (see aliased_fp32_sub_groups). An aliased one has
        no storage of its own, so moving it apart from lp_params would split the two copies."""
        return [
            partition for i, partition in enumerate(self.fp32_partitioned_groups_flat)
            if i not in self.aliased_fp32_sub_groups
        ]

    def _point_aliased_fp32_partitions_at_lp_buffer(self):
        """After lp_param_buffer moves, point each aliased master partition at its slice of it again. The master
        tensor stays the one the optimizer holds, and on the device it is again the sub-group's weight partition."""
        offset = 0
        for i, sub_group in enumerate(self.fp16_groups):
            sub_group_numel = sum(param.partition_numel() for param in sub_group)
            if i in self.aliased_fp32_sub_groups:
                master = self.fp32_partitioned_groups_flat[i]
                master.data = self.lp_param_buffer.narrow(0, offset, sub_group_numel)
                if i < len(self.fp16_partitioned_groups_flat):
                    self.fp16_partitioned_groups_flat[i] = master
            offset += sub_group_numel

    def offload_states(self,
                       include: Container[OffloadStateTypeEnum] = None,
                       device: OffloadDeviceEnum = OffloadDeviceEnum.cpu,
                       pin_memory: bool = True,
                       non_blocking: bool = False):
        if self.optimizer_replication_enabled:
            raise NotImplementedError("zero_optimizer_replicas does not support offloading optimizer states.")
        device = device.value

        self.empty_partition_cache()

        def needs_offload(target):
            return target not in self.offloaded_states and (include == None or target in include)

        if needs_offload(OffloadStateTypeEnum.optim_states) or needs_offload(OffloadStateTypeEnum.hp_params):
            assert self.optimizer.__class__ == deepspeed.ops.adam.fused_adam.FusedAdam, "Offloading is supported only for DeepSpeed FusedAdam."

        several_dtypes = (len(getattr(self, 'lp_param_buffers', {})) > 1 or len(self.grad_partitions_flat_buffers) > 1)
        if several_dtypes and (needs_offload(OffloadStateTypeEnum.lp_params)
                               or needs_offload(OffloadStateTypeEnum.lp_grads)):
            raise NotImplementedError("offload_states cannot move lp_params or lp_grads of a model with parameters "
                                      "kept in fp32 (data_types.keep_in_fp32_modules); set it to [] or leave "
                                      "those states out of include")

        # HP param
        if needs_offload(OffloadStateTypeEnum.hp_params):
            lp_params_stay = (OffloadStateTypeEnum.lp_params not in self.offloaded_states
                              and not needs_offload(OffloadStateTypeEnum.lp_params))
            if self.aliased_fp32_sub_groups and lp_params_stay:
                # A caller offloading hp_params to free device memory would otherwise not learn that these
                # sub-groups stayed.
                logger.warning_once(
                    f"offload_states: the fp32 master copy of {len(self.aliased_fp32_sub_groups)} sub-group(s) is the "
                    "weight partition itself, so it moves only with lp_params; offloading hp_params without lp_params "
                    "frees no device memory for it")
            if pin_memory:
                if not hasattr(self, "hp_params_pin_buffers"):
                    self.hp_params_pin_buffers = [
                        get_accelerator().pin_memory(torch.empty_like(t, device=device))
                        for t in self._fp32_partitions_with_own_storage()
                    ]

                for src_tensor, dest_buf in zip(self._fp32_partitions_with_own_storage(), self.hp_params_pin_buffers):
                    dest_buf.copy_(src_tensor, non_blocking=non_blocking)
                    src_tensor.data = dest_buf
            else:
                for buf in self._fp32_partitions_with_own_storage():
                    buf.data = buf.data.to(device, non_blocking=non_blocking)
            self.offloaded_states.add(OffloadStateTypeEnum.hp_params)

        # LP param
        if needs_offload(OffloadStateTypeEnum.lp_params):
            if pin_memory:
                if not hasattr(self, "lp_param_contiguous_pin_buffer"):
                    self.lp_param_contiguous_pin_buffer = get_accelerator().pin_memory(
                        torch.empty_like(self.lp_param_buffer, device=device))
                self.lp_param_contiguous_pin_buffer.copy_(self.lp_param_buffer, non_blocking=non_blocking)
                cpu_buffer = self.lp_param_contiguous_pin_buffer
            else:
                cpu_buffer = self.lp_param_buffer.to(device, non_blocking=non_blocking)

            self.lp_param_buffer.data = cpu_buffer
            for tensor, offset, tensor_numel in get_mapping_to_flat_buffer(
                [p.ds_tensor for p in self.module.parameters()]):
                tensor.data = cpu_buffer.narrow(0, offset, tensor_numel)

            self.fp16_partitioned_groups_flat.clear()
            self._point_aliased_fp32_partitions_at_lp_buffer()
            self.offloaded_states.add(OffloadStateTypeEnum.lp_params)

        # LP grad
        if needs_offload(OffloadStateTypeEnum.lp_grads):
            if pin_memory:
                if not hasattr(self, "lp_grad_partitions_flat_pin_buffers"):
                    self.lp_grad_partitions_flat_pin_buffers = get_accelerator().pin_memory(
                        torch.empty_like(self.grad_partitions_flat_buffer, device=device))
                self.lp_grad_partitions_flat_pin_buffers.copy_(self.grad_partitions_flat_buffer,
                                                               non_blocking=non_blocking)
                self.grad_partitions_flat_buffer.data = self.lp_grad_partitions_flat_pin_buffers
            else:
                self.grad_partitions_flat_buffer.data = self.grad_partitions_flat_buffer.data.to(device)
            self.averaged_gradients = {}

            self.__param_id_to_grad_partition = {}

            self.offloaded_states.add(OffloadStateTypeEnum.lp_grads)

        # contiguous bucket
        if needs_offload(OffloadStateTypeEnum.contiguous_grad_buffer):
            for bucket in self.ipg_buckets.values():
                if bucket.buffer is not None:
                    # Record properties like shape, strides, etc. as a meta tensor
                    bucket.buffer_meta = bucket.buffer.to("meta")
                    bucket.buffer = None
                    self.offloaded_states.add(OffloadStateTypeEnum.contiguous_grad_buffer)

        # Adam
        if needs_offload(OffloadStateTypeEnum.optim_states):
            offload_adam_states(self.optimizer, device, pin_memory=pin_memory, non_blocking=non_blocking)
            self.offloaded_states.add(OffloadStateTypeEnum.optim_states)

        gc.collect()
        get_accelerator().empty_cache()

    def reload_states(self, non_blocking: bool = False):

        device = get_accelerator().current_device_name()

        # HP param
        if OffloadStateTypeEnum.hp_params in self.offloaded_states:
            if hasattr(self, "hp_params_pin_buffers"):
                for src, dest in zip(self.hp_params_pin_buffers, self._fp32_partitions_with_own_storage()):
                    dest.data = src.to(device, non_blocking=non_blocking)
            else:
                for buf in self._fp32_partitions_with_own_storage():
                    buf.data = buf.data.to(device, non_blocking=non_blocking)
            self.offloaded_states.remove(OffloadStateTypeEnum.hp_params)

        # LP Param
        if OffloadStateTypeEnum.lp_params in self.offloaded_states:
            cpu_buffer = self.lp_param_contiguous_pin_buffer if hasattr(
                self, "lp_param_contiguous_pin_buffer") else self.lp_param_buffer
            self.lp_param_buffer.data = cpu_buffer.data.to(device, non_blocking=non_blocking)
            self._set_fp16_partitioned_groups_flat()
            self._point_aliased_fp32_partitions_at_lp_buffer()

            parameter_partitions = self._get_parameter_partitions()
            for tensor, offset, tensor_numel in get_mapping_to_flat_buffer(parameter_partitions):
                tensor.data = self.lp_param_buffer.narrow(0, offset, tensor_numel)
            self.offloaded_states.remove(OffloadStateTypeEnum.lp_params)

        # LP grad
        if OffloadStateTypeEnum.lp_grads in self.offloaded_states:
            if hasattr(self, "lp_grad_partitions_flat_pin_buffers"):
                self.grad_partitions_flat_buffer.data = self.lp_grad_partitions_flat_pin_buffers.to(
                    device, non_blocking=non_blocking)
            else:
                self.grad_partitions_flat_buffer.data = self.grad_partitions_flat_buffer.data.to(
                    device, non_blocking=non_blocking)
            self.averaged_gradients = {}

            offset = 0
            all_params = list(itertools.chain.from_iterable(self.fp16_groups))
            for param in all_params:
                self.__param_id_to_grad_partition[param.ds_id] = self.grad_partitions_flat_buffer.narrow(
                    0, offset, param.partition_numel())
                offset += param.partition_numel()

            self.offloaded_states.remove(OffloadStateTypeEnum.lp_grads)

        # contiguous bucket
        if OffloadStateTypeEnum.contiguous_grad_buffer in self.offloaded_states:
            for bucket in self.ipg_buckets.values():
                if bucket.buffer_meta is not None:
                    # We don't restore the data
                    bucket.buffer = torch.empty_like(bucket.buffer_meta, device=device)

            self.offloaded_states.remove(OffloadStateTypeEnum.contiguous_grad_buffer)

        # Adam
        if OffloadStateTypeEnum.optim_states in self.offloaded_states:
            reload_adam_states(self.optimizer, device, non_blocking=non_blocking)
            self.offloaded_states.remove(OffloadStateTypeEnum.optim_states)

        if non_blocking:
            get_accelerator().synchronize()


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


def estimate_zero3_model_states_mem_needs(total_params,
                                          largest_layer_params,
                                          num_gpus_per_node=1,
                                          num_nodes=1,
                                          cpu_offload=True,
                                          cpu_offload_params=True,
                                          zero_init=True,
                                          additional_buffer_factor=1.5):

    total_gpus = num_nodes * num_gpus_per_node
    gpus_factor = 1 / num_nodes
    largest_layer_memory = (4 * largest_layer_params)

    if cpu_offload:
        if cpu_offload_params:
            gpu_mem = largest_layer_memory

            if zero_init:
                cpu_mem = total_params * 18 * gpus_factor * additional_buffer_factor
            else:
                cpu_mem = total_params * max(4 * num_gpus_per_node, 18 * gpus_factor) * additional_buffer_factor

        else:
            gpu_mem = largest_layer_memory + int(2 * total_params / total_gpus)

            if zero_init:
                cpu_mem = total_params * 16 * gpus_factor * additional_buffer_factor
            else:
                cpu_mem = total_params * max(4 * num_gpus_per_node, 16 * gpus_factor) * additional_buffer_factor
    else:
        gpu_mem = largest_layer_memory + int(18 * total_params / total_gpus)
        if zero_init:
            cpu_mem = largest_layer_params * 4 * num_gpus_per_node * additional_buffer_factor
        else:
            cpu_mem = total_params * 4 * num_gpus_per_node * additional_buffer_factor

    return int(cpu_mem), int(gpu_mem), largest_layer_memory


def model_to_params(model):
    # shared params calculated only once
    total_params = sum(dict((p.data_ptr(), p.numel()) for p in model.parameters()).values())

    largest_layer_params = 0
    for m in model.modules():
        # assuming no shared params within a single layer
        layer_params = sum(p.numel() for p in m.parameters(recurse=False))
        largest_layer_params = max(largest_layer_params, layer_params)

    return total_params, largest_layer_params


def estimate_zero3_model_states_mem_needs_all_live(model,
                                                   num_gpus_per_node=1,
                                                   num_nodes=1,
                                                   additional_buffer_factor=1.5):
    """
    Print out estimates on memory usage requirements for ZeRO 3 params, optim states and gradients
    for a given ``model`` and hardware setup.

    If you have an actual model object, use this function and everything will be derived
    automatically.

    If it's a hypothetical model, use ``estimate_zero3_model_states_mem_needs_all_cold`` where you have to pass
    the ``total_params`` and ``largest_layer_params`` explicitly.

    Args:
        - ``model``: ``nn.Module`` object
        - ``num_gpus_per_node``: how many gpus per node (defaults to 1)
        - ``num_nodes``: how many nodes (defaults to 1),
        - ``additional_buffer_factor``: estimation factor (defaults to 1.5):

    """

    total_params, largest_layer_params = model_to_params(model)

    estimate_zero3_model_states_mem_needs_all_cold(total_params=total_params,
                                                   largest_layer_params=largest_layer_params,
                                                   num_gpus_per_node=num_gpus_per_node,
                                                   num_nodes=num_nodes,
                                                   additional_buffer_factor=additional_buffer_factor)


def estimate_zero3_model_states_mem_needs_all_cold(total_params,
                                                   largest_layer_params,
                                                   num_gpus_per_node=1,
                                                   num_nodes=1,
                                                   additional_buffer_factor=1.5):
    """
    Print out estimates on memory usage requirements for ZeRO 3 params, optim states and gradients
    for a given ``model`` and hardware setup.

    If it's a hypothetical model, use this function where you have to pass
    the ``total_params`` and ``largest_layer_params`` explicitly.

    If you have an actual model object, use ``estimate_zero3_model_states_mem_needs_all_live`` and everything
    will be derived automatically.

    Args:
        - ``total_params``: total  model params
        - ``largest_layer_params``: largest layer's params
        - ``num_gpus_per_node``: how many gpus per node (defaults to 1)
        - ``num_nodes``: how many nodes (defaults to 1),
        - ``additional_buffer_factor``: estimation factor (defaults to 1.5):

    """

    def format_options(cpu_offload, cpu_offload_params, zero_init):
        enabled = []
        padded_cpu_str = f'{OffloadDeviceEnum.cpu:4}'
        param_device = padded_cpu_str if cpu_offload_params else "none"
        enabled.append(f"offload_param={param_device}")
        optimizer_device = padded_cpu_str if cpu_offload else "none"
        enabled.append(f"offload_optimizer={optimizer_device}")
        enabled.append(f"zero_init={1 if zero_init else 0}")
        return ", ".join(enabled)

    nodes_str = "nodes" if num_nodes > 1 else "node"
    gpus_str = "GPUs" if num_gpus_per_node > 1 else "GPU"
    print(
        "Estimated memory needed for params, optim states and gradients for a:\n"
        f"HW: Setup with {num_nodes} {nodes_str}, {num_gpus_per_node} {gpus_str} per node.\n"
        f"SW: Model with {int(total_params/1e6)}M total params, {int(largest_layer_params/1e6)}M largest layer params."
    )
    print("  per CPU  |  per GPU |   Options")
    for cpu_offload in [True, False]:
        for cpu_offload_params in [True, False]:
            if not cpu_offload and cpu_offload_params:
                continue
            for zero_init in [True, False]:
                cpu_mem, gpu_mem, largest_layer_memory = estimate_zero3_model_states_mem_needs(
                    total_params=total_params,
                    largest_layer_params=largest_layer_params,
                    num_gpus_per_node=num_gpus_per_node,
                    num_nodes=num_nodes,
                    cpu_offload=cpu_offload,
                    cpu_offload_params=cpu_offload_params,
                    zero_init=zero_init,
                    additional_buffer_factor=additional_buffer_factor)

                options_str = format_options(cpu_offload=cpu_offload,
                                             cpu_offload_params=cpu_offload_params,
                                             zero_init=zero_init)
                print(f" {cpu_mem/2**30:7.2f}GB | {gpu_mem/2**30:6.2f}GB | {options_str}")
