# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import os
import re
import stat
import sys
import torch
import hashlib
import logging
from collections import defaultdict, OrderedDict, deque
from copy import copy
from shutil import copyfile
import gc

from torch.nn.modules import Module
from torch.nn.parameter import Parameter
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Lock
from weakref import ref

from typing import Callable, Dict, Union, Iterable, Container, List, Optional, Tuple

import deepspeed

from deepspeed import comm as dist
from deepspeed.runtime.utils import (see_memory_usage, DummyOptim, register_output_backward_hooks,
                                     check_internal_apis_for_count_used_parameters, view_as_uint8,
                                     get_tp_replicated_flat_range, validate_muon_tp_replicated_param)
from .zero.offload_config import OffloadDeviceEnum, OffloadStateTypeEnum
from deepspeed.runtime.base_optimizer import ZeROOptimizer
from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer
from deepspeed.runtime.zenflow.zenflow_stage_1_and_2 import ZenFlowZeroOptimizer
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
from deepspeed.runtime.zero.weight_quantizer import get_weight_quantizer
from deepspeed.runtime.zero.utils import (is_zero_supported_optimizer, ZeRORuntimeException, is_quantized_partition,
                                          QUANT_SCALE_ATTR)
from deepspeed.runtime.zero.parameter_offload import DeepSpeedZeRoOffload, ZeROOrderedDict, ensure_zero_ordered_dict
from deepspeed.runtime.zero.config import ZERO_OPTIMIZATION
from deepspeed.runtime.zenflow.engine import (configure_zenflow, zenflow_step, is_zenflow_update_boundary,
                                              sync_zenflow_optimizer_lr)
from deepspeed.runtime.reflow import engine as reflow_engine

from deepspeed.runtime.fp16.fused_optimizer import FP16_Optimizer
from deepspeed.runtime.fp16.loss_scaler import LossScaleConfig, LossScaleProfile
from deepspeed.runtime.fp16.unfused_optimizer import FP16_UnfusedOptimizer
from deepspeed.runtime.bf16_optimizer import BF16_Optimizer

from deepspeed.linear.optimized_linear import LoRAOptimizedLinear
from deepspeed.module_inject.layers import (GatherReplacedLayerParams, configure_tensor_parallel_runtime,
                                            collect_autotp_universal_checkpoint_info)
from deepspeed.module_inject.auto_ep_folding import (clear_autoep_folding_gradient_corrected,
                                                     is_autoep_folding_gradient_corrected,
                                                     reduce_autoep_folding_gradient)
from deepspeed.runtime.config import DEEPSPEED_OPTIMIZERS, \
    ADAGRAD_OPTIMIZER, ADAM_OPTIMIZER, ADAMW_OPTIMIZER, LAMB_OPTIMIZER, \
    TORCH_ADAM_PARAM, ADAM_W_MODE, ADAM_W_MODE_DEFAULT, MUADAM_OPTIMIZER, MUADAMW_OPTIMIZER, \
    MUSGD_OPTIMIZER, LION_OPTIMIZER, MUON_OPTIMIZER

from deepspeed.runtime.model_checkpointing.constants import ValidationMode, \
    CHECKPOINT_TAG_VALIDATION, CHECKPOINT_WRITER, CHECKPOINT_SERIALIZATION

from deepspeed.runtime.dataloader import DeepSpeedDataLoader
from deepspeed.runtime.constants import \
    ROUTE_TRAIN, ROUTE_PREDICT, ROUTE_EVAL, \
    BFLOAT16, FP16, GRADIENT_ACCUMULATION_STEPS, \
    DATA_PARALLEL_GROUP, GLOBAL_RANK, DDP_BFLOAT16, GRADIENT_ALLREDUCE_OP_MEAN
from deepspeed.runtime.zero.config import ZeroStageEnum
from deepspeed.checkpoint.constants import (
    AFFINE_MAP,
    AFFINE_MAP_PARAMS,
    AFFINE_MAP_VERSION,
    AUTOEP_AFFINE_MAPS,
    AUTOEP_EXPERT_PLACEMENT,
    AUTOEP_ZERO3_EXPERT_STATE_FORMAT_VERSION,
    AUTOEP_ZERO3_EXPERT_STATE_FORMAT_VERSION_KEY,
    AUTOEP_ZERO3_EXPERT_STATE_FORMAT_KEY,
    AUTOEP_ZERO3_PARTITIONED_EXPERT_STATE_FORMAT,
    CHECKPOINT_PARALLEL_DIMS,
    CHECKPOINT_PP_DEGREE,
    CHECKPOINT_TP_DEGREE,
    EXPERT_PARAMETER_PATTERNS,
    FOLDING_METADATA_KEY,
    FROZEN_PARAM_FRAGMENTS,
    ZERO3_EMPTY_PARAM_METADATA,
    OPTIMIZER_STATE_DICT,
    PARAM_GROUPS,
    UNIVERSAL_CHECKPOINT_INFO,
    UNIVERSAL_CHECKPOINT_VERSION_KEY,
    UNIVERSAL_CHECKPOINT_VERSION_VALUE,
    DS_AUTOEP_UC_META,
)
from deepspeed.checkpoint.autoep_zero3_metadata import (
    is_autoep_zero3_partitioned_entry,
    validate_autoep_zero3_partitioned_metadata,
)
from deepspeed.checkpoint.affine import AFFINE_MAP_FORMAT_VERSION
from deepspeed.checkpoint.autoep_affine import autoep_experts_for_rank
from deepspeed.checkpoint.utils import clone_tensors_for_torch_save, copy_state_except, detach_tensors
from deepspeed.checkpoint.ds_to_universal import dp_index_to_str
from deepspeed.runtime.sparse_tensor import SparseTensor

from deepspeed.runtime import lr_schedules
from deepspeed.utils import groups
from deepspeed.utils import logger, log_dist, log_dist_once, instrument_w_nvtx
from deepspeed.utils.torch import required_torch_version, is_functorch_transforming
from deepspeed.utils.z3_leaf_module import apply_zero_leaf_module_config
from deepspeed.utils.timer import NoopTimer, ThroughputTimer, SynchronizedWallClockTimer, \
    FORWARD_MICRO_TIMER, BACKWARD_MICRO_TIMER, BACKWARD_INNER_MICRO_TIMER, BACKWARD_REDUCE_MICRO_TIMER, \
    STEP_MICRO_TIMER, \
    FORWARD_GLOBAL_TIMER, BACKWARD_GLOBAL_TIMER, BACKWARD_INNER_GLOBAL_TIMER, BACKWARD_REDUCE_GLOBAL_TIMER, \
    STEP_GLOBAL_TIMER
from deepspeed.utils.debug import debug_extract_module_and_param_names, debug_clear_module_and_param_names
from deepspeed.monitor.monitor import MonitorMaster
from deepspeed.runtime.utils import clip_grad_norm_, compare_tensors_in_structures, maybe_loss_for_backward, is_optimized_parameter, _to_check_payload
from deepspeed.runtime.data_pipeline.constants import DATA_SAMPLING, \
    DATA_ROUTING, DATA_SAMPLING_ENABLED, CURRICULUM_LEARNING, \
    CURRICULUM_LEARNING_ENABLED, DATA_SAMPLING_NUM_WORKERS, RANDOM_LTD, \
    RANDOM_LTD_ENABLED, RANDOM_LTD_LAYER_ID, RANDOM_LTD_LAYER_NUM, \
    RANDOM_LTD_LAYER_TOKEN_LR_SCHEDULE, RANDOM_LTD_LAYER_TOKEN_LR_ENABLED, \
    RANDOM_LTD_GLOBAL_BATCH_SIZE, RANDOM_LTD_MICRO_BATCH_SIZE, DATA_EFFICIENCY
from deepspeed.runtime.checkpoint_engine import (create_checkpoint_engine, TorchCheckpointEngine, CheckpointCommitInfo)

from deepspeed.runtime.data_pipeline.data_routing.scheduler import RandomLTDScheduler
from deepspeed.runtime.data_pipeline.data_routing.helper import remove_random_ltd_state_dict
from deepspeed.runtime.data_pipeline.data_routing.basic_layer import RandomLayerTokenDrop

from deepspeed.runtime.torch_autocast import init_autocast_params, get_default_autocast_lower_precision_modules, autocast_if_enabled
from deepspeed.runtime.keep_in_fp32 import (KEEP_IN_FP32_AUTO, keep_in_fp32_pattern, keep_tensors_in_fp32,
                                            tensors_to_keep_in_fp32)

from .pipe.module import PipelineModule
from .utils import get_ma_status
from .compiler import is_compile_supported, compiled_autograd
from ..ops.adam import FusedAdam
from ..moe.sharded_moe import TopKGate, MOELayer
from ..moe.layer import MoE
from ..moe.utils import is_moe_param, configure_moe_param_groups
from ..git_version_info import version

from deepspeed.profiling.flops_profiler.profiler import FlopsProfiler
from deepspeed.utils.logging import print_json_dist, print_configuration, set_log_level_from_string

from deepspeed.accelerator import get_accelerator

from deepspeed.runtime.config import DtypeEnum

from deepspeed.compile.util import (is_deepcompile_supported, get_deepcompile_handle, deepcompile_backward_prologue,
                                    deepcompile_backward_epilogue)
from deepspeed.compile.passes.contract import validate_schedule
from deepspeed.compile.passes import (zero_1_and_2_compile, zero3_compile, prefetch, selective_gather,
                                      offload_parameters, offload_adam_states, offload_activation)
from deepspeed.compile.z3_eager_fallback import deepcompile_z3_forward_context

MEMORY_OPT_ALLREDUCE_SIZE = 500000000

# Quantized storage dtypes are also floating-point; casting them drops the encoding.
CASTABLE_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)

DeepSpeedOptimizerCallable = \
    Callable[[Union[Iterable[Parameter], Dict[str, Iterable]]], Optimizer]
DeepSpeedSchedulerCallable = Callable[[Optimizer], _LRScheduler]

try:
    import apex
    APEX_INSTALLED = hasattr(apex, 'optimizers') and hasattr(apex.optimizers, 'FusedAdam')
except ImportError:
    APEX_INSTALLED = False


def split_half_float_double_sparse(tensors):
    device_type = get_accelerator().device_name()
    supported_types = get_accelerator().supported_dtypes()

    for t in tensors:
        assert t.dtype in supported_types, f"attempting to reduce an unsupported grad type: {t.dtype}"

    sparse_tensor_buckets, dense_tensor_buckets = [], []
    for i, dtype in enumerate(supported_types):
        sparse_bucket, dense_bucket = [], []
        for t in tensors:
            if t.dtype == dtype:
                if isinstance(t, SparseTensor):
                    sparse_bucket.append(t)
                else:
                    dense_bucket.append(t)
        if sparse_bucket:
            sparse_tensor_buckets.append((dtype, sparse_bucket))
        if dense_bucket:
            dense_tensor_buckets.append((dtype, dense_bucket))
    return sparse_tensor_buckets, dense_tensor_buckets


class EngineTimers(object):
    r"""Wallclock timers for DeepSpeedEngine"""

    def __init__(self, enable_micro_timers, enable_global_timers):
        self.forward_timers = []
        self.backward_timers = []
        self.backward_inner_timers = []
        self.backward_reduce_timers = []
        self.step_timers = []
        self.global_timers = []
        self.micro_timers = []

        if enable_micro_timers:
            self.forward_timers += [FORWARD_MICRO_TIMER]
            self.backward_timers += [BACKWARD_MICRO_TIMER]
            self.backward_inner_timers += [BACKWARD_INNER_MICRO_TIMER]
            self.backward_reduce_timers += [BACKWARD_REDUCE_MICRO_TIMER]
            self.step_timers += [STEP_MICRO_TIMER]
            self.micro_timers += [
                FORWARD_MICRO_TIMER, BACKWARD_MICRO_TIMER, BACKWARD_INNER_MICRO_TIMER, BACKWARD_REDUCE_MICRO_TIMER,
                STEP_MICRO_TIMER
            ]

        if enable_global_timers:
            self.forward_timers += [FORWARD_GLOBAL_TIMER]
            self.backward_timers += [BACKWARD_GLOBAL_TIMER]
            self.backward_inner_timers += [BACKWARD_INNER_GLOBAL_TIMER]
            self.backward_reduce_timers += [BACKWARD_REDUCE_GLOBAL_TIMER]
            self.step_timers += [STEP_GLOBAL_TIMER]
            self.global_timers += [
                FORWARD_GLOBAL_TIMER, BACKWARD_GLOBAL_TIMER, BACKWARD_INNER_GLOBAL_TIMER, BACKWARD_REDUCE_GLOBAL_TIMER,
                STEP_GLOBAL_TIMER
            ]

    def active_timers(self):
        return self.micro_timers + self.global_timers


def _client_optimizer_needs_remap(optimizer):
    """Whether ``optimizer`` is one that module replacement can invalidate.

    A config-built or callable optimizer is constructed after the replacement and needs neither
    the source map nor the remap. Both the map construction in ``_configure_expert_parallel`` --
    which keeps the discarded pre-shard expert weights alive until the remap is done -- and the
    remap itself key off this one predicate, so the two cannot drift apart and silently leave
    the remap a no-op.
    """
    return optimizer is not None and hasattr(optimizer, "param_groups")


def _offload_device(offload_config):
    if offload_config is None:
        return None
    return OffloadDeviceEnum(offload_config.device).value


class _GroupsWithMPU:
    """The groups module with another engine's mpu; expert-group queries still go to the module."""

    def __init__(self, mpu):
        self.mpu = mpu

    def __getattr__(self, name):
        return getattr(groups, name)


def _model_parameters_need_remap(model_parameters):
    """Whether caller-supplied parameters were materialized before module replacement.

    A lazy iterable remains valid because the engine consumes it after AutoEP and AutoTP have
    replaced modules. Consuming it here would make it stale for later replacements. Flat lists and
    optimizer-style groups whose ``params`` values are lists already hold concrete identities and
    need the AutoEP source-aware remap.
    """
    if not isinstance(model_parameters, list):
        return False
    if model_parameters and isinstance(model_parameters[0], dict):
        return all(isinstance(group.get("params"), list) for group in model_parameters)
    return True


def _model_parameter_groups(model_parameters):
    if model_parameters is None:
        return None
    if model_parameters and isinstance(model_parameters[0], dict):
        return model_parameters
    return [{"params": model_parameters}]


def _resolve_replacement_param_groups(missing, replacement_sources, param_groups):
    """Pick the param group each replacement parameter belongs to.

    A replacement inherits the group its source parameters were in. A replacement none of whose
    sources are in any param group is left out entirely: the caller kept those parameters away
    from this optimizer on purpose, and adding the replacement would start training something
    they excluded.

    Returns the placement, keyed by ``id()``, and the number of replacements left out.
    """
    group_of_source = {}
    for group_index, group in enumerate(param_groups):
        for param in group["params"]:
            group_of_source[id(param)] = group_index

    placement = {}
    unoptimized = 0
    for param in missing:
        sources = replacement_sources.get(id(param), ())
        source_groups = sorted({group_of_source[id(s)] for s in sources if id(s) in group_of_source})
        unoptimized_sources = [s for s in sources if id(s) not in group_of_source]
        if source_groups and unoptimized_sources:
            raise RuntimeError("Module replacement (AutoEP) packed several source parameters into one tensor, but "
                               f"the client optimizer holds only {len(sources) - len(unoptimized_sources)} of "
                               f"{len(sources)} of them. The replacement is a single tensor, so the sources left out "
                               "cannot stay unoptimized -- optimizing it would train parameters the caller excluded, "
                               "and skipping it would stop training the ones they included. Give the optimizer all of "
                               'a layer\'s expert weights or none of them, declare the optimizer in the DeepSpeed '
                               'config ("optimizer": {...}) so it is built after replacement, or construct it after '
                               "deepspeed.initialize().")
        if len(source_groups) > 1:
            raise RuntimeError("Module replacement (AutoEP) built a single parameter from sources that the client "
                               f"optimizer had split across param groups {source_groups}, so it cannot be assigned "
                               "unambiguously. Put those source parameters in one param group, declare the optimizer "
                               'in the DeepSpeed config ("optimizer": {...}) so it is built after replacement, or '
                               "construct it after deepspeed.initialize().")
        if source_groups:
            placement[id(param)] = source_groups[0]
        else:
            unoptimized += 1

    return placement, unoptimized


def _remap_param_groups_after_module_replacement(param_groups, model, replacement_sources):
    """Replace stale parameters in optimizer-style groups and return remap counts."""
    if not replacement_sources:
        return 0, 0, 0

    live = {id(p): p for p in model.parameters()}
    sources = replacement_sources.sources
    discarded = replacement_sources.discarded

    def _was_replaced(param):
        return id(param) in discarded and id(param) not in live

    stale = 0
    owned = set()
    for group in param_groups:
        for param in group["params"]:
            owned.add(id(param))
            if _was_replaced(param):
                stale += 1
    if not stale:
        return 0, 0, 0

    missing = [p for p in live.values() if id(p) not in owned and id(p) in sources]
    placement, unoptimized = _resolve_replacement_param_groups(missing, sources, param_groups)
    missing = [p for p in missing if id(p) in placement]

    for group in param_groups:
        group["params"][:] = [p for p in group["params"] if not _was_replaced(p)]
    for param in missing:
        param_groups[placement[id(param)]]["params"].append(param)

    return stale, len(missing), unoptimized


def _remap_model_parameters_after_module_replacement(model_parameters, model, replacement_sources):
    """Re-point eagerly materialized ``model_parameters`` at replacement parameters."""
    param_groups = _model_parameter_groups(model_parameters)
    if param_groups is None:
        return
    _remap_param_groups_after_module_replacement(param_groups, model, replacement_sources)


def _remap_client_optimizer_after_module_replacement(optimizer, model, replacement_sources):
    """Re-point a caller-supplied optimizer at the post-replacement parameters.

    AutoEP swaps every MoE block for an ``AutoEPMoELayer`` in ``_configure_expert_parallel``,
    which runs long before ``_configure_optimizer``. ``torch.optim.Optimizer.__init__``
    materialises its argument eagerly (``param_groups = list(params)``), so an optimizer the
    caller built from ``model.parameters()`` still holds the discarded expert tensors while the
    live ``GroupedExperts`` weights belong to no param group at all.

    Symptoms without this remap:
      * with ``zero.Init`` -- silent. The stale params are still valid ZeRO params, so ZeRO-3
        accepts them and every expert and router simply never updates. Loss still falls because
        attention, shared experts and norms train normally.
      * without ``zero.Init`` -- ``AttributeError: 'Parameter' object has no attribute
        'partition_numel'`` from ``_create_fp16_sub_groups``, because the stale params were
        never converted.

    ``replacement_sources`` is the ``ReplacementSourceMap`` the replacement produced. It is empty
    unless a module replacement actually happened, which is what keeps this a no-op for every
    model AutoEP did not touch. Only parameters it names as replacements are added, so a module
    the caller deliberately kept out of the optimizer stays out, and a frozen replacement keeps
    the place its frozen source had -- the ZeRO optimizers filter frozen parameters themselves
    (``stage3.py: _get_trainable_parameter_groups``).

    A replacement rejoins the group its sources were already in, which keeps per-layer groupings
    such as layer-wise learning-rate decay working. When a replacement's own sources were split
    across groups we raise rather than guess, since guessing wrong silently mis-assigns weight
    decay.

    Removal is driven by ``replacement_sources.discarded``, the identity of every parameter the
    replacement detached, rather than by absence from the module tree. The two differ for a caller
    whose optimizer also owns something outside ``model.parameters()`` -- an auxiliary trainable
    loss term, say -- which is legitimate at ZeRO stage 0 and must survive. Parameters the
    replacement kept, such as shared experts, are still reachable from the model, so the
    ``live`` check leaves them in place.
    """
    if not _client_optimizer_needs_remap(optimizer):
        return  # config-built or callable optimizer: DeepSpeed builds it post-replacement
    if not replacement_sources:
        return  # nothing was replaced: leave the caller's optimizer exactly as it was

    param_groups = optimizer.param_groups
    discarded = replacement_sources.discarded
    live = {id(p) for p in model.parameters()}

    def _was_replaced(param):
        return id(param) in discarded and id(param) not in live

    state = getattr(optimizer, "state", None)
    if state is not None:
        populated = [p for p, value in state.items() if _was_replaced(p) and value]
        if populated:
            raise RuntimeError("Module replacement (AutoEP) cannot preserve already-populated optimizer state for "
                               f"{len(populated)} replaced parameter(s). Pass an optimizer with empty state and "
                               "restore a checkpoint created from the post-replacement layout after initialization.")

    stale, added, unoptimized = _remap_param_groups_after_module_replacement(param_groups, model, replacement_sources)
    if not stale:
        return

    # Empty state entries for detached parameters are safe to discard.
    if state is not None:
        for param in [p for p in list(state) if _was_replaced(p)]:
            del state[param]

    logger.info(
        "Remapped client optimizer after module replacement: dropped %d stale parameter(s), "
        "added %d replacement parameter(s), left %d replacement parameter(s) unoptimized "
        "because none of their sources were in this optimizer.", stale, added, unoptimized)


def _group_global_ranks(group):
    if group is None:
        return None
    size = dist.get_world_size(group=group)
    if size < 0:
        return []
    return [dist.get_global_rank(group, r) for r in range(size)]


@dataclass(frozen=True)
class ParallelDimension:
    """Local rank and global members in process-group rank order."""
    rank: int
    ranks: Tuple[int, ...]

    @property
    def world_size(self) -> int:
        return len(self.ranks)


@dataclass(frozen=True)
class EngineParallelLayout:
    """A snapshot of the calling rank's data and tensor parallel groups."""
    dp: ParallelDimension
    tp: ParallelDimension


def _parallel_dimension(group, size, global_rank):
    if group is None:
        if size == 1:
            return ParallelDimension(0, (global_rank, ))
        raise RuntimeError("Cannot describe a multi-rank dimension without a process group")

    ranks = tuple(_group_global_ranks(group))
    rank = dist.get_rank(group=group)
    if len(ranks) != size or not 0 <= rank < size or ranks[rank] != global_rank:
        raise RuntimeError("Inconsistent group membership for this engine")
    return ParallelDimension(rank, ranks)


def _find_autotp_sharded_state(model):
    """Return ``(is_parsed, tp_group, dp_group, error)`` from ``model`` or any AutoTP-sharded submodule.

    ``error`` describes submodules sharded over different groups. It is returned rather than raised because it may
    hold on only some ranks, and the caller agrees on it with the others.
    """
    from deepspeed.module_inject.layers import TensorParallel_Layer
    is_parsed = False
    sharded_tp_group = None
    sharded_dp_group = None
    sharded_tp_ranks = None
    error = None
    for module in model.modules():
        module_tp_group = None
        if getattr(module, "ds_autotp_parsed", False):
            is_parsed = True
            module_tp_group = groups.get_module_handle(module, "_ds_autotp_group")
            if sharded_dp_group is None:
                sharded_dp_group = groups.get_module_handle(module, "_ds_autotp_dp_group")
        elif isinstance(module, TensorParallel_Layer) and module.tp_world_size > 1 and module.mp_group is not None:
            is_parsed = True
            module_tp_group = module.mp_group
        if module_tp_group is not None:
            ranks = _group_global_ranks(module_tp_group)
            if sharded_tp_group is None:
                sharded_tp_group = module_tp_group
                sharded_tp_ranks = ranks
            elif ranks != sharded_tp_ranks and error is None:
                error = (f"The model contains AutoTP-sharded submodules from different tensor parallel groups "
                         f"({sharded_tp_ranks} and {ranks}).")
    return is_parsed, sharded_tp_group, sharded_dp_group, error


def _meshes_match(mesh_a, mesh_b):
    dim_names = getattr(mesh_a, "mesh_dim_names", None)
    if not dim_names or dim_names != getattr(mesh_b, "mesh_dim_names", None):
        return False
    return all(
        _group_global_ranks(mesh_a.get_group(
            mesh_dim=dim_name)) == _group_global_ranks(mesh_b.get_group(mesh_dim=dim_name)) for dim_name in dim_names)


def _checkpoint_parallel_metadata(mpu):
    from deepspeed.utils.bwc import bwc_pipeline_parallel_world_size, bwc_tensor_model_parallel_world_size

    # A Ulysses sequence-parallel mpu reports its sequence-parallel group through the model-parallel
    # accessors, but its ranks hold full parameter replicas.
    if hasattr(mpu, 'initialize_sequence_parallel'):
        mpu = None
    return {
        CHECKPOINT_PARALLEL_DIMS: {
            CHECKPOINT_PP_DEGREE: bwc_pipeline_parallel_world_size(mpu),
            CHECKPOINT_TP_DEGREE: bwc_tensor_model_parallel_world_size(mpu),
        }
    }


def _default_universal_checkpoint_info(parallel_dims):
    """Universal-checkpoint info for checkpoints whose parameters need no TP or PP merge patterns."""
    if parallel_dims[CHECKPOINT_PP_DEGREE] != 1 or parallel_dims[CHECKPOINT_TP_DEGREE] != 1:
        return None
    return {UNIVERSAL_CHECKPOINT_VERSION_KEY: UNIVERSAL_CHECKPOINT_VERSION_VALUE}


class _EngineBackwardGraphState:

    def __init__(self):
        self.active = False
        self.graph_task_ids = []


_ENGINE_BACKWARD_GRAPH_CONTEXT = ContextVar("deepspeed_engine_backward_graph_context", default=())


class _EngineBackwardGraphTracker:

    def __init__(self):
        self._lock = Lock()
        self._graph_task_refcounts = {}
        self._active_states = set()

    @staticmethod
    def supported():
        return hasattr(torch._C, "_current_graph_task_id")

    def new_state(self):
        return _EngineBackwardGraphState()

    @staticmethod
    def _clear_current_context(state):
        context = _ENGINE_BACKWARD_GRAPH_CONTEXT.get()
        _ENGINE_BACKWARD_GRAPH_CONTEXT.set(
            tuple(state_ref for state_ref in context if state_ref() is not None and state_ref() is not state))

    def register_current_graph(self, grad, state):
        graph_task_id = torch._C._current_graph_task_id() if self.supported() else -1
        with self._lock:
            if not state.active:
                state.active = True
                self._active_states.add(state)
            if graph_task_id != -1 and graph_task_id not in state.graph_task_ids:
                self._graph_task_refcounts[graph_task_id] = self._graph_task_refcounts.get(graph_task_id, 0) + 1
                state.graph_task_ids.append(graph_task_id)

        context = _ENGINE_BACKWARD_GRAPH_CONTEXT.get()
        with self._lock:
            context = tuple(state_ref for state_ref in context if state_ref() in self._active_states)
        _ENGINE_BACKWARD_GRAPH_CONTEXT.set((*context, ref(state)))
        torch.autograd.Variable._execution_engine.queue_callback(lambda: self._clear_current_context(state))
        return grad

    def unregister(self, state):
        with self._lock:
            if not state.active:
                return
            for graph_task_id in state.graph_task_ids:
                refcount = self._graph_task_refcounts[graph_task_id] - 1
                if refcount:
                    self._graph_task_refcounts[graph_task_id] = refcount
                else:
                    del self._graph_task_refcounts[graph_task_id]
            state.active = False
            self._active_states.remove(state)

    def is_current_graph_registered(self):
        graph_task_id = torch._C._current_graph_task_id() if self.supported() else -1
        context = _ENGINE_BACKWARD_GRAPH_CONTEXT.get()
        with self._lock:
            if graph_task_id in self._graph_task_refcounts:
                return True
            active_context = tuple(state_ref for state_ref in context if state_ref() in self._active_states)
        if active_context != context:
            _ENGINE_BACKWARD_GRAPH_CONTEXT.set(active_context)
        return bool(active_context)

    def active_registration_count(self):
        with self._lock:
            return len(self._active_states)


_ENGINE_BACKWARD_GRAPH_TRACKER = _EngineBackwardGraphTracker()


class DeepSpeedEngine(Module):
    r"""DeepSpeed engine for training."""

    def __init__(self,
                 args,
                 model,
                 optimizer=None,
                 model_parameters=None,
                 training_data=None,
                 lr_scheduler=None,
                 mpu=None,
                 dist_init_required=None,
                 collate_fn=None,
                 config=None,
                 config_class=None,
                 mesh_device=None,
                 dont_change_device=False):
        super(DeepSpeedEngine, self).__init__()
        self.dont_change_device = dont_change_device
        self.client_optimizer = optimizer
        self.client_lr_scheduler = lr_scheduler
        self.training_data = training_data
        self.collate_fn = collate_fn
        self.mpu = mpu
        self.all_to_all_group = None
        self.data_parallel_group = None
        self.global_steps = 0
        self.global_samples = 0
        self.micro_steps = 0
        # Unmanaged mode: backward() calls since the last step(), used to advance global_samples.
        self._unmanaged_backward_count = 0
        self.skipped_steps = 0
        self.gradient_average = config_class.gradient_allreduce_op == GRADIENT_ALLREDUCE_OP_MEAN
        self.warn_unscaled_loss = True
        self.config = config
        self._config = config_class
        # Expert groups this engine creates itself (AutoEP) do not keep it from publishing its TP groups.
        self._expert_groups_before_init = bool(groups._EXPERT_PARALLEL_GROUP)
        # Reject incompatible layouts before changing process-wide mesh or expert state.
        # An explicit mpu replaces groups.mpu; a data/sequence parallel mesh does not.
        requested_tp_size = self.autotp_size()
        if requested_tp_size > 1 and (mesh_device is not None or groups.mesh_device is not None):
            # The data parallel getters read groups.mesh_device before any mpu. A data/sequence parallel mesh
            # spans every rank, so its data parallel group would mix ranks that hold different TP shards.
            if mesh_device is not None:
                raise RuntimeError("An AutoTP engine cannot run on a data/sequence parallel mesh yet "
                                   "(see https://github.com/deepspeedai/DeepSpeed/issues/9081).")
            raise RuntimeError(
                "An AutoTP engine cannot be built after an engine with a data/sequence parallel mesh in the same "
                "process yet (see https://github.com/deepspeedai/DeepSpeed/issues/9081).")
        if mesh_device is not None and groups.mesh_device is None and (groups.mpu is not None
                                                                       or self._expert_groups_before_init):
            # Publishing the first mesh redirects the data parallel getters even for MoE engines without an mpu.
            raise RuntimeError(
                "An engine with a data/sequence parallel mesh cannot be built after an AutoTP, MoE, AutoEP, or "
                "explicit mpu engine in the same process yet (see https://github.com/deepspeedai/DeepSpeed/issues/9081)."
            )
        if mesh_device is not None and groups.mesh_device is not None:
            if not _meshes_match(mesh_device, groups.mesh_device):
                raise RuntimeError(
                    "An engine with a different data/sequence parallel mesh cannot be built in the same process yet "
                    "(see https://github.com/deepspeedai/DeepSpeed/issues/9081).")
            mesh_device = groups.mesh_device
        explicit_mpu = (self.mpu if self.mpu is not None and not isinstance(self.mpu, groups.TensorParallelGroups) else
                        (model.mpu() if isinstance(model, PipelineModule) and hasattr(model, "mpu") else None))
        if explicit_mpu is not None and groups.mesh_device is not None:
            raise RuntimeError(
                "An engine with an explicit mpu cannot be built after an engine with a data/sequence parallel mesh "
                "in the same process yet (see https://github.com/deepspeedai/DeepSpeed/issues/9081).")
        if explicit_mpu is not None and explicit_mpu is not groups.mpu and (groups._EXPERT_PARALLEL_GROUP or getattr(
                groups.mpu, "get_sequence_parallel_world_size", lambda: 1)() > 1):
            raise RuntimeError(
                "An engine with an explicit mpu cannot be built after an MoE, AutoEP, or sequence parallel engine "
                "in the same process yet (see https://github.com/deepspeedai/DeepSpeed/issues/9081).")
        engine_tp_size = max(requested_tp_size, 1)
        if requested_tp_size <= 1 and self.mpu is not None and not isinstance(self.mpu, groups.TensorParallelGroups) \
                and not hasattr(self.mpu, 'initialize_sequence_parallel'):
            # Without AutoTP, a model sharded before runs on the tensor parallel groups of the caller's mpu.
            from deepspeed.utils.bwc import bwc_tensor_model_parallel_world_size
            engine_tp_size = bwc_tensor_model_parallel_world_size(self.mpu)
        from deepspeed.module_inject.layers import TensorParallel_Layer
        for module in model.modules():
            sharded_tp_size = getattr(module, "ds_autotp_size", None)
            if sharded_tp_size is None and isinstance(module, TensorParallel_Layer) and module.tp_world_size > 1:
                # A layer sharded for another engine, passed without the model it was sharded in.
                sharded_tp_size = module.tp_world_size
            if sharded_tp_size is not None and sharded_tp_size != engine_tp_size:
                # Its layers keep the groups they were sharded with, and would be overwritten by a broadcast over
                # this engine's data parallel group.
                raise ValueError(
                    f"The model was already sharded by AutoTP with tensor parallel size {sharded_tp_size}, "
                    f"but this engine has tensor parallel size {engine_tp_size}.")
        if self._will_hold_other_groups(mesh_device, requested_tp_size, model):
            self._check_supported_with_own_groups(model, mesh_device, max(requested_tp_size, 1))
        if self._config.deterministic_mode:
            from .determinism import apply_determinism
            apply_determinism(self._config)
        self.loaded_checkpoint_mp_world_size = None
        self.loaded_checkpoint_dp_world_size = None
        self.enable_backward_allreduce = True
        self.inside_no_sync_ctxt = False
        self.dist_backend = get_accelerator().communication_backend_name()
        self.has_moe_layers = False
        self.num_experts = []
        self.gate_modules = []
        self.moe_layers = []
        self._step_applied = False
        self._global_grad_norm = None
        self.use_ds_comm = False  # False --> Use torch.dist, True --> Use ds.comm backend.
        self.checkpoint_engine = None
        self.optimizer = None
        self.basic_optimizer = None
        self.lr_scheduler = None

        self._is_gradient_accumulation_boundary = None
        self._replicated_kv_reducers = []
        # Deferral is a per-window decision; see _backward_prologue.
        self._replicated_kv_window = None
        self._replicated_kv_boundaries = 0
        self._replicated_kv_window_defer = False
        # Whether the window stays in param.grad; the fallback uses the same answer.
        self._replicated_kv_gradient_is_local = True
        # coalesce_grad_reduction() keeps every backward's gradient on the parameter.
        self._inside_coalesce_grad_reduction = False
        self.scale_wrt_gas = None
        self.losses = None
        self.mesh_device = mesh_device
        self._autoep_folding_spec = None
        self._autoep_folding_group_handles = None
        self._autoep_dw_stagings = []
        self._python_gc_generation = None

        # Flag to indicate that scale() was called before manual backward pass
        self._manual_backward_expected = False

        # for debug purposes - can then debug print: debug_get_module_name(module)
        debug_extract_module_and_param_names(model)

        if self.mesh_device:
            groups.mesh_device = self.mesh_device

        self._do_args_sanity_check(args)
        self._configure_with_arguments(args, mpu)
        self.pipeline_parallelism = isinstance(model, PipelineModule)
        self._do_sanity_check()
        from .quantization.quantizer import create_training_quantizer

        training_quantizer = create_training_quantizer(self._config.quantization_config)
        if training_quantizer is not None:
            training_quantizer.validate_environment(self, model)
        if self.log_level() is not None:
            set_log_level_from_string(self.log_level())
        self._set_distributed_vars(args)
        eager_model_parameters = _model_parameters_need_remap(model_parameters)
        autoep_replacement_sources = self._configure_expert_parallel(
            model, collect_sources=_client_optimizer_needs_remap(self.client_optimizer) or eager_model_parameters)
        _remap_client_optimizer_after_module_replacement(self.client_optimizer, model, autoep_replacement_sources)
        if eager_model_parameters:
            _remap_model_parameters_after_module_replacement(model_parameters, model, autoep_replacement_sources)
        # Only the remap needs it. Keeping it would reference the discarded pre-shard expert
        # weights for the rest of __init__, which is where ZeRO partitioning allocates.
        del autoep_replacement_sources
        sharded_tp_group = None
        if self.autotp_size() > 1:
            autotp_replacement_sources = self._configure_tensor_parallel(model, self.tensor_parallel_config())
            # AutoTP replaces the weights it shards when the model was built under zero.Init.
            _remap_client_optimizer_after_module_replacement(self.client_optimizer, model, autotp_replacement_sources)
            if eager_model_parameters:
                _remap_model_parameters_after_module_replacement(model_parameters, model, autotp_replacement_sources)
            del autotp_replacement_sources
            # Head counts were recorded against the whole model; the parameters are shards now.
            from deepspeed import resolve_per_head_muon_after_sharding
            resolve_per_head_muon_after_sharding(model)
            self._replicated_kv_reducers = [
                p._ds_replicated_kv_reducer for p in model.parameters() if hasattr(p, "_ds_replicated_kv_reducer")
            ]
        elif self.mpu is not None and not self._owns_parallel_groups() \
                and not hasattr(self.mpu, 'initialize_sequence_parallel'):
            # A model sharded before keeps its shards on its own tensor parallel groups, so the caller's mpu must
            # have the same ones, or the broadcast over the mpu's data parallel group would overwrite the shards.
            _, sharded_tp_group, _, sharded_error = _find_autotp_sharded_state(model)
            if sharded_tp_group is not None:
                self._check_tp_groups_match_engine(sharded_tp_group, error=sharded_error)
        elif self.mpu is None and (groups.mpu is not None or groups.mesh_device is not None) \
                and self.mesh_device is None and not self._sequence_parallel_from_groups_mpu():
            # Without an mpu of its own, this engine would inherit groups.mpu or groups.mesh_device: the layout of
            # an earlier engine, whose data parallel group may cover only part of the ranks.
            if self._config._param_dict.get("sequence_parallel_size", 1) > 1:
                # The config divided the batch world size by the SP size, but no compatible SP mpu
                # exists to provide the SP group; running plain DP would process too many samples.
                raise RuntimeError("sequence_parallel_size > 1 but no compatible sequence-parallel mpu is available; "
                                   "the engine would run plain DP with a batch world size already divided by SP. "
                                   "Provide an mpu with get_sequence_parallel_world_size or use a mesh device.")
            self.mpu = groups._get_or_create_tp_groups(tensor_model_parallel_size=1,
                                                       process_wide=not groups._holds_explicit_mpu()
                                                       and groups.mesh_device is None)
        if training_quantizer is not None and not training_quantizer.convert_after_device_placement:
            training_quantizer.convert(self, model)
        see_memory_usage("DeepSpeed Engine: After args sanity test", force=self.memory_breakdown())

        dist.configure(self._config)

        self.monitor = MonitorMaster(self._config.monitor_config)

        see_memory_usage(
            "DeepSpeed Engine: Before configure distributed model",
            force=self.memory_breakdown(),
        )

        self._deepcompile_active = False
        self._deepcompile_native_initialized = False

        # Configure distributed model
        self._configure_distributed_model(model)
        if training_quantizer is not None and training_quantizer.convert_after_device_placement:
            quantization_sources = training_quantizer.convert(self, self.module)
            _remap_client_optimizer_after_module_replacement(self.client_optimizer, model, quantization_sources)
            if eager_model_parameters:
                _remap_model_parameters_after_module_replacement(model_parameters, model, quantization_sources)
            del quantization_sources

        # These hooks should be disabled later if DeepCompile is not active.
        self.module_forward_pre_hook = self._create_module_forward_pre_hook()
        self.module_forward_post_hook = self._create_module_forward_post_hook()

        # needed for zero_to_fp32 weights reconstruction to remap nameless data to state_dict
        self.param_names = {param: name for name, param in model.named_parameters()}

        self._get_model_parameters()

        see_memory_usage("DeepSpeed Engine: After configure distributed model")

        # Configure wall clock timers
        self.timers = SynchronizedWallClockTimer()
        # Throughput timer
        self.tput_timer = ThroughputTimer(self._config.timers_config,
                                          batch_size=self.train_batch_size(),
                                          steps_per_output=self.steps_per_print(),
                                          monitor_memory=False)

        log_dist(f"DeepSpeed Flops Profiler Enabled: {self.flops_profiler_enabled()}", ranks=[0])

        if self.flops_profiler_enabled():
            self.flops_profiler = FlopsProfiler(self.module, self, self.flops_profiler_recompute_fwd_factor())

        if training_data:
            self.training_dataloader = self.deepspeed_io(training_data)
        else:
            self.training_dataloader = None

        # Configure optimizer and scheduler
        has_optimizer = False

        if optimizer or self.optimizer_name():
            has_optimizer = True
        # If no parameters given by init default to module parameters
        if model_parameters is None:
            model_parameters = self.module.parameters()

        # Explicit parameters were materialized before any module replacement; the default
        # module generator is materialized here, after replacement.
        if not isinstance(model_parameters, list):
            model_parameters = list(model_parameters)

        # grad scaler only for Z0 (no ZeRO) + fp16 + torch_autocast
        # ZeRO1/2/3 optimizers have their own grad scaler logic
        self.torch_autocast_z0_gradscaler = None
        if self.torch_autocast_enabled():
            init_autocast_params(self, self.torch_autocast_dtype(), self.torch_autocast_lower_precision_safe_modules())
            if (not self.zero_optimization() and self.torch_autocast_dtype() == torch.float16):
                self.torch_autocast_z0_gradscaler = torch.amp.GradScaler(device=get_accelerator().device_name())

        self._configure_zenflow = lambda: configure_zenflow(self)
        self._is_zenflow_update_boundary = lambda: is_zenflow_update_boundary(self)
        self._zenflow_step = lambda lr_kwargs: zenflow_step(self, lr_kwargs)
        self._sync_zenflow_optimizer_lr = lambda: sync_zenflow_optimizer_lr(self)

        self._configure_zenflow()

        if has_optimizer:
            self._configure_optimizer(optimizer, model_parameters)
            self._configure_lr_scheduler()
            self._report_progress(0)
        else:
            self._validate_muon_tp_replicated_groups(None)
            if self.zero_optimization():
                # no optim selected but zero is enabled
                self.optimizer = self._configure_zero_optimizer(optimizer=None)
            elif self.bfloat16_enabled():
                self.optimizer = self._configure_bf16_optimizer(optimizer=None)

        self._optimized_linear_offload_setup()

        self.save_non_zero_checkpoint = False
        self.save_zero_checkpoint = False
        if not isinstance(self.optimizer, DeepSpeedZeRoOffload):
            self._configure_checkpointing()

        if self.random_ltd_enabled():
            random_ltd_config = self.random_ltd_config()
            random_ltd_config[RANDOM_LTD_GLOBAL_BATCH_SIZE] = self.train_batch_size()
            random_ltd_config[RANDOM_LTD_MICRO_BATCH_SIZE] = self.train_micro_batch_size_per_gpu()
            self.random_ltd_scheduler = self._configure_random_ltd_scheduler(random_ltd_config)

        # Engine timers

        self.engine_timers = EngineTimers(enable_micro_timers=self.wall_clock_breakdown(),
                                          enable_global_timers=self.wall_clock_breakdown()
                                          or self.flops_profiler_enabled())

        self.engine_timers_cache = {}

        if self.global_rank == 0:
            self._config.print("DeepSpeedEngine configuration")
            if self.dump_state():
                print_configuration(self, "DeepSpeedEngine")

        # Use torch (un)flatten ops
        self.flatten = _flatten_dense_tensors
        self.unflatten = _unflatten_dense_tensors

        self._is_compiled = False
        self._compile_mode = None
        self._compiled_regions = []
        if is_deepcompile_supported():
            # Predefined compile passes
            self.register_compile_pass(zero_1_and_2_compile.NAME_Z1, zero_1_and_2_compile.add_z1_reduce,
                                       zero_1_and_2_compile.CONTRACT_Z1)
            self.register_compile_pass(zero_1_and_2_compile.NAME_Z2, zero_1_and_2_compile.add_z2_reduce,
                                       zero_1_and_2_compile.CONTRACT_Z2)
            self.register_compile_pass(zero3_compile.NAME, zero3_compile.add_z3_gather_release, zero3_compile.CONTRACT)
            self.register_compile_pass(prefetch.NAME, prefetch.schedule_prefetch, prefetch.CONTRACT)
            self.register_compile_pass(selective_gather.NAME, selective_gather.selective_gather,
                                       selective_gather.CONTRACT)
            self.register_compile_pass(offload_parameters.NAME, offload_parameters.offload_parameter_fwd,
                                       offload_parameters.CONTRACT)
            self.register_compile_pass(offload_adam_states.NAME, offload_adam_states.move_opt_states,
                                       offload_adam_states.CONTRACT)
            self.register_compile_pass(offload_activation.FLOOR_NAME, offload_activation.offload_activation_floor,
                                       offload_activation.CONTRACT)
            self.register_compile_pass(offload_activation.NAME, offload_activation.offload_activation,
                                       offload_activation.CONTRACT)
            self.register_compile_pass(offload_adam_states.NAME_SYNC, offload_adam_states.move_opt_states_sync,
                                       offload_adam_states.CONTRACT_SYNC)
            self.register_compile_pass(offload_adam_states.NAME_FOR_INIT,
                                       offload_adam_states.offload_adam_states_for_init,
                                       offload_adam_states.CONTRACT_FOR_INIT)

        # We now support PyTorch style backward, but it relies on the counter in ZeRO optimizers.
        # However, we need some internal APIs to count the number of only used parameters.
        # So we only enable this feature when those internal APIs are available.
        # Otherwise, we fallback to DeepSpeed style backward only.
        # See `count_used_parameters_in_backward` for more details.
        self._running_engine_backward = False
        self._running_engine_backward_count = 0
        self._running_engine_backward_lock = Lock()
        # True only while step() runs; the unmanaged-mode accumulation boundary.
        self._running_engine_step = False
        self._support_torch_style_backward = False
        if isinstance(self.optimizer, ZeROOptimizer) and check_internal_apis_for_count_used_parameters():
            self._support_torch_style_backward = True
            # These hooks are used for non-scalar backward support, such as `out.backward(out_grad)`,
            # not for `engine.backward(loss)`. In this case, we need to ensure that the preprocessing
            # and postprocessing around the backward call are handled correctly.
            # However, we cannot use `register_full_backward_hook` for post-backward hooks.
            # If none of the module inputs require gradients, `register_full_backward_hook` fires
            # when the gradients of the module outputs are computed. Our gradient
            # accumulation hooks are called later. But we want `_backward_post_hook` to be called
            # only after all gradients have been computed.
            # To handle this, the optimizer maintains a counter to track the number of gradients
            # that have been computed. When all gradients are ready, it calls `_backward_post_hook`.
            # See also: https://pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module.register_full_backward_hook
            self.optimizer.register_grad_acc_post_hook(self._backward_post_hook)

        self._is_compiled_autograd_enabled = False
        self._compile_kwargs = {}

        if self.dist_backend is None:
            self.enable_backward_allreduce = False

        # A rejected engine must not leave its input check or replica layout on a shared model.
        if self._owns_parallel_groups():
            sharded_tp_group = self.mpu.get_tensor_model_parallel_group()
        if sharded_tp_group is not None:
            groups.set_module_handle(model, "_ds_autotp_group", sharded_tp_group)
            groups.set_module_handle(model, "_ds_autotp_dp_group", self.data_parallel_group)
        if self.autotp_size() > 1:
            self._register_tp_dataloader_check()

    def _optimized_linear_offload_setup(self):
        self.optimized_linear_base_weight_sharding = False
        self.optimized_linear_lora_enabled = False
        offload_ratio = None
        for _, module in self.module.named_modules():
            if isinstance(module, LoRAOptimizedLinear):
                self.optimized_linear_lora_enabled = True
                if offload_ratio is not None:
                    assert offload_ratio == module.lora_config.offload_ratio, \
                        "all lora_config offload ratios should be the same across the model"
                offload_ratio = module.lora_config.offload_ratio
                if module.zero_shards > 1:
                    # set attr so checkpoint saving can handle BWS properly
                    self.optimized_linear_base_weight_sharding = True

        if offload_ratio is None:
            # Nothing enabled, do nothing
            return

        total_params = 0
        for _, p in self.module.named_parameters():
            if hasattr(p, 'ds_optim_param'):
                total_params += p.numel()

        offload_limit = total_params * offload_ratio
        logger.info(f'offloading {offload_ratio*100}% of eligible params, specifically {offload_limit} params')
        total_offloaded = 0
        for _, p in self.module.named_parameters():
            if hasattr(p, 'ds_optim_param'):
                if total_offloaded < offload_limit:
                    total_offloaded += p.numel()
                    p.ds_offload = True
                    p.offload()
                else:
                    p.ds_offload = False

    def _configure_expert_parallel(self, model, collect_sources=None):
        """Initialize AutoEP: detect MoE layers, create EP groups, replace with EP-enabled layers."""
        from deepspeed.module_inject.auto_ep_layer import ReplacementSourceMap

        autoep_config = self._config.expert_parallel_config
        if autoep_config is None or not autoep_config.enabled:
            return ReplacementSourceMap()

        from deepspeed.module_inject.auto_ep import AutoEP
        from deepspeed.module_inject.auto_ep_config import validate_autoep_config, validate_autoep_post_detection
        from deepspeed.module_inject.auto_ep_folding import build_folding_spec, validate_folding_global

        ep_size = autoep_config.autoep_size
        tp_size = self.autotp_size()
        sp_size = self._autoep_sequence_parallel_world_size()
        pp_size = 1
        # The process-wide AutoTP groups, passed as another engine's mpu, are the groups AutoEP folds over.
        borrows_process_wide_groups = isinstance(self.mpu, groups.TensorParallelGroups) and self.mpu.process_wide
        if self.mpu is not None and not borrows_process_wide_groups:
            from deepspeed.utils.bwc import bwc_pipeline_parallel_world_size, bwc_tensor_model_parallel_world_size
            bwc_tp_size = bwc_tensor_model_parallel_world_size(self.mpu)
            if bwc_tp_size != 1:
                raise ValueError("AutoEP does not currently support tensor model parallelism from mpu "
                                 f"(bwc_tensor_model_parallel_world_size={bwc_tp_size}). Disable tensor model "
                                 "parallelism for this run; AutoEP+TP support is planned as follow-up work.")
            pp_size = bwc_pipeline_parallel_world_size(self.mpu)

        world_size = dist.get_world_size()
        validate_autoep_config(autoep_config,
                               world_size,
                               pp_size,
                               tp_size,
                               sp_size,
                               zero_stage=self.zero_optimization_stage())
        if autoep_config.deferred_dw_flush_period > 1:
            # The engine flushes staged expert weight gradients in the backward that closes an accumulation
            # window, so it must know that backward while it runs and nothing may read gradients before it.
            if not self.managed_gradient_accumulation():
                raise ValueError("deferred_dw_flush_period needs the engine to know which backward closes a "
                                 "gradient accumulation window. Set managed_gradient_accumulation=true, or leave "
                                 "deferred_dw_flush_period unset.")
            if self.zenflow_config() is not None:
                raise ValueError("deferred_dw_flush_period does not support ZenFlow, which reads gradients between "
                                 "accumulation boundaries. Disable ZenFlow, or leave deferred_dw_flush_period unset.")
            if self.is_deepcompile_enabled():
                raise ValueError("deferred_dw_flush_period stages expert weight gradients in an eager autograd "
                                 "function, which DeepCompile does not trace. Disable DeepCompile, or leave "
                                 "deferred_dw_flush_period unset.")
        folding_spec = build_folding_spec(
            world_size=world_size,
            pp_size=pp_size,
            tp_size=max(tp_size, 1),
            ep_size=ep_size,
            etp_size=autoep_config.expert_tensor_parallel_size,
            mp_mode="tp" if tp_size > 1 else "sp",
        )
        compile_config = getattr(self._config, "compile_config", None)
        validate_folding_global(
            folding_spec,
            zero_stage=self.zero_optimization_stage(),
            sp_size=sp_size,
            deepcompile_enabled=bool(getattr(compile_config, "deepcompile", False)),
            use_data_before_expert_parallel=self._config.use_data_before_expert_parallel_,
            mpu=self.mpu,
            autoep_enabled=autoep_config.enabled,
            tp_preset=getattr(self._config.tensor_parallel_config, "preset_model", None),
            ep_preset=autoep_config.preset_model,
            offload_optimizer_device=_offload_device(self.zero_offload_optimizer()),
            offload_param_device=_offload_device(self.zero_offload_param()),
        )
        self._autoep_folding_spec = folding_spec

        # Create EP/EDP process groups
        mp_size = max(tp_size, sp_size, 1)
        mp_mode = "tp" if tp_size > 1 else "sp"
        groups._create_expert_and_data_parallel(
            expert_parallel_size_=ep_size,
            mp_size=mp_size,
            pp_size=pp_size,
            mp_mode=mp_mode,
            use_data_before_expert_parallel_=self._config.use_data_before_expert_parallel_,
            folding_spec=folding_spec if tp_size > 1 else None,
        )

        # Derive EP rank
        ep_group_name = f"ep_size_{ep_size}"
        ep_group = groups._get_expert_parallel_group(ep_group_name)
        ep_rank = dist.get_rank(group=ep_group)

        # Detect and replace MoE layers
        auto_ep = AutoEP(model, autoep_config)
        specs = auto_ep.ep_parser()

        replacement_sources = ReplacementSourceMap()
        if specs:
            validate_autoep_post_detection(autoep_config, specs)
            convert_to_zero_parameters = self._autoep_zero3_param_converter(model)
            on_moe_layer_replaced = None
            if convert_to_zero_parameters is not None:

                def on_moe_layer_replaced(replacement):
                    self._partition_autoep_zero3_experts(replacement, convert_to_zero_parameters)

            # The map holds the discarded pre-shard expert weights alive until the remap is
            # done, so only build it when there is a caller-supplied optimizer to remap.
            replacement_sources = auto_ep.replace_moe_layers(
                specs,
                ep_size=ep_size,
                ep_rank=ep_rank,
                collect_sources=(_client_optimizer_needs_remap(self.client_optimizer)
                                 if collect_sources is None else collect_sources),
                on_moe_layer_replaced=on_moe_layer_replaced,
            )
            logger.info(f"AutoEP: replaced {len(specs)} MoE layer(s) with ep_size={ep_size}")
            for module in model.modules():
                dw_staging = getattr(module, "dw_staging", None)
                if dw_staging is not None:
                    self._autoep_dw_stagings.append(dw_staging)

            # Re-tag optimizer flags for newly created AutoEP parameters
            from deepspeed import set_optimizer_flags
            set_optimizer_flags(self._config, model)
        return replacement_sources

    def _autoep_zero3_param_converter(self, model):
        if not self.zero_optimization_partition_weights():
            return None
        return next((param.convert_to_zero_parameters
                     for param in model.parameters() if hasattr(param, "convert_to_zero_parameters")), None)

    @staticmethod
    def _partition_autoep_zero3_experts(replacement, convert_to_zero_parameters):
        expert_params = list(replacement.experts.named_parameters())
        for name, param in expert_params:
            group_name = getattr(param, "ds_zero_partition_group_name", None)
            if group_name is None:
                raise AssertionError(f"AutoEP replacement expert parameter '{name}' is missing a ZeRO partition "
                                     "group name.")
            param.ds_zero_partition_process_group = groups._get_expert_data_parallel_group(group_name)
        convert_to_zero_parameters(param_list=[param for _, param in expert_params])
        # ZeRO parameters own method closures that form reference cycles. Collect the discarded
        # source layer now so its full expert weights cannot accumulate before the next replacement.
        gc.collect()

    def _autoep_sequence_parallel_world_size(self):
        if self.mpu is not None and hasattr(self.mpu, 'get_sequence_parallel_world_size'):
            return self.mpu.get_sequence_parallel_world_size()
        return groups._get_sequence_parallel_world_size()

    def _check_tp_groups_match_engine(self, sharded_group, requested_group=None, error=None):
        from deepspeed.utils.bwc import bwc_tensor_model_parallel_group
        engine_tp_group = bwc_tensor_model_parallel_group(self.mpu)
        expected_ranks = _group_global_ranks(engine_tp_group)
        for group, source in ((sharded_group, "the model was already sharded with"), (requested_group,
                                                                                      "passed to tp_model_init")):
            if group is None or error is not None:
                continue
            ranks = _group_global_ranks(group)
            if ranks != expected_ranks:
                error = (f"The tensor parallel group {source} has ranks {ranks}, "
                         f"but this engine's tensor parallel group has ranks {expected_ranks}.")

        # A rank may omit the optional group. Agree once over the engine's layout in every case.
        mismatch = torch.tensor([int(error is not None)], device=self.device)
        dist.all_reduce(mismatch, op=dist.ReduceOp.MAX, group=engine_tp_group)
        dist.all_reduce(mismatch, op=dist.ReduceOp.MAX, group=self.mpu.get_data_parallel_group())
        if mismatch.item():
            raise ValueError(error or "The tensor parallel group does not match this engine on another rank.")

    def _configure_tensor_parallel(self, model, tp_config):
        tp_size = self.autotp_size()
        is_parsed, sharded_tp_group, _, sharded_error = _find_autotp_sharded_state(model)
        if not is_parsed:
            if tp_config.tensor_parallel.tp_size not in (1, tp_size):
                raise ValueError(f"tensor_parallel.tp.tp_size ({tp_config.tensor_parallel.tp_size}) "
                                 f"does not match tensor_parallel.autotp_size ({tp_size}).")
            if tp_config.vocab_parallel_embedding and self.is_deepcompile_enabled() and self.compile_autotp():
                raise ValueError("vocab_parallel_embedding does not support the DeepCompile 'autotp' pass")
        self._configure_tensor_parallel_states(model)
        self._check_tp_groups_match_engine(sharded_tp_group, tp_config.tensor_parallel.tp_group, sharded_error)
        configure_tensor_parallel_runtime(tp_config)
        replacement_sources = self._apply_autotp_partitioning(model, tp_config)
        setattr(model, "ds_autotp_size", self.autotp_size())
        if hasattr(model, "_ds_autotp_tp_world_size"):
            delattr(model, "_ds_autotp_tp_world_size")
        return replacement_sources

    def _configure_tensor_parallel_states(self, model):
        self._set_client_model(model)
        # AutoTP + ZeRO stage 3 is supported for both inference and training. The
        # checkpoint paths (16-bit consolidated export and universal checkpoint
        # conversion) gather across both the ZeRO data-parallel and the tensor-parallel
        # dimensions, so saved/converted weights are complete.

        is_parsed, sharded_tp_group, sharded_dp_group, _ = _find_autotp_sharded_state(model)
        # This engine's own TP/DP groups: another engine's groups passed as mpu, the process-wide ones when they
        # have its layout, else new ones (#9081).
        if isinstance(self.mpu, groups.TensorParallelGroups):
            tp_groups = self.mpu
        elif self.mpu is not None and self.mpu is not groups:
            # An explicit mpu the caller passed, whose tensor parallel group the model was sharded over (if it
            # was sharded at all): shard and reduce over the caller's layout, not an earlier engine's recorded
            # groups. A mismatch with them is rejected further on, together with the model's shards.
            from deepspeed.utils.bwc import bwc_tensor_model_parallel_group
            tp_groups = groups.TensorParallelGroups(self.mpu.get_data_parallel_group(),
                                                    bwc_tensor_model_parallel_group(self.mpu),
                                                    process_wide=False,
                                                    from_explicit_mpu=True)
        elif is_parsed and sharded_tp_group is not None and sharded_dp_group is not None \
                and dist.get_world_size(group=sharded_tp_group) == self.autotp_size() \
                and (not self._can_publish_tp_groups() or not groups._existing_tp_groups_match(self.autotp_size())):
            tp_groups = groups.TensorParallelGroups(sharded_dp_group, sharded_tp_group, process_wide=False)
        else:
            tp_groups = groups._get_or_create_tp_groups(tensor_model_parallel_size=self.autotp_size(),
                                                        process_wide=self._can_publish_tp_groups())
        self.mpu = tp_groups

    def _register_tp_dataloader_check(self):
        # Send a tensor-free copy: a pickled device tensor is restored on the sender's device.
        def check_dataloader_inputs_same_across_ranks(module, args, kwargs):

            def broadcast_and_check(args, bcast_rank, bcast_group):
                if isinstance(args, tuple):
                    args = list(args)
                if len(args) > 0:
                    args = _to_check_payload(args)
                    if self.mpu.get_tensor_model_parallel_rank() == 0:
                        _src_args = [args]
                        dist.broadcast_object_list(object_list=_src_args,
                                                   src=bcast_rank,
                                                   group=bcast_group,
                                                   device=torch.device(get_accelerator().current_device_name()))
                        # Rank 0 does not need to compare with itself
                        is_equal = True
                    else:
                        _src_args = [None]
                        dist.broadcast_object_list(object_list=_src_args,
                                                   src=bcast_rank,
                                                   group=bcast_group,
                                                   device=torch.device(get_accelerator().current_device_name()))

                        is_equal = compare_tensors_in_structures(args, _src_args[0])

                    equal_tensor = torch.tensor(is_equal,
                                                dtype=self.communication_data_type,
                                                device=torch.device(get_accelerator().current_device_name()))
                    dist.all_reduce(equal_tensor, group=bcast_group)
                    assert torch.equal(
                        equal_tensor,
                        torch.tensor(self.mpu.get_tensor_model_parallel_world_size(),
                                     dtype=self.communication_data_type,
                                     device=torch.device(get_accelerator().current_device_name()))
                    ), "Data inconsistency within the TP group. Please check the Dataloader implementation to ensure consistency."

            bcast_rank = self.mpu.get_tensor_model_parallel_src_rank()
            bcast_group = self.mpu.get_tensor_model_parallel_group()

            broadcast_and_check(args, bcast_rank, bcast_group)
            broadcast_and_check(kwargs, bcast_rank, bcast_group)

            logger.info(":The Dataloader has passed the TP group consistency check.")
            self.first_dataloader_check.remove()

        self.first_dataloader_check = self.module.register_forward_pre_hook(check_dataloader_inputs_same_across_ranks,
                                                                            prepend=True,
                                                                            with_kwargs=True)

    def _check_fused_linear_vocab_parallel_loss(self):
        if self.zero_optimization_stage() == ZeroStageEnum.weights:
            # The fused loss runs after the LM head's forward, when ZeRO-3 has already released
            # the head's gathered weight.
            raise ValueError("vocab_parallel_ce_backend='fused_linear' does not support ZeRO stage 3")
        if self.is_deepcompile_enabled() and self.compile_autotp():
            raise ValueError("vocab_parallel_ce_backend='fused_linear' does not support the DeepCompile 'autotp' pass")

    def _apply_autotp_partitioning(self, model, tp_config):
        """Shard the model with AutoTP. Returns the ``ReplacementSourceMap`` of the parameters AutoTP
        replaced instead of resharding in place (weights of a model built under zero.Init)."""
        from deepspeed.module_inject.auto_ep_layer import ReplacementSourceMap

        if getattr(model, "ds_autotp_parsed", False):
            return ReplacementSourceMap()
        if get_accelerator().is_available() and self.local_rank >= 0:
            get_accelerator().set_device(self.local_rank)

        tp_size = self.autotp_size()
        tp_config.tensor_parallel.tp_size = tp_size
        # The layers must shard over the engine's TP group: the engine broadcasts and reduces over its DP group.
        tp_config.tensor_parallel.tp_group = self.mpu.get_tensor_model_parallel_group()

        from deepspeed.module_inject.auto_tp import AutoTP

        # Tensor parallel priority: custom config > HF tp_plan > AutoTP
        partition_config = None
        if hasattr(tp_config, "get_partition_config_object"):
            partition_config = tp_config.get_partition_config_object()

        model_config = getattr(model, "config", None)
        # AutoTP derives its per-model sharding metadata from the model config; the warning
        # below only needs the kv-head count, which that same metadata already carries.
        # from_model_config descends into text_config itself, so multimodal outer configs
        # work here too.
        from deepspeed.module_inject.tp_shard import AutoTPMeta
        from deepspeed.module_inject.fusedqkv_utils import replicates_kv_block, replicated_kv_shard_heads

        meta = AutoTPMeta.from_model_config(model_config)
        # Replicated-K/V layouts are bounded by query heads, not K/V heads.
        replicated_kv = replicates_kv_block(model)
        shard_heads = replicated_kv_shard_heads(meta, replicated_kv)

        # The replicated-K/V rejection lives in AutoTP.set_tensor_parallel_config and also
        # covers inference; keep this warning only for non-replicated layouts.
        if not replicated_kv and shard_heads is not None and tp_size > shard_heads:
            log_dist(
                f"AutoTP: autotp_size ({tp_size}) exceeds the model's key-value head count "
                f"({shard_heads}); ranks beyond the head count hold no attention shard and "
                "attention throughput will not scale past that point.",
                ranks=[0],
                level=logging.WARNING)

        from deepspeed.runtime.tensor_parallel.config import _get_hf_tp_plan
        hf_tp_plan = _get_hf_tp_plan(model)

        def finalize_autotp(autotp=None, attach_uc_metadata=False, require_vocab_parallel_lm_head=False):
            if tp_config.vocab_parallel_embedding:
                sharded = autotp._replace_untied_input_embedding()
                if sharded is not None:
                    log_dist(f"AutoTP: vocab_parallel_embedding shards '{sharded}' along the vocabulary", ranks=[0])
            if autotp is not None:
                self._autotp_frozen_replicated_params = autotp.register_replicated_grad_hooks(model)

            from deepspeed.module_inject.layers import VocabParallelLinear
            vocab_parallel_heads = [module for module in model.modules() if isinstance(module, VocabParallelLinear)]
            if len(vocab_parallel_heads) > 1:
                raise ValueError("Unable to choose a loss for multiple no-gather vocab-parallel LM heads")
            if vocab_parallel_heads:
                from deepspeed.sequence.cross_entropy import configure_vocab_parallel_loss
                if tp_config.vocab_parallel_ce_backend == "fused_linear":
                    self._check_fused_linear_vocab_parallel_loss()
                configure_vocab_parallel_loss(model,
                                              vocab_parallel_heads[0],
                                              backend=tp_config.vocab_parallel_ce_backend)
            elif require_vocab_parallel_lm_head:
                # Every partitioning path must agree; otherwise the request degrades into ordinary
                # AutoTP with a gathered head and no distributed loss, which is easy to miss.
                raise ValueError(
                    "vocab_parallel_lm_head requires a supported nn.Linear named 'lm_head' or 'embed_out'")
            elif tp_config.vocab_parallel_ce_backend != "torch":
                raise ValueError(f"vocab_parallel_ce_backend='{tp_config.vocab_parallel_ce_backend}' requires a "
                                 "no-gather vocabulary-parallel LM head")

            if attach_uc_metadata:
                setattr(model, UNIVERSAL_CHECKPOINT_INFO, collect_autotp_universal_checkpoint_info(model))
            setattr(model, "ds_autotp_parsed", True)

        if partition_config is not None:
            autotp = AutoTP(module=model,
                            all_reduce_linears=(),
                            prefix="",
                            state_dict=None,
                            linear_layer_setting=(torch.nn.Linear, torch.nn.Embedding),
                            orig_layer_impl=None,
                            keep_module_on_host=tp_config.keep_module_on_host,
                            partition_config=partition_config,
                            vocab_parallel_lm_head=tp_config.vocab_parallel_lm_head is True,
                            model_config=model_config,
                            tp_grain_size=tp_config.tensor_parallel.tp_grain_size,
                            training_mode=True)
            autotp.set_tensor_parallel_config(tp_size, tp_config.tensor_parallel.tp_group)
            autotp.update_linear_policies()
            autotp._replace_module(model)
            finalize_autotp(autotp,
                            attach_uc_metadata=True,
                            require_vocab_parallel_lm_head=tp_config.vocab_parallel_lm_head is True)
            return autotp.replacement_sources

        if tp_size <= 1:
            setattr(model, "ds_autotp_parsed", True)
            return ReplacementSourceMap()

        from deepspeed.module_inject import replace_transformer_layer
        if hf_tp_plan:
            from deepspeed.module_inject.tp_plan_converter import TPPlanConverter
            from deepspeed.module_inject.autotp_config import AutoTPConfig

            layer_specs = TPPlanConverter.convert(hf_tp_plan)
            if layer_specs is not None:
                hf_requests_vocab_parallel_embedding = any(style.lower() == "embedding_rowwise"
                                                           for style in hf_tp_plan.values())
                has_tied_vocab_head = False
                if hf_requests_vocab_parallel_embedding:
                    embedding_weight_ids = {
                        id(module.weight)
                        for module in model.modules() if isinstance(module, torch.nn.Embedding)
                    }
                    has_tied_vocab_head = any(
                        isinstance(module, torch.nn.Linear) and module_name.split(".")[-1] in (
                            "lm_head", "embed_out") and id(module.weight) in embedding_weight_ids
                        for module_name, module in model.named_modules())
                auto_vocab_parallel_lm_head = tp_config.vocab_parallel_lm_head is None and has_tied_vocab_head
                use_vocab_parallel_lm_head = tp_config.vocab_parallel_lm_head is True or auto_vocab_parallel_lm_head
                if auto_vocab_parallel_lm_head:
                    if self.is_deepcompile_enabled() and self.compile_autotp():
                        use_vocab_parallel_lm_head = False
                        log_dist(
                            "AutoTP: keeping the tied embedding and output head replicated despite the "
                            "HuggingFace 'embedding_rowwise' plan because the DeepCompile 'autotp' pass "
                            "does not support vocabulary-parallel embeddings.",
                            ranks=[0],
                            level=logging.WARNING)
                gathered_output_patterns = [
                    pattern for pattern, style in hf_tp_plan.items()
                    if style.lower() in ("colwise_rep", "colwise_gather_output")
                ]
                log_dist(
                    f"Using HuggingFace tp_plan with {len(layer_specs)} layer specifications; "
                    f"gathered column output patterns={gathered_output_patterns}",
                    ranks=[0],
                )
                tp_plan_config = AutoTPConfig(tp_size=tp_size, layer_specs=layer_specs)
                autotp = AutoTP(
                    module=model,
                    all_reduce_linears=(),
                    prefix="",
                    state_dict=None,
                    linear_layer_setting=(torch.nn.Linear, torch.nn.Embedding),
                    orig_layer_impl=None,
                    keep_module_on_host=tp_config.keep_module_on_host,
                    partition_config=tp_plan_config,
                    vocab_parallel_lm_head=use_vocab_parallel_lm_head,
                    model_config=model_config,
                    tp_grain_size=tp_config.tensor_parallel.tp_grain_size,
                    training_mode=True,
                )
                autotp.set_tensor_parallel_config(tp_size, tp_config.tensor_parallel.tp_group)
                if use_vocab_parallel_lm_head:
                    from deepspeed.sequence.cross_entropy import validate_vocab_parallel_loss

                    # Only compatibility checks may fall back. Never catch errors after
                    # replacement has mutated the shared weights or installed collectives.
                    try:
                        autotp._resolve_vocab_parallel_lm_head()
                        validate_vocab_parallel_loss(model, backend=tp_config.vocab_parallel_ce_backend)
                    except (ValueError, NotImplementedError) as exc:
                        if not auto_vocab_parallel_lm_head:
                            raise
                        use_vocab_parallel_lm_head = False
                        autotp.vocab_parallel_lm_head = False
                        log_dist(
                            "AutoTP: keeping the tied embedding and output head replicated despite the "
                            f"HuggingFace 'embedding_rowwise' plan: {exc}",
                            ranks=[0],
                            level=logging.WARNING)
                    if auto_vocab_parallel_lm_head and use_vocab_parallel_lm_head:
                        log_dist(
                            "AutoTP: HuggingFace tp_plan requests 'embedding_rowwise' for a tied output head; "
                            "enabling vocabulary-parallel embedding/head sharding and distributed causal-LM loss. "
                            "Set vocab_parallel_lm_head=false to retain full-vocabulary logits.",
                            ranks=[0])
                autotp.update_linear_policies()
                autotp._replace_module(model)
                finalize_autotp(autotp,
                                attach_uc_metadata=True,
                                require_vocab_parallel_lm_head=use_vocab_parallel_lm_head)
                return autotp.replacement_sources
            log_dist(
                f"AutoTP: effective HuggingFace tp_plan could not be converted; falling back to heuristic AutoTP. "
                f"styles={sorted(set(hf_tp_plan.values()))!r}",
                ranks=[0],
            )
        else:
            log_dist("AutoTP: no effective HuggingFace tp_plan was found; falling back to heuristic AutoTP.",
                     ranks=[0])

        vocab_head_autotp = None
        if tp_config.vocab_parallel_lm_head:
            vocab_head_autotp = AutoTP(module=model,
                                       all_reduce_linears=(),
                                       prefix="",
                                       state_dict=None,
                                       linear_layer_setting=(torch.nn.Linear, torch.nn.Embedding),
                                       orig_layer_impl=None,
                                       keep_module_on_host=tp_config.keep_module_on_host,
                                       vocab_parallel_lm_head=True,
                                       model_config=model_config,
                                       tp_grain_size=tp_config.tensor_parallel.tp_grain_size,
                                       training_mode=True)
            vocab_head_autotp.set_tensor_parallel_config(tp_size, tp_config.tensor_parallel.tp_group)
            vocab_head_autotp._resolve_vocab_parallel_lm_head()

        replacement_sources = ReplacementSourceMap()
        parser_dict = AutoTP.tp_parser(model)
        for client_module, injection_policy in parser_dict:
            tp_config.injection_policy_tuple = injection_policy
            replace_transformer_layer(client_module,
                                      model,
                                      None,
                                      tp_config,
                                      model_config,
                                      training_mode=True,
                                      replacement_sources=replacement_sources)

        if vocab_head_autotp is not None:
            vocab_head_autotp._replace_vocab_parallel_lm_head()
            replacement_sources.update(vocab_head_autotp.replacement_sources)
        # vocab_parallel_embedding needs this model's tensor-parallel metadata and the ZeRO-3 gather of an AutoTP.
        embedding_autotp = None
        if tp_config.vocab_parallel_embedding:
            embedding_autotp = AutoTP(module=model,
                                      all_reduce_linears=(),
                                      prefix="",
                                      state_dict=None,
                                      linear_layer_setting=(torch.nn.Linear, torch.nn.Embedding),
                                      orig_layer_impl=None,
                                      keep_module_on_host=tp_config.keep_module_on_host,
                                      model_config=model_config,
                                      tp_grain_size=tp_config.tensor_parallel.tp_grain_size,
                                      training_mode=True)
            embedding_autotp.set_tensor_parallel_config(tp_size, tp_config.tensor_parallel.tp_group)
        finalize_autotp(embedding_autotp,
                        attach_uc_metadata=True,
                        require_vocab_parallel_lm_head=tp_config.vocab_parallel_lm_head is True)
        if embedding_autotp is not None:
            replacement_sources.update(embedding_autotp.replacement_sources)
        return replacement_sources

    def __del__(self):
        # An explicitly destroyed engine can be garbage-collected after a new engine has wrapped the same model;
        # tearing it down again here would clear state that now belongs to the new engine.
        if getattr(self, "_destroyed", False):
            return
        try:
            self.destroy()
        except Exception as exc:
            # Avoid destructor-time exceptions for partially initialized engines.
            logger.debug("DeepSpeedEngine.__del__ cleanup skipped: %s", exc, exc_info=True)

    def destroy(self):
        self._destroyed = True
        try:
            # DeepEP buffers ask the library not to reclaim them, so they outlive
            # the engine unless something releases them here. Only this engine's
            # own buffers: another engine in the same process still needs its own.
            module = getattr(self, "module", None)
            if module is not None:
                from deepspeed.module_inject.auto_ep_comm import destroy_exchanges
                destroy_exchanges(module)

            self._release_deepcompile_compiled_backward_state()
            self._release_deepcompile_dynamo_config()
            optimizer = getattr(self, "optimizer", None)
            if optimizer is not None and hasattr(optimizer, 'destroy'):
                optimizer.destroy()
            if self.is_deepcompile_active() or getattr(self, "_deepcompile_native_initialized", False):
                self._deactivate_deepcompile()
            # Callers often keep the model after destroy() (e.g. HF Trainer), and these hooks close
            # over the engine, so leaving them registered would keep the engine and optimizer alive.
            # This runs after _deactivate_deepcompile() because that re-registers the forward hooks.
            for hook_attr in ("module_forward_pre_hook", "module_forward_post_hook", "first_dataloader_check"):
                hook = getattr(self, hook_attr, None)
                if hook is not None:
                    hook.remove()
                    setattr(self, hook_attr, None)
            debug_clear_module_and_param_names()

            checkpoint_engine = getattr(self, "checkpoint_engine", None)
            if checkpoint_engine is not None and checkpoint_engine.is_decoupled():
                checkpoint_engine.cleanup()
        finally:
            python_gc_generation = getattr(self, "_python_gc_generation", None)
            if python_gc_generation is not None:
                from deepspeed.runtime.python_gc import python_gc_manager
                python_gc_manager.release(python_gc_generation)
                self._python_gc_generation = None

    def collect_python_gc(self):
        """Run Python cyclic GC at an application-selected safe boundary."""
        from deepspeed.runtime.python_gc import python_gc_manager
        return python_gc_manager.collect()

    def _configure_python_gc(self):
        if self._config.disable_python_gc:
            from deepspeed.runtime.python_gc import python_gc_manager
            self._python_gc_generation = python_gc_manager.acquire()

    def _get_model_parameters(self):
        if self.autotuning_profile_model_info():
            self.autotuning_model_info = {}
            num_params = 0
            trainable_num_params = 0

            for p in self.module.parameters():
                # since user code might call deepspeed.zero.Init() before deepspeed.initialize(), need to check the attribute to check if the parameter is partitioned in zero 3 already or not
                n = 0
                if hasattr(p, "ds_tensor"):  # if the parameter is partitioned in zero 3
                    n += p.ds_numel
                else:  # if the parameter is not partitioned in zero 3 yet
                    n += p.numel()
                num_params += n
                if p.requires_grad:
                    trainable_num_params += n
            if self.global_rank == 0:
                self.autotuning_model_info["num_params"] = num_params * self.mp_world_size
                self.autotuning_model_info["trainable_num_params"] = trainable_num_params * self.mp_world_size

            logger.info(f"model parameter = {num_params}")

    def get_batch_info(self):
        """Get all training batch related settings.
        Returns:
            train_batch_size (int): The effective training batch size. This is the amount of data
                samples that leads to one step of model update.
            train_micro_batch_size_per_gpu (int): Batch size to be processed by one GPU in one
                step (without gradient accumulation).
            gradient_accumulation_steps (int): Number of training steps to accumulate gradients
                before averaging and applying them.
        """
        return (
            self.train_batch_size,
            self.train_micro_batch_size_per_gpu,
            self.gradient_accumulation_steps,
        )

    def set_train_batch_size(self, train_batch_size):
        """Adjust the global batch size by increasing or decreasing the number of
        micro-batches (i.e., gradient accumulation steps). The size of each micro-batch
        (i.e., ``train_micro_batch_size_per_gpu``) is not changed.
        Args:
            train_batch_size (int): The new global batch size for training.
        Raises:
            ValueError: if ``train_batch_size`` is not divisible by the
                configured micro-batch size and data parallelism.
        """
        if train_batch_size % (self.train_micro_batch_size_per_gpu() * self.dp_world_size) != 0:
            raise ValueError('Train batch size must be divisible by micro-batch data parallelism')
        new_gas = train_batch_size // (self.train_micro_batch_size_per_gpu() * self.dp_world_size)
        # overwrite config
        self._config.train_batch_size = train_batch_size
        self._config.gradient_accumulation_steps = new_gas

    def set_train_micro_batch_size(self, micro_batch_size):
        """Adjust the micro batch size(i.e., the micro batch size in every data parallel group),
        while keep the gradient accumulation steps the same.
        Args:
            micro_batch_size (int): The new micro batch size for training.
        """
        # overwrite config
        new_global_batch_size = micro_batch_size * self._config.gradient_accumulation_steps * self.dp_world_size
        self._config.train_batch_size = new_global_batch_size
        self._config.train_micro_batch_size_per_gpu = micro_batch_size

    def set_data_post_process_func(self, post_process_func):
        if self.training_dataloader is not None:
            self.training_dataloader.post_process_func = post_process_func

    def set_custom_curriculum_learning_schedule(self, schedule_func_dict):
        if self.training_dataloader is not None and self.curriculum_learning_enabled():
            self.training_dataloader.data_sampler.set_custom_curriculum_learning_schedule(schedule_func_dict)

    def get_global_grad_norm(self) -> Optional[Union[float, torch.Tensor]]:
        """Return the 2-norm of all gradients. If there is model parallelism,
        the norm will be global.
        The computed norm will be cached and reused until the next step() pass.
        Returns ``None`` before the first step, when ZeRO Stage 1/2 gradient-norm computation is disabled,
        or for fp32 training without ZeRO when gradient clipping is disabled, since no norm is computed there.
        .. note::
            In the presence of model parallelism, this is a collective call
            and acts as a barrier among ``mpu.get_model_parallel_group()``.
        Returns:
            Optional[Union[float, torch.Tensor]]: norm, or ``None`` when unavailable
        """
        return self._global_grad_norm

    def __getattr__(self, name):
        """
        Pass through attributes defined in the model if they are not overridden by ds-engine.
        """
        try:
            return super().__getattr__(name)
        except AttributeError:
            _module = self.__dict__.get("module")
            if _module is None:
                try:
                    _module = super().__getattr__("module")
                except AttributeError:
                    _module = None
            if _module is not None:
                try:
                    return getattr(_module, name)
                except AttributeError:
                    pass
            raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def checkpoint_serialization_enabled(self):
        return self._config.checkpoint_config[CHECKPOINT_SERIALIZATION]

    def checkpoint_writer_enabled(self):
        return self._config.checkpoint_config[CHECKPOINT_WRITER] is not None

    def checkpoint_tag_validation_enabled(self):
        return self._config.checkpoint_config[CHECKPOINT_TAG_VALIDATION] != ValidationMode.IGNORE

    def checkpoint_tag_validation_fail(self):
        return self._config.checkpoint_config[CHECKPOINT_TAG_VALIDATION] == ValidationMode.FAIL

    def data_efficiency_enabled(self):
        return self._config.data_efficiency_enabled

    def data_efficiency_config(self):
        return self._config.data_efficiency_config

    def data_sampling_enabled(self):
        return self._config.data_efficiency_config[DATA_SAMPLING][DATA_SAMPLING_ENABLED]

    def data_sampling_config(self):
        return self._config.data_efficiency_config[DATA_SAMPLING]

    def curriculum_learning_enabled(self):
        return self._config.data_efficiency_config[DATA_SAMPLING][CURRICULUM_LEARNING][CURRICULUM_LEARNING_ENABLED]

    def curriculum_learning_config(self):
        return self._config.data_efficiency_config[DATA_SAMPLING][CURRICULUM_LEARNING]

    def random_ltd_enabled(self):
        return self._config.data_efficiency_config[DATA_ROUTING][RANDOM_LTD][RANDOM_LTD_ENABLED]

    def random_ltd_config(self):
        return self._config.data_efficiency_config[DATA_ROUTING][RANDOM_LTD]

    def random_ltd_initialize(self):
        assert self.random_ltd_enabled()
        random_ltd_config = self.random_ltd_config()
        random_ltd_queue = deque([x for x in sorted(random_ltd_config[RANDOM_LTD_LAYER_ID])])
        count = 0
        for name, layer in self.module.named_modules():
            if isinstance(layer, RandomLayerTokenDrop):
                if len(random_ltd_queue) != 0 and str(random_ltd_queue[0]) in name:  ###[1,2,3]
                    layer.init_config(random_ltd_config, self.random_ltd_scheduler, count)
                    random_ltd_queue.popleft()
                    count += 1

        if random_ltd_config[RANDOM_LTD_LAYER_NUM] != count:
            raise ValueError(f'random_ltd_layer_num {random_ltd_config[RANDOM_LTD_LAYER_NUM]} must be \
                equivalent to the len of random_ltd_layer_id {count}')

        if random_ltd_config[RANDOM_LTD_LAYER_TOKEN_LR_SCHEDULE][RANDOM_LTD_LAYER_TOKEN_LR_ENABLED]:
            assert self.client_lr_scheduler is None
            raise ValueError('not yet support')

    def _will_hold_other_groups(self, mesh_device, requested_tp_size, model):
        """Whether this engine will run on TP/DP groups other than the process-wide ones (#9081)."""
        # TensorParallelGroups only describe TP and DP. Counting SP in the batch size would silently
        # undercount samples, whether this engine creates the groups or borrows them.
        if requested_tp_size > 1 or isinstance(self.mpu, groups.TensorParallelGroups):
            if self._config._param_dict.get("sequence_parallel_size", 1) > 1:
                raise RuntimeError("sequence_parallel_size > 1 requires sequence parallel groups, "
                                   "which AutoTP and shared TensorParallelGroups do not provide.")
        if isinstance(self.mpu, groups.TensorParallelGroups):
            # Another engine's groups, passed as mpu to share them.
            if mesh_device is not None:
                raise ValueError("An engine with a data/sequence parallel mesh cannot use another engine's groups "
                                 "as its mpu.")
            borrowed_tp_size = self.mpu.get_tensor_model_parallel_world_size()
            if borrowed_tp_size != max(requested_tp_size, 1):
                raise ValueError(f"The mpu passed to this engine holds another engine's groups with tensor parallel "
                                 f"size {borrowed_tp_size}, but this engine has tensor parallel size "
                                 f"{max(requested_tp_size, 1)}.")
            return not self.mpu.process_wide or groups._holds_explicit_mpu() or groups.mesh_device is not None
        if requested_tp_size > 1 and self.mpu is not None and self.mpu is not groups \
                and not isinstance(model, PipelineModule):
            # An explicit mpu this engine was given, not the process-wide groups. A pipeline
            # engine's mpu is its own topology, which it publishes to groups.mpu as before, so
            # the per-engine groups of #9081 do not apply to it.
            from deepspeed.utils.bwc import bwc_pipeline_parallel_world_size, bwc_tensor_model_parallel_group, \
                bwc_tensor_model_parallel_world_size
            if bwc_pipeline_parallel_world_size(self.mpu) > 1:
                raise ValueError("An AutoTP engine cannot use an mpu with pipeline parallelism.")
            if getattr(self.mpu, "get_sequence_parallel_world_size", lambda: 1)() > 1:
                raise RuntimeError("An AutoTP engine cannot use a sequence parallel mpu yet "
                                   "(see https://github.com/deepspeedai/DeepSpeed/issues/9081).")
            mpu_tp_size = bwc_tensor_model_parallel_world_size(self.mpu)
            if mpu_tp_size != requested_tp_size:
                raise ValueError(f"The mpu passed to this engine has tensor parallel size {mpu_tp_size}, "
                                 f"but this engine has tensor parallel size {requested_tp_size}.")
            tp_ranks = _group_global_ranks(bwc_tensor_model_parallel_group(self.mpu)) or []
            if len(tp_ranks) != requested_tp_size:
                raise ValueError(f"The mpu passed to this engine has tensor parallel group ranks {tp_ranks}, "
                                 f"which does not have size {requested_tp_size} on rank {dist.get_rank()}.")
            if not _group_global_ranks(self.mpu.get_data_parallel_group()):
                raise ValueError(f"Rank {dist.get_rank()} does not belong to the data parallel group of the mpu "
                                 f"passed to this engine.")
            return True
        if requested_tp_size > 1:
            return not self._can_publish_tp_groups() or not groups._existing_tp_groups_match(requested_tp_size)
        if self.mpu is not None or self._sequence_parallel_from_groups_mpu():
            return False
        if groups.mesh_device is not None:
            return mesh_device is None
        if groups.mpu is None:
            return False
        # Without an mpu of its own, this engine gets TP1 groups instead of inheriting groups.mpu.
        if groups.mpu is groups:
            return not groups._existing_tp_groups_match(1)
        # A data/sequence parallel mesh engine still reads its layout through the module getters.
        return mesh_device is None

    def _sequence_parallel_from_groups_mpu(self):
        """Whether this engine's config asks for sequence parallelism without a mesh, which only groups.mpu, such as
        an earlier engine's Ulysses mpu, provides. Such an engine keeps inheriting groups.mpu."""
        requested_size = self._config._param_dict.get("sequence_parallel_size", 1)
        if requested_size <= 1:
            return False
        if groups._get_model_parallel_world_size() != 1:
            return False
        get_sp_world_size = getattr(groups.mpu, "get_sequence_parallel_world_size", None)
        return get_sp_world_size is not None and get_sp_world_size() == requested_size

    def _check_supported_with_own_groups(self, model, mesh_device, tensor_model_parallel_size):
        """Raise for what still reads the process-wide groups, before this engine changes any state (#9081)."""
        if mesh_device is not None:
            # A data/sequence parallel mesh does not replace groups.mpu, and the model parallel size and rank
            # are still read from it.
            groups._check_existing_tp_groups(tensor_model_parallel_size)
        unsupported = "An engine whose tensor or data parallel layout differs from an earlier engine's cannot use " \
                      "{} yet (see https://github.com/deepspeedai/DeepSpeed/issues/9081)."
        autoep_config = self._config.expert_parallel_config
        if autoep_config is not None and autoep_config.enabled:
            raise ValueError(unsupported.format("AutoEP"))
        if self.zero_hpz_partition_size() > 1:
            raise ValueError(unsupported.format("hpZ"))
        if self.zero_quantized_gradients():
            raise ValueError(unsupported.format("quantized gradients"))
        # Expert groups are still built from the process-wide groups.
        from deepspeed.module_inject.auto_ep_layer import AutoEPMoELayer
        if any(isinstance(module, (MoE, AutoEPMoELayer)) for module in model.modules()):
            raise ValueError(unsupported.format("MoE layers"))

    def _can_publish_tp_groups(self):
        """Whether this engine's TP groups may become the process-wide ones (#9081). groups.mpu may hold an mpu
        passed to an earlier engine, and an earlier MoE engine without TP groups reads groups.mpu in its forward."""
        if groups._holds_explicit_mpu():
            return False
        return not (self._expert_groups_before_init and groups._TENSOR_MODEL_PARALLEL_GROUP is None)

    def _owns_parallel_groups(self):
        """Whether this engine reads its TP/DP groups from its own TensorParallelGroups (#9081)."""
        return isinstance(self.mpu, groups.TensorParallelGroups)

    def get_parallel_layout(self) -> EngineParallelLayout:
        """Return a read-only snapshot of this rank's dense DP and TP groups.

        Each dimension exposes its local ``rank``, ``world_size`` and a tuple of global
        ``ranks`` in group order. The snapshot holds no process groups. This local
        query requires a live engine and membership in both groups.

        Raises:
            NotImplementedError: For sequence, pipeline or expert parallelism.
            RuntimeError: If the engine's group membership is inconsistent.
        """
        from deepspeed.utils.bwc import (bwc_pipeline_parallel_world_size, bwc_tensor_model_parallel_group,
                                         bwc_tensor_model_parallel_world_size)

        # Ulysses can expose its sequence group through the model-parallel getters.
        if self.sequence_parallel_size > 1 or hasattr(self.mpu, 'initialize_sequence_parallel'):
            raise NotImplementedError("Sequence parallel layouts are not supported")
        if self.has_moe_layers or bwc_pipeline_parallel_world_size(self.mpu) > 1:
            raise NotImplementedError("Expert and pipeline parallel layouts are not supported")

        rank = dist.get_rank()
        dp = _parallel_dimension(self.data_parallel_group, self.dp_world_size, rank)
        tp = _parallel_dimension(bwc_tensor_model_parallel_group(self.mpu),
                                 bwc_tensor_model_parallel_world_size(self.mpu), rank)
        return EngineParallelLayout(dp, tp)

    def get_data_parallel_rank(self):
        if self.mpu is not None and self.mpu is not groups and not hasattr(self.mpu, 'initialize_sequence_parallel') \
                and hasattr(self.mpu, 'get_data_parallel_rank'):
            return self.mpu.get_data_parallel_rank()
        if self.data_parallel_group is not None:
            return dist.get_rank(group=self.data_parallel_group)
        if getattr(self, 'seq_data_parallel_group', None) is not None:
            return dist.get_rank(group=self.seq_data_parallel_group)
        return groups.get_data_parallel_rank()

    def get_tensor_parallel_rank(self):
        if self.mpu is not None and self.mpu is not groups:
            if hasattr(self.mpu, 'initialize_sequence_parallel'):
                return 0
            from deepspeed.utils.bwc import bwc_tensor_model_parallel_rank
            return bwc_tensor_model_parallel_rank(self.mpu)
        if self.mpu is None:
            return 0
        return groups.get_tensor_model_parallel_rank()

    def get_model_parallel_rank(self):
        if self.mpu is not None and self.mpu is not groups:
            if hasattr(self.mpu, 'initialize_sequence_parallel'):
                return 0
            if hasattr(self.mpu, 'get_model_parallel_rank'):
                return self.mpu.get_model_parallel_rank()
        if self.mpu is None:
            return 0
        return groups.get_model_parallel_rank()

    def get_sequence_parallel_group(self):
        return self.seq_parallel_group

    def wall_clock_breakdown(self):
        return self._config.wall_clock_breakdown

    def flops_profiler_enabled(self):
        return self._config.flops_profiler_config.enabled or self.autotuning_enabled()

    def flops_profiler_recompute_fwd_factor(self):
        return self._config.flops_profiler_config.recompute_fwd_factor

    def flops_profiler_profile_step(self):
        step = self._config.flops_profiler_config.profile_step
        if self._config.autotuning_config.enabled:
            step = self.autotuning_start_profile_step()
        return step

    def flops_profiler_module_depth(self):
        return self._config.flops_profiler_config.module_depth

    def flops_profiler_top_modules(self):
        return self._config.flops_profiler_config.top_modules

    def flops_profiler_detailed(self):
        if self._config.autotuning_config.enabled:
            return False
        return self._config.flops_profiler_config.detailed

    def flops_profiler_output_file(self):
        return self._config.flops_profiler_config.output_file

    def memory_breakdown(self):
        return self._config.memory_breakdown

    def autotuning_enabled(self):
        return self._config.autotuning_config.enabled

    def autotuning_start_profile_step(self):
        return self._config.autotuning_config.start_profile_step

    def autotuning_end_profile_step(self):
        return self._config.autotuning_config.end_profile_step

    def autotuning_metric_path(self):
        path = self._config.autotuning_config.metric_path
        if not path:
            path = os.path.join(os.getcwd(), "autotuning_metric.json")
        return path

    def autotuning_model_info_path(self):
        path = self._config.autotuning_config.model_info_path
        if not path:
            path = os.path.join(os.getcwd(), "autotuning_model_info.json")
        return path

    def autotuning_metric(self):
        return self._config.autotuning_config.metric

    def autotuning_profile_model_info(self):
        return self.autotuning_enabled(
        ) and self._config.autotuning_config.model_info and self._config.autotuning_config.model_info.get(
            "profile", False)

    def train_batch_size(self):
        return self._config.train_batch_size

    def train_micro_batch_size_per_gpu(self):
        return self._config.train_micro_batch_size_per_gpu

    def optimizer_name(self):
        return (self.client_optimizer.__class__.__name__ if self.client_optimizer else self._config.optimizer_name)

    def optimizer_params(self):
        return self._config.optimizer_params

    def optimizer_legacy_fusion(self):
        return self._config.optimizer_legacy_fusion

    def scheduler_name(self):
        return self._config.scheduler_name

    def scheduler_params(self):
        return self._config.scheduler_params

    def zero_optimization(self):
        return self._config.zero_enabled

    def zero_allow_untested_optimizer(self):
        return self._config.zero_allow_untested_optimizer

    def zero_force_ds_cpu_optimizer(self):
        return self._config.zero_force_ds_cpu_optimizer

    def zero_reduce_scatter(self):
        return self._config.zero_config.reduce_scatter

    def zero_overlap_comm(self):
        return self._config.zero_config.overlap_comm

    def zero_offload_optimizer(self):
        return self._config.zero_config.offload_optimizer

    def zero_offload_param(self):
        return self._config.zero_config.offload_param

    def zero_use_cpu_optimizer(self):
        if self._config.zero_config.offload_optimizer is not None:
            return self._config.zero_config.offload_optimizer.device in [OffloadDeviceEnum.cpu, OffloadDeviceEnum.nvme]
        return False

    def zero_cpu_offload(self):
        if self._config.zero_config.offload_optimizer is not None:
            return self._config.zero_config.offload_optimizer.device == OffloadDeviceEnum.cpu
        return False

    def zero_partial_offload(self):
        return getattr(self._config.zero_config.offload_optimizer, "ratio", 1.0)

    def super_offload(self):
        return getattr(self._config.zero_config.offload_optimizer, "super_offload", False)

    def cpuadam_cores_perc(self):
        return getattr(self._config.zero_config.offload_optimizer, "cpuadam_cores_perc", 0.9)

    def zero_sub_group_size(self):
        return self._config.zero_config.sub_group_size

    def zero_optimization_stage(self):
        return self._config.zero_optimization_stage

    def compile_zero_optimization_stage(self):
        """Determines if zero-pass is set in deepcompile's passes attributes."""
        return "z1" in self._config.compile_config.passes or "z3" in self._config.compile_config.passes

    def compile_autosp(self):
        """Determines if AutoSP is set in deepcompile's passes attributes."""
        return "autosp" in (getattr(self._config.compile_config, "passes", None) or [])

    def compile_autotp(self):
        """Determines if AutoTP is set in deepcompile's passes attributes."""
        return "autotp" in (getattr(self._config.compile_config, "passes", None) or [])

    def uses_parallelization_pass_only(self):
        """Determines if the compiled graph comes from a parallelization pass rather than ZeRO."""
        return self.compile_autosp() or self.compile_autotp()

    def zero_reduce_bucket_size(self):
        return self._config.zero_config.reduce_bucket_size

    def zero_multi_rank_bucket_allreduce(self):
        return self._config.zero_config.use_multi_rank_bucket_allreduce

    def zero_allgather_bucket_size(self):
        return self._config.zero_config.allgather_bucket_size

    def zero_compute_grad_norm(self):
        return self._config.zero_config.compute_grad_norm

    def zero_retain_gpu_grad_partition_until_step(self):
        return self._config.zero_config.retain_gpu_grad_partition_until_step

    def zero_optimization_partition_gradients(self):
        return self.zero_optimization_stage() >= ZeroStageEnum.gradients

    def zero_optimization_partition_weights(self):
        return self.zero_optimization_stage() >= ZeroStageEnum.weights

    def is_first_weights_partition_group(self):
        return self.zero_optimization_partition_weights()

    def zero_contiguous_gradients(self):
        return self._config.zero_config.contiguous_gradients

    def zero_load_from_fp32_weights(self):
        return self._config.zero_config.load_from_fp32_weights

    def zero_elastic_checkpoint(self):
        return self._config.zero_config.elastic_checkpoint

    def zero_nvme_offload_optimizer(self):
        return getattr(self.optimizer, "swap_optimizer", False)

    def zero_max_live_parameters(self):
        return self._config.zero_config.max_live_parameters

    def zero_max_reuse_distance(self):
        return self._config.zero_config.max_reuse_distance

    def zero_prefetch_bucket_size(self):
        return self._config.zero_config.prefetch_bucket_size

    def zero_module_granularity_threshold(self):
        return self._config.zero_config.module_granularity_threshold

    def zero_param_persistence_threshold(self):
        return self._config.zero_config.param_persistence_threshold

    def zero_model_persistence_threshold(self):
        return self._config.zero_config.model_persistence_threshold

    def zero_gather_16bit_weights_on_model_save(self):
        return self._config.zero_config.gather_16bit_weights_on_model_save

    def zero_legacy_stage1(self):
        return self._config.zero_config.legacy_stage1

    def zero_ignore_unused_parameters(self):
        return self._config.zero_config.ignore_unused_parameters

    def zero_save_muon_momentum_buffer_in_memory(self):
        return self._config.zero_config.save_muon_momentum_buffer_in_memory

    def tensor_parallel_config(self):
        return self._config.tensor_parallel_config

    def autotp_size(self):
        return self._config.tensor_parallel_config.autotp_size

    def fp16_enabled(self):
        return self._config.float16_config.enabled

    def bfloat16_enabled(self):
        return self._config.bfloat16_config.enabled

    def quantized_format_enabled(self, format_name):
        """Whether an enabled training quantizer uses this format family."""
        return self._config.quantization_config.is_format_enabled(format_name)

    def fp16_master_weights_and_gradients(self):
        return self._config.float16_config.fp16_master_weights_and_grads

    def bf16_master_weights_and_gradients(self):
        return self._config.bfloat16_config.bf16_master_weights_and_grads

    def bf16_optimizer_states(self):
        return self._config.bfloat16_config.bf16_optimizer_states

    def torch_autocast_enabled(self) -> bool:
        return self._config.torch_autocast_enabled

    def torch_autocast_dtype(self) -> torch.dtype:
        return self._config.torch_autocast_dtype

    def torch_autocast_lower_precision_safe_modules(self) -> List[str]:
        module_names = self._config.torch_autocast_lower_precision_safe_modules
        return get_default_autocast_lower_precision_modules() if module_names is None else module_names

    def fp16_auto_cast(self):
        return self._config.float16_config.auto_cast

    def loss_scale(self):
        return self._config.float16_config.loss_scale

    def gradient_accumulation_steps(self):
        return self._config.gradient_accumulation_steps

    def managed_gradient_accumulation(self):
        return self._config.managed_gradient_accumulation

    def use_node_local_storage(self):
        return self._config.use_node_local_storage

    def load_universal_checkpoint(self):
        return self._config.load_universal_checkpoint

    def log_level(self):
        return self._config.log_level

    @property
    def communication_data_type(self):
        res = self._config.communication_data_type
        if res is not None:
            return res

        if self.fp16_enabled():
            return torch.float16

        if self.bfloat16_enabled():
            return torch.bfloat16

        return torch.float32

    @communication_data_type.setter
    def communication_data_type(self, value):
        self._config.communication_data_type = value

    def postscale_gradients(self):
        return not self._config.prescale_gradients

    def gradient_predivide_factor(self):
        return self._config.gradient_predivide_factor

    def steps_per_print(self):
        return self._config.steps_per_print

    def zero_allgather_partitions(self):
        return self._config.zero_config.allgather_partitions

    def zero_round_robin_gradients(self):
        return self._config.zero_config.round_robin_gradients

    def zero_parameter_alignment(self):
        return self._config.zero_config.parameter_alignment

    def zero_hpz_partition_size(self):
        return self._config.zero_config.zero_hpz_partition_size

    def zero_quantized_weights(self):
        return self._config.zero_config.zero_quantized_weights

    def zero_quantized_nontrainable_weights(self):
        return self._config.zero_config.zero_quantized_nontrainable_weights

    def zero_quantized_gradients(self):
        return self._config.zero_config.zero_quantized_gradients

    def zero_log_trace_cache_warnings(self):
        return self._config.zero_config.log_trace_cache_warnings

    def zero_allgather_sequential(self):
        return self._config.zero_config.allgather_sequential

    def is_sanity_checks_enabled(self):
        return self._config.zero_config.enable_sanity_checks

    def dump_state(self):
        return self._config.dump_state

    def gradient_clipping(self):
        return self._config.gradient_clipping

    def dynamic_loss_scale(self):
        return self._config.float16_config.loss_scale == 0

    def initial_dynamic_scale(self):
        return self._config.float16_config.initial_dynamic_scale()

    def dynamic_loss_scale_args(self):
        return self._config.float16_config.dynamic_loss_scale_args()

    def swap_tensor_config(self):
        return self._config.swap_tensor_config

    def aio_config(self):
        return self._config.aio_config

    def zenflow_config(self):
        return self._config.zero_config.zenflow

    def get_data_types(self):
        model_dtype = torch.float32
        if self.fp16_enabled():
            model_dtype = torch.float16
        elif self.bfloat16_enabled():
            model_dtype = torch.bfloat16

        if self._config.grad_accum_dtype is None:
            grad_accum_dtype = model_dtype
        else:
            grad_accum_dtype = DtypeEnum(self._config.grad_accum_dtype).value
        return (model_dtype, grad_accum_dtype)

    def _assert_valid_mixed_precision_config(self):
        """param_dtype, if set, must match the enabled fp16/bf16 mode.

        The optimizer/master-weight/reduction paths derive the model dtype from
        the fp16/bf16 flags, so a divergent param_dtype is unsafe.
        """
        if self._config.param_dtype is None:
            return
        if self.fp16_enabled():
            model_dtype = torch.half
        elif self.bfloat16_enabled():
            model_dtype = torch.bfloat16
        else:
            model_dtype = torch.float32
        requested = DtypeEnum(self._config.param_dtype).value
        assert requested == model_dtype, (f"data_types.param_dtype='{self._config.param_dtype}' conflicts with the "
                                          f"enabled precision mode (model dtype {model_dtype}). Set the matching "
                                          f"fp16/bf16 'enabled' flag or omit data_types.param_dtype.")

    def _mixed_precision_dtypes(self):
        """Resolve (param_dtype, buffer_dtype) for the module cast.

        param_dtype follows the enabled fp16/bf16 mode (None if neither).
        buffer_dtype: config override, else None (buffers keep loaded dtype).
        Mismatched param_dtype is rejected in _assert_valid_mixed_precision_config.
        """
        if self.fp16_enabled():
            param_dtype = torch.half
        elif self.bfloat16_enabled():
            param_dtype = torch.bfloat16
        else:
            param_dtype = None

        buffer_dtype = None
        if self._config.buffer_dtype is not None:
            buffer_dtype = DtypeEnum(self._config.buffer_dtype).value

        return param_dtype, buffer_dtype

    def _cast_module_mixed_precision(self,
                                     param_dtype,
                                     buffer_dtype,
                                     is_zero_init_model,
                                     keep_pattern=None,
                                     keep_params=False):
        """Cast params to param_dtype; cast buffers only when buffer_dtype is set.

        Buffers whose names match keep_pattern stay in fp32, and so do matching parameters when
        keep_params is True (data_types.keep_in_fp32_modules, deepspeed/runtime/keep_in_fp32.py).
        """
        keep_params = keep_pattern is not None and keep_params
        kept = set()
        if keep_pattern is not None:
            kept = {
                id(t)
                for _, t, is_buffer in tensors_to_keep_in_fp32(self.module, keep_pattern) if is_buffer or keep_params
            }

        # ZeRO-Init params are already at the configured dtype and partitioned, so
        # the per-parameter cast applies only in the non-zero-init path.
        if param_dtype is not None and not is_zero_init_model:
            for p in self.module.parameters(recurse=True):
                if id(p) in kept:
                    continue
                if p.dtype in CASTABLE_DTYPES and p.dtype != param_dtype:
                    p.data = p.data.to(param_dtype)

        if keep_pattern is not None:
            # Also upcasts what arrives in a lower precision, and ZeRO-Init partitions.
            keep_tensors_in_fp32(self.module, keep_pattern, include_params=keep_params)
            if not keep_params:
                self._warn_listed_params_not_kept(keep_pattern)

        # Buffers are never ZeRO-partitioned.
        if buffer_dtype is not None:
            for b in self.module.buffers(recurse=True):
                if id(b) in kept:
                    continue
                if b.dtype in CASTABLE_DTYPES and b.dtype != buffer_dtype:
                    b.data = b.data.to(buffer_dtype)

    def _keeps_params_in_fp32(self):
        """Whether listed parameters can stay fp32 next to bf16/fp16 ones.

        Only ZeRO-3 without parameter offload holds one partition buffer per dtype. ZeRO-1/2 and the
        bf16/fp16 optimizers flatten each optimizer parameter group into one buffer of one dtype, and an
        offloaded ZeRO-3 model keeps its partitions in one CPU or NVMe buffer.
        """
        offload = self.zero_offload_param()
        params_offloaded = offload is not None and offload.device in (OffloadDeviceEnum.cpu, OffloadDeviceEnum.nvme)
        return self.zero_optimization_partition_weights() and not params_offloaded

    def _warn_listed_params_not_kept(self, keep_pattern):
        names = [name for name, _, is_buffer in tensors_to_keep_in_fp32(self.module, keep_pattern) if not is_buffer]
        if not names:
            return
        message = (f"data_types.keep_in_fp32_modules names {len(names)} parameters (first: {names[0]}), but "
                   f"only ZeRO stage 3 without parameter offload can keep parameters in fp32; they are cast "
                   f"to the training dtype. Buffers stay fp32.")
        if self._config.keep_in_fp32_modules != KEEP_IN_FP32_AUTO:
            raise ValueError(message + " Remove the parameter patterns or use ZeRO stage 3.")
        logger.warning(message)

    def _optimizer_has_ckpt_event_prologue(self):
        return self.optimizer is not None and hasattr(self.optimizer, 'checkpoint_event_prologue')

    def _optimizer_has_ckpt_event_epilogue(self):
        return self.optimizer is not None and hasattr(self.optimizer, 'checkpoint_event_epilogue')

    def _configure_lr_scheduler(self):
        if self.client_lr_scheduler:
            if isinstance(self.client_lr_scheduler, Callable):
                log_dist('DeepSpeed using client callable to create LR scheduler', ranks=[0])
                self.lr_scheduler = self.client_lr_scheduler(self.basic_optimizer)
            else:
                log_dist('DeepSpeed using client LR scheduler', ranks=[0])
                self.lr_scheduler = self.client_lr_scheduler
        else:
            # load lr scheduler from json configuration if lr scheduler is not defined and passed in
            lr_scheduler = self._scheduler_from_config(self.optimizer)
            log_dist(f"DeepSpeed using configured LR scheduler = {self.scheduler_name()}", ranks=[0])
            self.lr_scheduler = lr_scheduler

        log_dist(f'DeepSpeed LR Scheduler = {self.lr_scheduler}', ranks=[0])

    def _configure_checkpointing(self):
        # Enable optimization to parallelize checkpointing of DP state
        optimize_dp_state = not self.zero_optimization_partition_weights()
        # The checkpoint writer reads the layout from groups.mpu, which may describe another engine (#9081).
        checkpoint_groups = _GroupsWithMPU(self.mpu) if (self.mpu is not None and self.mpu is not groups) else groups
        self.checkpoint_engine = create_checkpoint_engine(config_params=self._config,
                                                          groups=checkpoint_groups,
                                                          zero_stage=self.zero_optimization_stage(),
                                                          has_moe_layers=self.has_moe_layers,
                                                          optimize_dp_state=optimize_dp_state)

        dp_rank = dist.get_rank(group=self.seq_data_parallel_group)
        rank = self.local_rank if self.use_node_local_storage() else dp_rank

        # Determine if this data parallel process needs to store the model checkpoint
        if self.checkpoint_engine.is_data_parallel_writer(rank) \
            or (self.zero_optimization_partition_weights() and self.is_first_weights_partition_group()):
            self.save_non_zero_checkpoint = True

        if hasattr(self.optimizer, 'dp_process_group'):
            param_rank = dist.get_rank(group=self.optimizer.dp_process_group)

            # Only the first parameter parallel process needs to store the
            # optimizer state checkpoints for zero
            self.save_zero_checkpoint = param_rank == dp_rank

    def _scheduler_from_config(self, optimizer):
        scheduler_name = self.scheduler_name()
        if scheduler_name is not None:
            if hasattr(lr_schedules, scheduler_name):
                scheduler = getattr(lr_schedules, scheduler_name)
            else:
                assert hasattr(torch.optim.lr_scheduler,
                               scheduler_name), f"DeepSpeed does not recognize LR scheduler {scheduler_name}"

                scheduler = getattr(torch.optim.lr_scheduler, scheduler_name)

            scheduler_params = self.scheduler_params()
            # torch schedulers accept only a torch.optim.Optimizer, not a DeepSpeed optimizer wrapper.
            instantiated_scheduler = scheduler(lr_schedules.get_torch_optimizer(optimizer), **scheduler_params)
            return instantiated_scheduler
        else:
            return None

    def _set_distributed_vars(self, args):
        device_rank = args.device_rank if args is not None and hasattr(args, 'device_rank') else self.local_rank
        if device_rank >= 0:
            get_accelerator().set_device(device_rank)
            self.device = torch.device(get_accelerator().device_name(device_rank))
            self.world_size = dist.get_world_size()
            self.global_rank = dist.get_rank()
        else:
            self.world_size = 1
            self.global_rank = 0
            self.device = get_accelerator().device()

    # Configure based on command line arguments
    def _configure_with_arguments(self, args, mpu):
        # After the distributed backend is initialized we are guaranteed the LOCAL_RANK
        # environment variable is set. We must align args.local_rank to this value for
        # backwards compatibility with scripts relying on [args|self].local_rank containing
        # the correct local rank info. _do_args_sanity_check will ensure this is the case.

        if "OMPI_COMM_WORLD_LOCAL_RANK" in os.environ:
            ompi_local_rank = os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK")
            local_rank = os.environ.get('LOCAL_RANK', ompi_local_rank)
            assert ompi_local_rank == local_rank, f"LOCAL_RANK ({local_rank}) != OMPI_COMM_WORLD_LOCAL_RANK ({ompi_local_rank}), " \
                "not sure how to proceed as we're seeing conflicting local rank info."
            os.environ['LOCAL_RANK'] = local_rank

        self.local_rank = int(os.environ['LOCAL_RANK'])
        if hasattr(args, 'local_rank'):
            args.local_rank = self.local_rank

    # Validate command line arguments
    def _do_args_sanity_check(self, args):
        assert "LOCAL_RANK" in os.environ or "OMPI_COMM_WORLD_LOCAL_RANK" in os.environ, "DeepSpeed requires the LOCAL_RANK environment " \
            "variable, it is set by the deepspeed launcher, deepspeed.init_distributed, or the torch's launcher. If using a " \
            "different launcher please ensure LOCAL_RANK is set prior to initializing deepspeed."

        if hasattr(args, 'local_rank') and args.local_rank is not None:
            assert isinstance(args.local_rank,
                              int), f"args.local_rank of {args.local_rank} is an unknown type {type(args.local_rank)}"
            if args.local_rank >= 0:
                env_local_rank = int(os.environ.get("LOCAL_RANK"))
                assert (
                    env_local_rank == args.local_rank
                ), f"Mismatch in local rank setting, args.local_rank={args.local_rank} but env['LOCAL_RANK']={env_local_rank}."

    def _is_supported_optimizer(self, optimizer_name):
        return (optimizer_name in DEEPSPEED_OPTIMIZERS or getattr(torch.optim, optimizer_name, None) is not None)

    def _supported_optims(self):
        FairseqOptimizer = None
        try:
            from fairseq.optim.fairseq_optimizer import FairseqOptimizer
        except ImportError:
            pass

        expected_optim_types = [Optimizer]
        if FairseqOptimizer:
            # fairseq optims are not torch.optim objects
            expected_optim_types.append(FairseqOptimizer)
        return expected_optim_types

    # Validate configuration based on command line arguments
    def _do_sanity_check(self):
        if self.fp16_enabled() and not get_accelerator().is_fp16_supported():
            raise ValueError("Type fp16 is not supported on your device.")

        if self.bfloat16_enabled() and not get_accelerator().is_bf16_supported():
            raise ValueError("Type bf16 is not supported on your device.")

        self._assert_valid_mixed_precision_config()

        expected_optim_types = self._supported_optims()
        expected_optim_types += [type(None), Callable]
        assert isinstance(self.client_optimizer, tuple(expected_optim_types)), \
            f'Client Optimizer is of unexpected type {type(self.client_optimizer)}'

        if not self.client_optimizer:
            if self.optimizer_name() is not None:
                assert self._is_supported_optimizer(
                    self.optimizer_name()), "{} is not a supported DeepSpeed Optimizer".format(self.optimizer_name())

        if self.optimizer_name() == LAMB_OPTIMIZER:
            assert (self.dynamic_loss_scale()), "DeepSpeed {} optimizer requires dynamic loss scaling".format(
                self.optimizer_name())

        # Detect invalid combinations of client optimizer and client scheduler
        if isinstance(self.client_lr_scheduler, _LRScheduler):
            assert isinstance(self.client_optimizer, Optimizer), \
                f'Client Optimizer (type = {type(self.client_optimizer)} is not instantiated but Client LR Scheduler is instantiated'

        if not self.managed_gradient_accumulation():
            assert self.zero_optimization_partition_gradients() or not self.zero_overlap_comm(), \
                "managed_gradient_accumulation=False supports ZeRO overlap_comm only with ZeRO stage 2"
            assert not self.pipeline_parallelism, \
                "managed_gradient_accumulation=False is not supported with pipeline parallelism"
            assert not self.is_deepcompile_enabled(), \
                "managed_gradient_accumulation=False is not supported with DeepCompile"

    def _broadcast_model(self):
        if self.dist_backend is None:
            return

        def is_replicated(p):
            if hasattr(p, "ds_status") and p.ds_status is not ZeroParamStatus.AVAILABLE:
                return False
            elif hasattr(p, 'ds_optim_param'):
                # do not broadcast OptimizedLinear parameters, they are unique per base weight shard
                return False
            return True

        for n, p in self.module.named_parameters():
            # Broadcast the model for different parameters
            if is_moe_param(p):
                if torch.is_tensor(p) and is_replicated(p):
                    dist.broadcast(view_as_uint8(p.data),
                                   groups._get_expert_broadcast_src_rank(p.group_name),
                                   group=self.expert_data_parallel_group[p.group_name])
            else:
                if torch.is_tensor(p) and is_replicated(p):
                    dist.broadcast(view_as_uint8(p.data),
                                   dist.get_global_rank(self.seq_data_parallel_group, 0),
                                   group=self.seq_data_parallel_group)

    @staticmethod
    def __check_params(model: Module, dtype: torch.dtype) -> None:
        return

    def _set_client_model(self, model):
        # register client model in _modules so that nn.module methods work correctly
        modules = self.__dict__.get('_modules')
        modules['module'] = model
        # register module attribute in engine but avoid getattr
        self.__dict__['module'] = model

    def _configure_distributed_model(self, model):
        self._set_client_model(model)
        apply_zero_leaf_module_config(self.module, getattr(self._config.zero_config, "leaf_module", None))
        is_zero_init_model = self.zero_optimization_partition_weights() and any(
            [hasattr(param, "ds_id") for param in self.module.parameters()])

        if self.fp16_enabled() or self.bfloat16_enabled():
            check_dtype = torch.half if self.fp16_enabled() else torch.bfloat16
            if is_zero_init_model:
                self.__check_params(self.module, check_dtype)
            # Cast params only; preserve fp32 buffers (e.g. rotary inv_freq)
            # unless buffer_dtype is set. Replaces blanket module.half()/bfloat16().
            param_dtype, buffer_dtype = self._mixed_precision_dtypes()
            keep_pattern = keep_in_fp32_pattern(self.module, self._config.keep_in_fp32_modules, param_dtype)
            self._cast_module_mixed_precision(param_dtype, buffer_dtype, is_zero_init_model, keep_pattern,
                                              self._keeps_params_in_fp32())
        else:
            self.__check_params(self.module, torch.float)

        # zero.Init() handles device placement of model
        if not (self.dont_change_device or is_zero_init_model):
            self.module.to(self.device)

        # MoE related initialization
        try:
            from deepspeed.module_inject.auto_ep_layer import AutoEPMoELayer as _AutoEPMoELayer
        except ImportError:
            _AutoEPMoELayer = None
        for _, module in self.module.named_modules():
            if isinstance(module, MoE):
                self.has_moe_layers = True
                self.num_experts.append(module.num_experts)
            elif _AutoEPMoELayer is not None and isinstance(module, _AutoEPMoELayer):
                self.has_moe_layers = True
                self.num_experts.append(module.num_experts)

        if self.has_moe_layers:
            for _, module in self.module.named_modules():
                if isinstance(module, TopKGate):
                    self.gate_modules.append(module)
                    if self.wall_clock_breakdown():
                        module.wall_clock_breakdown = True
                if isinstance(module, MOELayer):
                    self.moe_layers.append(module)
                    if self.wall_clock_breakdown():
                        module.wall_clock_breakdown = True

        # Pass the mpu from here to groups, for the code that still queries groups. The module getters keep
        # describing the engine that created the process-wide TP groups; other groups of an engine stay with it.
        if self._owns_parallel_groups():
            if self.mpu.process_wide and not groups._holds_explicit_mpu():
                groups.mpu = groups
        elif self.mpu is not None:
            groups.mpu = self.mpu

        folding_group_handles = None
        try:
            from deepspeed.module_inject.auto_ep_folding import FoldingGroupHandles, local_folding_ranks
        except ImportError:
            FoldingGroupHandles = None
            local_folding_ranks = None
        if (FoldingGroupHandles is not None and self._autoep_folding_spec is not None
                and self._autoep_folding_spec.tp_size > 1):
            ep_group_name = f"ep_size_{self._autoep_folding_spec.ep_size}"
            rank = dist.get_rank()
            local_ranks = local_folding_ranks(rank, self._autoep_folding_spec)
            folding_group_handles = FoldingGroupHandles(
                spec=self._autoep_folding_spec,
                tp_group=groups.get_tensor_model_parallel_group(),
                dense_dp_group=groups._get_data_parallel_group(),
                ep_group=groups._get_expert_parallel_group(ep_group_name),
                edp_group=groups._get_expert_data_parallel_group(ep_group_name),
                ep_group_name=ep_group_name,
                tp_ranks=local_ranks["tp"],
                dense_dp_ranks=local_ranks["dense_dp"],
                ep_ranks=local_ranks["ep"],
                edp_ranks=local_ranks["edp"],
            )
            self._autoep_folding_group_handles = folding_group_handles

        # Set deepspeed parallelism spec. for the model including expert parallelism
        for _, module in self.module.named_modules():
            if _AutoEPMoELayer is not None and isinstance(module, _AutoEPMoELayer):
                module.set_deepspeed_parallelism(self._config.use_data_before_expert_parallel_,
                                                 folding_group_handles=folding_group_handles)
            elif hasattr(module, 'set_deepspeed_parallelism'):
                module.set_deepspeed_parallelism(self._config.use_data_before_expert_parallel_)

        # Query the groups module to get information about various parallel groups
        self.local_all_to_all_group = None
        if self.zero_quantized_gradients():
            log_dist("Using quantized gradients", ranks=[0])
            self.local_all_to_all_group = groups._get_local_all_to_all_group()
        if self._owns_parallel_groups():
            self.data_parallel_group = self.mpu.get_data_parallel_group()
            self.dp_world_size = self.mpu.get_data_parallel_world_size()
            self.seq_data_parallel_group = self.data_parallel_group
            self.seq_dp_world_size = self.dp_world_size
            self.mp_world_size = self.mpu.get_model_parallel_world_size()
        else:
            self.data_parallel_group = groups._get_data_parallel_group()
            self.dp_world_size = groups._get_data_parallel_world_size()
            self.seq_data_parallel_group = groups._get_sequence_data_parallel_group()
            self.seq_dp_world_size = groups._get_sequence_data_parallel_world_size()
            self.mp_world_size = groups._get_model_parallel_world_size()
            if self.mpu is None and self.mesh_device is None and self.mp_world_size == 1:
                # Plain data parallelism over every rank. A marker rather than the group keeps the model
                # deep-copyable, which a process group is not.
                setattr(self.module, "_ds_autotp_tp_world_size", 1)
        self.checkpoint_mp_rank = 0
        if self.mp_world_size > 1:
            self.checkpoint_mp_rank = self.mpu.get_model_parallel_rank()
        self.expert_parallel_group = groups._get_expert_parallel_group_dict()
        self.expert_data_parallel_group = groups._get_expert_data_parallel_group_dict()
        self.sequence_parallel_size = 1 if self._owns_parallel_groups() else groups._get_sequence_parallel_world_size()
        if self.sequence_parallel_size > 1:
            # Inserted Warning for PyTorch < 2.3
            if not required_torch_version(min_version=2.3):
                logger.warning(
                    "DeepSpeed Sequence Parallelism (Ulysses) with PyTorch < 2.3 may encounter "
                    "rank indexing errors during backward pass when sp_size < world_size. "
                    "Please use the weighted all-reduce workaround shown in the regression test "
                    "(https://github.com/deepspeedai/DeepSpeed/blob/master/tests/unit/v1/sequence_parallelism/test_ulysses.py) "
                    "or upgrade to PyTorch 2.3+.")
            self.communication_data_type = self._config.seq_parallel_communication_data_type
            self.seq_parallel_group = groups._get_sequence_parallel_group()

        if dist.get_rank() == 0:
            summary = "********** distributed groups summary **********\n"
            summary += f"\t {self.dp_world_size=}\n"
            summary += f"\t {self.mp_world_size=}\n"
            summary += f"\t {self.seq_dp_world_size=}\n"
            summary += f"\t {self.sequence_parallel_size=}\n"
            summary += "***********************************************"
            logger.info(summary)

        if not is_zero_init_model:
            self._broadcast_model()

    def _validate_zero3_moe_compatibility(self):
        if not self.has_moe_layers:
            return

        try:
            from deepspeed.module_inject.auto_ep_layer import AutoEPMoELayer as _AutoEPMoELayer
        except ImportError:
            _AutoEPMoELayer = None

        autoep_layers = []
        native_moe_layers = []
        for name, module in self.module.named_modules():
            if isinstance(module, MoE):
                native_moe_layers.append(name)
            elif _AutoEPMoELayer is not None and isinstance(module, _AutoEPMoELayer):
                autoep_layers.append(name)

        if native_moe_layers:
            raise AssertionError("Native DeepSpeed MoE is not supported with ZeRO Stage 3. "
                                 "Use AutoEP or choose ZeRO stage 1/2.")
        if not autoep_layers:
            raise AssertionError("MoE not supported with Stage 3")
        if self.sequence_parallel_size != 1:
            raise AssertionError("AutoEP with ZeRO Stage 3 does not support sequence parallelism yet "
                                 f"(sequence_parallel_size={self.sequence_parallel_size}).")
        if self.zero_quantized_gradients():
            raise AssertionError("AutoEP with ZeRO Stage 3 does not support zero_quantized_gradients yet.")
        hpz_partition_size = getattr(getattr(self._config, "zero_config", None), "zero_hpz_partition_size", 1)
        if hpz_partition_size > 1:
            raise AssertionError("AutoEP with ZeRO Stage 3 does not support hpZeRO secondary tensor groups yet "
                                 f"(zero_optimization.zero_hpz_partition_size={hpz_partition_size}).")

        expert_tp_size = getattr(self._config.expert_parallel_config, "expert_tensor_parallel_size", 1)
        if expert_tp_size != 1:
            raise AssertionError("AutoEP with ZeRO Stage 3 only supports "
                                 "expert_parallel.expert_tensor_parallel_size=1.")

    @staticmethod
    def _is_same_process_group(group_a, group_b):
        if group_a is group_b:
            return True
        if group_a is None or group_b is None:
            return False
        return dist.get_all_ranks_from_group(group_a) == dist.get_all_ranks_from_group(group_b)

    def _resolve_zero3_param_placement(self):
        for name, param in self.module.named_parameters():
            family = getattr(param, "ds_zero_placement_family", "replicated")
            if family == "autoep_expert":
                group_name = getattr(param, "ds_zero_partition_group_name", getattr(param, "group_name", None))
                if group_name is None:
                    raise AssertionError(f"AutoEP expert parameter '{name}' is missing a ZeRO partition group name.")
                partition_group = groups._get_expert_data_parallel_group(group_name)
            elif family == "replicated":
                group_name = None
                partition_group = self.seq_data_parallel_group
            else:
                raise AssertionError(f"Parameter '{name}' has unsupported ZeRO placement family '{family}'.")

            if hasattr(param, "ds_id"):
                # Already ZeRO-partitioned, e.g. converted under zero.Init.
                # The partition group was fixed at conversion time and cannot
                # be re-resolved here. An expert parameter partitioned over
                # any other group would silently reduce-scatter different
                # experts across the wrong ranks, so fail fast instead of
                # recording placement metadata the partitioning does not match.
                actual_group = getattr(param, "ds_process_group", None)
                if family == "autoep_expert" and not self._is_same_process_group(actual_group, partition_group):
                    raise AssertionError(f"AutoEP expert parameter '{name}' was already ZeRO-partitioned over a "
                                         "non-expert process group. Build the model so AutoEP expert parameters are "
                                         "created by the engine transform instead of wrapping AutoEPMoELayer modules "
                                         "directly in zero.Init.")
                if actual_group is not None:
                    if (dist.get_world_size(group=actual_group) != dist.get_world_size(group=partition_group)
                            and dist.get_world_size(group=partition_group) == 1):
                        # When the engine's DP group is a singleton (e.g. AutoTP consumes
                        # every rank), parameters created under zero.Init before TP groups
                        # existed still carry the wider world partition group. Unshard them
                        # once and re-tag them to the singleton group so ZeRO-3 does not
                        # issue cross-rank collectives on the same communicator as TP.
                        self._unshard_param_for_singleton_dp(param, partition_group)
                        actual_group = partition_group
                    # Keep placement metadata consistent with the actual
                    # partitioning rather than the freshly resolved target.
                    partition_group = actual_group

            param.ds_zero_placement_family = family
            param.ds_zero_partition_group_name = group_name
            param.ds_zero_partition_process_group = partition_group
            param.ds_zero_partition_rank = dist.get_rank(group=partition_group)
            param.ds_zero_partition_world_size = dist.get_world_size(group=partition_group)

    @staticmethod
    def _unshard_param_for_singleton_dp(param, partition_group):
        from deepspeed.runtime.zero.partition_parameters import _quantize_nontrainable_partition

        old_ds_tensor = getattr(param, "ds_tensor", None)
        nvme_swapper = getattr(param, "nvme_swapper", None)
        was_nvme = (getattr(old_ds_tensor, "final_location", None) == OffloadDeviceEnum.nvme
                    and nvme_swapper is not None)
        was_quantized = is_quantized_partition(old_ds_tensor)

        with torch.no_grad():
            param.all_gather()
        if was_nvme:
            # Release the swap-in buffer holding the pre-unshard partition before
            # rebuilding a full-size NVMe shard under the singleton group.
            nvme_swapper.remove_partition_and_release_buffers([param])
        if nvme_swapper is not None:
            swappable_tensor = getattr(nvme_swapper, "swappable_tensor", None)
            ensure_buffer_size = getattr(nvme_swapper, "ensure_buffer_size", None)
            target_is_nvme = swappable_tensor(numel=param.ds_numel) if swappable_tensor is not None else was_nvme
            if target_is_nvme and ensure_buffer_size is not None:
                ensure_buffer_size(param.ds_numel)
        param.ds_process_group = partition_group
        param.ds_tensor = None
        param.partition(has_been_updated=True)
        if was_quantized and not is_quantized_partition(param.ds_tensor):
            _quantize_nontrainable_partition(param, param.ds_tensor, True)

    # check if parameters are duplicated in optimizer param_groups
    def _check_for_duplicates(self, optimizer):
        for name, param in self.module.named_parameters():
            param_id = id(param)

            def ids_list(group):
                return [id(param) for param in group]

            occurrence = sum([
                ids_list(group['params']).count(param_id) if param_id in ids_list(group['params']) else 0
                for group in optimizer.param_groups
            ])
            assert occurrence <= 1, f"Parameter with name: {name} occurs multiple times in optimizer.param_groups. Make sure it only appears once to prevent undefined behavior."

    def _do_optimizer_sanity_check(self, basic_optimizer):
        model_dtype, grad_accum_dtype = self.get_data_types()
        zero_enabled = self.zero_optimization()
        if zero_enabled:
            if not is_zero_supported_optimizer(basic_optimizer):
                assert (
                    self.zero_allow_untested_optimizer()
                ), 'You are using an untested ZeRO Optimizer. Please add <"zero_allow_untested_optimizer": true> in the configuration file to use it.'

                if self.global_rank == 0:
                    logger.warning("**** You are using ZeRO with an untested optimizer, proceed with caution *****")
            if model_dtype == torch.bfloat16 and grad_accum_dtype == torch.float32 and self.zero_optimization_stage(
            ) == 1 and not self.zero_cpu_offload():
                if not self.zero_compute_grad_norm():
                    raise ValueError("zero_optimization.compute_grad_norm=false does not support ZeRO Stage 1 with "
                                     "BF16 parameters and FP32 gradient accumulation")
                return BFLOAT16
            return ZERO_OPTIMIZATION
        # data type checks
        elif model_dtype == grad_accum_dtype:
            if model_dtype == torch.float32:
                return None
            if model_dtype == torch.bfloat16 and self.pipeline_parallelism:
                logger.warning(
                    "**** BF16 gradient accumulation is not safe numerically with large number of accumulation steps, proceed with caution *****"
                )
                return BFLOAT16
            return FP16 if model_dtype == torch.float16 else DDP_BFLOAT16
        else:
            raise NotImplementedError(f"unsupported mix of {model_dtype=} and {grad_accum_dtype=}")

        return None

    # Configure optimizer
    def _configure_optimizer(self, client_optimizer, model_parameters):
        # A frozen stage still runs backward on its input and participates in clipping.
        # Plain torch optimizers accept an empty parameter group, but reject an empty iterable.
        allow_empty_stage = (self.pipeline_parallelism and self.module.num_stages > 1
                             and self.zero_optimization_stage() <= ZeroStageEnum.optimizer_states
                             and not self.fp16_enabled() and self.torch_autocast_z0_gradscaler is None)
        if allow_empty_stage and not model_parameters and not any(p.requires_grad for p in self.module.parameters()):
            model_parameters = [{"params": []}]
        if client_optimizer is None:
            if self.has_moe_layers:
                model_parameters = configure_moe_param_groups(model_parameters)
            basic_optimizer = self._configure_basic_optimizer(model_parameters)
            log_dist(f"Using DeepSpeed Optimizer param name {self.optimizer_name()} as basic optimizer", ranks=[0])
        else:
            if isinstance(client_optimizer, tuple(self._supported_optims())):
                basic_optimizer = client_optimizer
                log_dist('Using client Optimizer as basic optimizer', ranks=[0])
            else:
                basic_optimizer = client_optimizer(model_parameters)
                log_dist('Using client callable to create basic optimizer', ranks=[0])

            if (self.zero_use_cpu_optimizer() and not isinstance(basic_optimizer, deepspeed.ops.adam.DeepSpeedCPUAdam)
                    and not isinstance(basic_optimizer, deepspeed.ops.lion.DeepSpeedCPULion)):
                if self.zero_force_ds_cpu_optimizer():
                    msg = f'You are using ZeRO-Offload with a client provided optimizer ({type(basic_optimizer)}) which in most cases will yield poor performance. Please either use deepspeed.ops.adam.DeepSpeedCPUAdam or set an optimizer in your ds-config (https://www.deepspeed.ai/docs/config-json/#optimizer-parameters). If you really want to use a custom optimizer w. ZeRO-Offload and understand the performance impacts you can also set <"zero_force_ds_cpu_optimizer": false> in your configuration file.'
                    raise ZeRORuntimeException(msg)

        reflow_engine.reject_optimizer_without_reflow(self, basic_optimizer)
        # Keep the same group indices as non-pipeline training. Only a fully frozen
        # stage needs empty groups to construct the optimizer and participate in clipping.
        self._pipeline_checkpoint_groups = allow_empty_stage
        active_groups = [group for group in basic_optimizer.param_groups if group["params"]]
        if active_groups or not allow_empty_stage:
            basic_optimizer.param_groups[:] = active_groups
        # A client optimizer has to become the matching Reflow CPU optimizer; the config-built one already is one.
        if reflow_engine.reflow_enabled(self):
            basic_optimizer = reflow_engine.maybe_remap_client_optimizer(self, basic_optimizer)

        self._check_for_duplicates(basic_optimizer)
        self._validate_muon_tp_replicated_groups(basic_optimizer)

        self.basic_optimizer = basic_optimizer
        log_dist(f"DeepSpeed Basic Optimizer = {basic_optimizer.__class__.__name__}", ranks=[0])

        optimizer_wrapper = self._do_optimizer_sanity_check(basic_optimizer)

        if optimizer_wrapper == ZERO_OPTIMIZATION:
            self.optimizer = self._configure_zero_optimizer(basic_optimizer)
        elif optimizer_wrapper in [FP16, DDP_BFLOAT16]:
            lp_dtype = torch.float16 if optimizer_wrapper == FP16 else torch.bfloat16
            self.optimizer = self._configure_fp16_optimizer(basic_optimizer, lp_dtype)
        elif optimizer_wrapper == BFLOAT16:
            self.optimizer = self._configure_bf16_optimizer(basic_optimizer)
        else:
            self.optimizer = basic_optimizer

        self._configure_autoep_folding_optimizer_gradient_reduction()
        log_dist("DeepSpeed Final Optimizer = {}".format(self.optimizer.__class__.__name__), ranks=[0])

    def _configure_autoep_folding_optimizer_gradient_reduction(self):
        configure = getattr(self.optimizer, "configure_autoep_folding_tp_gradient_reduction", None)
        if configure is None:
            return
        configure(getattr(self, "_autoep_folding_spec", None))

    def get_optimizer_configuration(self, optimizer_parameters, adam_w_mode, allow_legacy_fallback=False):
        torch_adam = optimizer_parameters.pop(TORCH_ADAM_PARAM, False)
        user_fp32_optimizer_states = optimizer_parameters.pop('fp32_optimizer_states', None)
        if torch_adam:
            foreach = optimizer_parameters.pop('foreach', None)
            return (torch.optim.AdamW if adam_w_mode else torch.optim.Adam), {'foreach': foreach}

        if self.zero_use_cpu_optimizer():
            from deepspeed.ops.adam import DeepSpeedCPUAdam, ZenFlowCPUAdam
            use_reflow = reflow_engine.reflow_enabled(self)
            if use_reflow:
                CPUAdam = reflow_engine.cpu_adam_class()
            else:
                CPUAdam = ZenFlowCPUAdam if self.zenflow else DeepSpeedCPUAdam

            if self.bf16_optimizer_states():
                if user_fp32_optimizer_states:
                    logger.warning("bf16_optimizer_states is enabled; overriding fp32_optimizer_states "
                                   "to False so CPU Adam moments are stored in bf16.")
                fp32_optimizer_states = False
            elif user_fp32_optimizer_states is None:
                fp32_optimizer_states = True
            else:
                fp32_optimizer_states = user_fp32_optimizer_states
            optimizer_kwargs = {'adamw_mode': adam_w_mode, 'fp32_optimizer_states': fp32_optimizer_states}
            if self.zenflow:
                optimizer_kwargs['overlap_step'] = self.overlap_step
            if use_reflow:
                optimizer_kwargs['num_threads'] = reflow_engine.reflow_num_threads(self)
            return CPUAdam, optimizer_kwargs

        try:
            from deepspeed.ops.adam import FusedAdam
        except ImportError:
            if not allow_legacy_fallback:
                raise
            logger.warning("FusedAdam is unavailable; falling back to Muon's inline Adam update.")
            return None, {}
        return FusedAdam, {'adam_w_mode': adam_w_mode}

    # Which of the optimizer's config keys each half of a Muon param group accepts. Muon takes a
    # momentum and a Newton-Schulz method; the auxiliary Adam takes betas and eps.
    _MUON_HALF_KEYS = ("lr", "momentum", "weight_decay", "ns_method")
    _ADAM_HALF_KEYS = ("lr", "betas", "eps", "weight_decay")

    @staticmethod
    def _muon_half_defaults(optimizer_parameters, keys, lr_override):
        """Config-level settings for one half, with muon_lr / adam_lr overriding the shared lr."""
        defaults = {key: optimizer_parameters[key] for key in keys if key in optimizer_parameters}
        if lr_override in optimizer_parameters:
            defaults["lr"] = optimizer_parameters[lr_override]
        return defaults

    @staticmethod
    def _muon_param_groups(model_parameters, optimizer_parameters):
        """Split each incoming param group into its Muon and Adam halves.

        Muon has to build its own groups, because which half a parameter belongs to is a
        property of the parameter rather than of the config. The incoming groups still have to
        survive that: every other optimizer here receives `model_parameters` unchanged, so a
        group's own `lr` or `weight_decay` reaches it. Flattening the groups into one list threw
        those away, and the no-weight-decay-on-biases-and-norms grouping that most training
        recipes use was silently ignored - the parameters the user excluded were decayed at the
        config's rate instead, with nothing reported.

        Settings are resolved most-specific-last: the config's shared value, then `muon_lr` /
        `adam_lr`, then whatever the group itself sets.
        """
        groups, loose = [], []
        for item in model_parameters:
            (groups if isinstance(item, dict) else loose).append(item)
        if loose or not groups:
            groups.append({"params": loose})

        missing = [p for group in groups for p in group["params"] if not hasattr(p, "use_muon")]
        if missing:
            raise ValueError(f"The Muon optimizer needs every parameter tagged with use_muon, and {len(missing)} "
                             "are not. deepspeed.initialize tags them from the model it is given, so this means "
                             "model_parameters holds parameters that model does not. Set `param.use_muon = "
                             "True / False` on them, or pass them as part of the model.")

        muon_keys, adam_keys = DeepSpeedEngine._MUON_HALF_KEYS, DeepSpeedEngine._ADAM_HALF_KEYS
        halves = (
            (True, "muon", muon_keys, DeepSpeedEngine._muon_half_defaults(optimizer_parameters, muon_keys, "muon_lr")),
            (False, "adam", adam_keys, DeepSpeedEngine._muon_half_defaults(optimizer_parameters, adam_keys,
                                                                           "adam_lr")),
        )

        param_groups = []
        for index, group in enumerate(groups):
            overrides = {key: value for key, value in group.items() if key != "params"}
            trainable = [p for p in group["params"] if p.requires_grad]
            for use_muon, label, keys, defaults in halves:
                half = [p for p in trainable if bool(p.use_muon) is use_muon]
                if not half:
                    continue
                settings = dict(defaults)
                settings.update({key: value for key, value in overrides.items() if key in keys})
                # One incoming group is the common case and keeps the historical names; more than
                # one needs distinct ones, because MoE regrouping keys its buckets by name.
                prefix = overrides.get("name") or (f"group{index}" if len(groups) > 1 else None)
                name = f"{prefix}-{label}-params" if prefix else f"{label}-params"
                param_groups.append(dict(params=half, use_muon=use_muon, name=name, **settings))
        return param_groups

    def _configure_basic_optimizer(self, model_parameters):
        # Copy so the pop() calls below (torch_adam, adam_w_mode, fp32_optimizer_states) do not
        # mutate the shared config dict returned by optimizer_params().
        optimizer_parameters = dict(self.optimizer_params() or {})
        if "max_grad_norm" in optimizer_parameters.keys():
            raise ValueError(
                "'max_grad_norm' is not supported as an optimizer parameter, please switch to using the deepspeed parameter 'gradient_clipping' see: https://www.deepspeed.ai/docs/config-json/#gradient-clipping for more details"
            )

        if self.optimizer_name() in [ADAM_OPTIMIZER, ADAMW_OPTIMIZER]:
            adam_w_mode = optimizer_parameters.pop(ADAM_W_MODE, ADAM_W_MODE_DEFAULT)

            # Optimizer name of Adam forces AdamW logic unless adam_w_mode is explicitly set
            effective_adam_w_mode = self.optimizer_name() == ADAMW_OPTIMIZER or adam_w_mode
            adam_optimizer, adam_optimizer_kwargs = self.get_optimizer_configuration(
                optimizer_parameters, effective_adam_w_mode)
            optimizer = adam_optimizer(model_parameters, **optimizer_parameters, **adam_optimizer_kwargs)

        elif self.optimizer_name() == ADAGRAD_OPTIMIZER:
            if self.zero_use_cpu_optimizer():
                from deepspeed.ops.adagrad import DeepSpeedCPUAdagrad
                optimizer = DeepSpeedCPUAdagrad(model_parameters, **optimizer_parameters)
            else:
                optimizer = torch.optim.Adagrad(model_parameters, **optimizer_parameters)
        elif self.optimizer_name() == LAMB_OPTIMIZER:
            from deepspeed.ops.lamb import FusedLamb

            optimizer = FusedLamb(model_parameters, **optimizer_parameters)
        elif self.optimizer_name() == LION_OPTIMIZER:
            if self.zero_use_cpu_optimizer():
                from deepspeed.ops.lion import DeepSpeedCPULion
                if reflow_engine.reflow_enabled(self):
                    optimizer = reflow_engine.build_cpu_lion(self, model_parameters, optimizer_parameters)
                else:
                    optimizer = DeepSpeedCPULion(model_parameters, **optimizer_parameters)
            else:
                from deepspeed.ops.lion import FusedLion
                optimizer = FusedLion(model_parameters, **optimizer_parameters)
        elif self.optimizer_name() == MUADAM_OPTIMIZER:
            try:
                from mup import MuAdam
            except ImportError:
                logger.error("Install mup to use MuAdam optimizer")
            optimizer = MuAdam(model_parameters, **optimizer_parameters)
        elif self.optimizer_name() == MUADAMW_OPTIMIZER:
            try:
                from mup import MuAdamW
            except ImportError:
                logger.error("Install mup to use MuAdamW optimizer")
            optimizer = MuAdamW(model_parameters, **optimizer_parameters)
        elif self.optimizer_name() == MUSGD_OPTIMIZER:
            try:
                from mup import MuSGD
            except ImportError:
                logger.error("Install mup to use MuSGD optimizer")
            optimizer = MuSGD(model_parameters, **optimizer_parameters)
        elif self.optimizer_name() == MUON_OPTIMIZER:
            adam_w_mode = optimizer_parameters.pop(ADAM_W_MODE, ADAM_W_MODE_DEFAULT)
            adam_optimizer, adam_optimizer_kwargs = self.get_optimizer_configuration(optimizer_parameters,
                                                                                     adam_w_mode,
                                                                                     allow_legacy_fallback=True)
            param_groups = self._muon_param_groups(model_parameters, optimizer_parameters)
            if self.has_moe_layers:
                from deepspeed.moe.utils import split_params_into_different_moe_groups_for_optimizer
                param_groups = split_params_into_different_moe_groups_for_optimizer(param_groups)
            # Imported here because importing Muon compiles its kernels, which slows down import deepspeed.
            from deepspeed.runtime.zero.muon.muon_optimizer import MuonWithAuxAdam
            optimizer = MuonWithAuxAdam(param_groups,
                                        adam_optimizer=adam_optimizer,
                                        adam_optimizer_kwargs=adam_optimizer_kwargs,
                                        adam_w_mode=adam_w_mode,
                                        fallback_to_inline=adam_optimizer is not None
                                        and adam_optimizer.__name__ == "FusedAdam")
        else:
            torch_optimizer = getattr(torch.optim, self.optimizer_name())
            optimizer = torch_optimizer(model_parameters, **optimizer_parameters)
        return optimizer

    @staticmethod
    def _muon_tp_replicated_param(basic_optimizer):
        if basic_optimizer is None:
            return None
        hybrid_classes = []
        pure_classes = []
        for mod_name, cls_name in (
            ("deepspeed.runtime.zero.muon.muon_optimizer", "MuonWithAuxAdam"),
            ("deepspeed.runtime.zero.muon.original_muon", "MuonWithAuxAdam"),
            ("deepspeed.runtime.zero.muon.original_muon", "SingleDeviceMuonWithAuxAdam"),
        ):
            mod = sys.modules.get(mod_name)
            cls = getattr(mod, cls_name, None) if mod is not None else None
            if cls is not None:
                hybrid_classes.append(cls)
        native_muon = getattr(torch.optim, "Muon", None)
        if native_muon is not None:
            pure_classes.append(native_muon)
        for mod_name, cls_name in (
            ("deepspeed.runtime.zero.muon.original_muon", "Muon"),
            ("deepspeed.runtime.zero.muon.original_muon", "SingleDeviceMuon"),
        ):
            mod = sys.modules.get(mod_name)
            cls = getattr(mod, cls_name, None) if mod is not None else None
            if cls is not None:
                pure_classes.append(cls)
        if hybrid_classes and isinstance(basic_optimizer, tuple(hybrid_classes)):
            groups = [pg for pg in basic_optimizer.param_groups if pg.get("use_muon")]
        elif pure_classes and isinstance(basic_optimizer, tuple(pure_classes)):
            groups = basic_optimizer.param_groups
        else:
            return None
        return next(
            (p for pg in groups
             for p in pg.get("params", ()) if p.requires_grad and get_tp_replicated_flat_range(p) is not None),
            None,
        )

    def _validate_muon_tp_replicated_groups(self, basic_optimizer):
        bad_param = self._muon_tp_replicated_param(basic_optimizer)
        should_reject = bad_param is not None
        if dist.is_initialized():
            flag = torch.tensor(
                [1 if should_reject else 0],
                dtype=torch.int,
                device=get_accelerator().current_device_name(),
            )
            pp_group = None
            if self.mpu is not None:
                for getter_name in ("get_pipeline_model_parallel_group", "get_pipe_parallel_group"):
                    getter = getattr(self.mpu, getter_name, None)
                    if callable(getter):
                        try:
                            pp_group = getter()
                        except AssertionError:
                            # Megatron-style MPU getters assert when the PP group is uninitialized.
                            pp_group = None
                        if pp_group is not None:
                            break
            groups_to_check = [
                self.data_parallel_group,
                self.mpu.get_model_parallel_group()
                if self.mpu is not None and hasattr(self.mpu, "get_model_parallel_group") else None,
                pp_group,
            ]
            seen_groups = set()
            for pg_group in groups_to_check:
                if pg_group is None or pg_group in seen_groups:
                    continue
                seen_groups.add(pg_group)
                if dist.get_world_size(group=pg_group) > 1:
                    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=pg_group)
            should_reject = bool(flag.item() > 0)
        if should_reject:
            if bad_param is not None:
                validate_muon_tp_replicated_param(bad_param)
            raise NotImplementedError("Muon optimizer is not supported with AutoTP parameters that contain "
                                      "tensor-parallel replicated slices (e.g., GPTBigCode multi-query fused c_attn).")

    def _configure_random_ltd_scheduler(self, configs):
        return RandomLTDScheduler(configs)

    def _configure_fp16_optimizer(self, optimizer, low_precision_dtype):
        dynamic_loss_args = self.dynamic_loss_scale_args()
        clip_grad = self.gradient_clipping()

        if APEX_INSTALLED:
            fused_opts = (apex.optimizers.FusedAdam, FusedAdam)
        else:
            fused_opts = FusedAdam

        use_fused_optimizer = isinstance(optimizer, fused_opts)
        loss_scale_profile = LossScaleProfile.FUSED if use_fused_optimizer else LossScaleProfile.UNFUSED
        initial_dynamic_scale = self.initial_dynamic_scale() if loss_scale_profile == LossScaleProfile.FUSED else None
        loss_scale_config = LossScaleConfig(
            low_precision_dtype=low_precision_dtype,
            dynamic_loss_scale=self.dynamic_loss_scale(),
            static_loss_scale=self.loss_scale(),
            dynamic_loss_args=dynamic_loss_args,
            profile=loss_scale_profile,
            initial_dynamic_scale=initial_dynamic_scale,
        )

        if use_fused_optimizer:
            if loss_scale_config.dynamic_loss_scale:
                log_dist('Creating fp16 optimizer with dynamic loss scale', ranks=[0])
            else:
                log_dist(f'Creating fp16 optimizer with static loss scale: {loss_scale_config.cur_scale}', ranks=[0])
            timers = self.timers if self.wall_clock_breakdown() else NoopTimer()
            optimizer = FP16_Optimizer(
                optimizer,
                deepspeed=self,
                loss_scale_config=loss_scale_config,
                low_precision_dtype=low_precision_dtype,
                mpu=self.mpu,
                clip_grad=clip_grad,
                fused_adam_legacy=self.optimizer_legacy_fusion(),
                timers=timers,
                has_moe_layers=self.has_moe_layers,
            )
        else:
            if loss_scale_config.dynamic_loss_scale:
                log_dist('Creating fp16 unfused optimizer with dynamic loss scale', ranks=[0])
            else:
                log_dist(f'Creating fp16 unfused optimizer with static loss scale: {loss_scale_config.cur_scale}',
                         ranks=[0])
            optimizer = FP16_UnfusedOptimizer(
                optimizer,
                deepspeed=self,
                loss_scale_config=loss_scale_config,
                low_precision_dtype=low_precision_dtype,
                mpu=self.mpu,
                clip_grad=clip_grad,
                fused_lamb_legacy=self.optimizer_name() == LAMB_OPTIMIZER,
            )

        return optimizer

    def _configure_bf16_optimizer(self, optimizer):
        clip_grad = self.gradient_clipping()

        if optimizer is None:
            optimizer = DummyOptim(list(self.module.parameters()))

        log_dist('Creating BF16 optimizer', ranks=[0])

        timers = self.timers if self.wall_clock_breakdown() else NoopTimer()
        optimizer = BF16_Optimizer(optimizer,
                                   self.param_names,
                                   bfloat16_config=self._config.bfloat16_config,
                                   mpu=self.mpu,
                                   clip_grad=clip_grad,
                                   allgather_bucket_size=self.zero_allgather_bucket_size(),
                                   dp_process_group=self.seq_data_parallel_group,
                                   timers=timers,
                                   grad_acc_dtype=self.get_data_types()[1],
                                   has_moe_layers=self.has_moe_layers,
                                   torch_autocast_enabled=self.torch_autocast_enabled(),
                                   communication_data_type=self.communication_data_type)

        return optimizer

    def _configure_zero_optimizer(self, optimizer):
        zero_stage = self.zero_optimization_stage()

        model_dtype, gradient_accumulation_dtype = self.get_data_types()

        if self.bfloat16_enabled():
            check_grad_overflow = self._config.bfloat16_config.check_grad_overflow
        elif self.fp16_enabled():
            check_grad_overflow = True
        else:
            check_grad_overflow = False

        timers = self.timers if self.wall_clock_breakdown() else NoopTimer()

        if optimizer is None:
            optimizer = DummyOptim(list(self.module.parameters()))

        if self.zero_legacy_stage1():
            raise Exception(
                "The deprecated version of ZeRO Stage 1 is not supported in deepspeed >= 0.5.9. Please downgrade to a version less than 0.5.9 if you need to use this deprecated version of ZeRO."
            )

        if zero_stage <= ZeroStageEnum.gradients:
            overlap_comm = self.zero_overlap_comm()
            contiguous_gradients = self.zero_contiguous_gradients()
            round_robin_gradients = self.zero_round_robin_gradients()
            assert not isinstance(optimizer, DummyOptim), "zero stage {} requires an optimizer".format(zero_stage)

            log_dist(f'Creating {model_dtype} ZeRO stage {zero_stage} optimizer', ranks=[0])

            if isinstance(self.module, PipelineModule):
                if overlap_comm:
                    logger.warning("Pipeline parallelism does not support overlapped communication, will be disabled.")
                    overlap_comm = False
            Stage1And2ZeroOptimizer = DeepSpeedZeroOptimizer if not self.zenflow else ZenFlowZeroOptimizer.create(
                zenflow_config=self.zenflow_config())

            optimizer = Stage1And2ZeroOptimizer(
                optimizer,
                self.param_names,
                timers=timers,
                optimizer_params=self.optimizer_params(),
                static_loss_scale=self.loss_scale(),
                dynamic_loss_scale=self.dynamic_loss_scale(),
                dynamic_loss_args=self.dynamic_loss_scale_args(),
                clip_grad=self.gradient_clipping(),
                contiguous_gradients=contiguous_gradients,
                reduce_bucket_size=self.zero_reduce_bucket_size(),
                use_multi_rank_bucket_allreduce=self.zero_multi_rank_bucket_allreduce(),
                allgather_bucket_size=self.zero_allgather_bucket_size(),
                dp_process_group=self.seq_data_parallel_group,
                expert_parallel_group=self.expert_parallel_group if self.has_moe_layers else None,
                expert_data_parallel_group=self.expert_data_parallel_group if self.has_moe_layers else None,
                reduce_scatter=self.zero_reduce_scatter(),
                overlap_comm=overlap_comm,
                offload_optimizer_config=self.zero_offload_optimizer(),
                zenflow_config=self.zenflow_config(),
                mpu=self.mpu,
                postscale_gradients=self.postscale_gradients(),
                gradient_predivide_factor=self.gradient_predivide_factor(),
                gradient_average=self.gradient_average,
                gradient_accumulation_steps=self.gradient_accumulation_steps(),
                ignore_unused_parameters=self.zero_ignore_unused_parameters(),
                partition_grads=zero_stage == ZeroStageEnum.gradients,
                round_robin_gradients=round_robin_gradients,
                parameter_alignment=self.zero_parameter_alignment(),
                has_moe_layers=self.has_moe_layers,
                fp16_master_weights_and_gradients=self.fp16_master_weights_and_gradients(),
                bf16_master_weights_and_gradients=self.bf16_master_weights_and_gradients(),
                bf16_optimizer_states=self.bf16_optimizer_states(),
                gradient_accumulation_dtype=gradient_accumulation_dtype,
                model_dtype=model_dtype,
                communication_data_type=self.communication_data_type,
                torch_autocast_enabled=self.torch_autocast_enabled(),
                torch_autocast_dtype=self.torch_autocast_dtype(),
                elastic_checkpoint=self.zero_elastic_checkpoint(),
                check_grad_overflow=check_grad_overflow,
                compute_grad_norm=self.zero_compute_grad_norm(),
                retain_gpu_grad_partition_until_step=self.zero_retain_gpu_grad_partition_until_step())

        elif zero_stage == ZeroStageEnum.weights:
            self._validate_zero3_moe_compatibility()
            # AutoTP shards must be partitioned over the data-parallel group only; the group a
            # parameter already got from deepspeed.zero.Init is kept.
            if self.has_moe_layers or self.autotp_size() > 1:
                self._resolve_zero3_param_placement()
            if isinstance(optimizer, DummyOptim):
                log_dist("Creating ZeRO Offload", ranks=[0])
                # Another engine's hpZ group, built for its layout, is not used when hpZ is disabled.
                zero_param_parallel_group = (groups._get_zero_param_intra_parallel_group()
                                             if self.zero_hpz_partition_size() > 1 else None)
                if self.zero_hpz_partition_size() > 1 and zero_param_parallel_group is None:
                    self._set_zero_group_parallelism()
                    zero_param_parallel_group = groups._get_zero_param_intra_parallel_group()
                optimizer = DeepSpeedZeRoOffload(
                    self.module,
                    timers=timers,
                    ds_config=self.config,
                    overlap_comm=self.zero_overlap_comm(),
                    prefetch_bucket_size=self.zero_prefetch_bucket_size(),
                    max_reuse_distance=self.zero_max_reuse_distance(),
                    max_live_parameters=self.zero_max_live_parameters(),
                    param_persistence_threshold=self.zero_param_persistence_threshold(),
                    model_persistence_threshold=self.zero_model_persistence_threshold(),
                    dp_process_group=self.seq_data_parallel_group,
                    offload_param_config=self.zero_offload_param(),
                    mpu=self.mpu,
                    zero_param_parallel_group=zero_param_parallel_group,
                    zero_quantized_weights=self.zero_quantized_weights(),
                    zero_quantized_nontrainable_weights=self.zero_quantized_nontrainable_weights(),
                    zero_module_granularity_threshold=self.zero_module_granularity_threshold(),
                    log_trace_cache_warnings=self.zero_log_trace_cache_warnings(),
                )
            else:
                log_dist(f'Creating fp16 ZeRO stage {zero_stage} optimizer', ranks=[0])

                if self.zero_allgather_sequential():
                    log_dist(f"If zero_allgather_sequential is True, set prefetch_bucket_size to 1", ranks=[0])
                    self._config.zero_config.prefetch_bucket_size = 1

                log_dist(f'Creating {model_dtype} ZeRO stage {zero_stage} optimizer', ranks=[0])
                from deepspeed.runtime.zero.stage3 import DeepSpeedZeroOptimizer_Stage3
                from deepspeed.runtime.superoffload.superoffload_stage3 import SuperOffloadOptimizer_Stage3
                if self.super_offload():
                    Stage3ZeroOptimizer = SuperOffloadOptimizer_Stage3
                elif reflow_engine.reflow_enabled(self):
                    Stage3ZeroOptimizer = reflow_engine.stage3_optimizer_class(self)
                else:
                    Stage3ZeroOptimizer = DeepSpeedZeroOptimizer_Stage3
                optimizer = Stage3ZeroOptimizer(
                    self.module,
                    optimizer,
                    self.param_names,
                    timers=timers,
                    ds_config=self.config,
                    static_loss_scale=self.loss_scale(),
                    dynamic_loss_scale=self.dynamic_loss_scale(),
                    dynamic_loss_args=self.dynamic_loss_scale_args(),
                    clip_grad=self.gradient_clipping(),
                    contiguous_gradients=self.zero_contiguous_gradients(),
                    reduce_bucket_size=self.zero_reduce_bucket_size(),
                    prefetch_bucket_size=self.zero_prefetch_bucket_size(),
                    max_reuse_distance=self.zero_max_reuse_distance(),
                    max_live_parameters=self.zero_max_live_parameters(),
                    param_persistence_threshold=self.zero_param_persistence_threshold(),
                    model_persistence_threshold=self.zero_model_persistence_threshold(),
                    dp_process_group=self.seq_data_parallel_group,
                    all2all_process_group=self.local_all_to_all_group,
                    reduce_scatter=self.zero_reduce_scatter(),
                    overlap_comm=self.zero_overlap_comm(),
                    offload_optimizer_config=self.zero_offload_optimizer(),
                    offload_param_config=self.zero_offload_param(),
                    zenflow_config=self.zenflow_config(),
                    sub_group_size=self.zero_sub_group_size(),
                    offload_ratio=self.zero_partial_offload(),
                    mpu=self.mpu,
                    postscale_gradients=self.postscale_gradients(),
                    gradient_predivide_factor=self.gradient_predivide_factor(),
                    gradient_accumulation_steps=self.gradient_accumulation_steps(),
                    aio_config=self.aio_config(),
                    gradient_accumulation_dtype=gradient_accumulation_dtype,
                    model_dtype=model_dtype,
                    communication_data_type=self.communication_data_type,
                    torch_autocast_enabled=self.torch_autocast_enabled(),
                    torch_autocast_dtype=self.torch_autocast_dtype(),
                    fp16_master_weights_and_gradients=self.fp16_master_weights_and_gradients(),
                    bf16_master_weights_and_gradients=self.bf16_master_weights_and_gradients(),
                    bf16_optimizer_states=self.bf16_optimizer_states(),
                    zero_hpz_partition_size=self.zero_hpz_partition_size(),
                    zero_quantized_weights=self.zero_quantized_weights(),
                    zero_quantized_nontrainable_weights=self.zero_quantized_nontrainable_weights(),
                    zero_module_granularity_threshold=self.zero_module_granularity_threshold(),
                    log_trace_cache_warnings=self.zero_log_trace_cache_warnings(),
                    enable_sanity_checks=self.is_sanity_checks_enabled(),
                    cpuadam_cores_perc=self.cpuadam_cores_perc(),
                    save_muon_momentum_buffer_in_memory=self.zero_save_muon_momentum_buffer_in_memory(),
                )

        else:
            raise NotImplementedError("ZeRO stage {} not implemented".format(zero_stage))

        return optimizer

    @staticmethod
    def is_map_style_dataset(obj):
        return hasattr(obj, "__getitem__") and hasattr(obj, "__len__")

    @staticmethod
    def is_iterable_style_dataset(obj):
        return isinstance(obj, torch.utils.data.IterableDataset)  # hasattr(obj, "__iter__") should work as well

    def dataloader_drop_last(self):
        return self._config.dataloader_drop_last

    def was_step_applied(self) -> bool:
        """Returns True if the latest ``step()`` produced in parameter updates.
        Note that a ``False`` return is not an error condition. Steps are frequently
        no-ops, such as between gradient accumulation boundaries or when overflows
        occur.
        Returns:
            bool: Whether the latest ``step()`` modified model parameters.
        """
        return self._step_applied

    def deepspeed_io(self,
                     dataset,
                     batch_size=None,
                     route=ROUTE_TRAIN,
                     pin_memory=True,
                     data_sampler=None,
                     collate_fn=None,
                     num_local_io_workers=None):
        if not (self.is_map_style_dataset(dataset) or self.is_iterable_style_dataset(dataset)):
            raise ValueError("Training data must be a torch Dataset")

        if batch_size is None:
            batch_size = self.train_micro_batch_size_per_gpu()

        if collate_fn is None:
            collate_fn = self.collate_fn

        # Currently we only use timer in train route
        deepspeed_io_timer = None
        if route == ROUTE_TRAIN:
            deepspeed_io_timer = self.tput_timer

        # If mpu is provided, forward world size and parallel rank to sampler.
        data_parallel_world_size = self.dp_world_size
        data_parallel_rank = self.global_rank
        if self.mpu is not None:
            data_parallel_world_size = self.mpu.get_data_parallel_world_size()
            data_parallel_rank = self.mpu.get_data_parallel_rank()
        elif self.mesh_device is not None:
            # The ranks of a sequence parallel group must load the same samples.
            data_parallel_rank = dist.get_rank(group=self.mesh_device.get_group(mesh_dim="data_parallel"))

        if data_sampler is None and (route == ROUTE_PREDICT or route == ROUTE_EVAL):
            data_sampler = torch.utils.data.DistributedSampler(
                dataset,
                num_replicas=data_parallel_world_size,
                rank=data_parallel_rank,
                shuffle=False,
            )

        deepspeed_dataloader_config = {}
        if self.curriculum_learning_enabled():
            deepspeed_dataloader_config = {
                CURRICULUM_LEARNING: self.curriculum_learning_enabled(),
                DATA_EFFICIENCY: self.data_efficiency_config(),
                DATA_PARALLEL_GROUP: self.data_parallel_group,
                GRADIENT_ACCUMULATION_STEPS: self.gradient_accumulation_steps(),
                GLOBAL_RANK: self.global_rank,
                DATA_SAMPLING_NUM_WORKERS: self.data_sampling_config()[DATA_SAMPLING_NUM_WORKERS]
            }
        return DeepSpeedDataLoader(dataset=dataset,
                                   batch_size=batch_size,
                                   pin_memory=pin_memory,
                                   collate_fn=collate_fn,
                                   local_rank=self.local_rank,
                                   tput_timer=deepspeed_io_timer,
                                   num_local_io_workers=num_local_io_workers,
                                   data_sampler=data_sampler,
                                   data_parallel_world_size=data_parallel_world_size,
                                   data_parallel_rank=data_parallel_rank,
                                   dataloader_drop_last=self.dataloader_drop_last(),
                                   deepspeed_dataloader_config=deepspeed_dataloader_config)

    def train(self, mode=True):
        r""""""

        self.warn_unscaled_loss = True
        self.module.train(mode)

    def eval(self):
        r""""""

        self.warn_unscaled_loss = True
        self.module.train(False)

    def _scale_loss_by_gas(self, prescaled_loss, eval_micro_batches=None):
        # In pipeline evaluation, there is an option to use different micro-bs, which creates different number of
        # micro batches, thus the training gas, is not valid in this case. need to use the number of eval_micro_batches
        scaling_factor = self.gradient_accumulation_steps() if eval_micro_batches is None else eval_micro_batches
        if isinstance(prescaled_loss, torch.Tensor):
            scaled_loss = prescaled_loss / scaling_factor
        elif isinstance(prescaled_loss, tuple) or isinstance(prescaled_loss, list):
            scaled_loss = []
            for l in prescaled_loss:
                if isinstance(l, torch.Tensor):
                    scaled_loss.append(l / scaling_factor)
                else:
                    scaled_loss.append(l)
        else:
            scaled_loss = prescaled_loss
            if self.warn_unscaled_loss:
                logger.warning(f"DeepSpeed unable to scale loss because of type: {type(prescaled_loss)}")
                self.warn_unscaled_loss = False

        return scaled_loss

    def _create_module_forward_pre_hook(self):

        def _module_forward_pre_hook(module, inputs, kwargs):
            return self._forward_prologue(inputs, kwargs)

        return self.module.register_forward_pre_hook(_module_forward_pre_hook, prepend=False, with_kwargs=True)

    def _create_module_forward_post_hook(self):

        def _module_forward_post_hook(module, input, output):
            self._forward_epilogue()

        return self.module.register_forward_hook(_module_forward_post_hook)

    def _forward_prologue(self, inputs, kwargs):
        return_modified = False

        if not self.autotuning_profile_model_info():
            see_memory_usage("Engine before forward", force=self.memory_breakdown())

        flops_profiler_active = (self.flops_profiler_enabled()
                                 and self.global_steps == self.flops_profiler_profile_step() and self.global_rank == 0)

        if flops_profiler_active:
            self.flops_profiler.start_profile(ignore_list=None)

        if self.module.training and self.random_ltd_enabled():
            self.random_ltd_scheduler.update_seq(self.global_steps)

        self._start_timers(self.engine_timers.forward_timers)

        if self.zero_optimization_partition_weights():
            # Enable automated discovery of external parameters by indicating that
            # we are in a forward pass.
            for module in self.module.modules():
                ensure_zero_ordered_dict(module)
                module._parameters._in_forward = True

        if self.fp16_auto_cast():
            inputs = self._cast_inputs_half(inputs)
            return_modified = True

        if return_modified:
            return inputs, kwargs

    def _forward_epilogue(self):
        if self.zero_optimization_partition_weights():
            # Disable automated discovery of external parameters
            for module in self.module.modules():
                if isinstance(module._parameters, ZeROOrderedDict):
                    module._parameters._in_forward = False

        self._stop_timers(self.engine_timers.forward_timers)

        flops_profiler_active = (self.flops_profiler_enabled()
                                 and self.global_steps == self.flops_profiler_profile_step() and self.global_rank == 0)

        if flops_profiler_active:
            self.flops_profiler.stop_profile()

        if not self.autotuning_profile_model_info():
            see_memory_usage("Engine after forward", force=self.memory_breakdown())

    @instrument_w_nvtx
    def forward(self, *inputs, **kwargs):
        r"""Execute forward propagation
        Arguments:
            *inputs: Variable length input list
            **kwargs: variable length keyword arguments
        """
        # Clear the backward seen flag at the start of each forward pass.
        # This is used to track multiple gradient hook phases with reentrant checkpointing.
        if isinstance(self.optimizer, ZeROOptimizer):
            self.optimizer.clear_backward_seen_flag()

        if self.autotuning_profile_model_info():
            ma = get_ma_status()

        if self.is_deepcompile_enabled() and not self.is_deepcompile_active() and not self.is_compiled:
            log_dist_once(
                "DeepCompile is enabled but engine.compile() has not been called; executing without DeepCompile until compile() runs.",
                ranks=[0])

        if self.is_deepcompile_active() and hasattr(self, "launch_compile_passes"):
            # We can't have this in forward prologue as the compiler compiles hooks including the forward prologue.
            self.launch_compile_passes(self.global_steps)

        with deepcompile_z3_forward_context(self) as z3_eager_fallback, autocast_if_enabled(self):
            loss = self.module(*inputs, **kwargs)

        forward_graph_id = None

        def backward_prologue():
            self._backward_prologue()
            if z3_eager_fallback is not None and forward_graph_id is not None:
                z3_eager_fallback.record_backward_start(forward_graph_id)

        # Register output backward hooks
        # preprocess_once_fn is called for preprocessing
        # preprocess_per_tensor_fn scales a tensor for gradient accumulation
        hook_manager = register_output_backward_hooks(loss,
                                                      preprocess_once_fn=backward_prologue,
                                                      preprocess_per_tensor_fn=self._backward_prologue_per_tensor)
        if z3_eager_fallback is not None and hook_manager.hook_handles:
            forward_graph_id = z3_eager_fallback.record_forward_graph()

        if self.autotuning_profile_model_info():
            activation_mem = get_ma_status() - ma
            self.autotuning_model_info["activation_mem_per_gpu"] = activation_mem
            print_json_dist(self.autotuning_model_info, [0], path=self.autotuning_model_info_path())
            exit()

        return loss

    def _cast_inputs_half(self, inputs):
        if isinstance(inputs, (list, tuple)):
            new_inputs = []
            for v in inputs:
                new_inputs.append(self._cast_inputs_half(v))
            return inputs.__class__(new_inputs)
        elif isinstance(inputs, dict):
            new_inputs = {}
            for k, v in inputs.items():
                new_inputs[k] = self._cast_inputs_half(v)
            return new_inputs
        elif hasattr(inputs, 'half') and inputs.is_floating_point():
            return inputs.half()
        else:
            return inputs

    def print_forward_breakdown(self, fwd_time):
        gate_time = 0.0
        moe_time = 0.0
        falltoall = 0.0
        salltoall = 0.0

        for gate in self.gate_modules:
            gate_time += gate.gate_time

        for l in self.moe_layers:
            moe_time += l.time_moe
            falltoall += l.time_falltoall
            salltoall += l.time_salltoall

        # TODO: Allreduce/average them across ranks for more accurate timing.

        log_dist(
            f"time (ms) | fwd: {fwd_time:.2f} (fwd_moe: {moe_time:.2f}, 1st_a2a: {falltoall:.2f}, 2nd_a2a: {salltoall:.2f}, top_k: {gate_time:.2f})",
            ranks=[0])

    @instrument_w_nvtx
    def allreduce_gradients(self, bucket_size=MEMORY_OPT_ALLREDUCE_SIZE):
        # Skip gradient reduction when DeepCompile is enabled
        # DeepCompile handles its own gradient reduction through compiled graph operations
        if self.is_deepcompile_active() and not self.uses_parallelization_pass_only():
            return

        # Pass (PP) gas boundary flag to optimizer (required for zero)
        if hasattr(self.optimizer, "set_gradient_accumulation_boundary"):
            self.optimizer.set_gradient_accumulation_boundary(self.is_gradient_accumulation_boundary())
        if self.is_gradient_accumulation_boundary():
            self._reduce_autoep_folding_tp_replicated_gradients()
        # ZeRO stage >= 2 communicates during non gradient accumulation boundaries as well
        if self.zero_optimization_partition_gradients():
            self.optimizer.overlapping_partition_gradients_reduce_epilogue()

        # Communicate only at gradient accumulation boundaries
        elif self.is_gradient_accumulation_boundary():
            if self.zero_optimization_stage() == ZeroStageEnum.optimizer_states and hasattr(
                    self.optimizer, 'reduce_gradients'):
                self.optimizer.reduce_gradients(pipeline_parallel=self.pipeline_parallelism)
            else:
                grads = None
                self.buffered_allreduce_fallback(grads=grads, elements_per_buffer=bucket_size)
        elif self.zenflow:
            self.optimizer.reduce_gradients(pipeline_parallel=self.pipeline_parallelism)

    def _reduce_autoep_folding_tp_replicated_gradients(self):
        folding_spec = getattr(self, "_autoep_folding_spec", None)
        if folding_spec is None or folding_spec.tp_size <= 1 or not dist.is_initialized():
            return
        # ZeRO-2 and ZeRO-3 correct each gradient in their reduce hooks. A ZeRO-3 gradient still
        # waiting in the reduce bucket has been corrected already, and correcting it again here
        # would divide a routed-expert gradient by the TP size twice.
        if (isinstance(self.optimizer, ZeROOptimizer)
                and getattr(self.optimizer, "autoep_folding_tp_group", None) is not None and
            (getattr(self.optimizer, "partition_gradients", False) or self.zero_optimization_partition_weights())):
            return
        tp_group = groups.get_tensor_model_parallel_group()
        if tp_group is None:
            return

        for param_name, param in self.module.named_parameters():
            if not param.requires_grad or param.grad is None:
                continue
            if is_autoep_folding_gradient_corrected(param):
                clear_autoep_folding_gradient_corrected(param)
                continue
            reduce_autoep_folding_gradient(folding_spec, param, param.grad, tp_group=tp_group, param_name=param_name)

    def _check_autotp_frozen_replicated_params(self):
        # A replicated parameter frozen at initialize got no tensor-parallel gradient all-reduce, so
        # training it now would let the ranks drift apart silently instead of failing.
        unfrozen = [
            name for name, param in getattr(self, "_autotp_frozen_replicated_params", ()) if param.requires_grad
        ]
        if unfrozen:
            raise RuntimeError(f"AutoTP replicated parameters {unfrozen} were frozen at deepspeed.initialize and "
                               "have no tensor-parallel gradient all-reduce. Set requires_grad before "
                               "deepspeed.initialize instead of unfreezing them afterwards.")

    def _compute_replicated_kv_gradient_is_local(self):
        # The fallback and the deferral gate must agree on whether param.grad is cumulative.
        stage = self.zero_optimization_stage()
        optimizer = self.optimizer
        if stage == ZeroStageEnum.disabled:
            return not isinstance(optimizer, BF16_Optimizer) and not self.zero_use_cpu_optimizer()
        return (stage == ZeroStageEnum.optimizer_states and isinstance(optimizer, DeepSpeedZeroOptimizer)
                and not getattr(optimizer, "use_grad_accum_attribute", True) and not self.zero_use_cpu_optimizer()
                and not self.zenflow)

    def _backward_prologue(self):
        if is_functorch_transforming():
            return
        self._start_timers(self.engine_timers.backward_timers)
        self._check_autotp_frozen_replicated_params()

        if self._replicated_kv_reducers:
            # Deferral is safe only when the whole window stays in param.grad. ZeRO-1 with a
            # separate accumulation buffer, BF16_Optimizer, CPU/NVMe offload, and ZeRO-2/3
            # move or reduce each micro-batch's gradient; no_sync and coalesced reduction delay
            # the engine's own reduction. Latch the decision per actual accumulation boundary:
            # mixing paths double-counts, and manual windows need not align with the configured
            # accumulation length. The fallback reuses this signal; tensor identity is not enough.
            is_boundary = self.is_gradient_accumulation_boundary()
            window = self._replicated_kv_boundaries
            if window != self._replicated_kv_window:
                self._replicated_kv_window = window
                gradient_is_local = self._compute_replicated_kv_gradient_is_local()
                self._replicated_kv_window_defer = (gradient_is_local and self.gradient_accumulation_steps() > 1
                                                    and self.managed_gradient_accumulation()
                                                    and not self.inside_no_sync_ctxt and not self.pipeline_parallelism)
                self._replicated_kv_gradient_is_local = gradient_is_local
            defer_allowed = self._replicated_kv_window_defer and not self._inside_coalesce_grad_reduction
            gradient_accumulates = (self._replicated_kv_gradient_is_local or self._inside_coalesce_grad_reduction)
            for reducer in self._replicated_kv_reducers:
                reducer.set_accumulation_state(is_boundary, defer_allowed, gradient_accumulates)
            if is_boundary:
                self._replicated_kv_boundaries += 1

        # When necessary internal APIs are not available, we disable direct calls to tensor.backward()
        # and limit to engine.backward(loss) only.
        if not self._support_torch_style_backward and not self._running_engine_backward:
            raise RuntimeError("Direct calls to tensor.backward() are not supported in this configuration. "
                               "This occurs when either: (1) your PyTorch version lacks required internal APIs, "
                               "or (2) using ZeRO stage 0. "
                               "Please use engine.backward(loss) instead.")

        see_memory_usage("Engine before backward", force=self.memory_breakdown())

        # The backward that closes an accumulation window must return every staged expert weight gradient.
        for dw_staging in getattr(self, "_autoep_dw_stagings", ()):
            dw_staging.flush_on_stage = self.is_gradient_accumulation_boundary()

        if self.is_deepcompile_active() and not self.uses_parallelization_pass_only():
            deepcompile_backward_prologue(self.is_gradient_accumulation_boundary())

        if isinstance(self.optimizer, ZeROOptimizer):
            self.optimizer.backward_prologue()
            self.optimizer.enter_backward()
            self.optimizer.queue_post_backward_callback()

        if self.zenflow and self.auto_update:
            self.optimizer.zenflow_state ^= 1

        if self.zero_optimization():
            self.optimizer.set_gradient_accumulation_boundary(self.is_gradient_accumulation_boundary())

        self._start_timers(self.engine_timers.backward_inner_timers)

    def _backward_epilogue(self):
        self._stop_timers(self.engine_timers.backward_inner_timers)
        self._start_timers(self.engine_timers.backward_reduce_timers)
        # BF16_Optimizer (without immediate_grad_update) accumulates low
        # precision grads into a separate fp32 buffer in backward_epilogue().
        # Run it before allreduce so the boundary microbatch is reduced.
        bf16_optimizer = isinstance(self.optimizer, BF16_Optimizer)
        if bf16_optimizer:
            self.optimizer.backward_epilogue()

        if self.enable_backward_allreduce and not self.inside_no_sync_ctxt:
            # Traditional code path that allreduces the module parameter grads
            self.allreduce_gradients()

        if isinstance(self.optimizer, ZeROOptimizer):
            if not bf16_optimizer:
                self.optimizer.backward_epilogue()
            self.optimizer.exit_backward()

        if self.is_deepcompile_active() and not self.uses_parallelization_pass_only():
            deepcompile_backward_epilogue()

        see_memory_usage("Engine after backward", force=self.memory_breakdown())
        self._stop_timers(self.engine_timers.backward_reduce_timers)
        self._stop_timers(self.engine_timers.backward_timers)

    def _backward_prologue_per_tensor(self, grad):
        if is_functorch_transforming():
            return grad
        graph_loss_scaled = _ENGINE_BACKWARD_GRAPH_TRACKER.is_current_graph_registered()
        if graph_loss_scaled:
            return grad
        if grad is not None:
            return grad / self.gradient_accumulation_steps()
        return grad

    def _backward_post_hook(self):
        if is_functorch_transforming():
            return
        if not self._running_engine_backward:
            # An interrupted engine.backward() leaves the ZeRO backward depth active. The next
            # direct backward must not run an epilogue over that incomplete reduction state.
            if isinstance(self.optimizer, ZeROOptimizer) and self.optimizer._backward_active_depth > 1:
                return

            # Check if loss scaling was required but not applied
            needs_scaler = False
            if isinstance(self.optimizer, ZeROOptimizer):
                needs_scaler = self.optimizer.needs_scaler()
            elif self.torch_autocast_z0_gradscaler is not None:
                needs_scaler = True

            if needs_scaler and not self._manual_backward_expected:
                # User called backward() directly without using engine.scale() or engine.backward()
                error_msg = ("Loss scaling is required for this configuration, but backward() was called "
                             "directly without scaling the loss. Please use one of the following:"
                             " 1. engine.backward(loss)"
                             " 2. engine.scale(loss).backward()")
                raise RuntimeError(error_msg)

            # Clear the flag for next backward
            self._manual_backward_expected = False

            self._backward_epilogue()

    @contextmanager
    def no_sync(self):
        r"""
            Context manager to disable gradient reduction during backward pass.
            This context manager has the following effects on other DeepSpeed features:
            1. Incompatible with ZeRO stage 2/3 which rely on reduction for gradient partitioning.
            2. It is illegal to call engine.step() within the context manager.
            3. Tracking of gradient accumulation steps is disabled.
        """
        assert not self.zero_optimization_partition_gradients(), \
        f"no_sync context manager is incompatible with gradient partitioning logic of ZeRO stage {self.zero_optimization_stage()}"

        assert not self.inside_no_sync_ctxt, "no_sync context manager reentry is unsupported"

        self.inside_no_sync_ctxt = True
        try:
            yield
        finally:
            self.inside_no_sync_ctxt = False

    @contextmanager
    def coalesce_grad_reduction(self):
        r"""Coalesce ZeRO 1/2/3 gradient reduction across multiple engine.backward()
        calls. One with-block == one optimizer step: every backward inside
        leaves grads locally on params, and the flush on exit issues a single
        reduction pass that populates averaged_gradients for the next step().

        Constraints:
            - engine.step() inside the block raises.
            - Reentry / nesting with engine.no_sync() raises.
            - Do not span multiple gradient_accumulation_steps with multiple
              with-blocks; the flush overwrites averaged_gradients each exit.

        Unsupported (NotImplementedError): ZeRO stage 0, BF16/FP16_Optimizer
        wrappers, PipelineModule. Also requires managed_gradient_accumulation=True.
        """
        assert self.managed_gradient_accumulation(), \
            "coalesce_grad_reduction is not supported with managed_gradient_accumulation=False; " \
            "the caller already owns the accumulation boundary via step()"
        stage = self.zero_optimization_stage()
        if stage not in (ZeroStageEnum.optimizer_states, ZeroStageEnum.gradients, ZeroStageEnum.weights):
            raise NotImplementedError(f"coalesce_grad_reduction requires ZeRO stage 1/2/3, got stage {int(stage)}")
        if self.pipeline_parallelism:
            raise NotImplementedError("coalesce_grad_reduction is not supported under pipeline parallelism")
        optimizer = self.optimizer
        if not hasattr(optimizer, "_coalesce_grad_reduction"):
            # BF16_Optimizer / FP16_Optimizer route grads through their own
            # backward_epilogue path, bypassing DeepSpeedZeroOptimizer's
            # per-param hooks that this context relies on.
            raise NotImplementedError(
                f"coalesce_grad_reduction does not yet support optimizer wrapper {type(optimizer).__name__}")
        assert not self.inside_no_sync_ctxt, \
            "coalesce_grad_reduction cannot be nested inside another no_sync context"

        # Engine boundary is the source of truth; optimizer's copy is overwritten
        # by _backward_prologue from the engine value on each backward, so we
        # only need to save/restore the engine flag.
        saved_engine_boundary = self._is_gradient_accumulation_boundary
        self.inside_no_sync_ctxt = True
        self._inside_coalesce_grad_reduction = True
        optimizer._coalesce_grad_reduction = True
        try:
            yield
        finally:
            # Reset _coalesce_grad_reduction BEFORE the flush so the reducer calls
            # we drive in the flush helpers do NOT short-circuit at our guard
            # in process_gradients / reduce_ready_partitions_and_remove_grads.
            optimizer._coalesce_grad_reduction = False
            self.inside_no_sync_ctxt = False
            self._inside_coalesce_grad_reduction = False
            self._is_gradient_accumulation_boundary = True
            optimizer.set_gradient_accumulation_boundary(True)
            try:
                # Drive a single reduction pass over locally accumulated grads.
                # Iterate explicitly (rather than calling reduce_gradients) so
                # the path works regardless of overlap_comm / contiguous_gradients,
                # both of which alter reduce_gradients's control flow.
                if stage == ZeroStageEnum.weights:
                    self._flush_coalesced_reduction_zero3(optimizer)
                else:
                    self._flush_coalesced_reduction_zero12(optimizer)
            finally:
                self._is_gradient_accumulation_boundary = saved_engine_boundary

    def _flush_coalesced_reduction_zero12(self, optimizer):
        # Quiesce the reduction stream before re-entering it (overlap_comm uses
        # a separate stream + double-buffered ipg bucket). Without this the
        # bucket.index swap in reduce_independent_p_g_buckets_and_remove_grads
        # may race against the previous step's residual reduction.
        if getattr(optimizer, "overlap_comm", False) and hasattr(optimizer, "reduction_stream"):
            if not get_accelerator().resolves_data_dependency():
                optimizer.reduction_stream.synchronize()
        # Ensure ipg bucket buffers exist (process_gradients normally allocates
        # them via setup_buckets, but we suppressed it during coalesce period).
        # Note: micro_step_id increments by 1 here for the whole coalesce block,
        # which is fine -- copy_grads_in_partition's accumulate condition uses
        # micro_step_id > 0 OR not boundary, and we force boundary=True.
        optimizer.setup_buckets()
        for i, group in enumerate(optimizer.bit16_groups):
            for param in group:
                if not param.requires_grad:
                    continue
                # use_grad_accum_attribute=True parks the accumulated grad in
                # param.grad_accum instead of param.grad (backward_epilogue
                # routes it there each microbatch). get_gradient_for_reduction
                # returns the right one for both modes.
                if optimizer.get_gradient_for_reduction(param) is None:
                    continue
                optimizer.reduce_ready_partitions_and_remove_grads(param, i)
        optimizer.overlapping_partition_gradients_reduce_epilogue()

    def _flush_coalesced_reduction_zero3(self, optimizer):
        # Leaf-module unused-param zero-fill (stage3.py:1336-1337) runs from
        # the leaf module's own backward hook, BEFORE the reducer call we
        # suppress. So by flush time the leaf params already have grads (real
        # or zero-filled) populated by the hook regardless of _coalesce_grad_reduction.
        for group in optimizer.fp16_groups:
            for param in group:
                if param.requires_grad and param.grad is not None:
                    optimizer.reduce_ready_partitions_and_remove_grads(param)
        optimizer.independent_gradient_partition_epilogue()

    def scale(self, loss):
        r"""Apply loss scaler for manual backward pass.

        Use this method when calling loss.backward() directly instead of engine.backward().
        This applies the appropriate loss scaler for mixed precision training, allowing you
        to manually control the backward pass while still benefiting from DeepSpeed's
        gradient scaling functionality.

        Example::

            output = engine(input)
            loss = criterion(output, target)
            scaled_loss = engine.scale(loss)
            scaled_loss.backward()  # Manual backward call
            engine.step()

        Arguments:
            loss: Scalar loss tensor to be scaled

        Returns:
            Scaled loss tensor ready for .backward() call

        Raises:
            AssertionError: If loss is not a scalar tensor with grad_fn, or if no optimizer
                           is configured.
        """
        assert self.optimizer is not None and not isinstance(self.optimizer, DummyOptim), \
            "must provide optimizer during init in order to use scale"
        assert maybe_loss_for_backward(loss), \
            "loss must be a scalar tensor with grad_fn. For non-scalar tensors, use tensor.backward(grad)"

        # Apply loss scaler based on optimizer type
        scaled_loss = loss
        if isinstance(self.optimizer, ZeROOptimizer):
            scaled_loss = self.optimizer.scale_if_loss(scaled_loss)
        elif self.torch_autocast_z0_gradscaler:
            scaled_loss = self.torch_autocast_z0_gradscaler.scale(scaled_loss)

        # Mark that scale() was called for validation in backward hook
        self._manual_backward_expected = True

        return scaled_loss

    @instrument_w_nvtx
    def backward(self, loss, retain_graph=False, scale_wrt_gas=True):
        r"""Execute backward pass on the loss
        Arguments:
            loss: Torch tensor on which to execute backward propagation
            retain_graph: bool, default: false
                forward on user defined choice of retain_graph
            scale_wrt_gas: bool, default: true
                whether to scale gradients and return value by gradient accumulation steps

        With ``managed_gradient_accumulation=false``, ``backward()`` only accumulates
        gradients locally (it does not trigger the accumulation-boundary reduction); the
        reduction and optimizer update happen in ``step()``.
        """
        assert self.optimizer is not None and not isinstance(self.optimizer, DummyOptim), \
            "must provide optimizer during init in order to use backward"
        assert maybe_loss_for_backward(
            loss), "loss must be a scalar tensor. If you need to pass output gradients, backward() of output tensors"

        with self._running_engine_backward_lock:
            self._running_engine_backward_count += 1
            self._running_engine_backward = True
        engine_backward_graph_state = _ENGINE_BACKWARD_GRAPH_TRACKER.new_state()
        engine_backward_graph_hook = None
        try:
            # Unmanaged mode: count this backward so step() can advance global_samples by the actual micro-batch count.
            if not self.managed_gradient_accumulation():
                self._unmanaged_backward_count += 1

            # Set flag to prevent hooks from firing (we'll manually call prologue/epilogue)
            backward_kwargs = {"retain_graph": retain_graph}

            # fp32 copy for the monitor, divided by gas only after the cast so low precision losses do not underflow
            monitor_loss = None
            if self.monitor.enabled:
                monitor_loss = loss.detach().float().mean()
                if scale_wrt_gas:
                    monitor_loss = monitor_loss / self.gradient_accumulation_steps()

            loss = loss / self.gradient_accumulation_steps() if scale_wrt_gas else loss
            gas_scaled_loss = loss

            # TODO: handle these scaling with direct calls to loss.backward()
            if isinstance(self.optimizer, ZeROOptimizer):
                loss = self.optimizer.scale_if_loss(loss)
            elif self.torch_autocast_z0_gradscaler:
                loss = self.torch_autocast_z0_gradscaler.scale(loss)

            if loss.requires_grad:
                engine_backward_graph_hook = loss.register_hook(
                    lambda grad: _ENGINE_BACKWARD_GRAPH_TRACKER.register_current_graph(
                        grad, engine_backward_graph_state))

            with compiled_autograd(self._is_compiled_autograd_enabled, self._compile_kwargs):
                loss.backward(**backward_kwargs)

                # backward_epilogue is not called in a hook when self._support_torch_style_backward is False
                self._backward_epilogue()

            # Summed over the micro-batches of a step and reported as train_loss in step().
            # Added only after a successful backward.
            if monitor_loss is not None:
                self.losses = monitor_loss if self.losses is None else self.losses + monitor_loss

            return gas_scaled_loss
        finally:
            if engine_backward_graph_hook is not None:
                engine_backward_graph_hook.remove()
            _ENGINE_BACKWARD_GRAPH_TRACKER.unregister(engine_backward_graph_state)
            with self._running_engine_backward_lock:
                self._running_engine_backward_count -= 1
                self._running_engine_backward = self._running_engine_backward_count > 0

    def is_gradient_accumulation_boundary(self):
        """
        Query whether the current micro-batch is at the boundary of
        gradient accumulation, and thus will trigger gradient reductions and
        an optimizer step.

        In managed gradient accumulation (default), the result is driven by the internal
        micro-step counter. With ``managed_gradient_accumulation=false``, it is ``True``
        only while ``step()`` runs, since that call is the caller-owned boundary.

        Returns:
            bool: if the current step is a gradient accumulation boundary.

        """
        if self._is_gradient_accumulation_boundary is None:
            if not self.managed_gradient_accumulation():
                # Unmanaged mode: step() is the accumulation boundary (set only while step() runs).
                return self._running_engine_step
            if self.zenflow:
                return self._is_zenflow_update_boundary()
            else:
                return (self.micro_steps + 1) % self.gradient_accumulation_steps() == 0
        else:
            return self._is_gradient_accumulation_boundary

    def set_gradient_accumulation_boundary(self, is_boundary):
        """
        Manually overrides the DeepSpeed engine's gradient accumulation boundary state, this is an optional
        feature and should be used with care. The state should be set before to the intended
        value before each forward/backward. The final forward/backward should have the
        boundary state set to True. This style allows client code to only call engine.step() once after all
        the gradient accumulation passes are complete. See example below:
        .. code-block:: python
        engine.set_gradient_accumulation_boundary(False)
        for _ in range(gradient_accumulation_steps - 1):
            micro_batch = next(data_loader)
            loss = engine(micro_batch)
            engine.backward(loss)
        engine.set_gradient_accumulation_boundary(True)
        micro_batch = next(data_loader)
        loss = engine(micro_batch)
        engine.backward(loss)
        engine.step()
        Arguments:
            is_boundary (bool): are we at a gradient accumulation boundary or not?
        """
        assert self.managed_gradient_accumulation(), \
            "set_gradient_accumulation_boundary() is not supported with managed_gradient_accumulation=False; " \
            "the caller owns the boundary by calling step()"
        self._is_gradient_accumulation_boundary = is_boundary
        if hasattr(self.optimizer, "set_gradient_accumulation_boundary"):
            self.optimizer.set_gradient_accumulation_boundary(is_boundary)

    def zero_grad(self):
        """
        Zero parameter grads.
        """
        for param_name, param in self.module.named_parameters():
            param.grad = None

    def clip_fp32_gradients(self):
        return clip_grad_norm_(parameters=self.module.parameters(),
                               max_norm=self.gradient_clipping(),
                               mpu=self.mpu,
                               data_parallel_group=self.data_parallel_group)

    def _take_model_step(self, lr_kwargs):
        if self.gradient_clipping() > 0.0:
            if self.torch_autocast_z0_gradscaler:
                # Unscale for gradient clipping
                self.torch_autocast_z0_gradscaler.unscale_(self.optimizer)
            if not (self.fp16_enabled() or self.bfloat16_enabled() or self.zero_optimization()):
                # fp32 ZeRO-0 has no DeepSpeed optimizer wrapper to record the norm, so keep the one clipping computed
                self._global_grad_norm = self.clip_fp32_gradients()
        if self.torch_autocast_z0_gradscaler:
            self.torch_autocast_z0_gradscaler.step(self.optimizer)
            self.torch_autocast_z0_gradscaler.update()
        else:
            self.optimizer.step()

        if hasattr(self.optimizer, '_global_grad_norm'):
            self._global_grad_norm = self.optimizer._global_grad_norm

        # zero grad in basic optimizer could be unreliable and may not exhibit
        # the behavior that we want
        if self.bfloat16_enabled():
            # TODO: Temporary until bf16_optimizer and zero_optimizer are integrated
            if hasattr(self.optimizer, "zero_grad"):
                self.optimizer.zero_grad()
            else:
                self.zero_grad()
        elif self.zero_optimization() or self.fp16_enabled():
            self.optimizer.zero_grad()
        else:
            self.zero_grad()

        # Check overflow here since in DS fp16 optimizer, the overflow is updated in above step() function.
        overflow = False
        if hasattr(self.optimizer, "overflow"):
            overflow = self.optimizer.overflow
        self._step_applied = not overflow

        if overflow:
            self.skipped_steps += 1
        else:
            if self.lr_scheduler is not None:
                try:
                    self.lr_scheduler.step(**(lr_kwargs or {}))
                except TypeError:
                    # XXX Hack to work with Megatron 2.0 and DeepSpeed pipelines.
                    # We don't currently have a way to specify lr_kwargs from
                    # pipe_engine.train_batch()
                    self.lr_scheduler.step(self.train_batch_size())

        if self.steps_per_print() is not None:
            report_progress = self.global_rank == 0 if self.global_rank else True
            if report_progress and (self.global_steps + 1) % self.steps_per_print() == 0:
                self._report_progress(self.global_steps + 1)

        self.losses = None
        self.global_steps += 1
        if not self.managed_gradient_accumulation():
            # Caller owns the boundary: count actual micro-batches since last step(), not the fixed train_batch_size().
            samples_per_micro_batch = self.train_batch_size() // self.gradient_accumulation_steps()
            self.global_samples += samples_per_micro_batch * self._unmanaged_backward_count
            self._unmanaged_backward_count = 0
        else:
            self.global_samples += self.train_batch_size()

    def step(self, lr_kwargs=None):
        r"""Execute the weight update step after forward and backward propagation
        on effective_train_batch.

        In managed gradient accumulation (default), the optimizer update is applied only
        on the accumulation boundary tracked by the internal micro-step counter. With
        ``managed_gradient_accumulation=false``, every ``step()`` is the accumulation
        boundary: it finalizes the locally accumulated gradients and applies an update.
        """
        assert not self.inside_no_sync_ctxt, \
        "It is illegal to call Engine.step() inside no_sync context manager"

        see_memory_usage("Engine before step", force=self.memory_breakdown())

        # Check early because self.global_steps is incremented at some point here.
        # TODO: Delay self.global_steps increment until very end of this function.
        flops_profiler_active = self.flops_profiler_enabled(
        ) and self.global_steps == self.flops_profiler_profile_step() and self.global_rank == 0

        self._start_timers(self.engine_timers.step_timers)

        assert self.optimizer is not None and not isinstance(self.optimizer, DummyOptim), \
            "must provide optimizer during init in order to use step"

        report_progress = False

        self._step_applied = False  # assume False, will flip to True

        # Unmanaged mode: step() is the accumulation boundary.
        self._running_engine_step = True

        # Unmanaged boundary: stage 2/3 already reduced/partitioned per backward so only finalize (incl. offload); stage 0/1/DDP reduce here.
        if not self.managed_gradient_accumulation():
            if self.zero_optimization_partition_gradients():
                self.optimizer.finalize_gradient_accumulation_boundary()
            elif self.enable_backward_allreduce and not self.inside_no_sync_ctxt:
                self.allreduce_gradients()

        if self.zenflow:
            self.optimizer._sync_selective_optimizer_lr()
            if self.auto_update:
                self.update_interval += 1

        # Update the model when we reach gradient accumulation boundaries
        if self.is_gradient_accumulation_boundary():
            if self.checkpoint_engine.is_decoupled():
                self._commit_decoupled_checkpoint()

            if any(dw_staging.has_staged_rows for dw_staging in getattr(self, "_autoep_dw_stagings", ())):
                raise RuntimeError("Expert weight gradients are still staged at an optimizer step, which would "
                                   "apply them one step late. deferred_dw_flush_period needs the backward that "
                                   "closes each gradient accumulation window to run through the engine.")

            # Written before _take_model_step() resets self.losses and advances global_samples
            if self.monitor.enabled and self.global_rank == 0 and self.losses is not None:
                self.monitor.write_events([("Train/Samples/train_loss", self.losses.item(), self.global_samples)])

            self._take_model_step(lr_kwargs)

            report_progress = self.global_rank == 0 if self.global_rank else True

        if self.zenflow:
            self._zenflow_step(lr_kwargs)

        self.tput_timer.step(global_step=self.is_gradient_accumulation_boundary(), report_speed=report_progress)

        self._stop_timers(self.engine_timers.step_timers)

        # Log learning rate
        if self.monitor.enabled:
            if self.is_gradient_accumulation_boundary():
                if self.global_rank == 0:
                    self.summary_events = [("Train/Samples/lr", self.get_lr()[0], self.global_samples)]

                    loss_scale = self._get_optimizer_loss_scale() if self.fp16_enabled() else None
                    if loss_scale is not None:
                        self.summary_events.append((
                            "Train/Samples/loss_scale",
                            loss_scale,
                            self.global_samples,
                        ))

                    self.monitor.write_events(self.summary_events)

        # Check flops profiling
        if flops_profiler_active:
            if self.autotuning_enabled():
                self.flops = self.flops_profiler.get_total_flops() * 3
                self.fwd_duration = self.flops_profiler.get_total_duration()
            else:
                self.flops_profiler.print_model_profile(
                    profile_step=self.global_steps,
                    module_depth=self.flops_profiler_module_depth(),
                    top_modules=self.flops_profiler_top_modules(),
                    detailed=self.flops_profiler_detailed(),
                    output_file=self.flops_profiler_output_file(),
                )
            self.flops_profiler.end_profile()

        if self.autotuning_enabled() and self.global_steps == (self.autotuning_end_profile_step() + 1):
            self._autotuning_exit()

        if self.wall_clock_breakdown():
            # Update client accessible wall clock timers cache
            self._update_wall_clock_timers()

            # Log micro timing and reset
            self.timers.log(names=self.engine_timers.micro_timers, memory_breakdown=self.memory_breakdown())

        if self.wall_clock_breakdown() or self.flops_profiler_enabled():
            # Log global timing and reset
            if self.is_gradient_accumulation_boundary():
                if self.monitor.enabled:
                    self._write_monitor()

                if self.has_moe_layers:
                    fwd_time = self.timers(FORWARD_GLOBAL_TIMER).elapsed(reset=False)
                    self.print_forward_breakdown(fwd_time=fwd_time)

                self.timers.log(self.engine_timers.global_timers)

        self._running_engine_step = False
        self.micro_steps += 1
        see_memory_usage("Engine after step", force=self.memory_breakdown())

    def _start_timers(self, timer_names):
        for name in timer_names:
            self.timers(name).start()

    def _stop_timers(self, timer_names):
        record = self.is_gradient_accumulation_boundary() and \
            self.flops_profiler_enabled() and \
                (self.global_steps >= self.flops_profiler_profile_step())
        for name in timer_names:
            self.timers(name).stop(record=record)

    def _update_wall_clock_timers(self):
        self.engine_timers_cache = {}
        for name in self.engine_timers.active_timers():
            self.engine_timers_cache[name] = self.timers(name).elapsed_total(reset=False)

    def get_wall_clock_timers(self):
        r"""
            Return a dict snapshot of the Engine's wall clock timers.
        """
        return self.engine_timers_cache

    def _autotuning_exit(self):
        if self.global_rank == 0:
            msg = self.timers.get_mean([
                FORWARD_GLOBAL_TIMER,
                BACKWARD_GLOBAL_TIMER,
                STEP_GLOBAL_TIMER,
            ], reset=False)
            titer = 0.0
            titer += msg[FORWARD_GLOBAL_TIMER] if FORWARD_GLOBAL_TIMER in msg else 0
            titer += msg[BACKWARD_GLOBAL_TIMER] if BACKWARD_GLOBAL_TIMER in msg else 0
            titer += msg[STEP_GLOBAL_TIMER] if STEP_GLOBAL_TIMER in msg else 0
            titer *= self.gradient_accumulation_steps()
            msg["latency"] = titer
            msg["FLOPS_per_gpu"] = self.flops * 1_000_000 * self.gradient_accumulation_steps() / titer
            msg["throughput"] = self.train_batch_size() * 1_000_000 / \
                msg["latency"]
            print_json_dist(msg, [0], path=self.autotuning_metric_path())
            log_dist(
                f"Wrote metrics to {self.autotuning_metric_path()}, {os.path.abspath(self.autotuning_metric_path())}",
                ranks=[0])
            import atexit
            atexit.register(print, "Autotuning: done with running current ds config.")
        exit()

    def _write_monitor(self):
        if self.global_rank == 0:
            self.summary_events = [
                (
                    "Train/Samples/elapsed_time_ms_forward",
                    self.timers(FORWARD_GLOBAL_TIMER).elapsed_total(reset=False),
                    self.global_samples,
                ),
                (
                    "Train/Samples/elapsed_time_ms_backward",
                    self.timers(BACKWARD_GLOBAL_TIMER).elapsed_total(reset=False),
                    self.global_samples,
                ),
                (
                    "Train/Samples/elapsed_time_ms_backward_inner",
                    self.timers(BACKWARD_INNER_GLOBAL_TIMER).elapsed_total(reset=False),
                    self.global_samples,
                ),
                (
                    "Train/Samples/elapsed_time_ms_backward_allreduce",
                    self.timers(BACKWARD_REDUCE_GLOBAL_TIMER).elapsed_total(reset=False),
                    self.global_samples,
                ),
                (
                    "Train/Samples/elapsed_time_ms_step",
                    self.timers(STEP_GLOBAL_TIMER).elapsed_total(reset=False),
                    self.global_samples,
                ),
            ]
            self.monitor.write_events(self.summary_events)

    def _get_optimizer_param(self, param_name):
        result = []
        if not self.optimizer:
            return result
        for group in self.optimizer.param_groups:
            if param_name in group:
                result.append(group[param_name])
            else:
                result.append(0.0)
        return result

    def _get_optimizer_loss_scale(self):
        if not self.optimizer:
            return None
        if hasattr(self.optimizer, "loss_scale_config"):
            return self.optimizer.loss_scale_config.cur_scale
        return getattr(self.optimizer, "cur_scale", None)

    def get_lr(self):
        return self._get_optimizer_param("lr")

    def get_type(self):
        return self._get_optimizer_param("type")

    def get_mom(self):
        if self.optimizer_name() in ["SGD", "RMSprop"]:
            return self._get_optimizer_param("momentum")
        else:
            return self._get_optimizer_param("betas")

    def _report_progress(self, step):
        lr = self.get_lr()
        mom = self.get_mom()
        log_dist(f"step={step}, skipped={self.skipped_steps}, lr={lr}, mom={mom}", ranks=[0])

    def allreduce_bucket(self, bucket, dp_group, dp_world_size=None):
        tensor = self.flatten(bucket)

        tensor_to_allreduce = tensor

        if self.communication_data_type != tensor.dtype:
            tensor_to_allreduce = tensor.to(self.communication_data_type)

        if dp_world_size is None:
            dp_world_size = dist.get_world_size(group=dp_group)
        if not self.gradient_average:
            dist.all_reduce(tensor_to_allreduce, group=dp_group)
        elif self.postscale_gradients():
            if self.gradient_predivide_factor() != 1.0:
                tensor_to_allreduce.mul_(1.0 / self.gradient_predivide_factor())

            dist.all_reduce(tensor_to_allreduce, group=dp_group)
            if self.gradient_predivide_factor() != dp_world_size:
                tensor_to_allreduce.mul_(self.gradient_predivide_factor() / dp_world_size)
        else:
            tensor_to_allreduce.mul_(1. / dp_world_size)
            dist.all_reduce(tensor_to_allreduce, group=dp_group)

        if self.communication_data_type != tensor.dtype and tensor is not tensor_to_allreduce:
            tensor.copy_(tensor_to_allreduce)

        return tensor

    def allreduce_and_copy(self, small_bucket, dp_group, dp_world_size=None):
        allreduced = self.allreduce_bucket(small_bucket, dp_group, dp_world_size)
        for buf, synced in zip(small_bucket, self.unflatten(allreduced, small_bucket)):
            buf.copy_(synced)

    def allreduce_no_retain(self, bucket, dp_group, numel_per_bucket=500000000, dp_world_size=None):
        small_bucket = []
        numel = 0
        for tensor in bucket:
            small_bucket.append(tensor)
            numel = numel + tensor.numel()
            if numel > numel_per_bucket:
                self.allreduce_and_copy(small_bucket, dp_group, dp_world_size)
                small_bucket = []
                numel = 0
        if len(small_bucket) > 0:
            self.allreduce_and_copy(small_bucket, dp_group, dp_world_size)

    def _get_gradients_for_reduction(self):
        non_expert_grads = []
        expert_grads = {}
        if self.has_moe_layers:
            for key in self.expert_data_parallel_group.keys():
                expert_grads[key] = []

        for param in self.module.parameters():
            if not param.requires_grad:
                continue

            # Skip empty parameters (numel=0) as they contribute nothing to gradient reduction
            # and cause issues with flatten/unflatten operations
            if param.numel() == 0:
                continue

            if param.grad is None:
                # In cases where there is an imbalance of empty grads across
                # ranks we must create empty grads, this will ensure that every
                # rank is reducing the same size. In some cases it may make
                # sense in the future to support the ability to average not
                # w.r.t. world size but with a different value.
                param.grad = torch.zeros(param.size(), dtype=param.dtype, device=param.device)

            grad_data = param.grad.data
            if grad_data.is_sparse:
                # Call param.grad without data to avoid problem with setting of updated grads
                grad_data = SparseTensor(param.grad)

            if is_moe_param(param):
                expert_grads[param.group_name].append(grad_data)
            else:
                non_expert_grads.append(grad_data)

        return non_expert_grads, expert_grads

    def _reduce_non_expert_gradients(self, grads, elements_per_buffer):
        split_sparse_tensor_buckets, split_dense_tensor_buckets = split_half_float_double_sparse(grads)
        if self.pipeline_parallelism:
            dp_group = self.mpu.get_data_parallel_group()
            dp_world_size = dist.get_world_size(dp_group)
        else:
            dp_group = self.seq_data_parallel_group
            dp_world_size = dist.get_world_size(dp_group) / float(self.sequence_parallel_size)
        for _, sparse_bucket_tuple in enumerate(split_sparse_tensor_buckets):
            if sparse_bucket_tuple:
                bucket_type, sparse_bucket = sparse_bucket_tuple
                self.sparse_allreduce_no_retain(sparse_bucket, dp_group=dp_group, dp_world_size=dp_world_size)

        for _, dense_bucket_tuple in enumerate(split_dense_tensor_buckets):
            if dense_bucket_tuple:
                bucket_type, dense_bucket = dense_bucket_tuple
                self.allreduce_no_retain(dense_bucket,
                                         dp_group=dp_group,
                                         numel_per_bucket=elements_per_buffer,
                                         dp_world_size=dp_world_size)

    def _reduce_expert_gradients(self, expert_grads, elements_per_buffer):
        # to maintain the gradients value unaffected by ep_size setting,
        # utilize dp_world_size for allreduce average
        # Like the non-expert gradients: sum over the sequence-parallel ranks, average over data parallelism.
        dp_world_size = dist.get_world_size(self.seq_data_parallel_group) / float(self.sequence_parallel_size)
        for ep_name, expert_grads_group in expert_grads.items():
            ep_dp_group = groups._get_expert_data_parallel_group(ep_name)
            split_sparse_tensor_buckets, split_dense_tensor_buckets = split_half_float_double_sparse(
                expert_grads_group)

            for _, sparse_bucket_tuple in enumerate(split_sparse_tensor_buckets):
                if sparse_bucket_tuple:
                    bucket_type, sparse_bucket = sparse_bucket_tuple
                    self.sparse_allreduce_no_retain(sparse_bucket, dp_group=ep_dp_group, dp_world_size=dp_world_size)

            for _, dense_bucket_tuple in enumerate(split_dense_tensor_buckets):
                if dense_bucket_tuple:
                    bucket_type, dense_bucket = dense_bucket_tuple
                    # Separate between diff groups
                    self.allreduce_no_retain(dense_bucket,
                                             dp_group=ep_dp_group,
                                             numel_per_bucket=elements_per_buffer,
                                             dp_world_size=dp_world_size)

    def buffered_allreduce_fallback(self, grads=None, elements_per_buffer=500000000):
        if grads is None:
            if hasattr(self.optimizer, "get_grads_for_reduction"):
                # This is currently for BF16 optimizer
                non_expert_grads, expert_grads = self.optimizer.get_grads_for_reduction()
            else:
                non_expert_grads, expert_grads = self._get_gradients_for_reduction()
        else:
            assert not self.has_moe_layers, "attempting to reduce grads in unsupported way w.r.t. MoE"
            non_expert_grads = grads

        self._reduce_non_expert_gradients(non_expert_grads, elements_per_buffer)

        if self.has_moe_layers:
            self._reduce_expert_gradients(expert_grads, elements_per_buffer)

    def sparse_allreduce_no_retain(self, bucket, dp_group, dp_world_size=None):
        allreduced_sparses = self.sparse_allreduce_bucket(bucket, dp_group, dp_world_size)
        # Copy the reduced sparse tensor back to the original location
        for tensor in allreduced_sparses:
            tensor.orig_dense_tensor.data = tensor.to_coo_tensor()

    def sparse_allreduce_bucket(self, bucket, dp_group, dp_world_size=None):
        sparse_list = []
        for sparse in bucket:
            sparse_list.append(self.sparse_allreduce(sparse, dp_group, dp_world_size))
        return sparse_list

    def sparse_allreduce(self, sparse, dp_group, dp_world_size=None):
        original_data_type = sparse.values.dtype
        if self.communication_data_type != sparse.values.dtype:
            if self.communication_data_type in (torch.float16, torch.bfloat16):
                indices = sparse.indices.to(torch.int32)
            else:
                indices = sparse.indices
            values = sparse.values.to(self.communication_data_type)
        else:
            indices = sparse.indices
            values = sparse.values

        if dp_world_size is None:
            dp_world_size = dist.get_world_size(group=dp_group)
        if self.gradient_average:
            if self.postscale_gradients():
                values.mul_(self.gradient_predivide_factor() / (dp_world_size))
            else:
                values.mul_(1. / (dp_world_size))

        indices_device_list = self.sparse_all_gather(indices, dp_group)
        values_device_list = self.sparse_all_gather(values, dp_group)

        sparse.indices = torch.cat(indices_device_list).to(torch.long)
        sparse.values = torch.cat(values_device_list).to(original_data_type)
        return sparse

    def sparse_all_gather(self, value, dp_group):
        my_size = torch.LongTensor([value.size()[0]]).to(self.device)
        all_sizes = self.all_gather_scalar(my_size, dp_group)
        max_size = torch.cat(all_sizes).max()
        fill_size = max_size - my_size

        assert value.dim() in [1, 2]
        if value.dim() == 1:
            if fill_size > 0:
                value = torch.cat([value, value.new_empty(fill_size)])
            tensor_list = [value.new_empty(max_size) for _ in range(dist.get_world_size(group=dp_group))]
        else:
            if fill_size > 0:
                value = torch.cat([value, value.new_empty(fill_size, value.size()[1])])
            tensor_list = [
                value.new_empty(max_size,
                                value.size()[1]) for _ in range(dist.get_world_size(group=dp_group))
            ]

        dist.all_gather(tensor_list, value, group=dp_group)
        tensors = []
        for dev_idx, t in enumerate(tensor_list):
            size = all_sizes[dev_idx][0]
            tensors.append(t.index_select(0, torch.arange(size, dtype=torch.long, device=self.device)))

        return tensors

    def all_gather_scalar(self, value, dp_group):
        tensor_list = [value.new_zeros(value.size()) for _ in range(dist.get_world_size(group=dp_group))]
        dist.all_gather(tensor_list, value, group=dp_group)
        return tensor_list

    def module_state_dict(self, destination=None, prefix="", keep_vars=False, exclude_frozen_parameters=False):
        sd = self.module.state_dict(destination=destination, prefix=prefix, keep_vars=keep_vars)

        # Remove frozen parameter weights from state_dict if specified
        if exclude_frozen_parameters:
            for n, p in self.module.named_parameters():
                if not p.requires_grad and n in sd:
                    del sd[n]

        if self.random_ltd_enabled():
            sd = remove_random_ltd_state_dict(sd)
        return sd

    @staticmethod
    def _make_autoep_folding_metadata(folding_spec,
                                      *,
                                      family,
                                      ep_rank,
                                      zero_partition_group,
                                      zero_partition_rank,
                                      zero_partition_count,
                                      param_families=None):
        from deepspeed.checkpoint.autoep_universal import make_folding_metadata

        return make_folding_metadata(tp_size=folding_spec.tp_size,
                                     tp_rank=groups.get_tensor_model_parallel_rank(),
                                     ep_size=folding_spec.ep_size,
                                     ep_rank=ep_rank,
                                     zero_partition_group=zero_partition_group,
                                     zero_partition_rank=zero_partition_rank,
                                     zero_partition_count=zero_partition_count,
                                     family=family,
                                     param_families=param_families)

    @staticmethod
    def _autoep_non_expert_param_families(state_dict):
        families = {}
        for key in state_dict.keys():
            if ".router." in key:
                families[key] = "router_gate_replicated"
            elif ".shared_experts" in key:
                families[key] = "shared_expert"
            else:
                families[key] = "dense"
        return families

    @staticmethod
    def _autoep_param_family(param_name):
        if ".experts." in param_name:
            return "routed_expert"
        if ".router." in param_name:
            return "router_gate_replicated"
        if ".shared_experts" in param_name:
            return "shared_expert"
        return "dense"

    def _autoep_zero_optimizer_param_families(self):
        # The per-parameter record below assumes ZeRO-1/2, where each parameter group has one partition
        # group. ZeRO-3 partitions each sub-group over its own group, records those partitions in its
        # optimizer state (ds_zero_partition_groups), and refuses a checkpoint whose partitions differ.
        if self.zero_optimization_partition_weights():
            return None
        optimizer = self.optimizer
        real_dp_groups = getattr(optimizer, "real_dp_process_group", [])
        partition_counts = getattr(optimizer, "partition_count", [])
        param_families = {}
        for group_idx, param_shapes in enumerate(self._get_zero_param_shapes()):
            process_group = real_dp_groups[group_idx] if group_idx < len(
                real_dp_groups) else optimizer.dp_process_group
            partition_count = (partition_counts[group_idx]
                               if group_idx < len(partition_counts) else dist.get_world_size(group=process_group))
            partition_rank = dist.get_rank(group=process_group)
            for param_name in param_shapes.keys():
                family = DeepSpeedEngine._autoep_param_family(param_name)
                zero_partition_group = "edp" if family == "routed_expert" else "dense_dp"
                param_families[param_name] = {
                    "family": family,
                    "zero_partition_group": zero_partition_group,
                    "zero_partition_rank": partition_rank,
                    "zero_partition_count": partition_count,
                }
        return param_families

    @staticmethod
    def _validate_autoep_folding_checkpoint_metadata(state,
                                                     *,
                                                     folding_spec,
                                                     family,
                                                     zero_partition_group,
                                                     zero_partition_count,
                                                     tp_rank=None,
                                                     ep_rank=None,
                                                     zero_partition_rank=None,
                                                     param_families=None,
                                                     require_when_folded=True):
        has_metadata = isinstance(state, dict) and FOLDING_METADATA_KEY in state
        folded_runtime = folding_spec is not None and folding_spec.tp_size > 1
        if has_metadata and not folded_runtime:
            raise RuntimeError("Folded AutoEP+AutoTP checkpoint requires a folded runtime with matching "
                               "tensor_parallel.autotp_size and expert_parallel.autoep_size.")
        if not folded_runtime:
            return
        if require_when_folded and not has_metadata:
            raise RuntimeError("Missing AutoEP+AutoTP folding metadata in folded checkpoint.")
        if not has_metadata:
            return

        from deepspeed.checkpoint.autoep_universal import validate_folding_metadata

        validate_folding_metadata(state,
                                  tp_size=folding_spec.tp_size,
                                  ep_size=folding_spec.ep_size,
                                  etp_size=folding_spec.etp_size,
                                  etp_rank=0,
                                  tp_rank=tp_rank,
                                  ep_rank=ep_rank,
                                  zero_partition_group=zero_partition_group,
                                  zero_partition_rank=zero_partition_rank,
                                  zero_partition_count=zero_partition_count,
                                  param_families=param_families,
                                  family=family,
                                  shared_expert_placement="tp_sharded",
                                  dispatch_strategy="route_full_partition_dispatch")

    @staticmethod
    def load_moe_state_dict(checkpoint_path,
                            tag,
                            state_dict,
                            old_moe_load,
                            model=None,
                            mpu=None,
                            num_experts=1,
                            checkpoint_engine=TorchCheckpointEngine(),
                            autoep_layers=None,
                            folding_spec=None,
                            checkpoint_mp_rank=None):
        if checkpoint_mp_rank is None:
            checkpoint_mp_rank = 0 if mpu is None else mpu.get_model_parallel_rank()

        try:
            from deepspeed.module_inject.auto_ep_layer import AutoEPMoELayer as _AutoEPMoELayer
        except ImportError:
            _AutoEPMoELayer = None

        has_autoep_layers = _AutoEPMoELayer is not None and model is not None and any(
            isinstance(m, _AutoEPMoELayer) for _, m in model.named_modules())
        folded_autoep_tp = folding_spec is not None and folding_spec.tp_size > 1

        if old_moe_load:
            if has_autoep_layers:
                raise RuntimeError("Legacy checkpoint format (old_moe_load) is incompatible with AutoEP layers. "
                                   "Use Universal Checkpointing to convert the checkpoint first.")
            expp_rank = groups._get_expert_data_parallel_rank(groups._get_max_expert_size_name())

            num_local_experts = max(num_experts) // groups._get_expert_parallel_world_size(
                groups._get_max_expert_size_name())
            for local_expert_id in range(num_local_experts):
                global_expert_id = expp_rank * num_local_experts + local_expert_id
                expert_state_dict = checkpoint_engine.load(
                    DeepSpeedEngine._get_expert_ckpt_name(
                        checkpoint_path,
                        -1,  # -1 means ignore layer_id
                        global_expert_id,
                        tag,
                        checkpoint_mp_rank=checkpoint_mp_rank),
                    map_location=torch.device('cpu'))

                # Updating global -> local expert ids
                moe_str_prefix = '.deepspeed_moe.experts.deepspeed_experts.'
                for key in list(expert_state_dict.keys()):
                    local_key = key.replace(f'{moe_str_prefix}{global_expert_id}',
                                            f'{moe_str_prefix}{local_expert_id}')
                    expert_state_dict[local_key] = expert_state_dict.pop(key)
                state_dict.update(expert_state_dict)

        else:
            # Validate AutoEP metadata if present
            if autoep_layers is not None:
                DeepSpeedEngine._validate_autoep_zero3_partitioned_metadata(autoep_layers,
                                                                            model=model,
                                                                            require_partitioned=False)
            elif has_autoep_layers:
                logger.warning("Checkpoint does not contain ds_autoep_layers metadata. "
                               "Loading AutoEP expert weights using best-effort module detection.")

            moe_layer_id = 0
            for n_module, module in model.named_modules():
                if isinstance(module, MoE):  # and deepspeed.comm.get_rank() == 0:
                    group_name = module.expert_group_name
                    num_local_experts = module.num_local_experts
                    expp_rank = groups._get_expert_parallel_rank(group_name)
                    # loop all local_experts
                    for local_expert_id in range(num_local_experts):
                        global_expert_id = expp_rank * num_local_experts + local_expert_id
                        expert_state_dict = checkpoint_engine.load(DeepSpeedEngine._get_expert_ckpt_name(
                            checkpoint_path,
                            moe_layer_id,
                            global_expert_id,
                            tag,
                            checkpoint_mp_rank=checkpoint_mp_rank),
                                                                   map_location=torch.device('cpu'))
                        # Updating global -> local expert ids
                        moe_str_prefix = '.deepspeed_moe.experts.deepspeed_experts.'
                        for key in list(expert_state_dict.keys()):
                            local_key = key.replace(f'{moe_str_prefix}{global_expert_id}',
                                                    f'{moe_str_prefix}{local_expert_id}')
                            expert_state_dict[local_key] = expert_state_dict.pop(key)
                        state_dict.update(expert_state_dict)
                    moe_layer_id += 1

                elif _AutoEPMoELayer is not None and isinstance(module, _AutoEPMoELayer):
                    group_name = module.ep_group_name
                    num_local_experts = module.num_local_experts
                    expp_rank = groups._get_expert_parallel_rank(group_name)
                    exp_dp_rank = groups._get_expert_data_parallel_rank(group_name)
                    module_prefix = f"{n_module}." if n_module else ""

                    # Collect per-expert tensors to stack
                    stacked = {wname: [] for wname in ('w1', 'w2', 'w3')}

                    for local_expert_id in range(num_local_experts):
                        global_expert_id = expp_rank * num_local_experts + local_expert_id
                        expert_ckpt_path = DeepSpeedEngine._get_expert_ckpt_name(checkpoint_path,
                                                                                 moe_layer_id,
                                                                                 global_expert_id,
                                                                                 tag,
                                                                                 checkpoint_mp_rank=checkpoint_mp_rank)
                        if not os.path.exists(expert_ckpt_path):
                            raise FileNotFoundError(f"Expert checkpoint file not found: {expert_ckpt_path}. "
                                                    f"Expected layer_{moe_layer_id} expert_{global_expert_id}.")
                        expert_sd = checkpoint_engine.load(expert_ckpt_path, map_location=torch.device('cpu'))
                        DeepSpeedEngine._validate_autoep_folding_checkpoint_metadata(
                            expert_sd,
                            folding_spec=folding_spec,
                            family="routed_expert",
                            zero_partition_group="edp",
                            zero_partition_count=folding_spec.edp_size if folded_autoep_tp else None,
                            tp_rank=groups.get_tensor_model_parallel_rank() if folded_autoep_tp else None,
                            ep_rank=expp_rank if folded_autoep_tp else None)

                        for wname in ('w1', 'w2', 'w3'):
                            fused_key = f"{module_prefix}experts.{wname}"
                            expert_key = f"{fused_key}.{global_expert_id}"
                            if expert_key not in expert_sd:
                                raise RuntimeError(f"Expert checkpoint file is corrupt: key '{expert_key}' not found "
                                                   f"in {expert_ckpt_path}")
                            tensor = expert_sd[expert_key]
                            if tensor.dim() != 2:
                                raise RuntimeError(f"Expert checkpoint file is corrupt: expected 2D tensor for "
                                                   f"'{expert_key}', got {tensor.dim()}D in {expert_ckpt_path}")
                            stacked[wname].append(tensor)

                    # Stack back to fused [E_local, ...] format
                    for wname in ('w1', 'w2', 'w3'):
                        fused_key = f"{module_prefix}experts.{wname}"
                        state_dict[fused_key] = torch.stack(stacked[wname], dim=0)

                    moe_layer_id += 1

    def load_module_state_dict(self,
                               checkpoint,
                               strict=True,
                               custom_load_fn=None,
                               fetch_z3_params=False,
                               z3_params_to_fetch=None,
                               allowed_missing_keys=None):
        if z3_params_to_fetch is not None:
            params_to_fetch = [
                p for p in z3_params_to_fetch if hasattr(p, 'ds_id') and p.ds_status == ZeroParamStatus.NOT_AVAILABLE
            ]
        elif fetch_z3_params:
            params_to_fetch = [
                p for p in self.module.parameters()
                if hasattr(p, 'ds_id') and p.ds_status == ZeroParamStatus.NOT_AVAILABLE
            ]
        else:
            params_to_fetch = []

        with deepspeed.zero.GatheredParameters(params_to_fetch, modifier_rank=0):
            module_state_dict = checkpoint['module']
            if custom_load_fn:
                custom_load_fn(src=module_state_dict, dst=self.module)
            else:
                load_result = self.module.load_state_dict(
                    module_state_dict,  # TODO
                    strict=strict and allowed_missing_keys is None)
                # The expert-key allowance only tightens strict loads; a caller
                # passing strict=False keeps the usual non-strict semantics.
                if strict and allowed_missing_keys is not None:
                    missing_keys = set(load_result.missing_keys)
                    unexpected_keys = set(load_result.unexpected_keys)
                    unexpected_missing = missing_keys - set(allowed_missing_keys)
                    if unexpected_missing or unexpected_keys:
                        raise RuntimeError("Checkpoint module state did not match the model outside AutoEP expert "
                                           f"parameters: missing={sorted(unexpected_missing)}, "
                                           f"unexpected={sorted(unexpected_keys)}")

        if checkpoint.get(FROZEN_PARAM_FRAGMENTS, None) is not None:
            saved_frozen_params = checkpoint[FROZEN_PARAM_FRAGMENTS]
            restored_experts = DeepSpeedEngine._autoep_expert_parameter_names(None, self.module)
            for param in self.module.parameters():
                if is_optimized_parameter(param):
                    continue
                if param not in self.param_names:
                    raise ValueError(f"failed to find frozen {param} in named params")
                name = self.param_names[param]
                if not hasattr(param, 'ds_id') and name in restored_experts and name in module_state_dict:
                    # AutoEP already loaded this rank's expert files above. The
                    # shared checkpoint's frozen fragments belong to EP rank 0.
                    continue
                saved = saved_frozen_params[name].data
                if (self.zero_optimization_partition_weights() and not hasattr(param, 'ds_id') and param.numel() == 0
                        and saved.numel() == 0):
                    # A custom loader may adapt the shape of an empty tensor.
                    # The fragment has no values to overwrite after module load.
                    saved = saved.reshape(param.shape)
                self._restore_frozen_param_fragment(param, saved)

    def _get_zero_ckpt_prefix(self, dp_rank, bf16_mode):
        return f'{"bf16_" if bf16_mode else ""}zero_pp_rank_{dp_rank}'

    def _get_rank_zero_ckpt_name(self, checkpoints_path, tag, mp_rank, dp_rank, bf16_mode):
        file_prefix = self._get_zero_ckpt_prefix(dp_rank, bf16_mode=bf16_mode)
        zero_ckpt_name = os.path.join(
            checkpoints_path,
            str(tag),
            f"{file_prefix}_mp_rank_{mp_rank:02d}_optim_states.pt",
        )
        return zero_ckpt_name

    def _get_zero_ckpt_name(self, checkpoints_path, tag):
        pp_rank = dist.get_rank(group=self.optimizer.dp_process_group)
        bf16_mode = self.bfloat16_enabled()
        return self._get_rank_zero_ckpt_name(checkpoints_path, tag, self.checkpoint_mp_rank, pp_rank, bf16_mode)

    def _get_ckpt_name(self, checkpoints_path, tag, mp_placeholder=None, pp_placeholder=None, partition_weights=None):
        if mp_placeholder is not None:
            mp_rank_str = mp_placeholder
        else:
            mp_rank_str = f"{self.checkpoint_mp_rank:02d}"

        if partition_weights is None:
            partition_weights = self.zero_optimization_partition_weights()
        if partition_weights:
            if pp_placeholder is not None:
                pp_rank = pp_placeholder
            else:
                pp_rank = dist.get_rank(group=self.optimizer.dp_process_group)

            filename = "zero_pp_rank_{}".format(pp_rank)
            ckpt_name = os.path.join(
                checkpoints_path,
                str(tag),
                f"{filename}_mp_rank_{mp_rank_str}_model_states.pt",
            )
        else:
            ckpt_name = os.path.join(
                checkpoints_path,
                str(tag),
                "mp_rank_" + mp_rank_str + "_model_states.pt",
            )
        return ckpt_name

    def _get_optimizer_ckpt_name(self, checkpoints_path, tag, expp_rank):
        ckpt_name = os.path.join(checkpoints_path, str(tag),
                                 f'expp_rank_{expp_rank}_mp_rank_{self.checkpoint_mp_rank:02d}_optim_states.pt')
        return ckpt_name

    @staticmethod
    def _get_expert_ckpt_name(checkpoints_path, layer_id, expert_id, tag, mpu=None, checkpoint_mp_rank=None):
        if checkpoint_mp_rank is None:
            checkpoint_mp_rank = 0 if mpu is None else mpu.get_model_parallel_rank()

        if layer_id <= -1:
            # Used to support old checkpoint loading
            ckpt_name = os.path.join(checkpoints_path, '' if tag is None else str(tag),
                                     f'expert_{expert_id}_mp_rank_{checkpoint_mp_rank:02d}_model_states.pt')
        else:
            # Used to support new checkpoint loading
            ckpt_name = os.path.join(
                checkpoints_path, '' if tag is None else str(tag), f'layer_{layer_id}_expert_{expert_id}_mp_rank_'
                f'{checkpoint_mp_rank:02d}_model_states.pt')
        return ckpt_name

    def _get_all_ckpt_names(self, checkpoints_path, tag):
        # It is required that (checkpoints_path, tag) are consistent among all ranks.
        ckpt_file_pattern = self._get_ckpt_name(checkpoints_path,
                                                tag,
                                                mp_placeholder="*",
                                                pp_placeholder="0" if self.load_universal_checkpoint() else None)
        import glob

        def matching_files(pattern):
            # Only the generated filename contains wildcards. A tag like run[1] must never select run1.
            directory, filename = os.path.split(pattern)
            return glob.glob(os.path.join(glob.escape(directory), filename))

        ckpt_files = matching_files(ckpt_file_pattern)
        if self.load_universal_checkpoint():
            # The source's ZeRO stage named these files, and it may differ from ours. A universal load reads
            # only metadata from them, so the other stage's naming serves as well, unless both exist together.
            other_pattern = self._get_ckpt_name(checkpoints_path,
                                                tag,
                                                mp_placeholder="*",
                                                pp_placeholder="0",
                                                partition_weights=not self.zero_optimization_partition_weights())
            other_files = matching_files(other_pattern)
            if ckpt_files and other_files:
                raise ValueError(
                    f"Universal checkpoint directory {os.path.join(checkpoints_path, str(tag))} contains "
                    "both ZeRO-1/2 (mp_rank_*_model_states.pt) and ZeRO-3 (zero_pp_rank_*_model_states.pt) "
                    "model state files; reconvert into a clean directory.")
            if not ckpt_files:
                ckpt_files = other_files
        ckpt_files.sort()
        return ckpt_files

    def load_checkpoint(self,
                        load_dir,
                        tag=None,
                        load_module_strict=True,
                        load_optimizer_states=True,
                        load_lr_scheduler_states=True,
                        load_module_only=False,
                        custom_load_fn=None):
        """
        Load training checkpoint

        Arguments:
            load_dir: Required. Directory to load the checkpoint from
            tag: Checkpoint tag used as a unique identifier for checkpoint, if not provided will attempt to load tag in 'latest' file
            load_module_strict: Optional. Boolean to strictly enforce that the keys in state_dict of module and checkpoint match.
            load_optimizer_states: Optional. Boolean to load the training optimizer states from Checkpoint. Ex. ADAM's momentum and variance.
                When ``False``, ZeRO still restores the saved fp32 master weights but starts with fresh optimizer states.
            load_lr_scheduler_states: Optional. Boolean to add the learning rate scheduler states from Checkpoint.
            load_module_only: Optional. Boolean to load only the model weights from the checkpoint. Ex. warmstarting.
                ZeRO stages 1 and 2 rebuild fp32 master weights from the loaded model weights; universal checkpoints
                first load those model weights from their fp32 copies. ZeRO stage 3 restores fp32 weights because its
                model checkpoint does not contain the partitioned model weights.
                NVMe optimizer offload requires the same DP world size, parameter/subgroup layout, and swap storage
                configuration, and does not support custom_load_fn. Existing optimizer states are preserved.
            custom_load_fn: Optional. Custom model load function.

        Returns:
            A tuple of ``load_path`` and ``client_state``.
            *``load_path``: Path of the loaded checkpoint. ``None`` if loading the checkpoint failed.
            *``client_state``: State dictionary used for loading required training states in the client code.

        Important: under ZeRO3, one cannot load checkpoint with ``engine.load_checkpoint()`` right
        after ``engine.save_checkpoint()``. It is because ``engine.module`` is partitioned, and
        ``load_checkpoint()`` wants a pristine model. If insisting to do so, please reinitialize engine
        before ``load_checkpoint()``.

        """

        if tag is None:
            latest_tag = "latest_universal" if self.load_universal_checkpoint() else "latest"
            latest_path = os.path.join(load_dir, latest_tag)
            if os.path.isfile(latest_path):
                with open(latest_path, "r") as fd:
                    tag = fd.read().strip()
            else:
                if self.load_universal_checkpoint():
                    raise ValueError(f'Invalid for universal checkpoint: {latest_path} does not exist')
                else:
                    logger.warning(
                        f"Unable to find latest file at {latest_path}, if trying to load latest "
                        "checkpoint please ensure this file exists or pass an explicit checkpoint tag when loading a checkpoint."
                    )
                    return None, None

        if load_module_only and self.zero_nvme_offload_optimizer() and custom_load_fn is not None:
            raise ZeRORuntimeException("NVMe module-only checkpoint load does not support custom_load_fn")

        if self._optimizer_has_ckpt_event_prologue():
            # Prepare for checkpoint load by ensuring all parameters are partitioned
            self.optimizer.checkpoint_event_prologue()

        universal = self.load_universal_checkpoint()
        load_zero_optimizer_states = load_optimizer_states and not load_module_only
        # LambdaLR keeps one callable per target group. Loading by position first can discard
        # saved entries before ZeRO matches the groups by parameter name.
        defer_scheduler = (universal and self.zero_optimization() and load_zero_optimizer_states
                           and load_lr_scheduler_states and self.lr_scheduler is not None
                           and not self.zero_nvme_offload_optimizer())
        load_scheduler_now = load_lr_scheduler_states and not defer_scheduler
        # The model file and the optimizer shards must use the same mapping for this load.
        pipeline_groups = None
        # Engines without a configured optimizer have no group layout to match.
        if not universal and not load_module_only and getattr(self, "_pipeline_checkpoint_groups", False):
            from .pipe.checkpoint import PipelineCheckpointGroups
            pipeline_groups = PipelineCheckpointGroups()
        load_path, client_states = self._load_checkpoint(load_dir,
                                                         tag,
                                                         load_module_strict=load_module_strict,
                                                         load_optimizer_states=load_optimizer_states,
                                                         load_lr_scheduler_states=load_scheduler_now,
                                                         load_module_only=load_module_only,
                                                         custom_load_fn=custom_load_fn,
                                                         pipeline_groups=pipeline_groups)

        zero3 = self.zero_optimization_partition_weights()
        zero_checkpoint_requested = load_path is not None and self.zero_optimization()
        # Universal checkpoints keep the model weights only under zero/, so module-only loads still need it.
        load_zero_checkpoint = zero_checkpoint_requested and (not load_module_only or zero3 or universal)

        if load_zero_checkpoint and not self.zero_nvme_offload_optimizer():
            self._load_zero_checkpoint(load_dir,
                                       tag,
                                       load_optimizer_states=load_zero_optimizer_states,
                                       load_lr_scheduler_states=load_lr_scheduler_states,
                                       pipeline_groups=pipeline_groups)
            if defer_scheduler:
                # _load_checkpoint returns deferred states in the client payload.
                saved_state = client_states.pop('lr_scheduler')
                group_order = getattr(self.optimizer, 'universal_param_group_order', None)
                if group_order is None or saved_state is None:
                    self.lr_scheduler.load_state_dict(saved_state)
                else:
                    from deepspeed.checkpoint.universal_checkpoint import restore_universal_scheduler_order
                    restore_universal_scheduler_order(self.lr_scheduler,
                                                      group_order,
                                                      self.optimizer.universal_saved_param_group_count,
                                                      saved_state=saved_state)

        if load_zero_checkpoint and self.zero_nvme_offload_optimizer():
            from shutil import copytree, disk_usage
            rank = self.local_rank if self.use_node_local_storage() else self.global_rank
            rank_dir = "rank" + dp_index_to_str(rank)
            offload_dir = self.optimizer.optimizer_swapper.swap_folder
            offload_ckpt_dir = os.path.join(load_dir, tag, "offloaded_tensors", rank_dir)
            _, _, free = disk_usage(offload_dir)
            logger.info(f"Loading NVMe offload checkpoint from {offload_ckpt_dir} to {offload_dir}, "
                        f"{free / 1e9:,.2f} GB free on target filesystem...")
            if load_module_only:
                zero_sd_list = self._get_all_zero_checkpoints(load_dir, tag)
                if zero_sd_list is None:
                    raise ZeRORuntimeException("NVMe module-only checkpoint load requires the ZeRO checkpoint shards")
                partition_id = dist.get_rank(group=self.optimizer.dp_process_group)
                self.optimizer.load_module_only_nvme_checkpoint(zero_sd_list[partition_id], offload_ckpt_dir)
            else:
                if load_zero_optimizer_states:
                    copytree(offload_ckpt_dir, offload_dir, dirs_exist_ok=True)
                else:
                    for swap_info in self.optimizer.optimizer_swapper.swap_params_info.values():
                        fp32_path = swap_info.get_swap_paths()[0]
                        copyfile(os.path.join(offload_ckpt_dir, os.path.basename(fp32_path)), fp32_path)
                self.optimizer.reset_swap_buffers()
            _, _, free = disk_usage(offload_dir)
            logger.info(f"NVMe checkpoint load complete! {free / 1e9:,.2f} GB free on target filesystem")

        if self._optimizer_has_ckpt_event_epilogue():
            self.optimizer.checkpoint_event_epilogue()

        if load_zero_checkpoint and universal and not zero3:
            self.optimizer.update_lp_params()
            if load_module_only:
                self.optimizer.refresh_fp32_params()

        return load_path, client_states

    def _load_universal_checkpoint_buffers(self, checkpoint):
        """Restore the module's persistent buffers in a universal checkpoint load.

        A universal load takes the parameters from zero/, cut for this run's layout, and does not apply the saved
        module state. Persistent buffers (an MoE router's e_score_correction_bias, an AutoEP expert_bias) are only in
        that module state. Buffers are not partitioned, so the source rank's copy is the whole buffer.
        """
        saved = checkpoint.get('module') or {}
        live_buffers = dict(self.module.named_buffers())
        missing = []
        for name in self._get_buffer_names():
            if name not in saved:
                missing.append(name)
                continue
            live = live_buffers[name]
            if saved[name].shape != live.shape:
                raise RuntimeError(f"Universal checkpoint buffer {name!r} has shape {tuple(saved[name].shape)}, but "
                                   f"the model's buffer has shape {tuple(live.shape)}")
            with torch.no_grad():
                live.copy_(saved[name].to(device=live.device, dtype=live.dtype))
        if missing:
            logger.warning(f"Universal checkpoint has no saved value for the persistent buffers {missing}; "
                           "they keep their initial values")

    @staticmethod
    def _uses_autoep_zero3_partitioned_experts(autoep_layers):
        if not isinstance(autoep_layers, list):
            return False
        DeepSpeedEngine._validate_autoep_zero3_partitioned_metadata(autoep_layers, require_partitioned=False)
        return any(is_autoep_zero3_partitioned_entry(entry) for entry in autoep_layers)

    @staticmethod
    def _validate_autoep_zero3_partitioned_metadata(autoep_layers,
                                                    model=None,
                                                    require_partitioned=True,
                                                    validate_runtime_placement=False):
        try:
            from deepspeed.module_inject.auto_ep_layer import AutoEPMoELayer as _AutoEPMoELayer
        except ImportError:
            _AutoEPMoELayer = None

        expected_expert_prefixes = None
        expected_runtime_layers = None
        if _AutoEPMoELayer is not None and model is not None:
            expected_expert_prefixes = {
                module_name: f"{module_name}.experts" if module_name else "experts"
                for module_name, module in model.named_modules() if isinstance(module, _AutoEPMoELayer)
            }
            if not expected_expert_prefixes:
                expected_expert_prefixes = None
            if validate_runtime_placement:
                expected_runtime_layers = {}
                for module_name, module in model.named_modules():
                    if not isinstance(module, _AutoEPMoELayer):
                        continue
                    expected_runtime_layers[module_name] = {
                        'ep_rank': module.ep_rank,
                        'local_experts':
                        list(autoep_experts_for_rank(module.expert_placement_descriptor, module.ep_rank)),
                    }
                if not expected_runtime_layers:
                    expected_runtime_layers = None

        validate_autoep_zero3_partitioned_metadata(autoep_layers,
                                                   require_partitioned=require_partitioned,
                                                   expected_expert_prefixes=expected_expert_prefixes,
                                                   expected_runtime_layers=expected_runtime_layers,
                                                   version_context="This DeepSpeed build")

    @staticmethod
    def _autoep_expert_parameter_names(autoep_layers, model):
        names = set()
        if isinstance(autoep_layers, list):
            DeepSpeedEngine._validate_autoep_zero3_partitioned_metadata(autoep_layers, model=model)
            for entry in autoep_layers:
                if not isinstance(entry, dict):
                    continue
                if not is_autoep_zero3_partitioned_entry(entry):
                    continue
                prefix = entry.get('expert_key_prefix')
                if prefix:
                    names.update(f"{prefix}.{wname}" for wname in ('w1', 'w2', 'w3'))

        if names:
            return names

        try:
            from deepspeed.module_inject.auto_ep_layer import AutoEPMoELayer as _AutoEPMoELayer
        except ImportError:
            _AutoEPMoELayer = None
        if _AutoEPMoELayer is None or model is None:
            return names

        for module_name, module in model.named_modules():
            if not isinstance(module, _AutoEPMoELayer):
                continue
            module_prefix = f"{module_name}." if module_name else ""
            names.update(f"{module_prefix}experts.{wname}" for wname in ('w1', 'w2', 'w3'))
        return names

    def _load_checkpoint(self,
                         load_dir,
                         tag,
                         load_module_strict=True,
                         load_optimizer_states=True,
                         load_lr_scheduler_states=True,
                         load_module_only=False,
                         custom_load_fn=None,
                         pipeline_groups=None):

        from deepspeed.runtime.state_dict_factory import SDLoaderFactory

        ckpt_list = self._get_all_ckpt_names(load_dir, tag)
        checkpoint_engine = self.checkpoint_engine
        if self.load_universal_checkpoint() and type(checkpoint_engine) is TorchCheckpointEngine:
            # Universal restore takes the weights from zero/ and reads only metadata from the model-states file,
            # which every rank would otherwise unpickle in full, twice.
            checkpoint_engine = TorchCheckpointEngine(mmap=True)
        sd_loader = SDLoaderFactory.get_sd_loader(ckpt_list, checkpoint_engine=checkpoint_engine)

        is_pipe_parallel = isinstance(self.module, PipelineModule)

        checkpoint_mp_world_size = self.mp_world_size
        checkpoint_mp_rank = self.checkpoint_mp_rank
        if self.load_universal_checkpoint():
            # UC restores weights from zero/. Read metadata from the corresponding
            # source rank without invoking Megatron's model-specific weight merger.
            checkpoint_mp_rank = checkpoint_mp_rank * len(ckpt_list) // checkpoint_mp_world_size
            checkpoint_mp_world_size = len(ckpt_list)
        load_path, checkpoint, _ = sd_loader.load(checkpoint_mp_world_size,
                                                  checkpoint_mp_rank,
                                                  is_pipe_parallel=is_pipe_parallel)

        if checkpoint is None:
            return None, None

        folding_spec = getattr(self, "_autoep_folding_spec", None)
        folded_autoep_tp = folding_spec is not None and folding_spec.tp_size > 1
        ep_group_name = f"ep_size_{folding_spec.ep_size}" if folded_autoep_tp else None
        # A universal checkpoint is re-sliced from zero/ for this runtime's layout, so the layout the
        # source run recorded in its model states need not match.
        if not self.load_universal_checkpoint():
            DeepSpeedEngine._validate_autoep_folding_checkpoint_metadata(
                checkpoint,
                folding_spec=folding_spec,
                family="dense",
                zero_partition_group="dense_dp",
                zero_partition_count=folding_spec.dp_size if folded_autoep_tp else None,
                tp_rank=groups.get_tensor_model_parallel_rank() if folded_autoep_tp else None)

        if load_module_only and self.zero_nvme_offload_optimizer():
            if self.seq_dp_world_size != checkpoint['dp_world_size']:
                raise ZeRORuntimeException("NVMe module-only checkpoint load requires the same DP world size")
            saved_shapes = [list(group.items()) for group in checkpoint['param_shapes']]
            current_shapes = [list(group.items()) for group in self._get_zero_param_shapes()]
            if saved_shapes != current_shapes:
                raise ZeRORuntimeException("NVMe module-only checkpoint load requires matching parameter names, "
                                           "shapes, and optimizer subgroup order")

        fetch_z3_params = False
        z3_params_to_fetch = None
        autoep_partitioned_experts = False
        allowed_missing_keys = None

        if is_pipe_parallel:
            # Pipeline parallelism uses this to load its own checkpoint files.
            self._curr_ckpt_path = os.path.join(load_dir, tag)

        # Universal Checkpoint restores parameters from the zero/ layout, so
        # do not require regular MoE expert checkpoint files in that path.
        if self.has_moe_layers and not self.load_universal_checkpoint():
            old_moe_load = False
            if not isinstance(checkpoint['num_experts'], list):
                old_moe_load = True
            from deepspeed.checkpoint.constants import AUTOEP_LAYERS_KEY, AUTOEP_LAYERS_KEY_LEGACY
            autoep_layers = checkpoint.get(AUTOEP_LAYERS_KEY)
            if autoep_layers is None:
                autoep_layers = checkpoint.get(AUTOEP_LAYERS_KEY_LEGACY)
            autoep_partitioned_experts = (self.zero_optimization_partition_weights()
                                          and DeepSpeedEngine._uses_autoep_zero3_partitioned_experts(autoep_layers))
            if autoep_partitioned_experts:
                allowed_missing_keys = DeepSpeedEngine._autoep_expert_parameter_names(autoep_layers, self.module)
                if not allowed_missing_keys:
                    raise RuntimeError("AutoEP ZeRO-3 partition-native checkpoint metadata did not identify any "
                                       "live expert parameters to restore from ZeRO shards.")
            else:
                DeepSpeedEngine.load_moe_state_dict(load_dir,
                                                    tag,
                                                    state_dict=checkpoint['module'],
                                                    old_moe_load=old_moe_load,
                                                    model=self.module,
                                                    checkpoint_mp_rank=self.checkpoint_mp_rank,
                                                    num_experts=self.num_experts,
                                                    checkpoint_engine=self.checkpoint_engine,
                                                    autoep_layers=autoep_layers,
                                                    folding_spec=folding_spec)
            if self.zero_optimization_partition_weights():
                z3_params_to_fetch = []
                try:
                    from deepspeed.module_inject.auto_ep_layer import AutoEPMoELayer as _AutoEPMoELayer
                except ImportError:
                    _AutoEPMoELayer = None
                if _AutoEPMoELayer is not None:
                    for _, module in self.module.named_modules():
                        if isinstance(module, _AutoEPMoELayer):
                            z3_params_to_fetch.extend(module.experts.parameters())
        if not self.load_universal_checkpoint():
            checkpoint_for_module = self._restore_native_zero3_empty_parameter_shapes(
                checkpoint, allow_legacy_fallback=custom_load_fn is None)
            self.load_module_state_dict(checkpoint=checkpoint_for_module,
                                        strict=load_module_strict,
                                        custom_load_fn=custom_load_fn,
                                        fetch_z3_params=fetch_z3_params,
                                        z3_params_to_fetch=z3_params_to_fetch,
                                        allowed_missing_keys=allowed_missing_keys)
        else:
            self._load_universal_checkpoint_buffers(checkpoint)
            # The model-states file may be memory-mapped. Tensors outside the module weights outlive this load, in
            # the lr scheduler or in the returned client state, and must not depend on the file, which a later save
            # to the same tag truncates.
            checkpoint = copy_state_except(checkpoint, 'module')

        self.loaded_checkpoint_dp_world_size = checkpoint['dp_world_size']

        optim_checkpoint = None
        if load_module_only:
            deepspeed_states = ['module']
            if (self.optimizer is not None and hasattr(self.optimizer, 'refresh_fp32_params')
                    and not self.zero_nvme_offload_optimizer()):
                self.optimizer.refresh_fp32_params()
        else:
            has_zero_optimizer_state = self.zero_optimization()
            # Pipeline BF16 partitions its master weights even at Stage 0. They must be restored
            # independently of whether the caller wants to resume momentum and other optimizer state.
            load_bf16_shards = (self.pipeline_parallelism and isinstance(self.optimizer, BF16_Optimizer)
                                and not self.load_universal_checkpoint())
            if pipeline_groups is not None:
                # A new optimizer layout is valid when only the model and training counters are reused.
                load_scheduler = load_lr_scheduler_states and self.lr_scheduler is not None
                if load_optimizer_states or load_scheduler or has_zero_optimizer_state or load_bf16_shards:
                    pipeline_groups.restore(checkpoint, self, load_optimizer_states, load_scheduler)
            if (self.optimizer is not None and not has_zero_optimizer_state
                    and (load_optimizer_states or load_bf16_shards)):
                if self.has_moe_layers:
                    largest_group_name = groups._get_max_expert_size_name()
                    expp_rank = groups._get_expert_parallel_rank(largest_group_name)
                    exp_dp_rank = groups._get_expert_data_parallel_rank(largest_group_name)
                    optim_load_path = self._get_optimizer_ckpt_name(load_dir, tag, expp_rank)
                    optim_checkpoint = self.checkpoint_engine.load(optim_load_path, map_location=torch.device('cpu'))
                    DeepSpeedEngine._validate_autoep_folding_checkpoint_metadata(
                        optim_checkpoint,
                        folding_spec=folding_spec,
                        family="routed_expert",
                        zero_partition_group="edp",
                        zero_partition_count=folding_spec.edp_size if folded_autoep_tp else None,
                        tp_rank=groups.get_tensor_model_parallel_rank() if folded_autoep_tp else None,
                        ep_rank=expp_rank if folded_autoep_tp else None)
                else:
                    optim_checkpoint = checkpoint

                if load_bf16_shards and isinstance(optim_checkpoint.get('optimizer'), dict):
                    self._load_zero_checkpoint(load_dir,
                                               tag,
                                               load_optimizer_states=load_optimizer_states,
                                               pipeline_groups=pipeline_groups)
                elif not load_optimizer_states:
                    # A weights-only checkpoint has no optimizer partitions to read.
                    self.optimizer.refresh_fp32_params()
                    optim_checkpoint = None
                elif self.fp16_enabled() or self.bfloat16_enabled():
                    self.optimizer.load_state_dict(optim_checkpoint['optimizer'],
                                                   load_optimizer_states=load_optimizer_states)
                else:
                    self.optimizer.load_state_dict(optim_checkpoint['optimizer'])

            if load_lr_scheduler_states and self.lr_scheduler is not None:
                self.lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])

            if self.random_ltd_enabled() and self.random_ltd_scheduler is not None and 'random_ltd' in checkpoint:
                self.random_ltd_scheduler.load_state_dict(checkpoint['random_ltd'])

            if self.training_dataloader is not None and self.curriculum_learning_enabled(
            ) and 'data_sampler' in checkpoint:
                self.training_dataloader.data_sampler.load_state_dict(checkpoint['data_sampler'])

            self.global_steps = checkpoint['global_steps']
            self.global_samples = checkpoint.get('global_samples', self.global_steps * self.train_batch_size())
            self.skipped_steps = checkpoint['skipped_steps']
            self.loaded_checkpoint_mp_world_size = checkpoint['mp_world_size']
            deepspeed_states = [
                'module', 'skipped_steps', 'global_steps', 'dp_world_size', 'mp_world_size', 'data_sampler',
                'random_ltd'
            ]
        client_state = {}

        if load_lr_scheduler_states:
            deepspeed_states.append('lr_scheduler')
        if load_optimizer_states:
            deepspeed_states.append('optimizer')

        client_state = {key: value for key, value in checkpoint.items() if key not in deepspeed_states}

        if optim_checkpoint is not None:
            client_state['optimizer'] = optim_checkpoint['optimizer']

        return load_path, client_state

    def _load_zero_checkpoint(self,
                              load_dir,
                              tag,
                              load_optimizer_states=True,
                              load_lr_scheduler_states=False,
                              pipeline_groups=None):

        load_serial = None
        dp_size_changed = (not self.load_universal_checkpoint()
                           and self.seq_dp_world_size != self.loaded_checkpoint_dp_world_size)
        # Elastic ZeRO-1/2 checkpoints can repartition fp32 weights; the optimizer rejects rigid ones.
        if dp_size_changed and (load_optimizer_states or not isinstance(self.optimizer, DeepSpeedZeroOptimizer)):
            raise ZeRORuntimeException("The checkpoint being loaded used a DP " \
                f"world size of {self.loaded_checkpoint_dp_world_size} but the " \
                f"current world size is {self.seq_dp_world_size}. Automatic adjustment " \
                "of ZeRO checkpoint partitioning with a new world size is only supported for " \
                "fp32 weights of elastic ZeRO stage 1/2 checkpoints loaded without optimizer states. " \
                "Convert the checkpoint with ds_to_universal.py and load it with " \
                "checkpoint.load_universal=true.")

        universal = self.load_universal_checkpoint()
        pipeline_loading = self._config.zero_config.pipeline_loading_checkpoint
        if pipeline_loading and not universal:
            checkpoint_exists = any(
                self._get_all_zero_checkpoint_names(load_dir, tag, bf16_mode) is not None
                for bf16_mode in [self.bfloat16_enabled(), not self.bfloat16_enabled()])
            if not checkpoint_exists:
                raise ZeRORuntimeException(f"Unable to load ZeRO checkpoint from {os.path.join(load_dir, tag)}. "
                                           "Saved fp32 weights are required for this checkpoint load.")

        # When use loading checkpoint serial, checkpoint loading start from local rank 0,
        # all other local rank would be paused, waiting for its rank-1 peer ready and its notification.
        if pipeline_loading:
            assert self.zero_optimization_stage(
            ) == ZeroStageEnum.weights, "Only stage3 support for pipeline checkpoint loading"
            load_serial = torch.zeros(1).to(self.device)
            if dist.get_local_rank() != 0:
                dist.recv(tensor=load_serial, src=dist.get_rank() - 1)

        if universal:
            zero_sd_list = None
            checkpoint_folder = f'{os.path.join(load_dir, tag)}'
        else:
            checkpoint_folder = None
            zero_sd_list = self._get_all_zero_checkpoints(load_dir, tag)
            if zero_sd_list is None:
                raise ZeRORuntimeException(f"Unable to load ZeRO checkpoint from {os.path.join(load_dir, tag)}. "
                                           "Saved fp32 weights are required for this checkpoint load.")

        param_shapes = self._get_zero_param_shapes()
        if pipeline_groups is not None:
            scheduler = self.lr_scheduler if load_lr_scheduler_states else None
            pipeline_groups.restore_partitions(zero_sd_list, self.basic_optimizer, load_optimizer_states, scheduler,
                                               param_shapes)
        self.optimizer.load_state_dict(state_dict_list=zero_sd_list,
                                       load_optimizer_states=load_optimizer_states,
                                       load_from_fp32_weights=True,
                                       checkpoint_folder=checkpoint_folder,
                                       load_serial=load_serial,
                                       param_shapes=param_shapes)

        if self.load_universal_checkpoint():
            logger.info(f'loaded universal zero checkpoints from {checkpoint_folder} for rank {self.global_rank}')
        else:
            logger.info(f"loading {len(zero_sd_list)} zero partition checkpoints for rank {self.global_rank}")
        return True

    def _get_mp_rank_zero_checkpoint_names(self, load_dir, tag, mp_rank, dp_world_size, bf16_mode):
        zero_ckpt_names = []
        for dp_rank in range(dp_world_size):
            ckpt_name = self._get_rank_zero_ckpt_name(checkpoints_path=load_dir,
                                                      tag=tag,
                                                      mp_rank=mp_rank,
                                                      dp_rank=dp_rank,
                                                      bf16_mode=bf16_mode)
            zero_ckpt_names.append(ckpt_name)

        return zero_ckpt_names

    def _get_all_zero_checkpoint_names(self, load_dir, tag, bf16_mode):
        zero_ckpt_names = self._get_mp_rank_zero_checkpoint_names(load_dir=load_dir,
                                                                  tag=tag,
                                                                  mp_rank=self.checkpoint_mp_rank,
                                                                  dp_world_size=self.loaded_checkpoint_dp_world_size,
                                                                  bf16_mode=bf16_mode)
        for i, ckpt_name in enumerate(zero_ckpt_names):
            if not os.path.exists(ckpt_name):
                # transparently handle the old file pattern for optim_states
                if "optim_states.pt" in ckpt_name:
                    ckpt_name_try = ckpt_name.replace("_optim_states.pt", "optim_states.pt")
                    if os.path.exists(ckpt_name_try):
                        zero_ckpt_names[i] = ckpt_name_try
                        continue
                return None

        return zero_ckpt_names

    def _get_all_zero_checkpoint_state_dicts(self, zero_ckpt_names):
        zero_sd_list = []
        folding_spec = getattr(self, "_autoep_folding_spec", None)
        folded_autoep_tp = folding_spec is not None and folding_spec.tp_size > 1
        zero_partition_count = None
        zero_param_families = None
        if folded_autoep_tp:
            zero_partition_count = dist.get_world_size(group=self.optimizer.dp_process_group)
            zero_param_families = self._autoep_zero_optimizer_param_families()
        # Repartitioning to a new DP size merges every saved partition.
        load_all_partitions = (self.zero_elastic_checkpoint()
                               or len(zero_ckpt_names) != dist.get_world_size(group=self.optimizer.dp_process_group))
        for i, ckpt_name in enumerate(zero_ckpt_names):
            _state = None
            if ckpt_name is None:
                _state = {OPTIMIZER_STATE_DICT: None}
            # Fully load state for current rank
            elif load_all_partitions or dist.get_rank(group=self.optimizer.dp_process_group) == i:
                _state = self.checkpoint_engine.load(
                    ckpt_name,
                    map_location='cpu',
                )
            else:
                _state = {OPTIMIZER_STATE_DICT: None}
            if _state.get(OPTIMIZER_STATE_DICT) is not None or FOLDING_METADATA_KEY in _state:
                DeepSpeedEngine._validate_autoep_folding_checkpoint_metadata(
                    _state,
                    folding_spec=folding_spec,
                    family="zero_optimizer_state",
                    zero_partition_group="per_family",
                    zero_partition_count=zero_partition_count,
                    tp_rank=groups.get_tensor_model_parallel_rank() if folded_autoep_tp else None,
                    zero_partition_rank=i if folded_autoep_tp else None,
                    param_families=zero_param_families)
            zero_sd_list.append(_state)

        zero_optimizer_sd = [sd[OPTIMIZER_STATE_DICT] for sd in zero_sd_list]
        logger.info(f"successfully read {len(zero_optimizer_sd)} ZeRO state_dicts for rank {self.global_rank}")
        return zero_optimizer_sd

    def _get_all_zero_checkpoints(self, load_dir, tag):
        for bf16_mode in [self.bfloat16_enabled(), not self.bfloat16_enabled()]:
            zero_ckpt_names = self._get_all_zero_checkpoint_names(load_dir, tag, bf16_mode)
            if zero_ckpt_names is not None:
                # Warn if loading checkpoint of different bit16 type
                if bf16_mode is not self.bfloat16_enabled():
                    checkpoint_bit16 = BFLOAT16 if bf16_mode else FP16
                    engine_bit16 = BFLOAT16 if self.bfloat16_enabled() else FP16
                    logger.warning(f'Loading {checkpoint_bit16} zero checkpoints into {engine_bit16} training engine')
                return self._get_all_zero_checkpoint_state_dicts(zero_ckpt_names)

        return None

    def _checkpoint_tag_validation(self, tag):
        if self.checkpoint_tag_validation_enabled():
            s_hash = hashlib.sha1(tag.encode())
            bhash = torch.ByteTensor([s_hash.digest()]).flatten().to(self.device)
            max_bhash = bhash.clone()
            min_bhash = bhash.clone()
            dist.all_reduce(max_bhash, op=dist.ReduceOp.MAX)
            dist.all_reduce(min_bhash, op=dist.ReduceOp.MIN)
            valid = all(min_bhash == bhash) and all(max_bhash == bhash)
            msg = (f"[rank={dist.get_rank()}] The checkpoint tag name '{tag}' is not consistent across "
                   "all ranks. Including rank unique information in checkpoint tag could cause issues when "
                   "restoring with different world sizes.")
            if self.checkpoint_tag_validation_fail():
                assert valid, msg
            elif not valid:
                logger.warning(msg)

    def save_checkpoint(self, save_dir, tag=None, client_state={}, save_latest=True, exclude_frozen_parameters=False):
        """Save training checkpoint

        Arguments:
            save_dir: Required. Directory for saving the checkpoint
            tag: Optional. Checkpoint tag used as a unique identifier for the checkpoint, global step is
                used if not provided. Tag name must be the same across all ranks.
            client_state: Optional. State dictionary used for saving required training states in the client code.
            save_latest: Optional. Save a file 'latest' pointing to the latest saved checkpoint.
            exclude_frozen_parameters: Optional. Exclude frozen parameters from checkpointed state.
        Important: all processes must call this method and not just the process with rank 0. It is
        because each process needs to save its master weights and scheduler+optimizer states. This
        method will hang waiting to synchronize with other processes if it's called just for the
        process with rank 0.

        """
        if not save_dir:
            raise ValueError(f"save_dir must be a non-empty string, got {save_dir!r}")
        from deepspeed.utils.bwc import bwc_pipeline_parallel_world_size
        if (self.mpu is not None and not self.pipeline_parallelism and self.sequence_parallel_size == 1
                and not hasattr(self.mpu, 'initialize_sequence_parallel')
                and bwc_pipeline_parallel_world_size(self.mpu) == 1
                and self.dp_world_size * self.mp_world_size < dist.get_world_size()):
            # Each independent replica has a data parallel rank 0 for every tensor parallel rank, and they would
            # write the same files.
            raise RuntimeError(
                f"Cannot save a checkpoint of an engine whose tensor and data parallel groups span "
                f"{self.dp_world_size * self.mp_world_size} of {dist.get_world_size()} ranks yet: its independent "
                "replicas would overwrite each other's files (see https://github.com/deepspeedai/DeepSpeed/issues/9081)."
            )

        if self._optimizer_has_ckpt_event_prologue():
            # Custom preparation for checkpoint save, if applicable
            self.optimizer.checkpoint_event_prologue()

        rank = self.local_rank if self.use_node_local_storage() else self.global_rank

        # This is to make sure the checkpoint names are created without collision
        # There seems to be issue creating them in parallel

        # Ensure save_dir directory exists
        if rank == 0:
            self.checkpoint_engine.makedirs(save_dir, exist_ok=True)
        dist.barrier()

        if tag is None:
            tag = f"global_step{self.global_steps}"

        # Ensure tag is a string
        tag = str(tag)
        commit_info = CheckpointCommitInfo(tag=tag, save_dir=save_dir, save_latest=save_latest)

        self.checkpoint_engine.create(commit_info)

        # Ensure checkpoint tag is consistent across ranks
        self._checkpoint_tag_validation(tag)

        if self.has_moe_layers:
            self.save_non_zero_checkpoint = False
            self._create_checkpoint_file(save_dir, tag, False)
            self._save_moe_checkpoint(save_dir,
                                      tag,
                                      client_state=client_state,
                                      exclude_frozen_parameters=exclude_frozen_parameters)

        # We distribute the task of saving layer checkpoint files among
        # data parallel instances, so all procs should call _save_checkpoint.
        # All procs then call module_state_dict(), but only procs of data
        # parallel rank 0 save the general model params.
        if not self.has_moe_layers:
            self._create_checkpoint_file(save_dir, tag, False)
            self._save_checkpoint(save_dir,
                                  tag,
                                  client_state=client_state,
                                  exclude_frozen_parameters=exclude_frozen_parameters)

        if self.save_zero_checkpoint:
            self._create_zero_checkpoint_files(save_dir, tag)
            self._save_zero_checkpoint(save_dir, tag)

        if self.zero_nvme_offload_optimizer():
            from shutil import copytree, disk_usage
            rank_dir = "rank" + dp_index_to_str(rank)
            offload_dir = self.optimizer.optimizer_swapper.swap_folder
            offload_ckpt_dir = os.path.join(save_dir, tag, "offloaded_tensors", rank_dir)
            _, _, free = disk_usage(save_dir)
            logger.info(
                f"Copying NVMe offload files from {offload_dir} to {offload_ckpt_dir}, {free / 1e9:,.2f} GB free on target filesystem..."
            )
            copytree(offload_dir,
                     offload_ckpt_dir,
                     ignore=lambda _, dir_list: list(filter(lambda x: 'gradient' in x, dir_list)),
                     dirs_exist_ok=False)
            _, _, free = disk_usage(save_dir)
            logger.info(f"Copying complete! {free / 1e9:,.2f} GB free on target filesystem")

        if self._optimizer_has_ckpt_event_epilogue():
            self.optimizer.checkpoint_event_epilogue()

        # Save latest checkpoint tag
        if not self.checkpoint_engine.is_decoupled():
            commit_info = CheckpointCommitInfo(tag=tag, save_dir=save_dir, save_latest=save_latest)
            self.checkpoint_engine.commit(commit_info)
            # Every rank must finish writing its files for `tag` before `latest` points at it.
            dist.barrier()
            if save_latest and self.global_rank == 0:
                self._write_latest_tag(save_dir, tag)
        elif self.super_offload():
            # The decoupled writer reads the fp32 weights and Adam state from shared memory, which SuperOffload
            # updates in the next backward, before step() would commit this save.
            self._commit_decoupled_checkpoint()

        dist.barrier()

        return True

    def _commit_decoupled_checkpoint(self):
        assert self.checkpoint_engine.is_decoupled(), \
            f'{self.checkpoint_engine} is not a Decoupled Checkpoint Engine'

        commit_info = self.checkpoint_engine.get_commit_info()
        if commit_info is None:
            return

        self.checkpoint_engine.commit(commit_info)

        # Every rank must finish writing its files for the tag before `latest` points at it.
        dist.barrier()
        if self.global_rank == 0 and commit_info.save_latest:
            self._write_latest_tag(commit_info.save_dir, commit_info.tag)

        dist.barrier()

    @staticmethod
    def _write_latest_tag(save_dir, tag):
        # Write to a temporary file and rename it over `latest`, so a crash mid-write never
        # leaves `latest` empty or truncated; readers see either the old tag or the new one.
        latest_path = os.path.join(save_dir, 'latest')
        tmp_path = f"{latest_path}.tmp.{os.getpid()}"
        with open(tmp_path, 'w') as fd:
            fd.write(tag)
            fd.flush()
            os.fsync(fd.fileno())
        os.replace(tmp_path, latest_path)

    def _get_non_moe_state_dict(self, full_state_dict):
        """Remove expert-param keys from state dict, keeping all non-expert params.

        Handles both native MoE (deepspeed_moe.experts.*) and AutoEP (experts.w1/w2/w3).
        Preserves: router weights, shared_experts, any legacy/manually-built
        expert_bias keys, all non-MoE params.
        """
        try:
            from deepspeed.module_inject.auto_ep_layer import AutoEPMoELayer as _AutoEPMoELayer
        except ImportError:
            _AutoEPMoELayer = None

        expert_param_keys = set()

        for n_module, module in self.module.named_modules():
            module_prefix = f"{n_module}." if n_module else ""
            if isinstance(module, MoE):
                # Native MoE: remove keys with 'expert' except gate, scoped to this module
                for key in full_state_dict.keys():
                    if key.startswith(module_prefix) and 'expert' in key and 'moe.gate.wg.weight' not in key:
                        expert_param_keys.add(key)
            elif _AutoEPMoELayer is not None and isinstance(module, _AutoEPMoELayer):
                # AutoEP: remove only the fused expert weight keys (w1, w2, w3)
                experts_prefix = f"{module_prefix}experts."
                for key in full_state_dict.keys():
                    if key.startswith(experts_prefix) and key[len(experts_prefix):] in ('w1', 'w2', 'w3'):
                        expert_param_keys.add(key)

        for key in expert_param_keys:
            full_state_dict.pop(key)

        return full_state_dict

    def _common_checkpoint_state(self, module_state_dict, zero_optimizer_state, save_frozen_param):
        return dict(module=module_state_dict,
                    buffer_names=self._get_buffer_names(),
                    optimizer=self.optimizer.state_dict() if self.optimizer and not zero_optimizer_state else None,
                    param_shapes=self._get_zero_param_shapes() if self.optimizer and zero_optimizer_state else None,
                    frozen_param_shapes=self._get_zero_frozen_param_attributes(self._get_param_shape_func)
                    if save_frozen_param else None,
                    shared_params=self._get_shared_params() if self.optimizer and zero_optimizer_state else None,
                    frozen_param_fragments=self._get_zero_frozen_param_attributes(self._get_param_fragment_func)
                    if save_frozen_param else None,
                    lr_scheduler=self.lr_scheduler.state_dict() if self.lr_scheduler is not None else None,
                    data_sampler=self.training_dataloader.data_sampler.state_dict() if
                    (self.training_dataloader is not None and self.curriculum_learning_enabled()) else None,
                    random_ltd=self.random_ltd_scheduler.state_dict() if self.random_ltd_enabled() else None,
                    skipped_steps=self.skipped_steps,
                    global_steps=self.global_steps,
                    global_samples=self.global_samples,
                    dp_world_size=self.seq_dp_world_size,
                    mp_world_size=self.mp_world_size,
                    **_checkpoint_parallel_metadata(self.mpu),
                    ds_config=self.config,
                    ds_version=version)

    def _save_moe_checkpoint(self, save_dir, tag, client_state={}, exclude_frozen_parameters=False):
        save_path = self._get_ckpt_name(save_dir, tag)

        try:
            from deepspeed.module_inject.auto_ep_layer import AutoEPMoELayer as _AutoEPMoELayer
        except ImportError:
            _AutoEPMoELayer = None

        folding_spec = getattr(self, "_autoep_folding_spec", None)
        folded_autoep_tp = folding_spec is not None and folding_spec.tp_size > 1

        def folding_metadata(*,
                             family,
                             ep_rank,
                             zero_partition_group,
                             zero_partition_rank,
                             zero_partition_count,
                             param_families=None):
            if not folded_autoep_tp:
                return None
            return DeepSpeedEngine._make_autoep_folding_metadata(folding_spec,
                                                                 family=family,
                                                                 ep_rank=ep_rank,
                                                                 zero_partition_group=zero_partition_group,
                                                                 zero_partition_rank=zero_partition_rank,
                                                                 zero_partition_count=zero_partition_count,
                                                                 param_families=param_families)

        def autoep_expert_writer() -> bool:
            if folded_autoep_tp:
                return groups._get_data_parallel_rank() < folding_spec.ep_size
            return self.checkpoint_engine.is_data_parallel_writer(exp_dp_rank)

        # A hack to save the checkpointing directory. Pipeline parallelism overrides
        # module_state_dict() and uses this path to save the model. module_state_dict()
        # then instead just returns None.

        # Using layer_#_export_# to save the model's expert state_dict
        autoep_layer_info = []
        autoep_group_names = set()
        moe_layer_id = 0
        found_native_moe = False
        found_autoep = False
        for n_module, module in self.module.named_modules():
            if isinstance(module, MoE):  # and deepspeed.comm.get_rank() == 0:
                found_native_moe = True
                if self.zero_optimization_partition_weights() and found_autoep:
                    raise RuntimeError("AutoEP with ZeRO Stage 3 checkpointing does not support models that also "
                                       "contain native DeepSpeed MoE layers.")
                group_name = module.expert_group_name
                num_local_experts = module.num_local_experts
                expp_rank = groups._get_expert_parallel_rank(group_name)
                exp_dp_rank = groups._get_expert_data_parallel_rank(group_name)
                if not self.checkpoint_engine.is_data_parallel_writer(exp_dp_rank):
                    moe_layer_id += 1
                    continue

                # get all moe parameters
                moe_state_dict = {}
                for n, p in module.state_dict().items():
                    if 'expert' in n and 'moe.gate.wg.weight' not in n:
                        moe_state_dict[n_module + '.' + n] = p
                moe_str_prefix = '.deepspeed_moe.experts.deepspeed_experts.'
                # Reorder the moe name rank, so that each checkpoint only has one expert
                experts_state_dict = defaultdict(dict)
                for key in list(moe_state_dict.keys()):
                    m = re.match(f".*{moe_str_prefix}([0-9]+).*", key)

                    local_expert_id = None
                    if not m:
                        logger.warning(f'No expert found in key {key}.')
                    else:
                        local_expert_id = m.group(1)

                    global_expert_id = expp_rank * \
                        num_local_experts + int(local_expert_id)
                    expert_key = key.replace(f'{moe_str_prefix}{local_expert_id}',
                                             f'{moe_str_prefix}{global_expert_id}')
                    # truncating extra tensor (shared) storage
                    truncated = moe_state_dict.pop(key).clone().detach()
                    experts_state_dict[str(global_expert_id)][expert_key] = truncated

                # let save the moe parameters
                for global_expert_id, expert_state_dict in experts_state_dict.items():
                    # save the moe parameters
                    moe_save_path = self._get_expert_ckpt_name(save_dir,
                                                               moe_layer_id,
                                                               global_expert_id,
                                                               tag,
                                                               checkpoint_mp_rank=self.checkpoint_mp_rank)
                    if self.random_ltd_enabled():
                        expert_state_dict = remove_random_ltd_state_dict(expert_state_dict)
                    saveable_state_dict = expert_state_dict
                    if self.checkpoint_engine.preserves_storage_sharing():
                        saveable_state_dict = clone_tensors_for_torch_save(expert_state_dict)
                    self.checkpoint_engine.save(saveable_state_dict, moe_save_path)
                moe_layer_id += 1

            elif _AutoEPMoELayer is not None and isinstance(module, _AutoEPMoELayer):
                found_autoep = True
                if self.zero_optimization_partition_weights() and found_native_moe:
                    raise RuntimeError("AutoEP with ZeRO Stage 3 checkpointing does not support models that also "
                                       "contain native DeepSpeed MoE layers.")
                if self.zero_optimization_partition_weights() and self.zero_nvme_offload_optimizer():
                    raise RuntimeError("AutoEP with ZeRO Stage 3 checkpointing does not support NVMe optimizer "
                                       "swapping yet because expert state is restored from ZeRO optimizer shards.")
                group_name = module.ep_group_name
                num_local_experts = module.num_local_experts
                expp_rank = groups._get_expert_parallel_rank(group_name)
                exp_dp_rank = groups._get_expert_data_parallel_rank(group_name)
                module_prefix = f"{n_module}." if n_module else ""
                expert_params = [getattr(module.experts, wname) for wname in ('w1', 'w2', 'w3')]
                expert_affine_maps = {}
                for wname, param in zip(('w1', 'w2', 'w3'), expert_params):
                    param_metadata = getattr(param, DS_AUTOEP_UC_META, None)
                    if not isinstance(param_metadata, dict) or AFFINE_MAP not in param_metadata:
                        raise RuntimeError(f"AutoEP expert parameter {module_prefix}experts.{wname} "
                                           "is missing save-time affine map metadata.")
                    expert_affine_maps[f"{module_prefix}experts.{wname}"] = param_metadata[AFFINE_MAP]
                if self.zero_optimization_partition_weights():
                    frozen_expert_names = [
                        f"{module_prefix}experts.{wname}" for wname, param in zip(('w1', 'w2', 'w3'), expert_params)
                        if not param.requires_grad
                    ]
                    if frozen_expert_names:
                        raise RuntimeError("AutoEP with ZeRO Stage 3 checkpointing does not support frozen expert "
                                           "parameters yet because frozen fragments are not stored in ZeRO optimizer "
                                           f"shards: {frozen_expert_names}")

                # Collect metadata on ALL ranks (before writer guard)
                autoep_layer_info.append({
                    'moe_layer_id':
                    moe_layer_id,
                    'module_path':
                    n_module,
                    'num_experts':
                    module.num_experts,
                    'num_local_experts':
                    num_local_experts,
                    'ep_size':
                    module.ep_size,
                    AUTOEP_EXPERT_PLACEMENT:
                    module.expert_placement_descriptor,
                    AUTOEP_AFFINE_MAPS: {
                        AFFINE_MAP_VERSION: AFFINE_MAP_FORMAT_VERSION,
                        AFFINE_MAP_PARAMS: expert_affine_maps,
                    },
                    'expert_key_prefix':
                    f"{module_prefix}experts",
                    AUTOEP_ZERO3_EXPERT_STATE_FORMAT_KEY:
                    AUTOEP_ZERO3_PARTITIONED_EXPERT_STATE_FORMAT
                    if self.zero_optimization_partition_weights() else 'per_expert_files',
                    AUTOEP_ZERO3_EXPERT_STATE_FORMAT_VERSION_KEY:
                    AUTOEP_ZERO3_EXPERT_STATE_FORMAT_VERSION if self.zero_optimization_partition_weights() else None,
                    'ep_group_name':
                    group_name,
                    'ep_rank':
                    expp_rank,
                    'expert_data_parallel_rank':
                    exp_dp_rank,
                    'expert_data_parallel_world_size':
                    groups._get_expert_data_parallel_world_size(group_name),
                    'global_expert_start':
                    expp_rank * num_local_experts,
                    'global_expert_end':
                    expp_rank * num_local_experts + num_local_experts,
                })
                autoep_group_names.add(group_name)
                if len(autoep_group_names) > 1:
                    raise RuntimeError(f"AutoEP checkpointing requires a single EP group size, but found "
                                       f"multiple groups: {sorted(autoep_group_names)}. "
                                       f"All AutoEPMoELayer instances must use the same ep_size.")

                # Gate file writes behind writer guard. Folded AutoEP+AutoTP needs
                # one expert shard per (TP rank, EP rank), not only mp_rank_00.
                if self.zero_optimization_partition_weights():
                    moe_layer_id += 1
                    continue

                with deepspeed.zero.GatheredParameters(expert_params):
                    if autoep_expert_writer():
                        # Slice fused 3D tensors into per-expert state dicts.
                        for local_expert_id in range(num_local_experts):
                            global_expert_id = expp_rank * num_local_experts + local_expert_id
                            expert_state_dict = {}
                            for wname in ('w1', 'w2', 'w3'):
                                fused_key = f"{module_prefix}experts.{wname}"
                                param = getattr(module.experts, wname)
                                expert_state_dict[f"{fused_key}.{global_expert_id}"] = (
                                    param[local_expert_id].clone().detach())
                            if folded_autoep_tp:
                                expert_state_dict[FOLDING_METADATA_KEY] = folding_metadata(
                                    family="routed_expert",
                                    ep_rank=expp_rank,
                                    zero_partition_group="edp",
                                    zero_partition_rank=exp_dp_rank,
                                    zero_partition_count=folding_spec.edp_size,
                                )

                            moe_save_path = self._get_expert_ckpt_name(save_dir,
                                                                       moe_layer_id,
                                                                       global_expert_id,
                                                                       tag,
                                                                       checkpoint_mp_rank=self.checkpoint_mp_rank)
                            saveable = expert_state_dict
                            if self.checkpoint_engine.preserves_storage_sharing():
                                saveable = clone_tensors_for_torch_save(expert_state_dict)
                            self.checkpoint_engine.save(saveable, moe_save_path)

                moe_layer_id += 1

        if autoep_layer_info:
            DeepSpeedEngine._validate_autoep_zero3_partitioned_metadata(autoep_layer_info,
                                                                        model=self.module,
                                                                        require_partitioned=False,
                                                                        validate_runtime_placement=True)

        self._curr_ckpt_path = os.path.join(save_dir, tag)

        largest_group_name = groups._get_max_expert_size_name()
        expp_rank = groups._get_expert_parallel_rank(largest_group_name)
        exp_dp_rank = groups._get_expert_data_parallel_rank(largest_group_name)
        is_expert_dp_writer = self.checkpoint_engine.is_data_parallel_writer(exp_dp_rank)
        expert_checkpoint_writer = (groups._get_data_parallel_rank() < folding_spec.ep_size
                                    if folded_autoep_tp else is_expert_dp_writer)

        # Non-ZeRO AutoEP keeps per-expert optimizer files. ZeRO-1/2 and ZeRO-3
        # restore optimizer state from ZeRO shards, so do not emit an empty
        # per-expert optimizer payload for those stages.
        if not self.zero_optimization_partition_weights():
            if not expert_checkpoint_writer:
                return
            if not self.zero_optimization():
                optimizer_state = {'optimizer': self.optimizer.state_dict() if self.optimizer else None}
                if folded_autoep_tp:
                    optimizer_state[FOLDING_METADATA_KEY] = folding_metadata(
                        family="routed_expert",
                        ep_rank=expp_rank,
                        zero_partition_group="edp",
                        zero_partition_rank=exp_dp_rank,
                        zero_partition_count=folding_spec.edp_size)
                # TODO: why use BufferedWriter not the path
                file_path = self._get_optimizer_ckpt_name(save_dir, tag, expp_rank)
                saveable_state_dict = optimizer_state
                if self.checkpoint_engine.preserves_storage_sharing():
                    saveable_state_dict = clone_tensors_for_torch_save(optimizer_state)
                self.checkpoint_engine.save(saveable_state_dict, file_path)

        # Load flow uses below saved file for model parameters, RNG and more
        if self.zero_optimization_partition_weights() or dist.get_rank(group=self.data_parallel_group) == 0:
            # Get non-moe parameters
            # Classes DeepSpeedEngine and PipelineEngine have different behavior for method module_state_dict.
            # DeepSpeedEngine returns the state dict, where PipelineEngine saves the state dict and returns None.
            # We need to get the state dict, therefore, call to DeepSpeedEngine (base class for PipelineEngine)
            model_state_dict = self._get_non_moe_state_dict(
                DeepSpeedEngine.module_state_dict(self, exclude_frozen_parameters=exclude_frozen_parameters))

            zero_optimizer_state = self.zero_optimization()
            save_frozen_param = self.zero_optimization_partition_gradients() and not exclude_frozen_parameters
            zero_param_shapes = self._get_zero_param_shapes() if self.optimizer and zero_optimizer_state else None
            if autoep_layer_info and self.zero_optimization_partition_weights():
                DeepSpeedEngine._validate_autoep_zero3_partitioned_metadata(autoep_layer_info, model=self.module)
                expert_param_names = DeepSpeedEngine._autoep_expert_parameter_names(autoep_layer_info, self.module)
                zero_shape_names = {
                    name
                    for param_group_shapes in (zero_param_shapes or [])
                    for name in param_group_shapes.keys()
                }
                missing_expert_shapes = expert_param_names - zero_shape_names
                if missing_expert_shapes:
                    raise RuntimeError("AutoEP ZeRO-3 checkpoint metadata references expert parameters that are "
                                       f"missing from ZeRO param_shapes: {sorted(missing_expert_shapes)}")
            universal_checkpoint_info = getattr(self.module, UNIVERSAL_CHECKPOINT_INFO, None)
            if universal_checkpoint_info is not None:
                universal_checkpoint_info = dict(universal_checkpoint_info)
            elif autoep_layer_info:
                universal_checkpoint_info = {}
            if autoep_layer_info:
                universal_checkpoint_info.setdefault(UNIVERSAL_CHECKPOINT_VERSION_KEY,
                                                     UNIVERSAL_CHECKPOINT_VERSION_VALUE)
                universal_checkpoint_info[EXPERT_PARAMETER_PATTERNS] = [r'.*\.experts\.w[123]$']
                universal_checkpoint_info['ds_autoep_layers'] = autoep_layer_info

            state = self._common_checkpoint_state(model_state_dict, zero_optimizer_state, save_frozen_param)
            self._save_native_zero3_empty_parameter_shapes(state)
            state['num_experts'] = self.num_experts
            state['ds_autoep_layers'] = autoep_layer_info if autoep_layer_info else None
            if universal_checkpoint_info is not None:
                state[UNIVERSAL_CHECKPOINT_INFO] = universal_checkpoint_info
            if folded_autoep_tp:
                ep_group_name = f"ep_size_{folding_spec.ep_size}"
                state[FOLDING_METADATA_KEY] = folding_metadata(
                    family="dense",
                    ep_rank=groups._get_expert_parallel_rank(ep_group_name),
                    zero_partition_group="dense_dp",
                    zero_partition_rank=groups._get_data_parallel_rank(),
                    zero_partition_count=folding_spec.dp_size,
                    param_families=DeepSpeedEngine._autoep_non_expert_param_families(model_state_dict))
            # Check for reserved-key collisions with client_state
            reserved_keys = {
                'ds_autoep_layers', 'autoep_layers', UNIVERSAL_CHECKPOINT_INFO, FOLDING_METADATA_KEY,
                CHECKPOINT_PARALLEL_DIMS
            }
            collisions = reserved_keys.intersection(client_state.keys())
            if collisions:
                raise KeyError(f"client_state contains reserved checkpoint keys: {sorted(collisions)}. "
                               f"These keys are used internally by DeepSpeed checkpoint metadata.")
            state.update(client_state)
            logger.info(f'Saving model checkpoint: {save_path}')
            saveable_state_dict = state
            if self.checkpoint_engine.preserves_storage_sharing():
                saveable_state_dict = clone_tensors_for_torch_save(state)
            self.checkpoint_engine.save(saveable_state_dict, save_path)

    def _create_checkpoint_file(self, save_dir, tag, zero_checkpoint):
        name_function = (self._get_zero_ckpt_name if zero_checkpoint else self._get_ckpt_name)
        try:
            checkpoint_name = name_function(save_dir, tag)
            path = os.path.dirname(checkpoint_name)
            self.checkpoint_engine.makedirs(path, exist_ok=True)
        except OSError:
            logger.error(f"Failed saving model checkpoint to {save_dir} with tag {tag}")
            return False

        return True

    def _create_zero_checkpoint_files(self, save_dir, tag):
        success = True
        # zero checkpoint files are created sequentially
        for rank in range(dist.get_world_size(self.optimizer.dp_process_group)):
            if rank == self.global_rank:
                success = self._create_checkpoint_file(save_dir, tag, True)

        return success

    def _save_checkpoint(self, save_dir, tag, client_state={}, exclude_frozen_parameters=False):

        save_path = self._get_ckpt_name(save_dir, tag)

        zero_optimizer_state = self.zero_optimization()

        save_frozen_param = self.zero_optimization_partition_gradients() and not exclude_frozen_parameters

        # A hack to save the checkpointing directory. Pipeline parallelism overrides
        # module_state_dict() and uses this path to save the model. module_state_dict()
        # then instead just returns None.  The module_state_dict() implementation in
        # PipelineEngine expects the save path to be set in self._curr_ckpt_path.
        self._curr_ckpt_path = os.path.join(save_dir, tag)
        module = self.module_state_dict(exclude_frozen_parameters=exclude_frozen_parameters)
        self._curr_ckpt_path = None

        state = self._common_checkpoint_state(module, zero_optimizer_state, save_frozen_param)
        self._save_native_zero3_empty_parameter_shapes(state)
        autotp_uc_info = getattr(self.module, UNIVERSAL_CHECKPOINT_INFO, None)
        if autotp_uc_info is None and zero_optimizer_state:
            autotp_uc_info = _default_universal_checkpoint_info(state[CHECKPOINT_PARALLEL_DIMS])
        if autotp_uc_info is not None:
            state[UNIVERSAL_CHECKPOINT_INFO] = autotp_uc_info
        if CHECKPOINT_PARALLEL_DIMS in client_state:
            raise KeyError(f"client_state contains reserved checkpoint key: {CHECKPOINT_PARALLEL_DIMS}. "
                           "This key is used internally by DeepSpeed checkpoint metadata.")
        state.update(client_state)
        log_dist(message=f'Saving model checkpoint: {save_path}', ranks=[0])

        if self.save_non_zero_checkpoint:
            self.checkpoint_engine.save(state_dict=state, path=save_path)

    def _save_native_zero3_empty_parameter_shapes(self, checkpoint):
        # Keep the existing native ZeRO-3 wire representation of an empty
        # parameter: a flat placeholder, with its logical shape in metadata.
        # Unlike frozen parameters, trainable empty parameters remain present
        # even when exclude_frozen_parameters is set.
        if not self.zero_optimization_partition_weights() or checkpoint['module'] is None:
            return
        module = checkpoint['module']
        saved_params = set()
        shapes = OrderedDict()
        for name, param in self.module.named_parameters(remove_duplicate=False):
            if not hasattr(param, 'ds_id') and param.numel() == 0 and name in module:
                module[name] = module[name].reshape(-1)
                shapes[name] = param.shape
                saved_params.add(param)

        # Store internal shapes in the module's existing state_dict metadata,
        # not the top-level client_state namespace. Track optimizer-excluded
        # trainable empties separately for fp32 checkpoint conversion.
        if not hasattr(module, "_metadata"):
            module = OrderedDict(module)
            checkpoint['module'] = module
        metadata = copy(getattr(module, "_metadata", {}))
        root_metadata = copy(metadata.get("", {}))
        trainable = []
        # With exclude_frozen_parameters a canonical name can be omitted
        # while another registered name of the same parameter remains.
        for name, param in self.module.named_parameters():
            if param not in saved_params:
                continue
            shapes[name] = param.shape
            if param.requires_grad:
                trainable.append(name)
            if checkpoint['frozen_param_shapes'] is not None:
                checkpoint['frozen_param_shapes'][name] = param.shape
                checkpoint['frozen_param_fragments'][name] = param.detach().cpu().reshape(-1)
        root_metadata[ZERO3_EMPTY_PARAM_METADATA] = {"shapes": shapes, "trainable": trainable}
        metadata[""] = root_metadata
        module._metadata = metadata

    def _restore_native_zero3_empty_parameter_shapes(self, checkpoint, allow_legacy_fallback):
        # Restore the saved source shape. PyTorch or the caller's custom load
        # function decides how that source shape maps to the destination.
        # The native loader only selects model-state files named for the
        # destination ZeRO stage. Older checkpoints may store an unparsed config.
        if not self.zero_optimization_partition_weights():
            return checkpoint
        module = copy(checkpoint['module'])
        metadata = copy(getattr(module, "_metadata", {}))
        root_metadata = copy(metadata.get("", {}))
        empty_metadata = root_metadata.pop(ZERO3_EMPTY_PARAM_METADATA, None)
        if empty_metadata is not None:
            metadata[""] = root_metadata
            module._metadata = metadata
            shapes = empty_metadata["shapes"]
        else:
            shapes = dict(checkpoint.get('frozen_param_shapes') or {})
            for group in checkpoint.get('param_shapes') or []:
                shapes.update(group)
        aliases = checkpoint.get('shared_params') or {}
        # Actual buffers are stored as values, not partition placeholders.
        # Optimizer-owned and frozen nonempty source parameters also must keep
        # their wire representation, even if a destination ties them to an
        # empty parameter. Classify source names before destination identity.
        source_other_names = set(checkpoint.get('buffer_names') or ())
        source_other_names.update(name for group in checkpoint.get('param_shapes') or []
                                  for name, shape in group.items() if torch.Size(shape).numel() != 0)
        source_other_names.update(name for name, shape in (shapes or {}).items() if torch.Size(shape).numel() != 0)

        def source_has_other_kind(name):
            return name in source_other_names or aliases.get(name, name) in source_other_names

        # Legacy ZenFlow could save the transposed physical shape of a
        # partitioned empty parameter. Only the default native loader may
        # retain the historical compatibility with that reversed logical shape.
        saved_config = checkpoint.get('ds_config')
        saved_zero = saved_config.get('zero_optimization') if isinstance(saved_config, dict) else None
        # Historical writers could have saved just a config filename. Do not
        # reopen it; in that case the original source option is unavailable.
        source_may_use_zenflow = (not isinstance(saved_config, dict)
                                  or (isinstance(saved_zero, dict) and saved_zero.get('zenflow') not in (None, False)))
        legacy_zenflow = empty_metadata is None and allow_legacy_fallback and self.zenflow and source_may_use_zenflow
        legacy_targets = dict(self.module.named_parameters(remove_duplicate=False)) if legacy_zenflow else {}

        # Use saved names rather than destination names when possible: a custom
        # load function can rename parameters or adapt their shapes.
        if shapes is not None:
            for name, saved in module.items():
                if source_has_other_kind(name):
                    continue
                canonical = aliases.get(name, name)
                shape = shapes.get(name, shapes.get(canonical))
                if shape is not None and torch.Size(shape).numel() == 0 and torch.is_tensor(saved) and tuple(
                        saved.shape) == (0, ):
                    target = legacy_targets.get(name)
                    if (target is not None and not hasattr(target, "ds_id") and target.numel() == 0 and len(shape) == 2
                            and tuple(target.shape) == tuple(reversed(shape))):
                        shape = target.shape
                    module[name] = saved.reshape(shape)

        if empty_metadata is None and allow_legacy_fallback:
            # Old native checkpoints loaded flat placeholders into partitioned
            # parameters. When no source shape or other source kind is known,
            # preserve that behavior for the default loader using the logical
            # destination shape. Custom loaders still see the saved shape.
            for name, param in self.module.named_parameters(remove_duplicate=False):
                if hasattr(param, "ds_id") or param.numel() != 0 or source_has_other_kind(name):
                    continue
                canonical = aliases.get(name, name)
                if shapes is not None and (name in shapes or canonical in shapes):
                    continue
                saved = module.get(name)
                if torch.is_tensor(saved) and tuple(saved.shape) == (0, ):
                    module[name] = saved.reshape(param.shape)
        return {**checkpoint, 'module': module}

    def _get_buffer_names(self):
        buffer_names = []

        # we save buffer names so that we could extract later the real buffers from the saved
        # state_dict["module"] in the non-zero checkpoint - the buffers are already there but they
        # are intermixed with param placeholders

        # have to traverse the tree to be able to skip non-persistent buffers
        def get_layer_named_buffers(module, prefix=""):
            for name, buf in module.named_buffers(recurse=False):
                if buf is not None and name not in module._non_persistent_buffers_set:
                    buffer_names.append(prefix + name)

            for name, child in module.named_children():
                if child is not None:
                    get_layer_named_buffers(child, prefix + name + ".")

        get_layer_named_buffers(self.module, prefix="")

        return buffer_names

    def _get_param_shape_func(self, param):
        return param.ds_shape if hasattr(param, 'ds_id') else param.shape

    def _get_param_fragment_func(self, param):
        tensor = param.ds_tensor if hasattr(param, 'ds_id') else param
        if is_quantized_partition(tensor):
            # Checkpoints store full-precision fragments; raw int8 codes have no scales.
            tensor = get_weight_quantizer().dequantize(tensor.data,
                                                       getattr(tensor, QUANT_SCALE_ATTR),
                                                       dtype=param.dtype)
        return tensor.detach().cpu()

    def _restore_frozen_param_fragment(self, param, saved):
        if saved.dtype == torch.int8:
            raise RuntimeError("This checkpoint stores frozen parameter fragments as int8 codes without their "
                               "scales, so the frozen weights cannot be restored. Reload the base model "
                               "weights and save a new checkpoint with this version.")

        if not hasattr(param, 'ds_id'):
            param.data.copy_(saved.to(param.device))
            return

        tensor = param.ds_tensor
        if not is_quantized_partition(tensor):
            tensor.data.copy_(saved.to(tensor.device))
            return

        restored = get_weight_quantizer().dequantize(tensor.data, getattr(tensor, QUANT_SCALE_ATTR), dtype=param.dtype)
        restored.copy_(saved.to(restored.device))
        quantized, scale = get_weight_quantizer().quantize(restored)
        tensor.data = quantized
        setattr(tensor, QUANT_SCALE_ATTR, scale)

    def _get_zero_frozen_param_attributes(self, attr_func):
        frozen_param_fragments = OrderedDict()

        # "Frozen" here means "not owned by the optimizer", which also covers zero-element
        # parameters: they are not in the flat groups, so this is where their shape is saved.
        for param in self.module.parameters():
            if is_optimized_parameter(param):
                continue
            if param not in self.param_names:
                raise ValueError(f"failed to find frozen {param} in named params")
            name = self.param_names[param]
            frozen_param_fragments[name] = attr_func(param)

        return frozen_param_fragments

    def _get_zero_param_shapes(self):
        """Returns a dict of name to shape mapping, only for the flattened fp32 weights saved by the
        optimizer. the names are exactly as in state_dict. The order is absolutely important, since
        the saved data is just flattened data with no identifiers and requires reconstruction in the
        same order it was saved.
        We can't rely on self.module.named_parameters() to get the saved tensors, as some params
        will be missing and others unsaved and then it'd be impossible to reconstruct state_dict
        from the flattened weights.
        optimizer.bit16_groups seems to be the easiest to use as it's in all zeroX versions.
        """
        param_group_shapes = []
        cnt = 0
        numel = 0

        # zero2 started using a round_robin_bit16_groups which is a shuffled version of bit16_groups -
        # if we don't use it, we get parameters ordered incorrectly
        if hasattr(self.optimizer, "round_robin_bit16_groups"):
            bit16_groups = self.optimizer.round_robin_bit16_groups
        elif self.bfloat16_enabled() and hasattr(self.optimizer, "bf16_groups"):
            bit16_groups = self.optimizer.bf16_groups
        else:
            bit16_groups = self.optimizer.bit16_groups if self.zero_optimization_stage(
            ) == 2 else self.optimizer.fp16_groups

        for bit16_group in bit16_groups:
            param_shapes = OrderedDict()
            for param in bit16_group:
                cnt += 1
                numel += param.ds_numel if hasattr(param, "ds_numel") else param.numel()
                shape = param.ds_shape if hasattr(param, "ds_shape") else param.shape
                if param not in self.param_names:
                    raise ValueError("failed to find optimizer param in named params")
                name = self.param_names[param]
                param_shapes[name] = shape
            param_group_shapes.append(param_shapes)

        return param_group_shapes

    def _get_shared_params(self):
        """
        Returns a dict of shared params, which can later be used to reconstruct the original state dict,
        e.g. in `zero_to_fp32`. Each dict entry is a pair of param names, where the key is the name
        of the variable that isn't stored and the value is the actual param holding data.
        """
        shared_index = {}
        shared_params_by_full_name = {}

        is_zero3_model = (self.zero_optimization_partition_weights()
                          and any(hasattr(param, "ds_id") for param in self.module.parameters()))

        def get_layer_state_dict(module, prefix=""):
            # handle params
            for name, param in module.named_parameters(recurse=False):
                if param is None or (is_zero3_model and not hasattr(param, "ds_id") and param.numel() != 0):
                    continue
                key = prefix + name

                # When weights are manged by stage 3, we can't rely on param.data_ptr() as it will be reused
                # as weights get gathered and reduced, but param.ds_id is unique across all zero weights
                # (and shared params will have the same param.ds_id)
                param_id = (param.ds_id if hasattr(param, "ds_id") else param) if is_zero3_model else param.data_ptr()

                if param_id in shared_index:
                    # shared weights
                    shared_params_by_full_name[key] = shared_index[param_id]
                else:
                    shared_index[param_id] = key

            for name, child in module.named_children():
                if child is not None:
                    get_layer_state_dict(child, prefix + name + ".")

        if dist.get_rank() == 0:
            get_layer_state_dict(self.module, prefix="")
        # Every native ZeRO-3 rank may restore its own model-state file.
        # Empty parameters are not partitioned and have the same registration
        # identity on each rank; retain their aliases in every file.
        if is_zero3_model:
            canonical_names = {param: name for name, param in self.module.named_parameters()}
            for name, param in self.module.named_parameters(remove_duplicate=False):
                if not hasattr(param, "ds_id") and param.numel() == 0 and name != canonical_names[param]:
                    shared_params_by_full_name[name] = canonical_names[param]

        return shared_params_by_full_name

    def _copy_recovery_script(self, save_path):
        base_dir = os.path.dirname(os.path.dirname(__file__))
        for script in ("zero_to_fp32.py", "zero_to_torch.py"):
            src = os.path.join(base_dir, "utils", script)
            dst = os.path.join(save_path, script)
            copyfile(src, dst)
            self._change_recovery_script_permissions(dst)

    def _change_recovery_script_permissions(self, dst):
        # make executable (safeguard for file shares - Azure as example)
        try:
            os.chmod(dst, os.stat(dst).st_mode | stat.S_IEXEC)
        except (FileNotFoundError, PermissionError) as e:
            #this message is used in unit test TestZeRONonDistributed
            logger.info(
                f'Warning: Could not change permissions for {dst} due to error: {e}. Continuing without changing permissions.'
            )

    def _save_zero_checkpoint(self, save_path, tag):
        zero_checkpoint_name = self._get_zero_ckpt_name(save_path, tag)
        zero_sd = dict(optimizer_state_dict=self.optimizer.state_dict(), ds_config=self.config, ds_version=version)
        if (getattr(self, "_pipeline_checkpoint_groups", False) and self.zero_elastic_checkpoint()
                and self.lr_scheduler is not None):
            from .pipe.checkpoint import uses_native_scheduler_step, scheduled_group_settings
            # Native schedulers reapply their saved iteration on load.
            if not uses_native_scheduler_step(self.lr_scheduler):
                zero_sd[OPTIMIZER_STATE_DICT][PARAM_GROUPS] = [
                    scheduled_group_settings(group) for group in self.basic_optimizer.param_groups
                ]
        folding_spec = getattr(self, "_autoep_folding_spec", None)
        if folding_spec is not None and folding_spec.tp_size > 1:
            ep_group_name = f"ep_size_{folding_spec.ep_size}"
            zero_sd[FOLDING_METADATA_KEY] = DeepSpeedEngine._make_autoep_folding_metadata(
                folding_spec,
                family="zero_optimizer_state",
                ep_rank=groups._get_expert_parallel_rank(ep_group_name),
                zero_partition_group="per_family",
                zero_partition_rank=dist.get_rank(group=self.optimizer.dp_process_group),
                zero_partition_count=dist.get_world_size(group=self.optimizer.dp_process_group),
                param_families=self._autoep_zero_optimizer_param_families(),
            )
        # The fp32 master partitions require grad so that the base optimizer steps them; save them without it, from the
        # device they are on, as every checkpoint engine saved them before.
        self.checkpoint_engine.save(detach_tensors(zero_sd), zero_checkpoint_name)

        if self.global_rank == 0:
            self._copy_recovery_script(save_path)
        ckpt_type = 'zero' if self.zero_optimization() else 'bf16_zero'

    def _replace_module_consolidated_state_dict(self):
        """
        Get a full non-partitioned state_dict with fp16 weights on cpu.
        Important: this function must be called on all ranks and not just rank 0.
        This is similar to nn.Module.state_dict (modelled after _save_to_state_dict)
        This method is used for tensor parallel training.

        Returns:
        OrderedDict: The consolidated state dictionary if the current process rank is 0, otherwise None.
        """
        #TODO: If we use both Zero3 and tensor parallel simultaneously
        # we need to consolidate the gather mechanisms of both.
        state_dict = OrderedDict() if dist.get_rank() == 0 else None

        def get_layer_state_dict(module, prefix=""):
            with GatherReplacedLayerParams(list(module.parameters(recurse=False)), module, enabled=True):
                for name, param in module.named_parameters(recurse=False):
                    if param is None:
                        continue
                    key = prefix + name
                    if (dist.get_rank() == 0):
                        state_dict[key] = param.detach().cpu()

            for name, child in module.named_children():
                if child is not None:
                    get_layer_state_dict(child, prefix + name + ".")

        get_layer_state_dict(self.module, prefix="")

        # ensure that all GPU communication tasks are completed before the process exits
        get_accelerator().synchronize()
        return state_dict

    def _consolidated_16bit_state_dict(self, exclude_frozen_parameters=False):
        """
        Consolidate the 16-bit state dictionary.
        """
        if self.zero_optimization_stage() == ZeroStageEnum.weights:
            return self._zero3_consolidated_16bit_state_dict(exclude_frozen_parameters)
        elif self.autotp_size() > 1:
            return self._replace_module_consolidated_state_dict()

        raise ValueError("consolidated_16bit_state_dict is only applicable to cases where weights are partitioned, "
                         "including Zero Stage 3 and tensor parallelism.")

    def _has_autoep_layers(self):
        try:
            from deepspeed.module_inject.auto_ep_layer import AutoEPMoELayer as _AutoEPMoELayer
        except ImportError:
            return False
        return any(isinstance(module, _AutoEPMoELayer) for _, module in self.module.named_modules())

    def _raise_if_autoep_zero3_consolidated_export(self, operation):
        if self.zero_optimization_partition_weights() and self._has_autoep_layers():
            raise NotImplementedError(f"{operation} is not supported for AutoEP with ZeRO Stage 3 checkpoint "
                                      "partitions. AutoEP expert parameters are partitioned over expert replica "
                                      "groups, so global-DP consolidation would produce incomplete expert tensors. "
                                      "Use ds_to_universal.py for an expert-aware checkpoint conversion.")

    def _zero3_consolidated_16bit_state_dict(self, exclude_frozen_parameters=False):
        """
        Get a full non-partitioned state_dict with fp16 weights on cpu.
        Important: this function must be called on all ranks and not just rank 0.
        This is similar to nn.Module.state_dict (modelled after _save_to_state_dict), but:
        1. consolidates the weights from different partitions on gpu0
        2. works on one layer at a time to require as little gpu0 memory as possible, by
        moving the already consolidated weights to cpu
        3. takes care to keep the shared params shared when gradually copying the params to cpu
        Returns:
            a consolidated fp16 ``state_dict`` on cpu on rank 0, ``None`` on other ranks
        """
        if not self.zero_optimization_partition_weights():
            raise ValueError("this function requires ZeRO-3 mode")
        self._raise_if_autoep_zero3_consolidated_export("_zero3_consolidated_16bit_state_dict")

        state_dict = OrderedDict() if dist.get_rank() == 0 else None
        shared_params = {}
        # GatheredParameters (below) merges only the ZeRO data-parallel partition. When
        # AutoTP is active the result is still a single tensor-parallel shard, so the
        # TP shards must be gathered as well to materialize the full weight on rank 0.
        autotp_enabled = self.autotp_size() > 1

        def get_layer_state_dict(module, prefix=""):
            # gather one layer at a time to be memory-efficient
            # must use modifier_rank=0 to release GPU memory after each layer gathered
            module_params = list(module.parameters(recurse=False))
            with deepspeed.zero.GatheredParameters(module_params, modifier_rank=0):
                with GatherReplacedLayerParams(module_params, module, enabled=autotp_enabled):
                    if dist.get_rank() == 0:
                        # handle params
                        for name, param in module.named_parameters(recurse=False):
                            if param is None or (exclude_frozen_parameters and not param.requires_grad):
                                continue
                            key = prefix + name
                            # can't rely on param.data_ptr() as it will be reused as weights gets
                            # gathered and reduced, but param.ds_id is unique across all zero weights
                            # (and shared params will have the same param.ds_id)
                            param_id = param.ds_id if hasattr(param, "ds_id") else param
                            if param_id in shared_params:
                                # shared weights
                                state_dict[key] = state_dict[shared_params[param_id]]
                            else:
                                state_dict[key] = param.detach().cpu()
                                shared_params[param_id] = key

                        # now buffers - not sure if need to take care of potentially shared weights here
                        for name, buf in module.named_buffers(recurse=False):
                            if (buf is not None and name not in module._non_persistent_buffers_set):
                                state_dict[prefix + name] = buf.detach().cpu()

            for name, child in module.named_children():
                if child is not None:
                    get_layer_state_dict(child, prefix + name + ".")

        # Prepare for checkpoint save by ensuring all parameters are partitioned
        if self._optimizer_has_ckpt_event_prologue():
            self.optimizer.checkpoint_event_prologue()

        see_memory_usage("before get_layer_state_dict", force=False)
        get_layer_state_dict(self.module, prefix="")
        if dist.get_rank() == 0:
            # The recursive traversal deduplicates tied parameters and shared
            # child modules; retain every registered name of an empty tensor.
            for name, param in self.module.named_parameters(remove_duplicate=False):
                if (not hasattr(param, "ds_id") and param.numel() == 0
                        and (param.requires_grad or not exclude_frozen_parameters) and name not in state_dict):
                    state_dict[name] = state_dict[shared_params[param]]
        see_memory_usage("after get_layer_state_dict", force=False)

        if self._optimizer_has_ckpt_event_epilogue():
            self.optimizer.checkpoint_event_epilogue()

        return state_dict

    def save_fp16_model(self, save_dir, save_filename="pytorch_model.bin"):
        """has been renamed to save_16bit_model, keeping this around for backwards
        compatibility"""
        return self.save_16bit_model(save_dir, save_filename)

    def save_16bit_model(self, save_dir, save_filename="pytorch_model.bin", exclude_frozen_parameters=False):
        """
        Save 16bit model weights

        This method saves the 16bit model weights at the desired destination.

        Arguments:
            save_dir: Required. Directory for saving the model
            save_filename: Optional. Filename to save to. Defaults to ``pytorch_model.bin``
            exclude_frozen_parameters: Optional. Exclude frozen parameters from checkpointed state.

        Returns:
            ``True`` when a model has been saved, ``False`` otherwise. It will not be saved if
            stage3_gather_16bit_weights_on_model_save is ``False``.

        Important: all processes must call this method and not just the process with rank 0. It is
        because the processes need to work in sync to gather the weights. This method will hang
        waiting to synchronize with other processes if it's called just for the process with rank 0.

        """

        path = os.path.join(save_dir, save_filename)

        if self.zero_optimization_partition_weights():
            self._raise_if_autoep_zero3_consolidated_export("save_16bit_model")
            if self.zero_gather_16bit_weights_on_model_save():
                # consolidation is expensive in time and memory and therefore isn't a default
                state_dict = self._zero3_consolidated_16bit_state_dict(
                    exclude_frozen_parameters=exclude_frozen_parameters)
            else:
                # the model will be bogus if not consolidated so don't confuse the user by saving it
                logger.info(
                    f"Did not save the model {path} because stage3_gather_16bit_weights_on_model_save is False")
                return False
        else:
            state_dict = self.module_state_dict(exclude_frozen_parameters=exclude_frozen_parameters)

        tag = f"global_step{self.global_steps}"
        tag = str(tag)
        commit_info = CheckpointCommitInfo(tag=tag, save_dir=save_dir, save_latest=False)
        self.checkpoint_engine.create(commit_info)

        if dist.get_rank() == 0:
            self.checkpoint_engine.makedirs(save_dir, exist_ok=True)
            logger.info(f"Saving model weights to {path}, tag: {tag}")
            self.checkpoint_engine.save(state_dict, path)

        self.checkpoint_engine.commit(commit_info)

        return True

    def empty_partition_cache(self):
        """
        Release GPU memory consumed by offloaded model parameters.
        """
        if hasattr(self.optimizer, 'empty_partition_cache'):
            self.optimizer.empty_partition_cache()
            gc.collect()
            get_accelerator().empty_cache()

    def get_autosp_backend(self, compile_kwargs):
        from deepspeed.compile.init_sp import init_autosp

        if self.compile_autosp() and self.zero_optimization_stage() not in [
                ZeroStageEnum.disabled, ZeroStageEnum.optimizer_states
        ]:
            logger.info(
                f"Currently AutoSP does not compose with ZeRO stage 2 and 3. Falling back to the torch compiler.")
            return None

        autosp_size = self._config._param_dict.get("sequence_parallel_size", 1)
        if self.sequence_parallel_size != autosp_size:
            raise ValueError(f"AutoSP shards the sequence over sequence_parallel_size={autosp_size} ranks, "
                             f"but the engine reduces gradients over a sequence parallel group of "
                             f"{self.sequence_parallel_size} ranks. Do not pass an mpu or a mesh_param whose "
                             "sequence parallel dimension differs from sequence_parallel_size.")

        compile_config = self._config.compile_config
        compile_kwargs['fullgraph'] = True
        return init_autosp(self._config)

    def get_autotp_backend(self, compile_kwargs):
        if self.autotp_size() <= 1:
            logger.info("AutoTP compile pass requires tensor_parallel.autotp_size > 1. "
                        "Falling back to the torch compiler.")
            return None

        if self.first_dataloader_check is not None:
            self.first_dataloader_check.remove()
            self.first_dataloader_check = None
            logger.warning("Skipping the TP dataloader consistency check because the AutoTP compile pass "
                           "requires a full graph. Ensure the dataloader yields identical inputs on every "
                           "rank of the TP group.")

        compile_kwargs['fullgraph'] = True
        # Imported here because init_tp imports the custom ops, and registering them slows down import deepspeed.
        from deepspeed.compile.init_tp import init_autotp
        tp_group = self.mpu.get_tensor_model_parallel_group() if self.mpu is not None else None
        return init_autotp(self.module, tp_group=tp_group)

    def get_deepcompile_backend(self, backend, compile_kwargs, schedule):
        from deepspeed.compile.init_z1_and_2 import init_z1_and_2
        from deepspeed.compile.init_z3 import init_z3

        if self.zero_optimization_stage() != ZeroStageEnum.optimizer_states \
                and self.zero_optimization_stage() != ZeroStageEnum.weights \
                and self.zero_optimization_stage() != ZeroStageEnum.gradients:
            logger.info(
                f"Currently DeepCompile supports ZeRO stage 1, 2, or 3 only, but ZeRO stage is set to {self.zero_optimization_stage()}. Falling back to the torch compiler."
            )
            return None

        compile_config = self._config.compile_config
        if (("zero_optimization" in self.config and "offload_optimizer" in self.config["zero_optimization"]
             and "offload_param" in self.config["zero_optimization"])
                and self._config.zero_config.offload_param.device == "cpu"
                and self._config.zero_config.offload_optimizer.device == "cpu"):
            compile_config.offload_parameters = True
        if self.zero_optimization_stage() == ZeroStageEnum.optimizer_states:
            return init_z1_and_2(self, backend, compile_config, compile_kwargs, schedule)
        elif self.zero_optimization_stage() == ZeroStageEnum.gradients:
            return init_z1_and_2(self, backend, compile_config, compile_kwargs, schedule, use_z2=True)
        elif self.zero_optimization_stage() == ZeroStageEnum.weights:
            return init_z3(self, backend, compile_config, compile_kwargs, schedule)
        return None

    def get_deepspeed_compile_backend(self, backend, compile_kwargs, schedule):
        from deepspeed.compile.backend import opt_passes

        resolved_backend = None

        if schedule is not None:

            def passes_name_to_fn(passes):
                for p in passes:
                    assert callable(p) or p in opt_passes, f"Unknown pass {p}"
                return [p if callable(p) else opt_passes[p] for p in passes]

            validate_schedule(schedule, opt_passes)
            schedule = [(step, passes_name_to_fn(passes)) for step, passes in schedule]

        assert backend in ['inductor', 'eager'], f"Backend {backend} is not supported for DeepCompile."

        if self.compile_autotp() and (self.compile_autosp() or self.compile_zero_optimization_stage()):
            raise NotImplementedError("The AutoTP compile pass cannot yet be combined with AutoSP or the ZeRO "
                                      "passes. Run 'autotp' on its own until the passes are made composable.")

        if self.compile_autosp():
            resolved_backend = self.get_autosp_backend(compile_kwargs)
        elif self.compile_autotp():
            resolved_backend = self.get_autotp_backend(compile_kwargs)
        else:
            try:
                resolved_backend = self.get_deepcompile_backend(backend, compile_kwargs, schedule)
            except BaseException:
                self._deactivate_deepcompile()
                raise

        return resolved_backend, schedule

    def compile(self,
                backend=get_accelerator().get_compile_backend(),
                compile_kwargs={},
                schedule=None,
                compiled_autograd_enabled=False) -> None:
        """Compile the module using the specified backend and kwargs.

        With ``compile.autoep_non_moe`` enabled in the DeepSpeed config, compile the
        callable parents of AutoEP layers while keeping routing, token movement,
        expert compute, and collectives eager. Otherwise, compile the full module.
        """
        # Avoid graph breaks
        deepspeed.utils.nvtx.enable_nvtx = False

        if not is_compile_supported():
            raise RuntimeError("compile is not supported in your version of PyTorch.")

        compile_mode = "autoep_non_moe" if self._config.compile_config.autoep_non_moe else "model"

        if self.is_compiled:
            if self._compile_mode == compile_mode:
                return
            raise RuntimeError(
                "Engine is already compiled; compile.autoep_non_moe cannot be changed after compilation.")

        if 'backend' in compile_kwargs:
            logger.warning("The `backend` in `compile_kwargs` will be overridden. Use the `backend` argument instead.")

        logger.info(f"Compiling mode={compile_mode} deepcompile={self.is_deepcompile_enabled()} backend={backend}")

        if compile_mode == "autoep_non_moe":
            if self.is_deepcompile_enabled():
                raise ValueError("compile.autoep_non_moe=True uses vanilla torch.compile and cannot be combined "
                                 "with DeepCompile.")
            autoep_config = getattr(self._config, "expert_parallel_config", None)
            if getattr(autoep_config, "comm_backend", "comm") != "comm":
                raise ValueError("compile.autoep_non_moe=True supports only expert_parallel.comm_backend='comm'.")
            if self.autotp_size() > 1:
                raise ValueError("compile.autoep_non_moe=True does not support AutoEP+AutoTP folding yet.")
            if self._autoep_sequence_parallel_world_size() > 1:
                raise ValueError("compile.autoep_non_moe=True does not support sequence parallelism yet.")
            folding_spec = getattr(self, "_autoep_folding_spec", None)
            if getattr(self, "pipeline_parallelism", False) or getattr(folding_spec, "pp_size", 1) > 1:
                raise ValueError("compile.autoep_non_moe=True does not support pipeline parallelism yet.")
            if self.zero_optimization_partition_weights():
                raise ValueError("compile.autoep_non_moe=True does not support ZeRO Stage 3 yet.")
            for offload_config in (self.zero_offload_optimizer(), self.zero_offload_param()):
                if offload_config is not None and offload_config.device != OffloadDeviceEnum.none:
                    raise ValueError(
                        "compile.autoep_non_moe=True does not support optimizer or parameter offload yet.")
            if schedule is not None:
                raise ValueError("compile.autoep_non_moe=True does not support DeepCompile schedules.")
            if compiled_autograd_enabled:
                raise ValueError("compile.autoep_non_moe=True does not support compiled autograd yet.")
            from .compiler import compile_autoep_non_moe_regions
            self._compiled_regions = compile_autoep_non_moe_regions(self.module, backend, compile_kwargs)
            self._is_compiled = True
            self._compile_mode = compile_mode
            self._compile_kwargs = compile_kwargs
            return

        resolved_backend = None
        if self.is_deepcompile_enabled():
            resolved_backend, schedule = self.get_deepspeed_compile_backend(backend, compile_kwargs, schedule)

        is_deepspeed_compile_backend = resolved_backend is not None

        # default to torch.compiler backend if deepspeed config validation fails
        backend = resolved_backend or backend

        # Hook state must align with whether DeepCompile is active.
        self._set_deepcompile_active(is_deepspeed_compile_backend)

        # create new dict to avoid modifying original dict
        try:
            self.module.compile(**{**compile_kwargs, 'backend': backend})
        except BaseException:
            if is_deepspeed_compile_backend or getattr(self, "_deepcompile_native_initialized", False):
                # Restore default hooks if compilation fails before completing.
                self._deactivate_deepcompile()
            raise

        self._is_compiled = True
        self._compile_mode = compile_mode
        self._compile_kwargs = compile_kwargs
        if compiled_autograd_enabled:
            if not self._deepcompile_active:
                self._is_compiled_autograd_enabled = compiled_autograd_enabled
            else:
                logger.warning("Compiled autograd is not compatible with DeepCompile, disabling compiled autograd.")
                self._is_compiled_autograd_enabled = False

    def _initialize_deepcompile_native(self, compile_config):
        dc = get_deepcompile_handle()
        dc.init(self.data_parallel_group, compile_config, self.zero_reduce_bucket_size())
        self._deepcompile_native_initialized = True
        return dc

    def _cleanup_deepcompile_native(self) -> None:
        if not getattr(self, "_deepcompile_native_initialized", False):
            return
        self._deepcompile_native_initialized = False
        get_deepcompile_handle().cleanup()

    def _deactivate_deepcompile(self) -> None:
        try:
            self._cleanup_deepcompile_native()
        finally:
            self._set_deepcompile_active(False)

    def _set_deepcompile_active(self, active: bool) -> None:
        """Toggle DeepCompile runtime state and manage forward hooks accordingly."""
        if not active:
            self._release_deepcompile_compiled_backward_state()
            self._release_deepcompile_dynamo_config()

        if self._deepcompile_active == active:
            return

        if active:
            if self.module_forward_pre_hook is not None:
                self.module_forward_pre_hook.remove()
                self.module_forward_pre_hook = None
            if self.module_forward_post_hook is not None:
                self.module_forward_post_hook.remove()
                self.module_forward_post_hook = None
        else:
            if self.module_forward_pre_hook is None:
                self.module_forward_pre_hook = self._create_module_forward_pre_hook()
            if self.module_forward_post_hook is None:
                self.module_forward_post_hook = self._create_module_forward_post_hook()

        self._deepcompile_active = active

    def _release_deepcompile_compiled_backward_state(self) -> None:
        owned_frames = getattr(self, "_deepcompile_owned_frames", None)
        if owned_frames:
            from deepspeed.compile.backend import cleanup_compiled_backward_state
            cleanup_compiled_backward_state(owned_frames=owned_frames)

    def _release_deepcompile_dynamo_config(self) -> None:
        restore_dynamo_config = getattr(self, "_deepcompile_dynamo_config_restore", None)
        if restore_dynamo_config is not None:
            restore_dynamo_config()
            del self._deepcompile_dynamo_config_restore

    def get_compile_time(self):
        from deepspeed.compile.backend import opt_pass_times
        return opt_pass_times

    def register_compile_pass(self, pass_name: str, pass_fn: Callable, contract=None) -> None:
        from deepspeed.compile.backend import register_compile_pass
        register_compile_pass(pass_name, pass_fn, contract)

    def is_deepcompile_enabled(self) -> bool:
        return self._config.compile_config.deepcompile

    def is_deepcompile_active(self) -> bool:
        return getattr(self, "_deepcompile_active", False)

    @property
    def is_compiled(self) -> bool:
        return self._is_compiled

    def _refine_include_states(self, include: Container[OffloadStateTypeEnum]) -> Container[OffloadStateTypeEnum]:
        if include is None:
            include = list(OffloadStateTypeEnum)

        if self.zero_use_cpu_optimizer():
            exclude_states = [OffloadStateTypeEnum.hp_params, OffloadStateTypeEnum.optim_states]
            if self.zero_optimization_partition_weights():
                exclude_states.append(OffloadStateTypeEnum.lp_grads)
            include = [x for x in include if x not in exclude_states]

        return include

    def offload_states(self,
                       include: Container[OffloadStateTypeEnum] = None,
                       device: OffloadDeviceEnum = OffloadDeviceEnum.cpu,
                       pin_memory: bool = True,
                       non_blocking: bool = False) -> None:
        """Offload the engine's states to the specified device.

        Arguments:
            include: Optional. The set of states to offload. If not provided, all states are offloaded.
            device: Optional. The device to move the ZeRO optimizer buffers to. Currently only `OffloadDeviceEnum.cpu` is supported.
            pin_memory: Optional. Whether to pin the memory of the offloaded states.
            non_blocking: Optional. Whether to offload the states asynchronously.
        """
        include = self._refine_include_states(include)
        param_offload_config = self.zero_offload_param()
        assert param_offload_config is None or param_offload_config.device == OffloadDeviceEnum.none, "Moving states across devices is not supported for offloaded parameters."

        assert not isinstance(
            self.optimizer,
            DeepSpeedZeRoOffload), "Moving states across devices is not supported without an optimizer."

        if device == OffloadDeviceEnum.none:
            logger.warning("No device specified for offloading states.")
            return

        if device == OffloadDeviceEnum.nvme:
            raise ValueError("NVMe offload is not supported for offloading states.")

        self.optimizer.offload_states(include=include, device=device, pin_memory=pin_memory, non_blocking=non_blocking)

    def reload_states(self, non_blocking: bool = False) -> None:
        """Reload the engine states to the original device.

        Arguments:
            non_blocking: Optional. Whether to offload the states asynchronously.
        """
        assert not isinstance(
            self.optimizer,
            DeepSpeedZeRoOffload), "Moving states across devices is not supported without an optimizer."

        self.optimizer.reload_states(non_blocking=non_blocking)
