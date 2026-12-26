# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
Copyright NVIDIA/Megatron

Helper functions and classes from multiple sources.
"""

from collections import OrderedDict, defaultdict
from collections.abc import Iterable
import os
import sys
import psutil
import gc
from math import isfinite, sqrt

from numpy import prod

import torch
from torch.nn import functional as F
from torch.utils._pytree import SUPPORTED_NODES, LeafSpec, tree_flatten, tree_unflatten
try:
    from torch._six import inf
except ModuleNotFoundError:
    from torch import inf
from typing import Union, List, Dict, Sequence
from deepspeed import comm as dist
from deepspeed.comm import pg_utils
from deepspeed.moe.utils import is_moe_param
from deepspeed.utils import groups, logger
from deepspeed.utils.bwc import (bwc_tensor_model_parallel_rank, bwc_pipeline_parallel_world_size,
                                 bwc_pipeline_parallel_group)
from deepspeed.runtime.constants import PIPE_REPLICATED
from deepspeed.accelerator import get_accelerator
from deepspeed.module_inject.policy import transpose

torch_memory_reserved = get_accelerator().memory_reserved
torch_max_memory_reserved = get_accelerator().max_memory_reserved


class DummyOptim():
    """
    Dummy optimizer presents model parameters as a param group, this is
    primarily used to allow ZeRO-3 without an optimizer
    """

    def __init__(self, params):
        self.param_groups = []
        self.param_groups.append({'params': params})


def flatten_dense_tensors(tensors):
    # Plain aliases keep per-parameter dispatch recipes out of collective buffers.
    tensors = [
        tensor.as_subclass(torch.Tensor) if hasattr(tensor, "__tensor_flatten__") else tensor for tensor in tensors
    ]
    return torch._utils._flatten_dense_tensors(tensors)


def set_tensor_data(tensor, data):
    if hasattr(data, "__tensor_flatten__"):
        data = data.as_subclass(torch.Tensor)
    if hasattr(tensor, "__tensor_flatten__"):
        # Zero-offset, bounded aliases preserve wrapper serialization without saving adjacent parameters.
        start = data.storage_offset() * data.element_size()
        storage = data.untyped_storage()[start:start + data.numel() * data.element_size()]
        data = torch.empty(0, dtype=data.dtype, device=data.device).set_(storage, 0, data.shape, data.stride())
        # Dispatch the rebind so wrapper subclasses update their inner storage too.
        with torch.no_grad():
            tensor.set_(data)
    tensor.data = data


def view_as_uint8(tensor):
    # PyTorch cannot reinterpret a scalar as a dtype with a different element size.
    if tensor.ndim == 0:
        tensor = tensor.unsqueeze(0)
    return tensor.view(torch.uint8)


def filter_empty_parameters(params):
    """Filter out empty parameters (numel == 0) from optimizer params.

    This is useful for optimizers that perform operations like division by numel,
    which would produce NaNs for empty parameters.

    Args:
        params: Either a list/tuple of Parameters, or a list of parameter group dicts
                (each dict has 'params' key with list of Parameters)

    Returns:
        Filtered params in the same format as input (list of Parameters or list of dicts)
    """
    if not isinstance(params, (list, tuple)) or len(params) == 0:
        return params

    # Check if first element is a dict (parameter groups) or a Parameter
    if isinstance(params[0], dict):
        # params is a list of parameter group dicts
        filtered_params = []
        for param_group in params:
            filtered_group = {}
            trainable_params = []
            for key, value in param_group.items():
                if key == 'params':
                    # Filter out empty parameters
                    trainable_params = [p for p in value if p.numel() > 0]
                else:
                    filtered_group[key] = value
            # Only add group if it has non-empty parameters
            if len(trainable_params) > 0:
                filtered_group['params'] = trainable_params
                filtered_params.append(filtered_group)
        return filtered_params
    else:
        # params is a list of Parameters
        return [p for p in params if p.numel() > 0]


def noop_decorator(func):
    return func


class noop_context(object):

    def __init__(self):
        pass

    def __enter__(self):
        pass

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass


def ensure_directory_exists(filename):
    """Create the directory path to ``filename`` if it does not already exist.

    Args:
        filename (str): A file path.
    """
    dirname = os.path.dirname(filename)
    os.makedirs(dirname, exist_ok=True)


def set_random_seed(seed):
    """Set the random seed for common PRNGs used during training: random, numpy, and torch.

    Args:
        seed (int): the seed to use
    """
    import numpy
    import random
    random.seed(seed)

    # pytest-randomly passes a too large seed
    # `numpy.random.default_rng` could be a better approach, but it requires more changes to use rngs explicitly
    # numpy.random accepts only 32-bit integers
    numpy.random.seed(seed % (2**32))
    # torch.manual_seed accepts only 64-bit integers
    torch.manual_seed(seed % (2**63))


def is_model_parallel_parameter(p) -> bool:
    if hasattr(p, 'model_parallel') and p.model_parallel:
        return True

    if hasattr(p, 'tensor_model_parallel') and p.tensor_model_parallel:
        return True

    return False


def get_tp_replicated_flat_range(p):
    """Return ``(start, end)`` flat element range replicated across TP ranks, or ``None``."""
    rep_range = getattr(p, 'ds_tp_replicated_flat_range', None)
    if rep_range is None:
        return None
    rep_start, rep_end = int(rep_range[0]), int(rep_range[1])
    if rep_start >= rep_end:
        return None
    return rep_start, rep_end


def split_tp_replicated_tensor(tensor, param, tensor_mp_rank, flat_offset=0, transposed_shape=None):
    """Split ``tensor`` into ``(included_slices, excluded_slices)`` for TP norm accounting.

    Partial-replicated model-parallel parameters (e.g. GPTBigCode's fused ``c_attn``
    with a shared K/V block) hold identical values and identical reduced gradients for
    the replicated range on every TP rank. Counting ``included_slices`` across TP ranks
    and only counting ``excluded_slices`` on TP rank 0 avoids inflating finite norms by
    ``TP`` while allowing callers to retain full-tensor gradient clipping and nonfinite
    detection on the excluded slices.

    Returns zero-copy ``narrow`` views for the common unpartitioned whole-row suffix
    case (including non-contiguous 2D+ tensors). General flat or partitioned ranges use
    ``reshape(-1)``, which may allocate a contiguous view/copy on non-contiguous inputs.
    When ``transposed_shape`` is provided (e.g. ZenFlow reversed-dimension flattened
    gradients), flat offsets are mapped back to original row-major indices.
    """
    if tensor_mp_rank == 0:
        return [tensor], []
    rep_range = get_tp_replicated_flat_range(param)
    if rep_range is None:
        return [tensor], []
    rep_start, rep_end = rep_range
    total_numel = tensor.numel()
    if transposed_shape is not None and len(transposed_shape) > 1:
        if total_numel == 0:
            return [], []
        flat = tensor.reshape(-1)
        rem = torch.arange(flat_offset, flat_offset + total_numel, device=flat.device, dtype=torch.int64)
        orig_idx = torch.zeros_like(rem)
        for dim in reversed(transposed_shape):
            orig_idx = orig_idx * dim + (rem % dim)
            rem = rem // dim
        excluded_mask = (orig_idx >= rep_start) & (orig_idx < rep_end)
        zero = torch.zeros((), dtype=flat.dtype, device=flat.device)
        return [torch.where(excluded_mask, zero, flat)], [torch.where(excluded_mask, flat, zero)]
    if (flat_offset == 0 and tensor.ndim >= 1 and tensor.shape[0] > 0 and total_numel > 0 and rep_end >= total_numel):
        row_stride = total_numel // tensor.shape[0]
        if row_stride > 0 and 0 <= rep_start < total_numel and rep_start % row_stride == 0:
            split_row = rep_start // row_stride
            included = [tensor.narrow(0, 0, split_row)] if split_row > 0 else []
            excluded = [tensor.narrow(0, split_row, tensor.shape[0] - split_row)]
            return included, excluded

    slice_end = flat_offset + total_numel
    ov_start = max(flat_offset, rep_start)
    ov_end = min(slice_end, rep_end)
    if ov_start >= ov_end:
        return [tensor], []

    flat = tensor.reshape(-1)
    included = []
    if ov_start > flat_offset:
        included.append(flat.narrow(0, 0, ov_start - flat_offset))
    if ov_end < slice_end:
        included.append(flat.narrow(0, ov_end - flat_offset, slice_end - ov_end))
    excluded = [flat.narrow(0, ov_start - flat_offset, ov_end - ov_start)]
    return included, excluded


def iter_tp_replicated_slices(tensor, param, tensor_mp_rank, flat_offset=0, transposed_shape=None, chunk_size=524288):
    """Yield ``(included_slices, excluded_slices)`` in bounded chunks for transposed layouts."""
    if (transposed_shape is None or len(transposed_shape) <= 1 or tensor_mp_rank == 0
            or get_tp_replicated_flat_range(param) is None):
        yield split_tp_replicated_tensor(tensor,
                                         param,
                                         tensor_mp_rank,
                                         flat_offset=flat_offset,
                                         transposed_shape=transposed_shape)
        return
    total_numel = tensor.numel()
    if total_numel == 0:
        return
    flat = tensor.reshape(-1)
    for off in range(0, total_numel, chunk_size):
        part = flat.narrow(0, off, min(chunk_size, total_numel - off))
        yield split_tp_replicated_tensor(part,
                                         param,
                                         tensor_mp_rank,
                                         flat_offset=flat_offset + off,
                                         transposed_shape=transposed_shape)


def slice_non_replicated_tp_tensor(tensor, param, tensor_mp_rank, flat_offset=0, transposed_shape=None):
    """Return slices of ``tensor`` excluding elements replicated across all TP ranks."""
    included, _ = split_tp_replicated_tensor(tensor,
                                             param,
                                             tensor_mp_rank,
                                             flat_offset=flat_offset,
                                             transposed_shape=transposed_shape)
    return included


def nonfinite_sentinel_for_slices(excluded_slices, dtype=None, device=None):
    """Return a 1-element sentinel tensor (``0.0`` if finite, ``inf`` if NaN/Inf) for excluded slices."""
    non_empty = [s for s in excluded_slices if s.numel() > 0]
    if not non_empty:
        return None
    invalid = has_inf_or_nan(non_empty[0])
    for s in non_empty[1:]:
        invalid = invalid.logical_or(has_inf_or_nan(s.to(invalid.device)))
    out_device = device if device is not None else non_empty[0].device
    out_dtype = dtype if dtype is not None else torch.float32
    return torch.where(invalid.to(out_device), torch.full((1, ), float('inf'), dtype=out_dtype, device=out_device),
                       torch.zeros((1, ), dtype=out_dtype, device=out_device))


def validate_muon_tp_replicated_param(param):
    """Reject Muon on TP parameters with replicated rows since local orthogonalization diverges."""
    if get_tp_replicated_flat_range(param) is not None:
        raise NotImplementedError(
            "Muon optimizer is not supported for tensor-parallel parameters with partially replicated rows "
            "(e.g. GPTBigCode fused QKV), as local full-matrix orthogonalization causes replicated K/V rows to "
            "diverge across TP ranks.")


def copy_to_device(item, device, criterion_func):
    """
    Return a copy of tensor on specified device.
    Works on individual tensors, and tensors contained/nested in lists, tuples, and dicts.
    Parameters:
        item: tensor to copy or (possibly nested) container of tensors to copy.
        device: target device
        criterion_func: Function to restrict copy operation to items meet criterion

    Returns:
        None
    """
    if criterion_func(item):
        return item.to(device)
    elif isinstance(item, list):
        return [copy_to_device(v, device, criterion_func) for v in item]
    elif isinstance(item, tuple):
        return tuple([copy_to_device(v, device, criterion_func) for v in item])
    elif isinstance(item, dict):
        return {k: copy_to_device(v, device, criterion_func) for k, v in item.items()}
    else:
        return item


def move_to_device(item, device, criterion_func=None):
    """
    Move tensor on to specified device by changing the storage.
    Works on individual tensors, and tensors contained/nested in lists, tuples, and dicts.
    Parameters:
        item: tensor to move or (possibly nested) container of tensors to move.
        device: target device
        criterion_func: Function to restrict move operation to items meet criterion, defaults to `None` which is an equivalent to always move

    Returns:
        None
    """
    if (criterion_func is not None and criterion_func(item)):
        device_copy = item.to(device)
        item.data = device_copy.data
        return item
    elif isinstance(item, list):
        return [move_to_device(v, device, criterion_func) for v in item]
    elif isinstance(item, tuple):
        return tuple([move_to_device(v, device, criterion_func) for v in item])
    elif isinstance(item, dict):
        return {k: move_to_device(v, device, criterion_func) for k, v in item.items()}
    else:
        return item.to(device)


def get_norm_with_moe_layers_fast(all_groups_norm, group):
    # This implementation standardizes the grad_norm across ranks. A more precise implementation can be found in 'get_norm_with_moe_layers'.
    # Need to allreduce (avg) the norms across different ranks because moe params will not be synced during allreduce
    scaled_norm = all_groups_norm * 1.0 / float(dist.get_world_size(group=group))
    scaled_norm_tensor = torch.tensor(scaled_norm, device=get_accelerator().current_device_name(), dtype=torch.float)
    dist.all_reduce(scaled_norm_tensor, group=group)
    all_groups_norm = scaled_norm_tensor.item()
    return all_groups_norm


def has_inf_or_nan(x):
    """Whether ``x`` contains any NaN or infinity, as a scalar tensor on ``x``'s device.

    Reduces before testing rather than testing elementwise: ``max`` propagates NaN and exposes ``+inf``,
    ``min`` exposes ``-inf``, so two scalars settle the question and nothing proportional to ``x`` is
    allocated. Elementwise forms materialize an fp32 copy and boolean masks, which on a large fused weight
    reaches double-digit GiB of transient device memory.

    The result stays on the device rather than being converted to a Python ``bool`` so that callers
    accumulating it across many gradients do not pay a host synchronization per tensor. Callers wanting a
    ``bool`` get one from ordinary truthiness.

    An empty tensor holds no non-finite value, and the guard is required rather than defensive: ``amax``
    raises on an empty input. A sparse tensor reaches this when the model itself produces natively sparse
    gradients, where only the stored entries can be non-finite -- the implicit zeros cannot -- so the
    reduction runs over those.
    """
    if x.is_sparse:
        # ``amax``/``amin`` have no sparse implementation, and the public ``values()`` rejects uncoalesced
        # tensors, which is the layout ``SparseTensor.to_coo_tensor`` produces.
        x = x._values()
    if x.numel() == 0:
        return torch.tensor(False, device=x.device)
    return torch.isfinite(x.amax()).logical_and(torch.isfinite(x.amin())).logical_not()


def is_invalid_grad_norm(norm):
    if torch.is_tensor(norm):
        return bool((~torch.isfinite(norm) | (norm < 0)).any())
    return not isfinite(float(norm)) or norm < 0


class CheckOverflow(object):
    '''Checks for overflow in gradient across parallel process'''

    def __init__(self, param_groups=None, mpu=None, zero_reduce_scatter=False, deepspeed=None):
        self.mpu = mpu
        self.params = [] if param_groups else None
        self.zero_reduce_scatter = zero_reduce_scatter
        self.deepspeed = deepspeed
        self.has_moe_params = False
        if param_groups:
            for group in param_groups:
                for param in group:
                    self.params.append(param)
                    if is_moe_param(param):
                        self.has_moe_params = True

    def check_using_norm(self, norm_group, reduce_overflow=True):
        # TODO: I don't think reduce_overflow is needed if mpu is None
        overflow = any(is_invalid_grad_norm(norm) for norm in norm_group)
        overflow_gpu = get_accelerator().FloatTensor([overflow])
        if self.has_moe_params:
            # In this case, we need to do an all_reduce across
            # the expert_parallel_group, so that if there was
            # an overflow due to expert weights, we detect it

            # Only need to check groups.get_largest_expert_parallel_group()
            dist.all_reduce(overflow_gpu, op=dist.ReduceOp.MAX, group=groups._get_max_expert_parallel_group())
        if self.mpu is not None and not groups._is_dense_data_parallel(self.mpu):
            dist.all_reduce(overflow_gpu, op=dist.ReduceOp.MAX, group=self.mpu.get_model_parallel_group())
        elif reduce_overflow:
            dp_group = self.mpu.get_data_parallel_group() if self.mpu is not None else None
            dist.all_reduce(overflow_gpu, op=dist.ReduceOp.MAX, group=dp_group)
            dist.barrier(group=dp_group)
        overflow = overflow_gpu[0].item()
        return bool(overflow)

    def check(self, param_groups=None):
        params = []
        has_moe_params = False
        if param_groups is None:
            params = self.params
            has_moe_params = self.has_moe_params
        else:
            assert param_groups is not None, \
                "self.params and param_groups both cannot be none"

            for group in param_groups:
                for param in group:
                    params.append(param)
                    if is_moe_param(param):
                        has_moe_params = True

        return self.has_overflow(params, has_moe_params=has_moe_params)

    # `params` is a list / generator of torch.Variable
    def has_overflow_serial(self, params):
        for i, p in enumerate(params):
            if p.grad is not None and self._has_inf_or_nan(p.grad.data, i):
                return True
        return False

    def has_overflow(self, params, has_moe_params=None):
        if has_moe_params is None:
            has_moe_params = self.has_moe_params
        overflow = self.has_overflow_serial(params)
        # Since each model parallel GPU carries only part of the model,
        # make sure overflow flag is synced across all the model parallel GPUs
        overflow_gpu = get_accelerator().ByteTensor([overflow])
        if has_moe_params:
            # All reduce this across expert_parallel_group, so that if an expert
            # overflows, we detect it here
            dist.all_reduce(overflow_gpu, op=dist.ReduceOp.MAX, group=groups._get_max_expert_parallel_group())
        if self.zero_reduce_scatter:
            dist.all_reduce(overflow_gpu, op=dist.ReduceOp.MAX, group=dist.get_world_group())
        elif self.mpu is not None:
            if self.deepspeed is not None:
                using_pipeline = hasattr(self.deepspeed, 'pipeline_enable_backward_allreduce')
                if (using_pipeline and self.deepspeed.pipeline_enable_backward_allreduce
                        is False) or (not using_pipeline and self.deepspeed.enable_backward_allreduce is False):
                    dist.all_reduce(overflow_gpu, op=dist.ReduceOp.MAX, group=self.mpu.get_data_parallel_group())
            dist.all_reduce(overflow_gpu, op=dist.ReduceOp.MAX, group=self.mpu.get_model_parallel_group())
        elif self.deepspeed is not None and self.deepspeed.enable_backward_allreduce is False:
            dist.all_reduce(overflow_gpu, op=dist.ReduceOp.MAX, group=dist.get_world_group())

        overflow = overflow_gpu[0].item()
        return bool(overflow)

    # `x` is a torch.Tensor
    @staticmethod
    def _has_inf_or_nan(x, i):
        return has_inf_or_nan(x)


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


def get_global_norm(norm_list):
    """ Compute total from a list of norms
    """
    if any(is_invalid_grad_norm(norm) for norm in norm_list):
        return float("inf")
    total_norm = 0.0
    for norm in norm_list:
        total_norm += norm**2.0
    return sqrt(total_norm)


def _nan_to_inf(local_max):
    """Map a NaN local maximum to +inf so a MAX all-reduce cannot drop it.

    A MAX all-reduce may not propagate NaN (on Gloo it depends on which rank holds it).
    +inf always wins a MAX and is still an invalid norm.
    """
    return torch.where(torch.isnan(local_max), torch.full_like(local_max, float('inf')), local_max)


def clip_grad_norm_(parameters, max_norm, norm_type=2, mpu=None, data_parallel_group=None):
    """Clips gradient norm of an iterable of parameters.

    This has been adapted from Nvidia megatron. We add norm averaging
    to consider MoE params when calculating norm as they will result
    in different norms across different ranks.

    This is adapted from torch.nn.utils.clip_grad.clip_grad_norm_ and
    added functionality to handle model parallel parameters. Note that
    the gradients are modified in place.

    Arguments:
        parameters (Iterable[Tensor] or Tensor): an iterable of Tensors or a
            single Tensor that will have gradients normalized
        max_norm (float or int): max norm of the gradients
        norm_type (float or int): type of the used p-norm. Can be ``'inf'`` for
            infinity norm.

    Returns:
        Total norm of the parameters (viewed as a single vector).
    """
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = list(parameters)
    norm_type = float(norm_type)

    # Expert parameters are not replicated across the data parallel group, so the
    # rank-averaging below cannot reconstruct a global norm from them: each rank's
    # norm covers a different set of experts. Combine those the way the bf16 and
    # fp16 optimizers already do, over the expert parallel group.
    #
    # Read ownership from the parameters, before dropping the ones with no gradient.
    # The two branches below issue different collectives, so this decision has to
    # come out the same on every rank -- and a rank whose experts received no tokens
    # this step has expert parameters but no expert gradients.
    # The registry of expert groups is built identically on every rank, so an empty one
    # means no MoE is configured anywhere and the choice is already made: take the
    # original path, with no collective and no host sync. This is a per-step call from
    # `_take_model_step`, so the common case must not pay for the MoE one.
    registry = sorted(getattr(groups, "_EXPERT_PARALLEL_GROUP", None) or {})
    expert_group_names = []
    if registry:
        # A rank can legitimately own no expert at all -- under pipeline parallelism, a
        # stage holding only dense layers -- so reading ownership locally cannot guarantee
        # the same choice everywhere. One scalar settles it, and it has to be reduced over
        # the world rather than the data parallel group: under pipeline parallelism that
        # group is one stage wide (`PipelineParallelGrid.get_data_parallel_group`), while
        # the expert norm below reduces over the pipeline group, which spans stages. A
        # per-stage vote let an expert stage and a dense stage issue different collectives
        # on that group. The second slot carries "an expert here has no group name", which
        # has no expert parallel group to reduce over, so such a call stays on the
        # original path rather than guessing which group the parameter belongs to.
        vote = torch.tensor([
            float(any(is_moe_param(p) and getattr(p, "group_name", None) is not None for p in parameters)),
            float(any(is_moe_param(p) and getattr(p, "group_name", None) is None for p in parameters)),
        ],
                            device=get_accelerator().current_device_name(),
                            dtype=torch.float)
        dist.all_reduce(vote, group=groups._clone_world_group())
        if vote[0].item() > 0 and vote[1].item() == 0:
            expert_group_names = registry

    parameters = list(filter(lambda p: p.grad is not None, parameters))

    expert_tensors: Dict[str, List[torch.Tensor]] = {}
    if expert_group_names:
        # `get_norm_with_moe_layers` issues one collective per entry, so every rank has to
        # walk the groups in the same order. Start from the registry's order rather than
        # the order this rank's parameters happen to come in.
        expert_tensors = {group_name: [] for group_name in expert_group_names}
        for p in parameters:
            if is_moe_param(p):
                expert_tensors.setdefault(p.group_name, []).append(p.grad.data)
        # Every rank has to reduce over every group, whether or not its own experts
        # were used this step; a zero contributes nothing to the sum of p-th powers
        # and nothing to a max over absolute values.
        zero = torch.zeros(1, device=get_accelerator().current_device_name())
        for tensors in expert_tensors.values():
            if not tensors:
                tensors.append(zero)

    norm_parameters = [p for p in parameters if not is_moe_param(p)] if expert_tensors else parameters

    all_norms = []
    if norm_type == inf:
        for p in norm_parameters:
            all_norms.append(p.grad.data.abs().max().float())
        # Everything may be an expert, leaving nothing replicated to take a max over.
        # Zero is the identity here: these are absolute values.
        total_norm = torch.stack(all_norms).max() if all_norms \
            else torch.zeros((), dtype=torch.float32, device=get_accelerator().current_device_name())
        total_norm = total_norm.to(get_accelerator().current_device_name())
        # Take max across all GPUs.
        if mpu is not None:
            total_norm = _nan_to_inf(total_norm)
            dist.all_reduce(total_norm, op=dist.ReduceOp.MAX, group=mpu.get_model_parallel_group())
    else:
        tensor_mp_rank = bwc_tensor_model_parallel_rank(mpu=mpu) if mpu is not None else 0
        total_norm = 0
        for p in norm_parameters:
            if hasattr(p, PIPE_REPLICATED) and p.ds_pipe_replicated:
                sentinel = nonfinite_sentinel_for_slices([p.grad.data.detach()],
                                                         dtype=torch.float32,
                                                         device=p.grad.device)
                if sentinel is not None:
                    all_norms.append(sentinel.squeeze(0))
                continue
            if mpu is not None:
                if (tensor_mp_rank == 0) or is_model_parallel_parameter(p):
                    included, excluded = split_tp_replicated_tensor(p.grad.data.detach(), p, tensor_mp_rank)
                    for sub in included:
                        all_norms.append(sub.float().norm(norm_type))
                    sentinel = nonfinite_sentinel_for_slices(excluded, dtype=torch.float32, device=p.grad.device)
                    if sentinel is not None:
                        all_norms.append(sentinel.squeeze(0))
                else:
                    sentinel = nonfinite_sentinel_for_slices([p.grad.data.detach()],
                                                             dtype=torch.float32,
                                                             device=p.grad.device)
                    if sentinel is not None:
                        all_norms.append(sentinel.squeeze(0))
            else:
                param_norm = p.grad.data.detach().float().norm(norm_type)
                all_norms.append(param_norm)
        if len(all_norms) > 0:
            # The p-norm over every gradient is (sum_i ||g_i||_p ** p) ** (1/p), and the
            # 1/norm_type root is taken below, so each per-parameter norm has to be raised
            # to norm_type here. Squaring only matches that for norm_type == 2.
            total_norm = torch.stack(all_norms).pow(norm_type).sum().float()
        else:
            total_norm = torch.zeros((), dtype=torch.float32, device=get_accelerator().current_device_name())
        total_norm = total_norm.to(get_accelerator().current_device_name())
        # Sum across all model parallel GPUs.
        if mpu is not None:
            dist.all_reduce(total_norm, op=dist.ReduceOp.SUM, group=mpu.get_model_parallel_group())
        total_norm = total_norm.pow(1. / norm_type)

    if expert_tensors:
        # `total_norm` now covers only the replicated parameters, so it is already the
        # same on every rank. Fold the experts in over their own group, counting each
        # expert once, rather than averaging norms that describe different parameters.
        moe_norm = get_norm_with_moe_layers(total_norm, mpu=mpu, expert_tensors=expert_tensors, norm_type=norm_type)
        # That helper reports a non-finite norm as -1. Left as-is it would make
        # `clip_coef` negative and flip the sign of every gradient; inf keeps the
        # behaviour the averaging path already had, which is to scale them to zero.
        if moe_norm == -1:
            moe_norm = float('inf')
        total_norm = torch.tensor([float(moe_norm)], device=total_norm.device, dtype=torch.float)
    else:
        # Need to average total_norm across different GPUs due to the presence of moe params
        # An engine's own TP/DP groups or explicit mpu may differ from the process-wide ones (#9081).
        if data_parallel_group is not None:
            pg = data_parallel_group
        elif mpu is not None and mpu is not groups and not hasattr(mpu, 'initialize_sequence_parallel') \
                and hasattr(mpu, 'get_data_parallel_group'):
            pg = mpu.get_data_parallel_group()
        else:
            pg = groups._get_data_parallel_group()
        scaled_norm = total_norm * 1.0 / float(dist.get_world_size(group=pg))
        scaled_norm_tensor = scaled_norm

        dist.all_reduce(scaled_norm_tensor, group=pg)
        total_norm = scaled_norm_tensor
        if parameters:
            total_norm = total_norm.to(parameters[0].device)

    max_norm = torch.tensor([float(max_norm)], device=total_norm.device)
    clip_coef = max_norm / (total_norm + 1e-6)
    tmp_tensor = torch.tensor([1.0], device=clip_coef.device)
    clip_coef = torch.min(tmp_tensor, clip_coef)
    for p in parameters:
        p.grad.data.mul_(clip_coef)
    return total_norm


def get_flattened_grad_norm(parameters, norm_type=2, mpu=None, grad_norm_mask=None):
    """Get grad norm of an iterable of parameters.

    This is adapted from torch.nn.utils.clip_grad.clip_grad_norm_ and
    added functionality to handle model parallel parameters. Note that
    the gradients are modified in place. Taken from Nvidia Megatron.

    Arguments:
        parameters (Iterable[Tensor] or Tensor): an iterable of Tensors or a
            single Tensor that will have gradients normalized
        norm_type (float or int): type of the used p-norm. Can be ``'inf'`` for
            infinity norm.
        grad_norm_mask (List[Tensor]): A list of Tensor, where
            each Tensor is a 2D Tensor containing ranges of [start_index, end_index].
    Returns:
        Total norm of the parameters (viewed as a single vector).
    """
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = list(filter(lambda p: p.grad is not None, parameters))

    norm_type = float(norm_type)
    if norm_type == inf:
        local_max = _get_local_norm_contribution([p.grad.data for p in parameters], norm_type,
                                                 get_accelerator().current_device_name())
        total_norm_cuda = _nan_to_inf(local_max).reshape(1)
        # Take max across all GPUs.
        if mpu is not None:
            dist.all_reduce(total_norm_cuda, op=dist.ReduceOp.MAX, group=mpu.get_model_parallel_group())
        total_norm = total_norm_cuda[0].item()
    else:
        total_norm = 0.
        for idx, p in enumerate(parameters):
            # Use grad_norm_mask to avoid redundant computation of flattened gradient norm
            if grad_norm_mask is not None and len(grad_norm_mask[idx]) > 0:

                # A loop-free implementation to create a mask tensor based on a range list
                # which is logically equivalent to the following implementation.
                # # mask_tensor_ = torch.zeros_like(p, device=p.device, dtype=bool)
                # # for mask_idx in grad_norm_mask[idx]:
                # #   mask_tensor_[mask_idx[0]:mask_idx[1]] = True
                cum_sum_pairs = torch.tensor([1, -1], device=get_accelerator().current_device_name(),
                                             dtype=p.dtype).repeat(grad_norm_mask[idx].shape[0], 1)
                mask_tensor = torch.zeros(p.shape[0] + 1,
                                          device=get_accelerator().current_device_name(),
                                          dtype=p.dtype)
                mask_tensor = mask_tensor.scatter_(0, grad_norm_mask[idx].view(-1),
                                                   cum_sum_pairs.view(-1)).cumsum(0).bool()[:-1]

                param_norm = torch.masked_fill(p.grad.data, mask_tensor, 0).float().norm(norm_type)

            else:
                param_norm = p.grad.data.float().norm(norm_type)
            total_norm += param_norm.item()**norm_type

        # Sum across all model parallel GPUs.
        total_norm_cuda = get_accelerator().FloatTensor([float(total_norm)])
        if mpu is not None:
            dist.all_reduce(total_norm_cuda, op=dist.ReduceOp.SUM, group=mpu.get_model_parallel_group())
        total_norm = total_norm_cuda[0].item()**(1. / norm_type)

    if total_norm == float('inf') or total_norm == -float('inf') or total_norm != total_norm:
        total_norm = -1

    return total_norm


def get_grad_zeros(parameters, mpu=None):
    """Compute the number of grads with zero values.

    This is adapted from get_grad_norm

    Arguments:
        parameters (Iterable[Tensor] or Tensor): an iterable of Tensors or a
            single Tensor that will have gradients normalized

    Returns:
        Total number of params with zero values (viewed as a single vector).
    """
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = list(filter(lambda p: p.grad is not None, parameters))

    total_zeros = 0.
    tensor_mp_rank = bwc_tensor_model_parallel_rank(mpu=mpu)
    for p in parameters:
        # Pipeline parallelism may replicate parameters. Avoid multi-counting.
        if hasattr(p, PIPE_REPLICATED) and p.ds_pipe_replicated:
            continue

        # Filter to avoid over-counting replicated tensors from tensor
        # model parallelism
        if (tensor_mp_rank > 0) and not is_model_parallel_parameter(p):
            continue

        for sub in slice_non_replicated_tp_tensor(p.grad.data, p, tensor_mp_rank):
            count_zeros = sub.numel() - torch.count_nonzero(sub)
            total_zeros += count_zeros.item()

    # Sum across all model parallel GPUs.
    total_zeros_cuda = get_accelerator().FloatTensor([float(total_zeros)])
    if mpu is not None:
        dist.all_reduce(total_zeros_cuda, op=dist.ReduceOp.SUM, group=mpu.get_model_parallel_group())
    total_zeros = total_zeros_cuda[0].item()

    return total_zeros


def get_weight_norm(parameters, norm_type=2, mpu=None):
    """Get norm of an iterable of parameters.

    This is adapted from torch.nn.utils.clip_grad.clip_grad_norm_ and
    added functionality to handle model parallel parameters. Note that
    the gradients are modified in place. Taken from Nvidia Megatron.

    Arguments:
        parameters (Iterable[Tensor] or Tensor): an iterable of Tensors or a
            single Tensor that will have gradients normalized
        norm_type (float or int): type of the used p-norm. Can be ``'inf'`` for
            infinity norm.

    Returns:
        Total norm of the parameters (viewed as a single vector).
        -1 if the norm value is NaN or Inf.
    """
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]

    norm_type = float(norm_type)
    if norm_type == inf:
        local_max = _get_local_norm_contribution([p.data for p in parameters], norm_type,
                                                 get_accelerator().current_device_name())
        total_norm_cuda = _nan_to_inf(local_max).reshape(1)
        # Take max across all GPUs.
        if mpu is not None:
            dist.all_reduce(total_norm_cuda, op=dist.ReduceOp.MAX, group=mpu.get_model_parallel_group())
        total_norm = total_norm_cuda[0].item()
    else:
        total_norm = 0.
        tensor_mp_rank = bwc_tensor_model_parallel_rank(mpu=mpu)
        for p in parameters:
            # Pipeline parallelism may replicate parameters. Avoid multi-counting.
            if hasattr(p, PIPE_REPLICATED) and p.ds_pipe_replicated:
                continue

            # Filter to avoid over-counting replicated tensors from tensor
            # model parallelism
            if (tensor_mp_rank > 0) and not is_model_parallel_parameter(p):
                continue

            included, excluded = split_tp_replicated_tensor(p.data, p, tensor_mp_rank)
            for sub in included:
                param_norm = sub.float().norm(norm_type)
                total_norm += param_norm**norm_type
            sentinel = nonfinite_sentinel_for_slices(excluded, dtype=torch.float32, device=p.data.device)
            if sentinel is not None:
                total_norm += sentinel.squeeze(0)

        # Sum across all model parallel GPUs.
        total_norm_cuda = get_accelerator().FloatTensor([float(total_norm)])
        if mpu is not None:
            dist.all_reduce(total_norm_cuda, op=dist.ReduceOp.SUM, group=mpu.get_model_parallel_group())
        total_norm = total_norm_cuda[0].item()**(1. / norm_type)

    if total_norm == float('inf') or total_norm == -float('inf') or total_norm != total_norm:
        total_norm = -1

    return total_norm


def prefix_sum_inc(weights):
    """ Compute an inclusive prefix sum.

    Example:
        >>> prefix_sum_inc([3,4,5])
        [3, 7, 12]
    """
    weights_ = [w for w in weights]
    for x in range(1, len(weights_)):
        weights_[x] += weights_[x - 1]
    return weights_


def partition_uniform(num_items, num_parts):
    import numpy
    parts = [0] * (num_parts + 1)
    # First check for the trivial edge case
    if num_items <= num_parts:
        for p in range(num_parts + 1):
            parts[p] = min(p, num_items)
        return parts

    chunksize = num_items // num_parts
    residual = num_items - (chunksize * num_parts)

    parts = numpy.arange(0, (num_parts + 1) * chunksize, chunksize)

    for i in range(residual):
        parts[i + 1:] += 1
    parts = parts.tolist()

    return parts


def partition_balanced(weights, num_parts):
    """
    use dynamic programming solve `The Linear Partition Problem`.
    see https://www8.cs.umu.se/kurser/TDBAfl/VT06/algorithms/BOOK/BOOK2/NODE45.HTM
    """
    import numpy as np
    n = len(weights)
    m = num_parts

    if n <= m:
        return partition_uniform(n, m)

    dp_max = np.full((n + 1, m + 1), np.inf)
    dp_min = np.full((n + 1, m + 1), np.inf)
    dp_cost = np.full((n + 1, m + 1), np.inf)
    position = np.zeros((n + 1, m + 1), dtype=int)
    prefix_sum = np.zeros((n + 1))
    prefix_sum[1:] = np.cumsum(weights)

    dp_max[0, 0] = 0
    dp_cost[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, min(i, m) + 1):
            for k in range(i):
                max_sum = max(dp_max[k, j - 1], prefix_sum[i] - prefix_sum[k])
                min_sum = min(dp_min[k, j - 1], prefix_sum[i] - prefix_sum[k])
                cost = max_sum - min_sum
                if dp_cost[i, j] >= cost:
                    dp_cost[i, j] = cost
                    dp_max[i, j] = max_sum
                    dp_min[i, j] = min_sum
                    position[i, j] = k

    parts = [n]
    for i in reversed(range(1, m + 1)):
        parts.append(position[parts[-1], i])
    parts.reverse()

    return parts


class PartitionedTensor:

    def __init__(self, tensor, group, partition_meta=None):
        super().__init__()

        self.group = group
        self.num_parts = dist.get_world_size(group=self.group)
        self.rank = dist.get_rank(group=self.group)
        self.orig_size = list(tensor.size())
        self.orig_device = tensor.device
        self.local_data, self.partition = self._partition_tensor(tensor)
        self.even_split = tensor.numel() % self.num_parts == 0

    @classmethod
    def from_meta(cls, meta, local_part, group, device=get_accelerator().device_name()):
        assert meta.dtype == torch.long
        dummy = torch.ones(dist.get_world_size(group=group))
        part_obj = cls(tensor=dummy, group=group)

        meta = meta.tolist()

        # [N, list0, ..., listN-1]
        part_obj.orig_size = meta[1:(1 + meta[0])]
        meta = meta[1 + meta[0]:]

        part_obj.orig_device = device
        part_obj.local_data = local_part.detach()

        part_obj.group = group

        # Partition is encoded like the rowptr of a CSR matrix:
        # [num_parts, rank, 0, part_1, ..., part_num_parts]
        # TODO: support shuffle between different partition granularities
        assert part_obj.num_parts == meta[0]
        assert part_obj.rank == meta[1]
        part_obj.partition = meta[2:]  # length num_parts+1

        return part_obj

    def _partition_tensor(self, tensor):
        partition = partition_uniform(num_items=tensor.numel(), num_parts=self.num_parts)
        start = partition[self.rank]
        length = partition[self.rank + 1] - start
        tensor_part = tensor.detach().contiguous().view(-1).narrow(0, start=start, length=length).clone()

        return tensor_part, partition

    def full(self, device=None):
        if device is None:
            device = self.orig_device

        # Allocate the full tensor as a flat buffer.
        full_numel = prod(self.full_size())
        flat_tensor = torch.zeros([full_numel], dtype=self.local_data.dtype, device=device)
        if self.even_split:
            # Collect the full tensor
            dist.all_gather_into_tensor(flat_tensor, self.local_data, group=self.group)
        else:
            for part_id in range(self.num_parts):
                part_size = self.partition[part_id + 1] - self.partition[part_id]
                buf = flat_tensor.narrow(0, start=self.partition[part_id], length=part_size)
                if part_id == self.rank:
                    buf.copy_(self.local_data)
                dist.broadcast(buf, part_id, self.group)
        return flat_tensor.view(self.full_size()).clone().detach()

    def to_meta(self):
        """Returns a torch.LongTensor that encodes partitioning information.

        Can be used along with ``data()`` to serialize a ``PartitionedTensor`` for
        communication.

        Returns:
            torch.LongTensor: a tensor encoding the meta-information for the partitioning
        """
        meta = []
        meta.append(len(self.orig_size))
        meta += list(self.orig_size)
        meta.append(self.num_parts)
        meta.append(self.rank)
        meta += self.partition
        return torch.LongTensor(data=meta).to(self.orig_device)

    def data(self):
        return self.local_data

    def local_size(self):
        return self.local_data.size()

    def full_size(self):
        return self.orig_size


mem_alloced = 0
mem_cached = 0


def memory_status(msg, print_rank=-1, reset_max=False):
    global mem_alloced, mem_cached

    rank = dist.get_rank()
    if print_rank != -1 and rank != print_rank:
        return

    get_accelerator().synchronize()

    if reset_max:
        get_accelerator().reset_max_memory_cached()
        get_accelerator().reset_max_memory_allocated()

    new_alloced = get_accelerator().memory_allocated()
    new_cached = get_accelerator().memory_cached()

    delta_alloced = new_alloced - mem_alloced
    delta_cached = new_cached - mem_cached

    mem_cached = new_cached
    mem_alloced = new_alloced

    max_alloced = get_accelerator().max_memory_allocated()
    max_cached = get_accelerator().max_memory_cached()

    # convert to GB for printing
    new_alloced /= 1024**3
    new_cached /= 1024**3
    delta_alloced /= 1024**3
    delta_cached /= 1024**3
    max_alloced /= 1024**3
    max_cached /= 1024**3

    print(
        f'RANK={rank} MEMSTATS', msg, f'device={get_accelerator().current_device_name()} '
        f'current alloc={new_alloced:0.4f}GB (delta={delta_alloced:0.4f}GB max={max_alloced:0.4f}GB) '
        f'current cache={new_cached:0.4f}GB (delta={delta_cached:0.4f}GB max={max_cached:0.4f}GB)')


def get_ma_status():
    if dist.is_initialized() and not dist.get_rank() == 0:
        return 0
    return get_accelerator().memory_allocated()


def empty_cache():
    get_accelerator().empty_cache()
    get_accelerator().reset_peak_memory_stats()


def is_optimized_parameter(param):
    """Whether an optimizer wrapper should own ``param``: trainable, with at least one element.

    Frozen parameters have always been left out of the optimizer groups. A zero-element
    parameter is left out the same way: it has nothing to optimize, and binding it to a flat
    buffer loses its shape, because torch's ``unflatten_dense_tensors`` hands back a 1-D
    ``zeros({0})`` for it. Checkpointing records such parameters with the frozen ones (see
    ``DeepSpeedEngine._get_zero_frozen_param_attributes``) so they are rebuilt with their shape.
    """
    numel = param.ds_numel if hasattr(param, "ds_numel") else param.numel()
    return param.requires_grad and numel > 0


def see_memory_usage(message, force=False):
    if not force:
        return
    if dist.is_initialized() and not dist.get_rank() == 0:
        return

    # python doesn't do real-time garbage collection so do it explicitly to get the correct RAM reports
    gc.collect()

    # Print message except when distributed but not rank 0
    print(message)
    print(f"MA {round(get_accelerator().memory_allocated() / (1024 * 1024 * 1024),2 )} GB \
        Max_MA {round(get_accelerator().max_memory_allocated() / (1024 * 1024 * 1024),2)} GB \
        CA {round(torch_memory_reserved() / (1024 * 1024 * 1024),2)} GB \
        Max_CA {round(torch_max_memory_reserved() / (1024 * 1024 * 1024))} GB ")

    vm_stats = psutil.virtual_memory()
    used_GB = round(((vm_stats.total - vm_stats.available) / (1024**3)), 2)
    print(f'CPU Virtual Memory:  used = {used_GB} GB, percent = {vm_stats.percent}%')

    # get the peak memory to report correct data, so reset the counter for the next call
    get_accelerator().reset_peak_memory_stats()


def call_to_str(base, *args, **kwargs):
    """Construct a string representation of a call.

    Args:
        base (str): name of the call
        args (tuple, optional): args to ``base``
        kwargs (dict, optional): kwargs supplied to ``base``

    Returns:
        str: A string representation of base(*args, **kwargs)
    """
    name = f'{base}('
    if args:
        name += ', '.join(repr(arg) for arg in args)
        if kwargs:
            name += ', '
    if kwargs:
        name += ', '.join(f'{key}={repr(arg)}' for key, arg in kwargs.items())
    name += ')'
    return name


def get_only_unique_item(items):
    item_set = set(items)
    if len(item_set) != 1:
        raise RuntimeError(f"expected there to be only one unique element in {items}")
    unique_item, = item_set

    return unique_item


def mask_nan_or_inf_with_val_inplace(input, device=None, val=-1.):
    norm_is_inf = input.isinf()
    norm_is_nan = input.isnan()
    inf_or_nan = norm_is_nan.logical_or(norm_is_inf)
    err = torch.tensor(-1.0, device=device, dtype=torch.float)
    input.masked_fill_(inf_or_nan, err)


def combine_grad_norm_groups(norm_groups, norm_type=2):
    """L2-combine per-group gradient norms without laundering the -1 invalid sentinel.

    Several DeepSpeed helpers replace inf/NaN group norms with -1. Combining those
    with ``vector_norm`` squares the sentinel to 1.0, so clipping treats a failed
    group as a healthy unit-norm group. Non-finite or negative group norms stay
    invalid (positive infinity) instead.
    """
    norm_groups = list(norm_groups)
    device = next((norm.device for norm in norm_groups if torch.is_tensor(norm)), None)
    stacked = torch.stack([
        norm if torch.is_tensor(norm) else torch.tensor(norm, dtype=torch.float, device=device) for norm in norm_groups
    ])
    invalid = (~torch.isfinite(stacked) | (stacked < 0)).any()
    combined = torch.linalg.vector_norm(stacked, ord=norm_type)
    return torch.where(invalid, torch.full_like(combined, float("inf")), combined)


def _get_local_norm_contribution(input_tensors, norm_type, device):
    """Compute the FP32 input to the global MAX or SUM reduction."""
    all_norms = []
    for tensor in input_tensors:
        if norm_type == inf:
            if tensor.numel() == 0:
                continue
            tensor_norm = tensor.detach().abs().max().float()
        else:
            tensor_norm = tensor.detach().float().norm(norm_type)
        all_norms.append(tensor_norm.to(device))

    if not all_norms and norm_type > 0:
        return torch.zeros((), dtype=torch.float32, device=device)

    local_norms = torch.stack(all_norms)
    if norm_type == inf:
        return local_norms.max()
    return local_norms.pow(norm_type).sum()


def get_global_norm_of_tensors(input_tensors, norm_type=2, mpu=None, moe_ep_group=None):
    """Get norm of an iterable of tensors.

    This is adapted from torch.nn.utils.clip_grad.clip_grad_norm_ and
    added functionality to handle model parallel parameters. Taken from Nvidia Megatron.

    Arguments:
        input_tensors (Iterable[Tensor]): an iterable of Tensors will have norm computed
        norm_type (float or int): type of the used p-norm. Can be ``'inf'`` for
            infinity norm.

    Returns:
        Total norm of the tensors (viewed as a single vector), as a detached float32 scalar tensor.
    """
    assert isinstance(input_tensors, Iterable), f'expected Iterable type not {type(input_tensors)}'
    input_tensors = list(input_tensors)
    assert all([torch.is_tensor(t) for t in input_tensors]), 'expected list of only tensors'

    norm_type = float(norm_type)
    device = get_accelerator().current_device_name()
    return_device = input_tensors[0].device if input_tensors else device
    device_total_norm = _get_local_norm_contribution(input_tensors, norm_type, device)
    if norm_type == inf:
        device_total_norm = _nan_to_inf(device_total_norm)
    reduce_op = dist.ReduceOp.MAX if norm_type == inf else dist.ReduceOp.SUM

    if mpu is not None:
        # For MoE grads, reduce over model parallel only if MoE-TP is enabled.
        if moe_ep_group is None or groups._get_expert_model_parallel_world_size() > 1:
            dist.all_reduce(device_total_norm, op=reduce_op, group=mpu.get_model_parallel_group())
        # If MoE grads and MoE-TP disabled, reduce over pipeline parallel.
        elif bwc_pipeline_parallel_world_size(mpu) > 1:
            dist.all_reduce(device_total_norm, op=reduce_op, group=bwc_pipeline_parallel_group(mpu))

    if pg_utils.is_parallel(moe_ep_group):
        dist.all_reduce(device_total_norm, op=reduce_op, group=moe_ep_group)
    total_norm = device_total_norm.to(return_device)
    if norm_type != inf:
        total_norm = total_norm.pow(1. / norm_type)

    mask_nan_or_inf_with_val_inplace(total_norm, device=total_norm.device)

    return total_norm


def clip_tensors_by_global_norm(input_tensors, max_norm=1.0, global_norm=None, mpu=None, eps=1e-6):
    """Clip list of tensors by global norm.
    Args:
        input_tensors: List of tensors to be clipped
        max_norm (float, optional): Max norm used for clipping. Defaults to 1.0
        global_norm (float, optional): Precomputed norm. Defaults to None.
        mpu (optional): model parallelism unit. Defaults to None.
        eps (float, optional): epsilon value added to grad norm. Defaults to 1e-6
    Returns:
        float: the global norm
    """
    if global_norm is None:
        global_norm = get_global_norm_of_tensors(input_tensors, mpu=mpu)
    clip_coef = max_norm / (global_norm + eps)
    if clip_coef < 1:
        for tensor in input_tensors:
            tensor.detach().mul_(clip_coef)
    return global_norm


def align_dense_tensors(tensor_list, alignment):
    num_elements = sum(t.numel() for t in tensor_list)
    remaining = num_elements % alignment

    if remaining:
        elements_to_add = alignment - remaining
        pad_tensor = torch.zeros(elements_to_add, device=tensor_list[0].device, dtype=tensor_list[0].dtype)
        padded_tensor_list = tensor_list + [pad_tensor]
    else:
        padded_tensor_list = tensor_list

    return padded_tensor_list


def all_gather_into_tensor_dp_groups(groups_flat, partitioned_param_groups, dp_process_group):
    for group_id, (group_flat, partitioned_params) in enumerate(zip(groups_flat, partitioned_param_groups)):
        partition_id = dist.get_rank(group=dp_process_group[group_id])
        dp_world_size = dist.get_world_size(group=dp_process_group[group_id])
        if dp_world_size == 1:
            # no groups share optimizer states
            # pipeline parallel with bf16 will default call this even if dp size = 1.
            continue
        dist.all_gather_into_tensor(group_flat, partitioned_params[partition_id], dp_process_group[group_id])


def all_gather_dp_groups(groups_flat, partitioned_param_groups, dp_process_group, start_alignment_factor,
                         allgather_bucket_size):
    if dist.has_all_gather_into_tensor():
        return all_gather_into_tensor_dp_groups(groups_flat, partitioned_param_groups, dp_process_group)

    for group_id, partitioned_params in enumerate(partitioned_param_groups):
        # Sequential AllGather Best of both worlds
        partition_id = dist.get_rank(group=dp_process_group[group_id])
        dp_world_size = dist.get_world_size(group=dp_process_group[group_id])

        if dp_world_size == 1:
            # no groups share optimizer states
            # pipeline parallel with bf16 will default call this even if dp size = 1.
            continue
        num_shards = max(1, partitioned_params[partition_id].numel() * dp_world_size // allgather_bucket_size)

        shard_size = partitioned_params[partition_id].numel() // num_shards

        # Enforce nccl/rccl alignment of start location of each shard
        shard_size = shard_size - (shard_size % start_alignment_factor)

        num_elements = shard_size

        assert shard_size * num_shards <= partitioned_params[partition_id].numel()

        for shard_id in range(num_shards):

            if shard_id == (num_shards - 1):
                num_elements = partitioned_params[partition_id].numel() - shard_id * shard_size

            shard_list = []
            for dp_id in range(dp_world_size):
                curr_shard = partitioned_params[dp_id].narrow(0, shard_id * shard_size, num_elements).detach()
                shard_list.append(curr_shard)

            dist.all_gather(shard_list, shard_list[partition_id], dp_process_group[group_id])


def get_tensor_bytes(item):
    if torch.is_tensor(item):
        return item.numel() * item.element_size()
    elif isinstance(item, list):
        return sum([get_tensor_bytes(v) for v in item])
    elif isinstance(item, tuple):
        return sum([get_tensor_bytes(v) for v in item])
    elif isinstance(item, dict):
        return sum([get_tensor_bytes(v) for v in item.values()])
    else:
        return 0


def _get_folder_size(folder):
    size = 0
    for path, _, files in os.walk(folder):
        size += sum([os.path.getsize(os.path.join(path, f)) for f in files])
    return size


def get_checkpoint_folder_size(save_dir, tag, local_rank=None):
    if local_rank == 0:
        folder = os.path.join(save_dir, tag)
        size_tensor = torch.tensor(_get_folder_size(folder)).to(get_accelerator().device_name())
    else:
        size_tensor = torch.tensor(0).to(get_accelerator().device_name())

    dist.reduce(tensor=size_tensor, dst=0)
    return int(size_tensor)


class TLinear(torch.nn.Linear):

    def __init__(self, orig_layer, name=""):
        self.name = name
        super().__init__(orig_layer.weight.shape[1], orig_layer.weight.shape[0], bias=(orig_layer.bias is not None))
        self.weight.data = transpose(orig_layer.weight.data)
        self.bias = orig_layer.bias
        self._fwd_func = self._fwd_bias_add if self.bias is not None else self._fwd

    def _fwd(self, input):
        return F.linear(input, self.weight)

    def _fwd_bias_add(self, input):
        return F.linear(input, self.weight, bias=self.bias)

    def forward(self, input):
        return self._fwd_func(input)


def get_inactive_params(param_list):
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
    return [param for param in param_list if (hasattr(param, 'ds_id') and \
                            param.ds_status == ZeroParamStatus.NOT_AVAILABLE)]


def get_norm_with_moe_layers(non_expert_norm, mpu, expert_tensors, norm_type=2):
    """ Compute the global norm with MoE experts

    Inputs:
    non_expert_norm (float) : the calculated norm of the non-expert params
    expert_tensors (Dict[ep_name, List[Tensor]): Dictionary of expert group name to list of grad tensors
    norm_type (int): the norm to use

    Returns:
        if norm is (-/+) inf, returns -1
        otherwise the global norm (float)
    """

    def to_tensor(v):
        return get_accelerator().FloatTensor([float(v)]).detach()

    group_norms = [non_expert_norm]
    for exp_name, tensors in expert_tensors.items():
        group_norm = get_global_norm_of_tensors(input_tensors=tensors,
                                                mpu=mpu,
                                                norm_type=norm_type,
                                                moe_ep_group=groups._get_expert_parallel_group(exp_name))
        group_norms.append(group_norm)

    # check if all norms are valid
    group_norms = torch.stack([to_tensor(norm) for norm in group_norms])
    if is_invalid_grad_norm(group_norms):
        return -1

    # combine norms
    if norm_type == inf:
        total_norm = group_norms.max().item()
    else:
        total_norm = group_norms.pow(norm_type).sum()
        total_norm = total_norm.item()**(1. / norm_type)
        if total_norm == float('inf') or total_norm == -float('inf'):
            total_norm = -1

    return total_norm


def _make_offload_state_key(key):
    return f"{key}_offload_buffer"


def offload_adam_states(optimizer, device, pin_memory: bool = False, non_blocking: bool = False):
    """Move optimizer states to device. Note that this assumes the state structure of DeepSpeed Adam."""

    def move_key(state, key):
        offload_buf_key = _make_offload_state_key(key)
        if offload_buf_key not in state:
            state[offload_buf_key] = torch.empty_like(state[key], device=device)
            if pin_memory:
                state[offload_buf_key] = get_accelerator().pin_memory(state[offload_buf_key])
        state[offload_buf_key].copy_(state[key], non_blocking=non_blocking)
        state[key].data = state[offload_buf_key]

    for _, state in optimizer.state.items():
        if "exp_avg" in state:
            move_key(state, "exp_avg")
        if "exp_avg_sq" in state:
            move_key(state, "exp_avg_sq")


def reload_adam_states(optimizer, device, non_blocking: bool = False):
    """Move optimizer states to device. Note that this assumes the state structure of DeepSpeed Adam."""

    def move_back_key(state, key):
        state[key].data = state[_make_offload_state_key(key)].to(device, non_blocking=non_blocking)

    for _, state in optimizer.state.items():
        if "exp_avg" in state:
            move_back_key(state, "exp_avg")
        if "exp_avg_sq" in state:
            move_back_key(state, "exp_avg_sq")


def is_transformers_cache(obj):
    """Skip checks for the `transformers` cache class when performing AutoTP tensor comparisons.

    DeepSpeedStaticCache follows that interface without subclassing it, and is a per-rank object too. Its module is
    looked up rather than imported: an instance implies it is loaded, and importing it would make every AutoTP
    input check depend on a rollout module whose annotations need Python 3.10.
    """
    static_cache = sys.modules.get("deepspeed.utils.static_cache")
    if static_cache is not None and isinstance(obj, static_cache.DeepSpeedStaticCache):
        return True
    try:
        from transformers.cache_utils import Cache
    except ImportError:
        return False

    return isinstance(obj, Cache)


def _to_check_payload(obj):
    """Tensor-free copy of an AutoTP input-check payload.

    Tensors are replaced by CPU copies (a pickled device tensor is restored on the
    sender's device by every receiver), and caches by their type: `is_transformers_cache`
    compares caches by type only, so their contents never need to travel.
    """
    from torch.utils._pytree import tree_map

    def leaf(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu()
        if is_transformers_cache(x):
            return type(x)
        return x

    return tree_map(leaf, obj)


def compare_tensors_in_structures(inputs1: Union[List, Dict], inputs2: Union[List, Dict]) -> bool:
    """
    Compare two lists or dictionaries for equality, including any tensors they may contain.

    Args:
        inputs1: First input, either a list or a dictionary.
        inputs2: Second input, either a list or a dictionary.

    Returns:
        True if inputs1 and inputs2 are equal; False otherwise.
    """
    if type(inputs1) != type(inputs2):  # Ensure types match
        return False

    if isinstance(inputs1, list) and isinstance(inputs2, list):
        if len(inputs1) != len(inputs2):
            return False
        for val1, val2 in zip(inputs1, inputs2):
            if is_transformers_cache(val1) and is_transformers_cache(val2):
                if type(val1) is not type(val2):
                    return False
                continue
            if isinstance(val1, torch.Tensor) and isinstance(val2, torch.Tensor):
                # torch.equal rejects tensors on different devices, so only move the remote
                # side, and only when it differs from where the local side lives.
                if val1.device != val2.device:
                    val2 = val2.to(val1.device)
                if not torch.equal(val1, val2):
                    return False
            elif val1 != val2:
                return False
        return True

    elif isinstance(inputs1, dict) and isinstance(inputs2, dict):
        if inputs1.keys() != inputs2.keys():
            return False
        for key in inputs1:
            val1, val2 = inputs1[key], inputs2[key]
            if is_transformers_cache(val1) and is_transformers_cache(val2):
                if type(val1) is not type(val2):
                    return False
                continue
            if isinstance(val1, torch.Tensor) and isinstance(val2, torch.Tensor):
                # torch.equal rejects tensors on different devices, so only move the remote
                # side, and only when it differs from where the local side lives.
                if val1.device != val2.device:
                    val2 = val2.to(val1.device)
                if not torch.equal(val1, val2):
                    return False
            elif val1 != val2:
                return False
        return True

    return False


def maybe_loss_for_backward(value) -> bool:
    """Check if the value is a loss tensor.
    Conditions:
    - The value must be a tensor.
    - The tensor must have exactly one element.
    - The tensor must have grad_fn defined.

    Args:
        value: The value to check.
    """
    return isinstance(value, torch.Tensor) and value.numel() == 1 and value.grad_fn is not None


def get_registered_tensor_container(value):
    """Return tensor-tree leaves and a rebuilding function for a custom registered container."""
    value_type = type(value)
    # Plain containers retain their existing traversal and reconstruction semantics.
    if value_type in (tuple, list, dict, OrderedDict, defaultdict) or value_type not in SUPPORTED_NODES:
        return None
    leaves, spec = tree_flatten(value)
    if isinstance(spec, LeafSpec):
        return None
    return leaves, lambda touched: tree_unflatten(touched, spec)


class OutputBackwardHookManager:
    """
    Manages backward hooks on output tensors to trigger preprocessing only once.

    This is an alternative to register_full_backward_pre_hook that avoids warnings
    and provides more fine-grained control over when preprocessing occurs.

    The hook manager automatically manages its lifetime by attaching itself to the
    output tensors. When the outputs are freed, the hook manager is also freed.

    This manager handles two types of preprocessing:
    1. Global preprocessing (run once per backward pass): timers, flags, setup
    2. Per-tensor preprocessing (run for each output tensor): gradient scaling, loss logging

    Usage:
        # Only global preprocessing (run once)
        hook_manager = OutputBackwardHookManager(
            preprocess_once_fn=lambda: start_timers()
        )

        # Both global and per-tensor preprocessing
        hook_manager = OutputBackwardHookManager(
            preprocess_once_fn=lambda: start_timers(),
            preprocess_per_tensor_fn=lambda tensor: scale_gradient(tensor)
        )

        outputs = model(*inputs)
        hook_manager.register_hooks_on_outputs(outputs)
        # No need to manually clean up - it's freed when outputs are freed
    """

    def __init__(self, preprocess_once_fn, preprocess_per_tensor_fn=None, *, include_registered_outputs=False):
        """
        Args:
            preprocess_once_fn: A callable that takes no arguments and performs
                               one-time preprocessing before backward (e.g., start timers).
                               Will only be called once per backward pass.
            preprocess_per_tensor_fn: Optional callable that takes a tensor and returns
                                     a potentially modified tensor. Called for each output
                                     tensor during backward (e.g., gradient scaling).
                                     If None, no per-tensor processing is done.
        """
        self.preprocess_once_fn = preprocess_once_fn
        self.preprocess_per_tensor_fn = preprocess_per_tensor_fn
        self.include_registered_outputs = include_registered_outputs
        self.preprocess_done = False
        self.hook_handles = []

    def _make_backward_hook(self, tensor):
        """
        Creates a backward hook for a specific tensor.

        Args:
            tensor: The output tensor this hook is attached to
        """

        def backward_hook(grad):
            # First, ensure global preprocessing happens once
            if not self.preprocess_done:
                self.preprocess_done = True
                self.preprocess_once_fn()

            # Then apply per-tensor preprocessing if provided
            if self.preprocess_per_tensor_fn is not None:
                # Per-tensor preprocessing receives the tensor
                # It can perform operations like gradient scaling
                grad = self.preprocess_per_tensor_fn(grad)

            return grad

        return backward_hook

    def _traverse_and_register_hooks(self, outputs, first_tensor_holder, seen):
        """
        Recursively traverse outputs to find tensors with grad_fn and register hooks.

        Args:
            outputs: Can be a tensor, tuple, list, dict, or nested structure of these.
            first_tensor_holder: List to hold the first tensor found (for attaching self)
            seen: Identities of tensors whose hooks have already been registered
        """
        if isinstance(outputs, torch.Tensor):
            if outputs.grad_fn is not None and (seen is None or id(outputs) not in seen):
                if seen is not None:
                    seen.add(id(outputs))
                # Store reference to first tensor to attach hook manager lifetime
                if not first_tensor_holder:
                    first_tensor_holder.append(outputs)
                # Pass the tensor to _make_backward_hook so per-tensor processing can access it
                hook_handle = outputs.register_hook(self._make_backward_hook(outputs))
                self.hook_handles.append(hook_handle)
        else:
            container = get_registered_tensor_container(outputs) if self.include_registered_outputs else None
            if container is not None:
                leaves, _ = container
                children = (leaf for leaf in leaves if torch.is_tensor(leaf))
            elif isinstance(outputs, (tuple, list)):
                children = outputs
            elif isinstance(outputs, dict):
                children = outputs.values()
            else:
                return
            for child in children:
                self._traverse_and_register_hooks(child, first_tensor_holder, seen)

    def register_hooks_on_outputs(self, outputs):
        """
        Register backward hooks on all output tensors that have grad_fn.

        Args:
            outputs: The outputs from the forward pass. Can be a tensor or nested structure.
        """
        # Reset state for new forward pass
        self.preprocess_done = False
        self.remove_hooks()

        # Register hooks on all tensors with grad_fn
        first_tensor_holder = []
        # ZeRO-3 transforms registered leaves to autograd output edges; share one hook per edge.
        seen = set() if self.include_registered_outputs else None
        self._traverse_and_register_hooks(outputs, first_tensor_holder, seen)

        # Attach this hook manager instance to the first output tensor
        # This ensures the hook manager is kept alive as long as the outputs are alive
        # and automatically freed when outputs are freed
        if first_tensor_holder:
            first_tensor = first_tensor_holder[0]
            if not hasattr(first_tensor, '_backward_hook_managers'):
                first_tensor._backward_hook_managers = []
            first_tensor._backward_hook_managers.append(self)

    def remove_hooks(self):
        """Remove all registered hooks."""
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles.clear()

    def reset(self):
        """Reset the preprocessing flag without removing hooks."""
        self.preprocess_done = False


def register_output_backward_hooks(outputs,
                                   preprocess_once_fn,
                                   preprocess_per_tensor_fn=None,
                                   *,
                                   include_registered_outputs=False):
    """
    Convenience function to register backward hooks on outputs.

    This function creates a hook manager that is automatically tied to the lifetime
    of the output tensors. When outputs are freed, the hook manager is also freed.

    Args:
        outputs: The outputs from forward pass (tensor, tuple, list, dict, or nested)
        preprocess_once_fn: A callable that takes no arguments and performs one-time
                           preprocessing before backward. Will only be called once per backward pass.
        preprocess_per_tensor_fn: Optional callable that takes a tensor and performs
                                 per-tensor preprocessing (e.g., gradient scaling).
                                 Called for each output tensor during backward.

    Returns:
        The hook manager instance (usually not needed, as lifetime is automatic)

    Example:
        # Only global preprocessing
        outputs = model(x)
        register_output_backward_hooks(outputs, lambda: print("Backward starting!"))

        # Both global and per-tensor preprocessing
        outputs = model(x)
        register_output_backward_hooks(
            outputs,
            preprocess_once_fn=lambda: start_timers(),
            preprocess_per_tensor_fn=lambda tensor: scale_tensor(tensor)
        )
        # Hook manager is automatically freed when outputs are freed
    """
    hook_manager = OutputBackwardHookManager(preprocess_once_fn,
                                             preprocess_per_tensor_fn,
                                             include_registered_outputs=include_registered_outputs)
    hook_manager.register_hooks_on_outputs(outputs)
    return hook_manager


def check_internal_apis_for_count_used_parameters() -> bool:
    """
    Ensure the Torch internal APIs needed by `count_used_parameters_in_backward` exist.
    """
    if not hasattr(torch.autograd.graph, '_get_grad_fn_or_grad_acc'):
        return False

    missing = [attr for attr in ("_current_graph_task_id", "_will_engine_execute_node") if not hasattr(torch._C, attr)]

    if missing:
        return False

    return True


def count_used_parameters_in_backward(parameters: Sequence[torch.nn.Parameter]) -> int:
    """
    Count the number of parameters that participate in the currently running backward graph.

    This helper is designed to be invoked from within a backward hook where a graph task
    is active. Parameters that do not require gradients, are detached, or are not touched
    by the current backward pass are ignored.

    torch.autograd.graph.register_multi_grad_hook is used for the purpose, but
    its verification on tensor shapes throws an error with ZeRO3 (it expects original tensor shape).
    So this function simplifies register_multi_grad_hook just to count used parameters.

    Args:
        parameters: Iterable of model parameters to inspect.

    Returns:
        The number of parameters whose gradient nodes will be executed by the autograd engine
        for the active backward call.
    """
    assert check_internal_apis_for_count_used_parameters(), (
        "count_used_parameters_in_backward requires internal PyTorch APIs that are not available "
        "in this PyTorch build.")

    from torch.autograd.graph import _get_grad_fn_or_grad_acc
    if torch._C._current_graph_task_id() == -1:
        raise RuntimeError("count_used_parameters_in_backward must be called during backward execution")

    seen_nodes = set()
    for param in parameters:
        if not isinstance(param, torch.Tensor) or not param.requires_grad:
            continue

        # Backward hooks run with grad mode disabled, but PyTorch <=2.4's
        # _get_grad_fn_or_grad_acc() requires grad mode for leaf params.
        with torch.enable_grad():
            grad_fn = _get_grad_fn_or_grad_acc(param)
        if grad_fn is None:
            continue

        if grad_fn in seen_nodes:
            continue

        seen_nodes.add(grad_fn)

    if not seen_nodes:
        return 0

    participating = sum(map(torch._C._will_engine_execute_node, seen_nodes))
    return int(participating)
