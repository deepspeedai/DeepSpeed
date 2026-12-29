# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import os
import gc
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from deepspeed import comm as dist
from deepspeed.utils import logger
from deepspeed.ops.adam import DeepSpeedCPUAdam, ZenFlowCPUAdam
from deepspeed.ops.adagrad import DeepSpeedCPUAdagrad
from deepspeed.ops.adam import FusedAdam
from deepspeed.ops.lion import DeepSpeedCPULion, FusedLion
from deepspeed.utils.nvtx import instrument_w_nvtx
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.utils import get_only_unique_item
from deepspeed.runtime.zero.offload_config import OffloadDeviceEnum

# ensure we only warn once, otherwise every iteration will trigger a warning
warned = False

QUANT_SCALE_ATTR = "ds_quant_scale"


def is_quantized_partition(tensor):
    """Whether a ZeRO partition's storage holds quantized codes."""
    return tensor is not None and hasattr(tensor, QUANT_SCALE_ATTR)


def active_partition(param, use_secondary_tensor=None):
    """The partition tensor a fetch reads; defaults to the secondary tensor when present."""
    if use_secondary_tensor is None:
        use_secondary_tensor = getattr(param, "ds_secondary_tensor", None) is not None
    return param.ds_secondary_tensor if use_secondary_tensor else param.ds_tensor


def is_quantized_param(param, use_secondary_tensor=None):
    return is_quantized_partition(active_partition(param, use_secondary_tensor))


def should_quantize_nontrainable_partition(param, tensor, enabled):
    """Whether frozen storage can be quantized in place.

    CPU- and NVMe-offloaded partitions stay unquantized: the quantizer runs on
    the accelerator, so rebinding their storage would move it back to the
    accelerator and defeat the offload. An NVMe partition also points into the
    swapper buffer, where the bytes on disk would remain unquantized. The
    partition length must also fit the quantizer's int8 grouping.
    """
    if not enabled or param.requires_grad or tensor is None:
        return False
    if getattr(tensor, "final_location", None) == OffloadDeviceEnum.nvme:
        return False
    if tensor.device.type != get_accelerator().device_name():
        logger.warning_once("zero_quantized_nontrainable_weights: frozen partitions stored on "
                            f"{tensor.device.type} stay unquantized")
        return False
    numel = tensor.numel()
    return numel >= 8 and numel % 8 == 0


def _initialize_parameter_parallel_groups(parameter_parallel_size=None):
    data_parallel_size = int(dist.get_world_size())
    parameter_parallel_size = parameter_parallel_size or data_parallel_size
    logger.info("data_parallel_size: %s, parameter_parallel_size: %s", data_parallel_size, parameter_parallel_size)
    assert data_parallel_size % parameter_parallel_size == 0, \
        'world size should be divisible by parameter parallel size'
    rank = dist.get_rank()
    my_group = None
    for i in range(data_parallel_size // parameter_parallel_size):
        ranks = range(i * parameter_parallel_size, (i + 1) * parameter_parallel_size)
        group = dist.new_group(ranks)
        if rank in ranks:
            my_group = group
    return my_group


class ZeRORuntimeException(Exception):
    pass


ZERO_SUPPORTED_OPTIMIZERS = [
    torch.optim.Adam, torch.optim.AdamW, FusedAdam, DeepSpeedCPUAdam, ZenFlowCPUAdam, torch.optim.Adagrad,
    DeepSpeedCPUAdagrad, DeepSpeedCPULion, FusedLion
]

# Add apex FusedAdam to supported list if apex is installed
try:
    import apex
    if hasattr(apex, 'optimizers') and hasattr(apex.optimizers, 'FusedAdam'):
        ZERO_SUPPORTED_OPTIMIZERS.append(apex.optimizers.FusedAdam)
except ImportError:
    pass

# Add ReflowCPUAdam / ReflowCPULion (Reflow async CPU-offload optimizer) to supported list
try:
    from deepspeed.runtime.reflow.reflow_cpu_adam import ReflowCPUAdam
    from deepspeed.runtime.reflow.reflow_cpu_lion import ReflowCPULion
    ZERO_SUPPORTED_OPTIMIZERS.append(ReflowCPUAdam)
    ZERO_SUPPORTED_OPTIMIZERS.append(ReflowCPULion)
except ImportError:
    pass


def get_norm_dtype():
    """Gradient norms accumulate in fp64 for accuracy, except on devices without fp64 (e.g. MPS)."""
    if get_accelerator().is_fp64_supported():
        return torch.double
    return torch.float


def per_tensor_norm(tensors, norm_type):
    """p-norm of each tensor, in the dtype the gradient norm accumulates in.

    ``tensors`` must already be on the compute device. The p = 2 case is one
    ``torch._foreach_norm`` call instead of one launch per tensor; values match the
    per-tensor loop up to the reduction order (fp64-ULP differences).

    The loop is kept for: p != 2 (only p = 2 is used by the ZeRO-3 gradient-norm path);
    fewer than two tensors (nothing to batch, and an empty list is rejected by the
    kernel); a zero-element tensor anywhere in the list (before torch 2.6 it made the
    CUDA kernel return wrong norms for the others, pytorch/pytorch#140066); backends
    where the batched kernel is not validated (only CUDA and CPU are; some XPU builds
    return wrong norms without raising, intel/torch-xpu-ops#6035); and torch < 2.4,
    which has no ``dtype`` argument.
    """
    norm_dtype = get_norm_dtype()
    # Batch only where _foreach_norm is validated: some XPU builds return wrong norms without raising
    # (intel/torch-xpu-ops#6035).
    if (norm_type == 2.0 and get_accelerator()._name in ("cuda", "cpu") and len(tensors) > 1
            and all(t.numel() > 0 for t in tensors)):
        try:
            return list(torch._foreach_norm(tensors, 2.0, dtype=norm_dtype))
        except TypeError:
            # torch < 2.4: the batched kernel has no ``dtype`` argument.
            pass
        except NotImplementedError:
            # the backend has no batched norm kernel.
            logger.debug("per_tensor_norm: batched reduction not implemented; using the loop")
        except RuntimeError as error:
            # Older torch on backends without the batched kernel fails here with a dispatch
            # error. Re-raise anything else (OOM, device-side assert, ...) instead of hiding
            # a real failure behind the slow path.
            message = str(error)
            if "Could not run" not in message and "not implemented" not in message.lower():
                raise
            logger.debug("per_tensor_norm: batched reduction unavailable (%s); using the loop", error)
    return [t.to(norm_dtype).norm(norm_type) for t in tensors]


def is_zero_supported_optimizer(optimizer):
    if dist.get_rank() == 0:
        logger.info(f'Checking ZeRO support for optimizer={optimizer.__class__.__name__} type={type(optimizer)}')
    # Add MuonWithAuxAdam to supported list if muon is installed. This happens here instead of at module level
    # because importing Muon compiles its kernels, which slows down import deepspeed.
    try:
        from deepspeed.runtime.zero.muon.muon_optimizer import MuonWithAuxAdam
        if MuonWithAuxAdam not in ZERO_SUPPORTED_OPTIMIZERS:
            ZERO_SUPPORTED_OPTIMIZERS.append(MuonWithAuxAdam)
    except ImportError:
        pass
    return type(optimizer) in ZERO_SUPPORTED_OPTIMIZERS


def agreement_ids(objects: Iterable, positions: Optional[Dict[int, int]]) -> List[int]:
    """What ranks compare to check that they hold the same modules or parameters, in the same order.

    ``ds_id`` comes from counters that live for the whole process, so a rank that built more ZeRO-3 modules or
    parameters earlier numbers the same model differently. An engine numbers its own modules and parameters by
    position once, in ``positions`` (from ``ds_id`` to position), and ranks compare those. An object the engine did
    not number, such as an external parameter from outside its module, is compared by its ``ds_id``, made negative
    so that it cannot equal a position.
    """
    if positions is None:
        return [obj.ds_id for obj in objects]
    return [positions.get(obj.ds_id, -1 - obj.ds_id) for obj in objects]


def _highest_disagreeing_rank(disagrees: bool, group=None) -> int:
    """The highest rank of ``group`` on which ``disagrees`` is true, or -1. Every rank of the group must call it.

    Only a rank whose list differs from rank0's can tell, and if it raised alone, the other ranks would go on to
    their next collective and wait there for it forever. So every rank learns of a disagreement and raises.
    """
    rank_tensor = torch.tensor(
        dist.get_rank() if disagrees else -1,
        dtype=int,
        device=torch.device(get_accelerator().device_name(os.environ["LOCAL_RANK"])),
        requires_grad=False,
    )
    dist.all_reduce(rank_tensor, op=dist.ReduceOp.MAX, group=group)
    return rank_tensor.cpu().item()


def _first_rank(group):
    """Global rank of ``group``'s first rank (``group`` None: the world)."""
    return 0 if group is None else dist.get_global_rank(group, 0)


@instrument_w_nvtx
def assert_lst_len_same_as_other_ranks(lst: List[int], group=None) -> None:
    rank0_len_tensor = torch.tensor(
        len(lst) if dist.get_rank(group=group) == 0 else -1,
        dtype=int,
        device=torch.device(get_accelerator().device_name(os.environ["LOCAL_RANK"])),
        requires_grad=False,
    )
    local_list_length = len(lst)
    dist.broadcast(rank0_len_tensor, src=_first_rank(group), group=group, async_op=False)
    rank0_list_length = rank0_len_tensor.cpu().item()
    disagreeing_rank = _highest_disagreeing_rank(rank0_list_length != local_list_length, group)
    if rank0_list_length != local_list_length:
        raise RuntimeError(f"Detected a disagreement on list length between rank0 and rank{dist.get_rank()}: "
                           f"\n rank0: {rank0_list_length} "
                           f"\n rank{dist.get_rank()}: {local_list_length}")
    if disagreeing_rank >= 0:
        raise RuntimeError(f"Detected a disagreement on list length between rank0 and rank{disagreeing_rank}: "
                           f"\n rank{dist.get_rank()}: {local_list_length}")


def get_lst_from_rank0(lst: List[int], group=None) -> None:
    """
    NOTE: creates both communication and synchronization overhead so should be used
    sparingly
    """
    lst_tensor = torch.tensor(
        lst if dist.get_rank(group=group) == 0 else [-1] * len(lst),
        dtype=int,
        device=torch.device(get_accelerator().device_name(os.environ["LOCAL_RANK"])),
        requires_grad=False,
    )
    dist.broadcast(lst_tensor, src=_first_rank(group), group=group, async_op=False)

    return [t.item() for t in lst_tensor.cpu()]


@instrument_w_nvtx
def assert_ints_same_as_other_ranks(ints: List[int], group=None) -> None:
    """
    NOTE: creates both communication and synchronization overhead so should be
    used sparingly

    takes a list of ints from each rank and ensures that they are the same
    across ranks, throwing an exception if they are not. ``group``: the ranks to compare (default: the world); a
    ZeRO-3 model partitioned over a subgroup must pass its group, or the other ranks would have to take part.
    """
    assert_lst_len_same_as_other_ranks(ints, group)
    rank0_ints = get_lst_from_rank0(ints, group)
    disagreeing_rank = _highest_disagreeing_rank(ints != rank0_ints, group)
    if ints != rank0_ints:
        raise RuntimeError(f"Detected a disagreement on list contents between rank0 and rank{dist.get_rank()}: "
                           f"\n list length: {len(ints)}"
                           f"\n rank0: {rank0_ints} "
                           f"\n rank{dist.get_rank()}: {ints}")
    if disagreeing_rank >= 0:
        raise RuntimeError(f"Detected a disagreement on list contents between rank0 and rank{disagreeing_rank}: "
                           f"\n list length: {len(ints)}"
                           f"\n rank{dist.get_rank()}: {ints}")


def is_builtin_type(obj):
    # https://stackoverflow.com/a/17795199
    return obj.__class__.__module__ == '__builtin__' or obj.__class__.__module__ == "builtins"


def isinstance_namedtuple(obj: object) -> bool:
    """
    Is this an instance of namedtuple/NamedTuple?
    From: https://stackoverflow.com/a/62692640

    Args:
        obj (object): An object.

    Returns:
        bool: True if namedtuple/NamedTuple else False.
    """
    return isinstance(obj, tuple) and hasattr(obj, '_asdict') and hasattr(obj, '_fields')


def is_zero_param(parameter):
    if not torch.is_tensor(parameter):
        return False
    return hasattr(parameter, 'ds_id')


def apply_to_tensors_only(function, value, warning_msg_fn=None):
    """
    Apply `function` to every Tensor in `value`.

    Args:
        function: The function class to apply.
        value (Any): Target object to apply `function` to.

    Returns:
        Any: Output of `function`.
    """
    if isinstance(value, (tuple, list)):
        touched_outputs = []
        for elem in value:
            touched_output = apply_to_tensors_only(function, elem)
            touched_outputs.append(touched_output)

        if isinstance_namedtuple(value):
            # namedtuples require a slightly different syntax.
            return value.__class__(*touched_outputs)

        return value.__class__(touched_outputs)
    elif isinstance(value, dict):
        # apply inplace to avoid recreating dict inherited objects
        for key in value.keys():
            value[key] = apply_to_tensors_only(function, value[key])
        return value

    elif isinstance(value, torch.Tensor):
        # this also applies to torch.Tensor's subclasses like torch.nn.parameter.Parameter
        touched_output = function(value)

        # restore zero param attributes if those get stripped by `backward_function`
        if not is_zero_param(touched_output) and is_zero_param(value):
            touched_output.ds_param_alias = value

        return touched_output
    else:
        if not is_builtin_type(value):
            global warned
            if warning_msg_fn and not warned and dist.get_rank() == 0:
                logger.warning(warning_msg_fn(value))
                warned = True
        return value


def get_mapping_to_flat_buffer(tensors: List[torch.Tensor]) -> List[Tuple[torch.Tensor, int, int]]:
    tensor_infos: List[Tuple[torch.Tensor, int, int]] = []

    offset = 0
    for tensor in tensors:
        tensor_numel = tensor.numel()
        # record some data so we can restore the device tensor later
        tensor_infos.append((tensor, offset, tensor_numel))
        offset += tensor_numel

    return tensor_infos


def defragment(tensors: List[torch.Tensor]) -> torch.Tensor:
    """move provided tensors into a contiguous flat buffer, with some additional
    measures taken to reduce memory fragmentation"""
    assert len(set(t.dtype for t in tensors)) == 1
    assert len(set(t.device for t in tensors)) == 1

    dtype = get_only_unique_item(t.dtype for t in tensors)
    total_numel = sum(p.numel() for p in tensors)
    tensor_infos: List[Tuple[torch.Tensor, int, int]] = get_mapping_to_flat_buffer(tensors)
    orig_device = get_only_unique_item(t.device for t in tensors)

    # Flatten on the device when it can hold the buffer next to the tensors, as ZeRO-1/2 do. The host path below
    # never holds both, but copies every byte to the host and back.
    accelerator = get_accelerator()
    accelerator.empty_cache()
    flat_buffer_bytes = total_numel * tensors[0].element_size()
    flatten_on_accelerator = accelerator.is_available() and accelerator.available_memory() >= flat_buffer_bytes

    if flatten_on_accelerator:
        try:
            device_buffer = torch.empty(total_numel, dtype=dtype, device=orig_device)
        except RuntimeError as error:
            # Some accelerators report the device's total memory less this process's own allocations, so the check
            # above can promise room the device does not have. Nothing has moved yet, so the host path still works.
            if 'out of memory' not in str(error):
                raise
            flatten_on_accelerator = False

    if flatten_on_accelerator:
        for tensor, offset, tensor_numel in tensor_infos:
            device_buffer.narrow(0, offset, tensor_numel).copy_(tensor)
            tensor.data = torch.empty(0, dtype=tensor.dtype, device=tensor.device)
        accelerator.empty_cache()
    else:
        cpu_buffer = torch.empty(total_numel, dtype=dtype, device="cpu")
        for tensor, offset, tensor_numel in tensor_infos:
            # move the tensor from device memory to host memory
            cpu_buffer.narrow(0, offset, tensor_numel).copy_(tensor)
            tensor.data = torch.empty(0, dtype=tensor.dtype, device=tensor.device)

        gc.collect()
        accelerator.empty_cache()

        # copy tensors (now flattened and contiguous) back to GPU
        device_buffer = cpu_buffer.to(orig_device)

    # restore device tensors
    for tensor, offset, tensor_numel in tensor_infos:
        tensor.data = device_buffer.narrow(0, offset, tensor_numel)

    return device_buffer
