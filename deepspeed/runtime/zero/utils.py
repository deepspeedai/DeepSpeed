# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import os
import gc
from types import MemberDescriptorType
from typing import List, Tuple

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten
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


@instrument_w_nvtx
def assert_lst_len_same_as_other_ranks(lst: List[int]) -> None:
    rank0_len_tensor = torch.tensor(
        len(lst) if dist.get_rank() == 0 else -1,
        dtype=int,
        device=torch.device(get_accelerator().device_name(os.environ["LOCAL_RANK"])),
        requires_grad=False,
    )
    local_list_length = len(lst)
    dist.broadcast(rank0_len_tensor, src=0, async_op=False)
    rank0_list_length = rank0_len_tensor.cpu().item()
    if rank0_list_length != local_list_length:
        raise RuntimeError(f"Detected a disagreement on list length between rank0 and rank{dist.get_rank()}: "
                           f"\n rank0: {rank0_list_length} "
                           f"\n rank{dist.get_rank()}: {local_list_length}")


def get_lst_from_rank0(lst: List[int]) -> None:
    """
    NOTE: creates both communication and synchronization overhead so should be used
    sparingly
    """
    lst_tensor = torch.tensor(
        lst if dist.get_rank() == 0 else [-1] * len(lst),
        dtype=int,
        device=torch.device(get_accelerator().device_name(os.environ["LOCAL_RANK"])),
        requires_grad=False,
    )
    dist.broadcast(lst_tensor, src=0, async_op=False)

    return [t.item() for t in lst_tensor.cpu()]


@instrument_w_nvtx
def assert_ints_same_as_other_ranks(ints: List[int]) -> None:
    """
    NOTE: creates both communication and synchronization overhead so should be
    used sparingly

    takes a list of ints from each rank and ensures that they are the same
    across ranks, throwing an exception if they are not.
    """
    assert_lst_len_same_as_other_ranks(ints)
    rank0_ints = get_lst_from_rank0(ints)
    if ints != rank0_ints:
        raise RuntimeError(f"Detected a disagreement on list contents between rank0 and rank{dist.get_rank()}: "
                           f"\n list length: {len(ints)}"
                           f"\n rank0: {rank0_ints} "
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


def get_non_dict_tensor_container(value):
    """Return leaves and a rebuilding function for an explicitly supported non-dict object.

    PyTorch pytree registration can describe opaque or immutable containers without
    inspecting their properties. For ordinary mutable slotted objects, inspect initialized slots through pytree
    flattening, including inherited slots, and keep the object itself. Opaque leaves
    require explicit registration instead of partially discovering a container.
    """
    if hasattr(value, '__dict__'):
        return None

    leaves, spec = tree_flatten(value)
    if not spec.is_leaf():
        return leaves, lambda touched: tree_unflatten(touched, spec)

    if not hasattr(type(value), '__slots__') or type(value).__setattr__ is not object.__setattr__:
        return None

    metadata_types = (str, bytes, bool, int, float, complex, type(None), torch.device, torch.dtype, torch.layout,
                      torch.memory_format)
    slots = []
    all_leaves = []
    for cls in type(value).__mro__:
        for descriptor in vars(cls).values():
            if not isinstance(descriptor, MemberDescriptorType):
                continue
            try:
                field = descriptor.__get__(value, type(value))
            except AttributeError:
                # A declared slot may not have been assigned.
                continue
            leaves, spec = tree_flatten(field)
            # A pytree leaf not known to be a tensor or scalar could hide tensors.
            # In that case require explicit registration for the whole object.
            if any(not torch.is_tensor(leaf) and type(leaf) not in metadata_types for leaf in leaves):
                return None
            if any(torch.is_tensor(leaf) for leaf in leaves):
                slots.append((descriptor, spec, len(leaves)))
                all_leaves.extend(leaves)

    if not all_leaves:
        return None

    def rebuild(touched):
        offset = 0
        for descriptor, spec, size in slots:
            descriptor.__set__(value, tree_unflatten(touched[offset:offset + size], spec))
            offset += size
        return value

    return all_leaves, rebuild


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
            container = get_non_dict_tensor_container(value)
            if container is not None:
                leaves, rebuild = container
                touched_tensors = {}
                touched_leaves = []
                for leaf in leaves:
                    if torch.is_tensor(leaf):
                        # Repeated fields referring to one tensor must keep that alias.
                        if id(leaf) not in touched_tensors:
                            touched_tensors[id(leaf)] = apply_to_tensors_only(function, leaf)
                        leaf = touched_tensors[id(leaf)]
                    touched_leaves.append(leaf)
                return rebuild(touched_leaves)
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
