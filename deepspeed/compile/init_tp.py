# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import torch
from packaging.version import Version
from torch.fx import GraphModule

import deepspeed.comm as dist
from deepspeed.module_inject.layers import TensorParallel_Layer
from deepspeed.utils.torch import required_torch_version

from .custom_ops.tp_collectives import get_tp_group_name
from .passes.tp_compile import apply_autotp, defer_collectives_to_compiler, DEFERRED_NAMES_ATTR

AUTOTP_MIN_TORCH_VERSION = 2.6
BROKEN_TRANSFORMERS_MOE_VERSIONS = ("5.8.0", "5.10.1")


def _check_autotp_compatibility(model):
    if not required_torch_version(min_version=AUTOTP_MIN_TORCH_VERSION):
        raise RuntimeError(f"The AutoTP compile pass requires PyTorch >= {AUTOTP_MIN_TORCH_VERSION}, found "
                           f"{torch.__version__}.")
    _check_broken_transformers_moe(model)


def _check_broken_transformers_moe(model):
    """Reject models whose experts forward the installed transformers cannot capture in a graph."""

    try:
        import transformers
    except ImportError:
        return
    first_broken, first_fixed = BROKEN_TRANSFORMERS_MOE_VERSIONS
    if not (Version(first_broken) <= Version(transformers.__version__) < Version(first_fixed)):
        return
    experts_modules = [
        name for name, module in model.named_modules()
        if hasattr(module, "_apply_gate") and hasattr(module, "is_concatenated")
        and getattr(getattr(module, "config", None), "_experts_implementation", None) == "batched_mm"
    ]
    if experts_modules:
        raise RuntimeError(
            f"transformers {transformers.__version__} mutates the MoE routing tensor in place inside "
            "batched_mm_experts_forward (huggingface/transformers#45621, fixed by #45634), and this model "
            f"routes through it (e.g. '{experts_modules[0]}'), so the AutoTP compile pass cannot capture a "
            f"full graph. Upgrade to transformers >= {first_fixed}.")


def _group_global_ranks(group):
    if group is None or not dist.is_initialized():
        return None
    try:
        size = dist.get_world_size(group=group)
        return None if size < 0 else tuple(dist.get_global_rank(group, r) for r in range(size))
    except (RuntimeError, ValueError, TypeError, AttributeError):
        return None


def _resolve_tp_group_name(model, tp_group=None) -> str:
    layer_groups = list({
        id(m.mp_group): m.mp_group
        for m in model.modules() if isinstance(m, TensorParallel_Layer) and m.mp_group is not None
    }.values())
    if tp_group is not None:
        group_name = get_tp_group_name(tp_group)
        if not group_name:
            raise RuntimeError(
                "AutoTP compile pass requires a named tensor-parallel ProcessGroup when tp_group is provided.")
        engine_ranks = _group_global_ranks(tp_group)
        mismatched = {
            name
            for g in layer_groups
            if g is not tp_group and (engine_ranks is None or _group_global_ranks(g) != engine_ranks) and (
                name := get_tp_group_name(g)) != group_name
        }
        if mismatched:
            raise RuntimeError(
                f"AutoTP compile pass found tensor-parallel layers with group names {sorted(mismatched)} "
                f"that do not match the engine TP group '{group_name}'.")
        return group_name

    layer_group_names = [get_tp_group_name(g) for g in layer_groups]
    unique_names = set(layer_group_names)
    if not unique_names:
        return ""
    if len(unique_names) > 1:
        ranks = {_group_global_ranks(g) for g in layer_groups}
        if None not in ranks and len(ranks) == 1 and any(unique_names):
            return next(name for name in layer_group_names if name)
        raise RuntimeError(f"AutoTP compile pass found ambiguous tensor-parallel group names across deferred layers: "
                           f"{sorted(unique_names)}.")
    return next(iter(unique_names))


def init_autotp(model, tp_group=None):
    """Hand the tensor-parallel collectives of an AutoTP-partitioned model over to the compiler.

    The model is expected to have been partitioned already by the regular AutoTP path, so this only
    suppresses the module-level collectives and returns a backend that emits them as graph nodes.
    """
    _check_autotp_compatibility(model)
    tp_group_name = _resolve_tp_group_name(model, tp_group=tp_group)
    defer_collectives_to_compiler(model, tp_group_name=tp_group_name)
    deferred_names = getattr(model, DEFERRED_NAMES_ATTR, None)

    def backend_fn(gm: GraphModule, real_inputs):
        apply_autotp(gm, real_inputs, deferred_names=deferred_names, tp_group_name=tp_group_name)
        return torch._inductor.compile(gm, real_inputs)

    return backend_fn
