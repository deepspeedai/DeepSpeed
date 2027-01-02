# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import os
import re
import torch
import types
from typing import List, Tuple, Union
from dataclasses import dataclass
from .affine import ParamAffineMap, SCALE_POWER_BY_STATE
from .utils import torch_load_mmap
from .constants import (FP32_WEIGHT_KEY, PARAM, VOCAB_TENSOR, CAT_DIM, PARAM_N_SUB_PARAMS, SUB_PARAM_SHAPE,
                        EP_IS_EXPERT_PARAM, EP_NUM_EXPERTS, DS_AUTOEP_UC_META, DS_AUTOTP_UC_META,
                        AUTOEP_EXPERT_PLACEMENT, AUTOEP_PARAM_EP_RANK, AUTOEP_PARAM_LOCAL_EXPERTS,
                        AUTOEP_PARAM_LOGICAL_SHAPE, AUTOEP_PLACEMENT_EXPERTS, AUTOEP_PLACEMENT_RANK,
                        AUTOEP_PLACEMENT_RANKS, UNIVERSAL_CHECKPOINT_VERSION_KEY, MIN_UNIVERSAL_CHECKPOINT_VERSION,
                        OPTIMIZER_STATE_DICT, ZERO3_SUB_GROUP_PARAMS, PARAM_GROUP_PARAM_NAMES)
from .autoep_affine import autoep_metadata_to_affine_map, extract_autoep_rank_tensor


@dataclass
class SubparamShape:
    patterns: List[str]
    shape: Tuple[Union[Tuple[int], int]]
    partition_dim: int


def _get_param_uc_restore_meta(param):
    """Return the restore-facing view of AutoTP UC metadata for a parameter.

    AutoTP parameter metadata intentionally serves two separate consumers:
    - restore-time fields at the top level, consumed here by UC loading
    - conversion-time fields under `conversion`, consumed by
      `collect_autotp_universal_checkpoint_info()` in `layers.py`
    """
    return getattr(param, DS_AUTOTP_UC_META, None)


def _resolve_autoep_partition(current_param, ckpt_dict, full_hp_param, ep_rank):
    meta = getattr(current_param, DS_AUTOEP_UC_META, None)
    if meta is None:
        return None
    if not isinstance(meta, dict):
        raise RuntimeError(f"AutoEP universal checkpoint target metadata must be a dict, got {type(meta).__name__}.")

    required = {
        AUTOEP_EXPERT_PLACEMENT,
        AUTOEP_PARAM_LOGICAL_SHAPE,
        AUTOEP_PARAM_EP_RANK,
        AUTOEP_PARAM_LOCAL_EXPERTS,
    }
    missing = required - meta.keys()
    if missing:
        raise RuntimeError(f"AutoEP universal checkpoint target metadata is missing fields {sorted(missing)}.")

    etp_size = meta.get('expert_tensor_parallel_size', meta.get('etp_size', 1))
    if etp_size != 1:
        raise NotImplementedError("Universal checkpoint restore for AutoEP expert tensor parallelism is not "
                                  f"supported; got expert_tensor_parallel_size={etp_size}.")

    logical_shape_value = meta[AUTOEP_PARAM_LOGICAL_SHAPE]
    if not isinstance(logical_shape_value, (tuple, list)):
        raise RuntimeError("AutoEP universal checkpoint target logical_shape must be a tuple or list.")
    logical_shape = tuple(logical_shape_value)

    checkpoint_num_experts = ckpt_dict.get(EP_NUM_EXPERTS)
    if checkpoint_num_experts is None:
        raise RuntimeError(f"AutoEP universal checkpoint is missing '{EP_NUM_EXPERTS}' metadata.")
    placement = meta[AUTOEP_EXPERT_PLACEMENT]
    placement_num_experts = placement.get('num_experts') if isinstance(placement, dict) else None
    if logical_shape and logical_shape[0] != checkpoint_num_experts and placement_num_experts == logical_shape[0]:
        ranks = placement.get(AUTOEP_PLACEMENT_RANKS, []) if isinstance(placement, dict) else []
        if ranks and checkpoint_num_experts % len(ranks) == 0:
            checkpoint_local_experts = checkpoint_num_experts // len(ranks)
            target_local_experts = len(meta[AUTOEP_PARAM_LOCAL_EXPERTS])
            raise ValueError("AutoEP expert shape mismatch: "
                             f"target_local_experts={target_local_experts}, "
                             f"checkpoint_local_experts={checkpoint_local_experts}.")
        raise ValueError("AutoEP universal checkpoint expert count disagrees with target logical shape: "
                         f"checkpoint={checkpoint_num_experts}, target={logical_shape}.")
    if tuple(full_hp_param.shape) != logical_shape:
        raise RuntimeError("AutoEP universal checkpoint tensor shape disagrees with target logical shape: "
                           f"checkpoint={tuple(full_hp_param.shape)}, target={logical_shape}.")
    if not logical_shape or logical_shape[0] != checkpoint_num_experts:
        raise RuntimeError("AutoEP universal checkpoint expert count disagrees with target logical shape: "
                           f"checkpoint={checkpoint_num_experts}, target={logical_shape}.")

    try:
        target_map = autoep_metadata_to_affine_map(meta, logical_shape)
        if not isinstance(ep_rank, int) or isinstance(ep_rank, bool):
            raise ValueError(f"ep_rank must be an integer, got {ep_rank!r}.")
        metadata_ep_rank = meta[AUTOEP_PARAM_EP_RANK]
        if metadata_ep_rank != ep_rank:
            raise ValueError(f"target ep_rank {ep_rank} does not match parameter metadata ep_rank {metadata_ep_rank}.")
        entries_by_rank = {
            entry[AUTOEP_PLACEMENT_RANK]: entry
            for entry in meta[AUTOEP_EXPERT_PLACEMENT][AUTOEP_PLACEMENT_RANKS]
        }
        expected_local_experts = entries_by_rank[ep_rank][AUTOEP_PLACEMENT_EXPERTS]
        if meta[AUTOEP_PARAM_LOCAL_EXPERTS] != expected_local_experts:
            raise ValueError("parameter metadata local_experts does not match the selected placement rank: "
                             f"{meta[AUTOEP_PARAM_LOCAL_EXPERTS]} != {expected_local_experts}.")
        return extract_autoep_rank_tensor(full_hp_param, target_map, ep_rank)
    except (AssertionError, KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Invalid AutoEP universal checkpoint target metadata: {exc}") from exc


def _narrow_sub_params(full_view, partition_dim, sub_dim_sizes, shard_widths, tp_rank, tp_world_size, uc_version):
    """Take this rank's piece of every sub-parameter and concatenate them back together.

    ``shard_widths`` gives the per-rank width of each sub-parameter, so a fused attention
    weight is cut on key/value head boundaries. Metadata written before UCP version 0.4 carries
    no widths and can only have been split evenly.
    """
    assert sum(sub_dim_sizes) == full_view.shape[partition_dim], (
        f"Sub-parameter sizes {list(sub_dim_sizes)} sum to {sum(sub_dim_sizes)}, but dimension {partition_dim} "
        f"of the parameter is {full_view.shape[partition_dim]}. The metadata describes a different parameter.")

    if uc_version < 0.4:
        # An even split is the only layout recoverable without recorded widths. Assuming it for
        # an uneven sub-parameter shifts every offset and silently drops the trailing elements,
        # so refuse rather than restore wrong weights.
        uneven = [size for size in sub_dim_sizes if size % tp_world_size != 0]
        assert not uneven, (
            f"Sub-parameter sizes {uneven} are not divisible by tp_world_size {tp_world_size}, and this "
            "metadata records no sub_param_shard_widths, so its uneven layout cannot be reconstructed.")
        shard_widths = [[size // tp_world_size] * tp_world_size for size in sub_dim_sizes]

    assert len(shard_widths) == len(sub_dim_sizes), (
        f"Got {len(shard_widths)} shard width entries for {len(sub_dim_sizes)} sub-parameters.")

    offset = 0
    merged_chunks = []
    for sub_dim_size, widths in zip(sub_dim_sizes, shard_widths):
        assert len(widths) == tp_world_size, (
            f"Sub-parameter of size {sub_dim_size} has {len(widths)} shard widths, expected one per tp rank "
            f"({tp_world_size}).")
        assert sum(widths) == sub_dim_size, (
            f"Sub-parameter shard widths {list(widths)} sum to {sum(widths)}, expected {sub_dim_size}.")
        start = offset + sum(widths[:tp_rank])
        merged_chunks.append(full_view.narrow(partition_dim, start, widths[tp_rank]))
        offset += sub_dim_size

    slice_tensor = torch.cat(merged_chunks, dim=partition_dim)
    return slice_tensor.flatten()


def _resolve_autotp_partition(current_param, ckpt_dict, full_hp_param, tp_rank, tp_world_size, state_key='fp32'):
    meta = _get_param_uc_restore_meta(current_param)
    if not meta:
        return None

    partition_dim = meta.get('partition_dim')
    logical_shape = meta.get('logical_shape')
    sub_param_shape = meta.get('sub_param_shape')
    sub_param_sizes = meta.get('sub_param_sizes')
    sub_param_shard_widths = meta.get('sub_param_shard_widths')
    partition_sizes = meta.get('partition_sizes')
    replicated = meta.get('replicated', False)
    uc_version = meta.get(UNIVERSAL_CHECKPOINT_VERSION_KEY, 0.0)

    # The layer could not describe how it split this parameter, so conversion refuses it. The
    # generic paths below would reassemble it as contiguous rank-ordered slices, which is not
    # how a fused layout was cut, so restoring here would silently corrupt the weight.
    unsupported_reason = meta.get('conversion', {}).get('unsupported_reason')
    if unsupported_reason:
        raise RuntimeError(f"Cannot restore a universal checkpoint into this AutoTP parameter: {unsupported_reason}")

    # The layer described its own layout, so take this rank's shard straight from the map.
    # This is the same piece list conversion used, run in the opposite direction, which is
    # what keeps the two sides from disagreeing about how a parameter was cut.
    affine_map = meta.get('conversion', {}).get('affine_map')
    if affine_map is not None:
        restored = ParamAffineMap.from_dict(affine_map)
        if tp_rank in restored.pieces_by_rank and restored.numel == full_hp_param.numel():
            # Each state needs its own power of a piece's scale, and a scaled optimizer state
            # is refused rather than rescaled -- passing the parameter's power for a moment
            # would apply the wrong factor with nothing to signal it.
            scale_power = SCALE_POWER_BY_STATE.get(state_key, 1)
            return restored.extract(full_hp_param, tp_rank, scale_power).flatten()

    if replicated:
        assert partition_dim is None
        slice_tensor = full_hp_param
        return slice_tensor.flatten()

    if partition_dim is None:
        return None

    if logical_shape is None:
        return None

    full_view = full_hp_param.view(logical_shape)

    # sub_param_sizes holds the resolved physical width of each sub-parameter, whereas
    # sub_param_shape may be a logical view spec such as (3, -1) whose partition_dim entry is
    # the sub-parameter *count*. Reading that count as a width restores only a fraction of the
    # parameter, so only fall back to sub_param_shape for older metadata that lacks the sizes.
    sub_dim_sizes = None
    if sub_param_sizes is not None:
        sub_dim_sizes = sub_param_sizes
    elif sub_param_shape is not None:
        if hasattr(sub_param_shape, "shape") and hasattr(sub_param_shape, "partition_dim"):
            shape_spec = sub_param_shape.shape
            partition_dim = sub_param_shape.partition_dim
        else:
            shape_spec = sub_param_shape
        sub_dim_sizes = shape_spec[partition_dim]

    if sub_dim_sizes is not None:
        if not isinstance(sub_dim_sizes, (tuple, list)):
            sub_dim_sizes = (sub_dim_sizes, )

        return _narrow_sub_params(full_view, partition_dim, sub_dim_sizes, sub_param_shard_widths, tp_rank,
                                  tp_world_size, uc_version)

    if partition_sizes is not None:
        shard_offset = sum(partition_sizes[:tp_rank])
        shard_size = partition_sizes[tp_rank]
        slice_tensor = full_view.narrow(partition_dim, shard_offset, shard_size)
        return slice_tensor.flatten()

    # torch.chunk sizes every block as ceil(size / tp_world_size) and shrinks the last one,
    # while AutoTP hands one extra element to each of the first `size % tp_world_size` ranks.
    # The two disagree once the split is uneven (10/4 -> chunk [3, 3, 3, 1] vs AutoTP
    # [3, 3, 2, 2]), and chunk can even return fewer blocks than there are ranks.
    partition_dim_size = full_view.shape[partition_dim]
    assert partition_dim_size % tp_world_size == 0, (
        f"Dimension {partition_dim} of size {partition_dim_size} is not divisible by tp_world_size "
        f"{tp_world_size}, and this checkpoint records no partition_sizes, so its uneven layout cannot "
        "be reconstructed.")
    slice_tensor = full_view.chunk(tp_world_size, dim=partition_dim)[tp_rank]
    return slice_tensor.flatten()


def _shape_flat_universal_state(param, tensor, ckpt_file):
    """Give a state that ds_to_universal wrote as a bare flat tensor (a ZeRO-3 source) the parameter's shape.

    Such a file records no tensor-parallel layout, so it can only fill a parameter that holds the whole tensor.
    """
    if tensor.numel() != param.numel():
        raise ValueError(f"{ckpt_file} holds a flat tensor of {tensor.numel()} elements with no tensor-parallel "
                         f"layout, but the parameter loading it has shape {tuple(param.shape)}. A universal "
                         "checkpoint converted from ZeRO-3 can be loaded into ZeRO-1/2 only without tensor "
                         "parallelism.")
    return tensor.view(param.shape)


def check_universal_checkpoint_version(universal_dir):
    """Reject universal checkpoints converted before MIN_UNIVERSAL_CHECKPOINT_VERSION.

    The version is recorded in zero/optimizer_state.pt by ds_to_universal after validating its input,
    so it identifies the conversion rather than inheriting the source model metadata version.
    """
    optim_state_path = os.path.join(universal_dir, 'zero', 'optimizer_state.pt')
    if not os.path.isfile(optim_state_path):
        raise ValueError(
            f"Universal checkpoint {universal_dir} is missing {optim_state_path} and cannot be verified as "
            f"universal checkpoint version >= {MIN_UNIVERSAL_CHECKPOINT_VERSION}. "
            "Reconvert the source checkpoint with the fixed version of DeepSpeed.")
    optim_sd = torch_load_mmap(optim_state_path, map_location=torch.device('cpu'), weights_only=False)
    uc_version = optim_sd.get(UNIVERSAL_CHECKPOINT_VERSION_KEY) if isinstance(optim_sd, dict) else None
    valid_version = not isinstance(uc_version, bool) and isinstance(uc_version, (int, float))
    if not valid_version or not (uc_version >= MIN_UNIVERSAL_CHECKPOINT_VERSION):
        raise ValueError(
            f"Universal checkpoint {universal_dir} has version {uc_version!r}, which is older than the minimum "
            f"supported version {MIN_UNIVERSAL_CHECKPOINT_VERSION}. Older universal checkpoints may contain "
            "mislabelled round_robin_gradients fragments. Reconvert the source checkpoint with the fixed version "
            "of DeepSpeed (for older ZeRO-1/2 round_robin_gradients checkpoints, load and resave with the fixed "
            "version and the same layout first).")


def load_universal_optimizer_step(optim_sd, checkpoint_dir, param_names):
    """The optimizer step each parameter was saved at, whichever ZeRO stage it came from.

    The optimizer advances one counter per parameter group, and a multi-task model can train its groups for
    different numbers of steps, so restoring one shared step to every group would move some to the wrong
    counter. Each caller therefore takes the step for the group it owns, looked up from this mapping.

    A ZeRO-1/2 source writes a step.pt next to each parameter's states, so the steps are keyed by parameter
    name. A ZeRO-3 source keeps the step in the global optimizer state, indexed by its fp32 sub-group; the
    converter also records which parameter names each of those sub-groups holds (ZERO3_SUB_GROUP_PARAMS), so
    the steps are re-keyed by parameter name and a caller matches its group's parameters instead of assuming
    the source's sub-group ids line up with its own parameter-group order. A ZeRO-3 universal checkpoint
    converted without that record keeps the sub-group keys, which no parameter name can match; callers then
    fall back to the source's first recorded step, the pre-mapping behavior.

    Returns a mapping; an entry is absent (or None) for a group the source never stepped.
    """
    if OPTIMIZER_STATE_DICT in optim_sd:
        state = optim_sd[OPTIMIZER_STATE_DICT]['state']
        steps = {}
        for sub_group_id, entry in state.items():
            step = entry.get('step')
            if step is not None:
                steps[sub_group_id] = step
        sub_group_params = optim_sd.get(ZERO3_SUB_GROUP_PARAMS)
        if sub_group_params:
            # Key by parameter name so a caller can look up its own group's step; sub-group ids mean
            # nothing to a target whose parameter groups are ordered differently.
            steps = {
                name: steps.get(sub_group_id)
                for sub_group_id, names in sub_group_params.items()
                for name in names
            }
        if param_names:
            stale_step_files = [
                name for name in param_names if os.path.isfile(os.path.join(checkpoint_dir, name, 'step.pt'))
            ]
            if stale_step_files:
                raise ValueError(f"Universal checkpoint {checkpoint_dir} contains both ZeRO-3 optimizer steps in "
                                 f"optimizer_state.pt and per-parameter step.pt files from a ZeRO-1/2 conversion "
                                 f"(e.g. {stale_step_files[0]}); reconvert into a clean directory.")
        return steps
    steps = {}
    for name in param_names:
        path = os.path.join(checkpoint_dir, name, 'step.pt')
        if os.path.isfile(path):
            steps[name] = torch.load(path, weights_only=False)
    return steps


def resolve_universal_optimizer_step(source_steps, param_names):
    """Look up the saved optimizer step for a target group or sub-group.

    When ``source_steps`` is keyed by parameter name (ZeRO-1/2 ``step.pt`` or ZeRO-3 with
    ``ZERO3_SUB_GROUP_PARAMS``), verify that every parameter sharing this step counter agrees on the
    saved step so parameters from differently stepped source groups are never silently collapsed onto
    one counter. For legacy ZeRO-3 universal checkpoints without ``ZERO3_SUB_GROUP_PARAMS``,
    ``source_steps`` is keyed by source sub-group id (ints): if all recorded steps agree, fall back to
    that shared step even when target sub-group counts change; if they diverge, reject the load because
    parameter membership cannot be matched.
    """
    if not source_steps:
        return None
    if any(isinstance(key, str) for key in source_steps):
        matched = [(name, source_steps[name]) for name in param_names if source_steps.get(name) is not None]
        if not matched:
            return None
        unique_steps = {int(step) for _, step in matched}
        if len(unique_steps) > 1:
            details = ", ".join(f"{name}={int(step)}" for name, step in matched)
            raise ValueError("Cannot restore universal checkpoint: parameters sharing one optimizer step counter have "
                             f"different saved steps ({details}). Keep them in separate optimizer parameter groups or "
                             "sub-groups so each retains its own step counter.")
        return matched[0][1]
    unique_steps = {int(step) for step in source_steps.values()}
    if len(unique_steps) > 1:
        raise ValueError("Cannot restore legacy ZeRO-3 universal checkpoint without zero3_sub_group_params when saved "
                         f"sub-groups have different optimizer steps ({sorted(unique_steps)}).")
    return next(iter(source_steps.values()))


def universal_groups_without_moments(checkpoint_dir, group_param_names, source_steps):
    """The indices of the groups in ``group_param_names`` whose parameters have no saved Adam moments.

    ZeRO creates Adam state on the first step, so ds_to_universal writes only fp32.pt for a checkpoint saved
    before it. A group with moments for some parameters but not others, a parameter with only one of the two
    moments, or a group with no moments even though the checkpoint records prior optimizer steps for it,
    cannot be restored. Every rank checks every group, so all ranks reject a damaged checkpoint together.
    """
    from deepspeed.runtime.zero.utils import ZeRORuntimeException
    missing = set()
    for group_id, param_names in enumerate(group_param_names):
        saved = []
        for param_name in param_names:
            param_dir = os.path.join(checkpoint_dir, param_name)
            has_exp_avg = os.path.isfile(os.path.join(param_dir, "exp_avg.pt"))
            has_exp_avg_sq = os.path.isfile(os.path.join(param_dir, "exp_avg_sq.pt"))
            if has_exp_avg != has_exp_avg_sq:
                raise ZeRORuntimeException(
                    f"{param_dir} has only one of the Adam moments exp_avg.pt and exp_avg_sq.pt")
            saved.append(has_exp_avg)
        if saved and not any(saved):
            # A ZeRO-1/2 source keeps its steps in per-parameter step.pt files, read only for these groups.
            steps = source_steps
            if steps is None:
                steps = load_universal_optimizer_step({}, checkpoint_dir, param_names)
            saved_step = resolve_universal_optimizer_step(steps, param_names)
            if saved_step is not None and int(saved_step) > 0:
                raise ZeRORuntimeException(
                    f"The universal checkpoint in {checkpoint_dir} records optimizer step {int(saved_step)} for "
                    f"{param_names}, but their Adam moments exp_avg.pt and exp_avg_sq.pt are missing.")
            missing.add(group_id)
        elif not all(saved):
            raise ZeRORuntimeException(f"The universal checkpoint in {checkpoint_dir} has Adam moments for only "
                                       f"some parameters of the optimizer group holding {param_names}.")
    return missing


def _same_group_settings(group, other):
    keys = set(group) - {'params'}
    if keys != set(other) - {'params'}:
        return False
    for key in keys:
        value, other_value = group[key], other[key]
        if torch.is_tensor(value) or torch.is_tensor(other_value):
            if not (torch.is_tensor(value) and torch.is_tensor(other_value) and torch.equal(value, other_value)):
                return False
        elif value != other_value:
            return False
    return True


def match_universal_param_groups(target_group_param_names,
                                 saved_param_groups,
                                 optim_sd,
                                 checkpoint_dir,
                                 *,
                                 pipeline=False):
    """Pair each target optimizer parameter group with its saved settings from ``optim_sd``.

    Returns the matched saved groups and, for each target group, the index of the saved group it took its
    settings from.

    When the checkpoint records which parameter names each saved group holds (``PARAM_GROUP_PARAM_NAMES`` from a
    ZeRO-1/2 source, ``ZERO3_SUB_GROUP_PARAMS`` from a ZeRO-3 source), groups are matched by parameter membership
    rather than position so reordered groups keep their own hyperparameters (lr, weight_decay, ...) alongside their
    step counters. A ZeRO-1/2 pipeline source saves the groups of every stage, so a target group may take its
    parameters from several saved groups, which must then agree on their settings. Checkpoints without such a
    record fall back to positional pairing. A pipeline stage may have empty slots the source omitted.
    For these slots return no settings and a None index, keeping the target optimizer and scheduler defaults.
    """
    saved_group_names = optim_sd.get(PARAM_GROUP_PARAM_NAMES)
    sub_group_params = optim_sd.get(ZERO3_SUB_GROUP_PARAMS)
    if saved_group_names is None and sub_group_params:
        saved_group_names = []
        for saved_group in saved_param_groups:
            names = []
            for sg_id in saved_group.get('params', ()):
                names.extend(sub_group_params.get(sg_id, ()))
            saved_group_names.append(names)
    if saved_group_names is None:
        if len(saved_param_groups) != len(target_group_param_names):
            if pipeline and len(saved_param_groups) == sum(bool(names) for names in target_group_param_names):
                active = iter(range(len(saved_param_groups)))
                order = [next(active) if names else None for names in target_group_param_names]
                return [saved_param_groups[i] if i is not None else {} for i in order], order
            raise ValueError(f"The universal checkpoint in {checkpoint_dir} has {len(saved_param_groups)} optimizer "
                             f"parameter groups, but this optimizer has {len(target_group_param_names)}.")
        return list(saved_param_groups), list(range(len(saved_param_groups)))

    saved_group_names = [set(names) for names in saved_group_names]
    matched = [None] * len(target_group_param_names)
    matched_indices = [None] * len(target_group_param_names)
    used_saved = set()
    for target_idx, target_names in enumerate(target_group_param_names):
        if not target_names:
            continue
        candidates = [
            saved_idx for saved_idx, saved_names in enumerate(saved_group_names) if target_names & saved_names
        ]
        covered = set().union(*(saved_group_names[saved_idx] for saved_idx in candidates))
        if not target_names <= covered:
            raise ValueError(f"Target optimizer parameter group {target_idx} in {checkpoint_dir} holds parameters "
                             f"{sorted(target_names - covered)} that no saved optimizer parameter group holds.")
        if any(saved_idx in used_saved for saved_idx in candidates):
            raise ValueError(f"Several target optimizer parameter groups in {checkpoint_dir} match one saved "
                             "parameter group.")
        first_group = saved_param_groups[candidates[0]]
        if not all(_same_group_settings(first_group, saved_param_groups[saved_idx]) for saved_idx in candidates[1:]):
            raise ValueError(f"Target optimizer parameter group {target_idx} in {checkpoint_dir} holds parameters "
                             "of saved optimizer parameter groups with different settings.")
        matched[target_idx] = saved_param_groups[candidates[0]]
        matched_indices[target_idx] = candidates[0]
        used_saved.update(candidates)

    if pipeline:
        # Older writers omitted empty groups. Unused saved groups can belong to
        # other stages, so keep the local defaults for slots without parameters.
        return [group if group is not None else {} for group in matched], matched_indices

    remaining = iter(saved_idx for saved_idx in range(len(saved_param_groups)) if saved_idx not in used_saved)
    for target_idx, group in enumerate(matched):
        if group is None:
            saved_idx = next(remaining, None)
            if saved_idx is None:
                raise ValueError(f"No saved optimizer parameter group in {checkpoint_dir} remains for empty "
                                 f"target optimizer parameter group {target_idx}.")
            matched_indices[target_idx] = saved_idx
            matched[target_idx] = saved_param_groups[saved_idx]

    return matched, matched_indices


# The entries of PyTorch's learning-rate schedulers that hold one value per optimizer parameter group. Other
# lists in a scheduler's state, such as OneCycleLR's phases, are not per group.
SCHEDULER_PER_GROUP_KEYS = ("base_lrs", "_last_lr", "lr_lambdas", "max_lrs", "min_lrs", "base_momentums",
                            "max_momentums")


def _same_scheduler_value(value, other):
    if torch.is_tensor(value) or torch.is_tensor(other):
        return (torch.is_tensor(value) and torch.is_tensor(other) and value.dtype == other.dtype
                and torch.equal(value, other))
    if isinstance(value, (list, tuple)):
        return (type(value) is type(other) and len(value) == len(other)
                and all(_same_scheduler_value(v, o) for v, o in zip(value, other)))
    if isinstance(value, dict):
        return (isinstance(other, dict) and value.keys() == other.keys()
                and all(_same_scheduler_value(value[k], other[k]) for k in value))
    return value == other


def merge_scheduler_states(stage_states):
    """One learning-rate scheduler state for the parameter groups of every pipeline stage, in stage order.

    Each stage's scheduler holds per-group entries for its own optimizer's groups only; the saved optimizer
    groups list every stage's in this same order. Non-per-group entries must agree across stages.
    """
    if not stage_states or any(not isinstance(state, dict) for state in stage_states):
        raise ValueError("Each pipeline stage's lr_scheduler state must be a dictionary; "
                         "load the checkpoint with load_lr_scheduler_states=False.")
    expected_keys = set(stage_states[0].keys())
    if any(set(state.keys()) != expected_keys for state in stage_states[1:]):
        raise ValueError("Pipeline stages saved incompatible lr_scheduler states; "
                         "load the checkpoint with load_lr_scheduler_states=False.")
    merged = dict(stage_states[0])
    merged_keys = set()
    # SequentialLR and ChainedScheduler keep each combined scheduler under _schedulers with its own per-group entries.
    if "_schedulers" in expected_keys:
        if any(not isinstance(state["_schedulers"], (list, tuple)) for state in stage_states):
            raise ValueError("Pipeline stages saved incompatible combined lr_scheduler states; "
                             "load the checkpoint with load_lr_scheduler_states=False.")
        if len({len(state["_schedulers"]) for state in stage_states}) != 1:
            raise ValueError("Pipeline stages saved different numbers of combined lr_schedulers; "
                             "load the checkpoint with load_lr_scheduler_states=False.")
        merged["_schedulers"] = type(merged["_schedulers"])(
            merge_scheduler_states([state["_schedulers"][idx] for state in stage_states])
            for idx in range(len(merged["_schedulers"])))
        merged_keys.add("_schedulers")
    for key in SCHEDULER_PER_GROUP_KEYS:
        if not any(isinstance(state.get(key), (list, tuple)) for state in stage_states):
            continue
        if any(not isinstance(state.get(key), (list, tuple)) for state in stage_states):
            raise ValueError(f"Pipeline stages disagree on per-group lr_scheduler entry {key!r}; "
                             "load the checkpoint with load_lr_scheduler_states=False.")
        merged[key] = type(merged[key])(value for state in stage_states for value in state[key])
        merged_keys.add(key)
    for key in sorted(expected_keys - merged_keys):
        if not all(_same_scheduler_value(merged[key], state[key]) for state in stage_states[1:]):
            raise ValueError(f"Pipeline stages disagree on lr_scheduler entry {key!r}; "
                             "load the checkpoint with load_lr_scheduler_states=False.")
    return merged


def _check_scheduler_group_entry(key, value, saved_group_count):
    if len(value) != saved_group_count:
        raise ValueError(f"The learning-rate scheduler state holds {len(value)} values of {key} for "
                         f"{saved_group_count} saved optimizer parameter groups, so they cannot be matched to "
                         "this optimizer's groups; load the checkpoint with load_lr_scheduler_states=False.")


def _validate_scheduler_group_counts(state, saved_group_count):
    """Ensure every known per-group entry in ``state`` and its combined schedulers matches ``saved_group_count``."""
    if not isinstance(state, dict):
        return
    if isinstance(state.get("_schedulers"), (list, tuple)):
        for child in state["_schedulers"]:
            _validate_scheduler_group_counts(child, saved_group_count)
    for key in SCHEDULER_PER_GROUP_KEYS:
        value = state.get(key)
        if isinstance(value, (list, tuple)):
            _check_scheduler_group_entry(key, value, saved_group_count)


def reorder_universal_scheduler_state(state, group_order, saved_group_count, *, defaults=None):
    """The source's learning-rate scheduler ``state`` with its per-group entries in this optimizer's groups.

    A universal load matches optimizer parameter groups by parameter name, so this optimizer may list them in
    another order than the source did, or take several saved groups into one; ``group_order[i]`` is the saved
    group of target group ``i``, out of ``saved_group_count``. A None index keeps the corresponding
    entry from the target scheduler's ``defaults`` for an empty pipeline group.
    """
    if not isinstance(state, dict):
        return state
    reordered = dict(state)
    if None in group_order and not isinstance(defaults, dict):
        raise ValueError("Missing scheduler defaults for empty optimizer groups")
    # SequentialLR and ChainedScheduler keep each scheduler they combine, with its own per-group entries.
    if isinstance(state.get("_schedulers"), (list, tuple)):
        children = defaults.get("_schedulers", ()) if defaults is not None else [None] * len(state["_schedulers"])
        if len(state["_schedulers"]) != len(children):
            raise ValueError("Pipeline checkpoint scheduler count mismatch")
        reordered["_schedulers"] = type(state["_schedulers"])(
            reorder_universal_scheduler_state(child, group_order, saved_group_count, defaults=current)
            for child, current in zip(state["_schedulers"], children))
    for key in SCHEDULER_PER_GROUP_KEYS:
        value = state.get(key)
        if not isinstance(value, (list, tuple)):
            continue
        _check_scheduler_group_entry(key, value, saved_group_count)
        if defaults is not None:
            _check_scheduler_group_entry(key, defaults.get(key, ()), len(group_order))
        reordered[key] = type(value)(defaults[key][i] if src is None else value[src]
                                     for i, src in enumerate(group_order))
    return reordered


def _known_scheduler(scheduler):
    """Whether ``scheduler`` and any it combines are PyTorch's or DeepSpeed's, whose per-group state is known."""
    if type(scheduler) is torch.optim.swa_utils.SWALR:
        return True
    module = type(scheduler).__module__
    if not (module.startswith("torch.optim.lr_scheduler") or module == "deepspeed.runtime.lr_schedules"):
        return False
    return all(_known_scheduler(child) for child in getattr(scheduler, "_schedulers", ()))


def restore_universal_scheduler_order(scheduler, group_order, saved_group_count, *, saved_state=None):
    """Restore per-group scheduler entries in the order of the matched optimizer groups.

    group_order[i] is the saved group of target group i, out of saved_group_count.
    Pass the original checkpoint state to map entries before the scheduler consumes them.
    Without it, align the state of an already loaded scheduler.
    """
    if list(group_order) == list(range(saved_group_count)):
        if _known_scheduler(scheduler):
            state = scheduler.state_dict() if saved_state is None else saved_state
            _validate_scheduler_group_counts(state, saved_group_count)
        if saved_state is not None:
            scheduler.load_state_dict(saved_state)
        return
    if not _known_scheduler(scheduler):
        raise ValueError(f"The optimizer parameter groups were matched to the checkpoint's in another order, which "
                         f"the state of {type(scheduler).__name__} cannot follow; load the checkpoint with "
                         "load_lr_scheduler_states=False, or keep the source's group order.")
    state = scheduler.state_dict() if saved_state is None else saved_state
    defaults = scheduler.state_dict() if None in group_order else None
    scheduler.load_state_dict(
        reorder_universal_scheduler_state(state, group_order, saved_group_count, defaults=defaults))


def load_hp_checkpoint_state(self, folder, tp_rank, tp_world_size, ep_rank=0, ep_size=1, load_optimizer_states=True):
    hp_mapping = self._hp_mapping
    if load_optimizer_states:
        hp_mapping.optim_fragment = {}

    # Stem to the filename listdir returned. Only an exact "{stem}.pt" file counts.
    hp_keys = {}
    for file in os.listdir(folder):
        # We expect files named something like "exp_avg.pt", "exp_avg_sq.pt", "fp32.pt"
        match = re.fullmatch(r'(.+)\.pt', file)
        if not match or not os.path.isfile(os.path.join(folder, file)):
            continue
        key = match.group(1)
        assert key not in hp_keys, (f"Duplicate universal checkpoint state {key!r} in {folder}: "
                                    f"{hp_keys[key]} and {file}")
        hp_keys[key] = file
    if FP32_WEIGHT_KEY not in hp_keys:
        from deepspeed.runtime.zero.utils import ZeRORuntimeException
        raise ZeRORuntimeException(
            f"Saved fp32 weights are required but {FP32_WEIGHT_KEY}.pt is missing from {folder}")
    if not load_optimizer_states:
        hp_keys = {FP32_WEIGHT_KEY: hp_keys[FP32_WEIGHT_KEY]}

    step = None
    for key, file in hp_keys.items():
        ckpt_file = os.path.join(folder, file)
        ckpt_dict = torch_load_mmap(ckpt_file, weights_only=False)

        if key == "step":
            step = ckpt_dict
            continue

        if torch.is_tensor(ckpt_dict):
            ckpt_dict = {PARAM: _shape_flat_universal_state(self, ckpt_dict, ckpt_file)}
        full_hp_param = ckpt_dict[PARAM]

        # EP-aware slicing for expert parameters saved in universal format.
        # Must happen BEFORE shape-match check so that after slicing,
        # full_hp_param.shape == self.shape triggers tp_rank=0, tp_world_size=1.
        is_expert_param = ckpt_dict.get(EP_IS_EXPERT_PARAM, False)
        autoep_hp_param = (_resolve_autoep_partition(self, ckpt_dict, full_hp_param, ep_rank)
                           if is_expert_param else None)
        if autoep_hp_param is not None:
            full_hp_param = autoep_hp_param
        elif is_expert_param and ep_size > 1:
            ep_num_experts = ckpt_dict.get(EP_NUM_EXPERTS)
            assert ep_num_experts is not None, \
                f"Expert param in {ckpt_file} missing '{EP_NUM_EXPERTS}' metadata"
            assert full_hp_param.shape[0] == ep_num_experts, \
                f"Expert param dim 0 ({full_hp_param.shape[0]}) != {EP_NUM_EXPERTS} ({ep_num_experts})"
            assert ep_num_experts % ep_size == 0, \
                f"num_experts ({ep_num_experts}) not divisible by ep_size ({ep_size})"
            num_local = ep_num_experts // ep_size
            ep_start = ep_rank * num_local
            ep_end = ep_start + num_local
            full_hp_param = full_hp_param[ep_start:ep_end]

        # need to deal with slices that were averaged.
        # the opposite of averaging here becomes an exact copy of the first slice
        # I thought of 2 ways:
        # implementation a. find a way for a client to pass a dict with patterns
        # if any(re.search(pattern, folder) for pattern in WEIGHTS_TO_AVERAGE_PATTERNS):
        #     tp_rank = 0
        #     tp_world_size = 1
        # the other approach is to assume that the saved data is correct and if full_hp_param.shape ==
        # self.shape that means we automatically copy?
        # implementation b.
        # this version requires no additional data passed from the client
        # if the shapes already match it must be slices that were averaged - so we just hack around those
        # AutoTP restore metadata already pins down this rank's slice of the universal tensor,
        # including layouts where one rank owns the whole thing (e.g. a single KV head under MQA).
        # Collapsing the TP topology here would contradict the recorded per-rank widths.
        has_autotp_meta = _get_param_uc_restore_meta(self) is not None
        if full_hp_param.shape == self.shape and not has_autotp_meta:
            tp_rank = 0
            tp_world_size = 1

        # special case for word_embeddings weights which get padded differently depending on TP degree.
        # the converter to universal currently strips the original padding completely so the saved
        # weight is padding-free and we just need to add new padding depending on the target TP
        # degree
        # AutoTP restore metadata already describes the exact (possibly uneven) partition layout,
        # so the legacy tp-degree-derived vocab padding must not be applied on top of it.
        is_vocab_tensor = ckpt_dict.get(VOCAB_TENSOR, False) and not is_expert_param and not has_autotp_meta
        if is_vocab_tensor:
            # In the absence of data passed from the user wrt new padded vocab specific to tp degree
            # we can again derive that data by reverse engineering the target shapes like so:
            padded_target_vocab_size = self.shape[0] * tp_world_size
            assert padded_target_vocab_size >= full_hp_param.shape[0], \
                f'Vocab tensor padded size {padded_target_vocab_size} < loaded universal size {full_hp_param.shape[0]}'
            if padded_target_vocab_size > full_hp_param.shape[0]:
                padding_size = padded_target_vocab_size - full_hp_param.shape[0]
                full_hp_param = torch.nn.functional.pad(full_hp_param, (0, 0, 0, padding_size), "constant", 0)

        autotp_tp_hp_slice = _resolve_autotp_partition(self,
                                                       ckpt_dict,
                                                       full_hp_param,
                                                       tp_rank,
                                                       tp_world_size,
                                                       state_key=key)
        if autotp_tp_hp_slice is not None:
            tp_hp_slice = autotp_tp_hp_slice
        else:
            full_param_numel = full_hp_param.numel()
            tp_slice_numel = self.numel()
            assert full_param_numel == tp_world_size * tp_slice_numel, \
                f'Loading {ckpt_file} full param numel {full_param_numel} != tensor slice numel {tp_slice_numel} * tp_world_size {tp_world_size}'

            sub_param_shape = ckpt_dict.get(SUB_PARAM_SHAPE, None)
            # since when we do many to 1 on tp we cat sometimes on dim=0 and other times on dim=1 we have to do exactly the same in reverse
            # special case is when a single parameter is effectively a container for multiple sub parameters
            # (more details at PARAM_N_SUB_PARAMS definition)
            chunk_dim = ckpt_dict.get(CAT_DIM, 0)
            n_sub_params = ckpt_dict.get(PARAM_N_SUB_PARAMS, 1)
            if sub_param_shape:
                partition_dim = sub_param_shape.partition_dim
                sub_dim_sizes = sub_param_shape.shape[partition_dim]
                if not isinstance(sub_dim_sizes, tuple):
                    sub_dim_sizes = (sub_dim_sizes, )

                partition_shape = [sum(d) if isinstance(d, tuple) else d for d in sub_param_shape.shape]
                full_hp_param = full_hp_param.view(partition_shape)

                offset = 0
                merged_chunks = []
                for sub_dim_size in sub_dim_sizes:
                    sub_params_tp_slice = full_hp_param.narrow(partition_dim,
                                                               offset, sub_dim_size).chunk(tp_world_size,
                                                                                           dim=partition_dim)[tp_rank]
                    merged_chunks.append(sub_params_tp_slice)
                    offset += sub_dim_size
                tp_hp_slice = torch.cat(merged_chunks, dim=partition_dim)

            elif n_sub_params > 1:
                sub_params = full_hp_param.chunk(n_sub_params, dim=chunk_dim)
                sub_params_tp_slice = [p.chunk(tp_world_size, dim=chunk_dim)[tp_rank] for p in sub_params]
                tp_hp_slice = torch.cat(sub_params_tp_slice, dim=chunk_dim)
            elif tp_world_size == 1:
                # chunk rejects a 0-D tensor, such as a scalar parameter.
                tp_hp_slice = full_hp_param
            else:
                # this performs the opposite of cat when merging TP slices
                tp_hp_slice = full_hp_param.chunk(tp_world_size, chunk_dim)[tp_rank]

            tp_hp_slice = tp_hp_slice.flatten()

        lp_frag_address = hp_mapping.lp_fragment_address
        tp_hp_fragment = tp_hp_slice.narrow(0, lp_frag_address.start, lp_frag_address.numel)

        if key == FP32_WEIGHT_KEY:
            dst_tensor = hp_mapping.get_hp_fragment()
            assert dst_tensor.numel() == lp_frag_address.numel, \
                f'Load checkpoint {key} dst numel {dst_tensor.numel()} != src numel {lp_frag_address.numel}'
            dst_tensor.data.copy_(tp_hp_fragment.data)
        else:
            assert tp_hp_fragment.numel() == lp_frag_address.numel, \
                f'Load checkpoint {key} dst numel {tp_hp_fragment.numel()} != src numel {lp_frag_address.numel}'

            hp_mapping.optim_fragment[key] = tp_hp_fragment.clone().detach()

    return step


def enable_universal_checkpoint(param_list):
    for param in param_list:
        param.load_hp_checkpoint_state = types.MethodType(load_hp_checkpoint_state, param)
