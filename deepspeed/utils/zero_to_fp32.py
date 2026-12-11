#!/usr/bin/env python

# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

# This script extracts fp32 consolidated weights from a zero 1, 2 and 3 DeepSpeed checkpoints. It gets
# copied into the top level checkpoint dir, so the user can easily do the conversion at any point in
# the future. Once extracted, the weights don't require DeepSpeed and can be used in any
# application.
#
# example:
#   python zero_to_fp32.py . output_dir/
#   or
#   python zero_to_fp32.py . output_dir/ --safe_serialization

import argparse
import torch
import glob
import math
import os
import re
import gc
import json
import base64
import numpy as np
from tqdm import tqdm
from collections import OrderedDict
from dataclasses import dataclass

# while this script doesn't use deepspeed to recover data, since the checkpoints are pickled with
# DeepSpeed data structures it has to be available in the current python environment.
from deepspeed.utils import logger
from deepspeed.checkpoint.constants import (DS_VERSION, OPTIMIZER_STATE_DICT, SINGLE_PARTITION_OF_FP32_GROUPS,
                                            FP32_FLAT_GROUPS, ZERO_STAGE, PARTITION_COUNT, PARAM_SHAPES, BUFFER_NAMES,
                                            FROZEN_PARAM_SHAPES, FROZEN_PARAM_FRAGMENTS, AUTOEP_LAYERS_KEY,
                                            AUTOEP_LAYERS_KEY_LEGACY, AUTOEP_ZERO3_EXPERT_STATE_FORMAT_KEY,
                                            AUTOEP_ZERO3_PARTITIONED_EXPERT_STATE_FORMAT, PARAM_ALIGNMENT_PADDINGS,
                                            CHECKPOINT_PARALLEL_DIMS, PARAM_SLICE_MAPPINGS)


@dataclass
class zero_model_state:
    buffers: dict()
    param_shapes: dict()
    shared_params: list
    ds_version: int
    frozen_param_shapes: dict()
    frozen_param_fragments: dict()
    buffer_names: list = None
    ds_config: dict = None
    tp_degree: int = 1
    pp_degree: int = 1
    dp_world_size: int = None


debug = 0

# load to cpu
device = torch.device('cpu')

OUTPUT_DTYPE_NAMES = {
    'float32': torch.float32,
    'fp32': torch.float32,
    'float16': torch.float16,
    'fp16': torch.float16,
    'bfloat16': torch.bfloat16,
    'bf16': torch.bfloat16,
}


def _resolve_output_dtype(dtype):
    requested_dtype = dtype
    if isinstance(dtype, str):
        dtype_name = dtype[6:] if dtype.startswith('torch.') else dtype
        dtype = OUTPUT_DTYPE_NAMES.get(dtype_name.lower())
    if dtype not in set(OUTPUT_DTYPE_NAMES.values()):
        supported = ', '.join(sorted(OUTPUT_DTYPE_NAMES))
        raise ValueError(f"Unsupported output dtype {requested_dtype!r}. Choose one of: {supported}")
    return dtype


def atoi(text):
    return int(text) if text.isdigit() else text


def natural_keys(text):
    '''
    alist.sort(key=natural_keys) sorts in human order
    http://nedbatchelder.com/blog/200712/human_sorting.html
    (See Toothy's implementation in the comments)
    '''
    return [atoi(c) for c in re.split(r'(\d+)', text)]


def get_model_state_file(checkpoint_dir, zero_stage):
    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(f"Directory '{checkpoint_dir}' doesn't exist")

    # there should be only one file
    if zero_stage <= 2:
        file = os.path.join(checkpoint_dir, "mp_rank_00_model_states.pt")
    elif zero_stage == 3:
        file = os.path.join(checkpoint_dir, "zero_pp_rank_0_mp_rank_00_model_states.pt")

    if not os.path.exists(file):
        raise FileNotFoundError(f"can't find model states file at '{file}'")

    return file


def get_checkpoint_files(checkpoint_dir, glob_pattern):
    # XXX: need to test that this simple glob rule works for multi-node setup too
    ckpt_files = sorted(glob.glob(os.path.join(checkpoint_dir, glob_pattern)), key=natural_keys)

    if len(ckpt_files) == 0:
        raise FileNotFoundError(f"can't find {glob_pattern} files in directory '{checkpoint_dir}'")

    return ckpt_files


def get_optim_files(checkpoint_dir):
    return get_checkpoint_files(checkpoint_dir, "*_optim_states.pt")


# Native DeepSpeed MoE layers save each expert next to the model states, as
# layer_<L>_expert_<E>_mp_rank_<M>_model_states.pt (expert_<E>_... in old checkpoints).
EXPERT_FILE_PATTERN = re.compile(r"(?:layer_\d+_)?expert_\d+_mp_rank_\d+_model_states\.pt")

# Expert parameter names look like <layer>.deepspeed_moe.experts.deepspeed_experts.<id>.<param>, with no
# <layer>. when the model itself is the MoE module. In the optimizer partitions <id> is the expert's index
# on its expert parallel rank; the expert files use the global index, ep_rank * num_local_experts + local index.
EXPERT_NAME_PATTERN = re.compile(r"^((?:.*\.)?deepspeed_moe\.experts\.deepspeed_experts\.)(\d+)(\..*)$")

# Config key for the D + E expert topology, see deepspeed.runtime.constants.
USE_DATA_BEFORE_EXPERT_PARALLEL = "use_data_before_expert_parallelism"


def get_model_state_files(checkpoint_dir):
    files = get_checkpoint_files(checkpoint_dir, "*_model_states.pt")
    return [f for f in files if not EXPERT_FILE_PATTERN.fullmatch(os.path.basename(f))]


def get_expert_state_files(checkpoint_dir):
    files = sorted(glob.glob(os.path.join(checkpoint_dir, "*_model_states.pt")), key=natural_keys)
    return [f for f in files if EXPERT_FILE_PATTERN.fullmatch(os.path.basename(f))]


def _load_expert_file(file):
    expert_state = torch.load(file, map_location=device, mmap=True, weights_only=False)
    # The keys of a top level MoE module are saved with a leading dot.
    return {name[1:] if name.startswith('.') else name: value for name, value in expert_state.items()}


def _has_autoep_zero3_partitioned_metadata(state_dict):
    autoep_layers = state_dict.get(AUTOEP_LAYERS_KEY)
    if autoep_layers is None:
        autoep_layers = state_dict.get(AUTOEP_LAYERS_KEY_LEGACY)
    if not isinstance(autoep_layers, list):
        return False
    return any(
        isinstance(entry, dict)
        and entry.get(AUTOEP_ZERO3_EXPERT_STATE_FORMAT_KEY) == AUTOEP_ZERO3_PARTITIONED_EXPERT_STATE_FORMAT
        for entry in autoep_layers)


def _raise_if_autoep_zero3_partitioned_state(state_dict):
    if _has_autoep_zero3_partitioned_metadata(state_dict):
        raise NotImplementedError("zero_to_fp32 does not support AutoEP ZeRO-3 partition-native checkpoints. "
                                  "AutoEP expert parameters are partitioned over expert replica groups, so "
                                  "global data-parallel consolidation would produce incomplete expert tensors. "
                                  "Use ds_to_universal.py for expert-aware conversion.")


def _raise_if_autoep_zero3_partitioned_checkpoint(model_files):
    for file in model_files:
        state_dict = torch.load(file, map_location=device, weights_only=False)
        _raise_if_autoep_zero3_partitioned_state(state_dict)


def parse_model_states(files):
    zero_model_states = []
    for file in files:
        state_dict = torch.load(file, map_location=device, weights_only=False)
        _raise_if_autoep_zero3_partitioned_state(state_dict)
        if state_dict.get(AUTOEP_LAYERS_KEY) or state_dict.get(AUTOEP_LAYERS_KEY_LEGACY):
            # AutoEP experts are fused w1/w2/w3 tensors, which the native MoE handling below can't place.
            raise NotImplementedError("zero_to_fp32 does not support AutoEP checkpoints. "
                                      "Use ds_to_universal.py for expert-aware conversion.")

        if BUFFER_NAMES not in state_dict:
            raise ValueError(f"{file} is not a model state checkpoint")
        buffer_names = state_dict[BUFFER_NAMES]
        if debug:
            print("Found buffers:", buffer_names)

        # recover just the buffers while restoring them to fp32 if they were saved in fp16
        buffers = {
            k: v.float() if v.is_floating_point() else v
            for k, v in state_dict["module"].items() if k in buffer_names
        }
        param_shapes = state_dict[PARAM_SHAPES]

        # collect parameters that are included in param_shapes
        param_names = []
        for s in param_shapes:
            for name in s.keys():
                param_names.append(name)

        # update with frozen parameters
        frozen_param_shapes = state_dict.get(FROZEN_PARAM_SHAPES, None)
        if frozen_param_shapes is not None:
            if debug:
                print(f"Found frozen_param_shapes: {frozen_param_shapes}")
            param_names += list(frozen_param_shapes.keys())

        # handle shared params
        shared_params = [[k, v] for k, v in state_dict["shared_params"].items()]

        ds_version = state_dict.get(DS_VERSION, None)

        frozen_param_fragments = state_dict.get(FROZEN_PARAM_FRAGMENTS, None)

        parallel_dims = state_dict.get(CHECKPOINT_PARALLEL_DIMS) or {}
        tp_degree = parallel_dims.get('tp_degree', state_dict.get('mp_world_size', 1)) or 1
        pp_degree = parallel_dims.get('pp_degree', 1) or 1

        z_model_state = zero_model_state(buffers=buffers,
                                         param_shapes=param_shapes,
                                         shared_params=shared_params,
                                         ds_version=ds_version,
                                         frozen_param_shapes=frozen_param_shapes,
                                         frozen_param_fragments=frozen_param_fragments,
                                         buffer_names=buffer_names,
                                         ds_config=state_dict.get('ds_config'),
                                         tp_degree=tp_degree,
                                         pp_degree=pp_degree,
                                         dp_world_size=state_dict.get('dp_world_size'))
        zero_model_states.append(z_model_state)

    return zero_model_states


def parse_optim_states(files, ds_checkpoint_dir, dp_world_size=None):
    total_files = len(files)
    state_dicts = []
    for f in tqdm(files, desc='Loading checkpoint shards'):
        state_dict = torch.load(f, map_location=device, mmap=True, weights_only=False)
        # immediately discard the potentially huge 2 optimizer states as we only care for fp32 master weights
        # and also handle the case where it was already removed by another helper script
        state_dict["optimizer_state_dict"].pop("optimizer_state_dict", None)
        state_dicts.append(state_dict)

    if ZERO_STAGE not in state_dicts[0][OPTIMIZER_STATE_DICT]:
        raise ValueError(f"{files[0]} is not a zero checkpoint")
    zero_stage = state_dicts[0][OPTIMIZER_STATE_DICT][ZERO_STAGE]
    world_size = state_dicts[0][OPTIMIZER_STATE_DICT][PARTITION_COUNT]

    # For ZeRO-2 each param group can have different partition_count as data parallelism for expert
    # parameters can be different from data parallelism for non-expert parameters. So we can just
    # use the max of the partition_count to get the dp world_size.

    if type(world_size) is list:
        world_size = max(world_size)
        # When only expert params train, every group is partitioned over an expert data parallel group,
        # which is smaller than the data parallel world size.
        if dp_world_size is not None:
            world_size = max(world_size, dp_world_size)

    if world_size != total_files:
        raise ValueError(
            f"Expected {world_size} of '*_optim_states.pt' under '{ds_checkpoint_dir}' but found {total_files} files. "
            "Possibly due to an overwrite of an old checkpoint, or a checkpoint didn't get saved by one or more processes."
        )

    # the groups are named differently in each stage
    if zero_stage <= 2:
        fp32_groups_key = SINGLE_PARTITION_OF_FP32_GROUPS
    elif zero_stage == 3:
        fp32_groups_key = FP32_FLAT_GROUPS
    else:
        raise ValueError(f"unknown zero stage {zero_stage}")

    fp32_flat_groups = [state_dicts[i][OPTIMIZER_STATE_DICT][fp32_groups_key] for i in range(len(state_dicts))]
    param_alignment_paddings = state_dicts[0][OPTIMIZER_STATE_DICT].get(PARAM_ALIGNMENT_PADDINGS)
    return zero_stage, world_size, fp32_flat_groups, param_alignment_paddings


def get_partition_counts(optim_file):
    """Return how many ranks each param group is partitioned over.

    Expert param groups of native MoE layers are only partitioned over their expert data parallel group,
    so this can be smaller than the data parallel world size.
    """
    optim_state = torch.load(optim_file, map_location=device, mmap=True, weights_only=False)[OPTIMIZER_STATE_DICT]
    partition_counts = optim_state[PARTITION_COUNT]
    if type(partition_counts) is not list:
        num_groups = len(optim_state[SINGLE_PARTITION_OF_FP32_GROUPS])
        partition_counts = [partition_counts] * num_groups
    return partition_counts


def get_partition_param_names(optim_files):
    """Per rank and param group, the names of the params that have a fragment in the rank's partition.

    Returns None for checkpoints that don't record them.
    """
    names = []
    for file in optim_files:
        optim_state = torch.load(file, map_location=device, mmap=True, weights_only=False)[OPTIMIZER_STATE_DICT]
        mappings = optim_state.get(PARAM_SLICE_MAPPINGS)
        if mappings is None:
            return None
        names.append([set(group) for group in mappings])
    return names


def _get_fp32_state_dict_from_zero_checkpoint(ds_checkpoint_dir, exclude_frozen_parameters):
    """
    Returns fp32 state_dict reconstructed from ds checkpoint

    Args:
        - ``ds_checkpoint_dir``: path to the deepspeed checkpoint folder (where the optimizer files are)

    """
    print(f"Processing zero checkpoint '{ds_checkpoint_dir}'")

    # parse_model_states rejects AutoEP ZeRO-3 partition-native checkpoints
    # before the expensive optimizer-shard load below.
    model_files = get_model_state_files(ds_checkpoint_dir)
    zero_model_states = parse_model_states(model_files)
    print(f'Parsing checkpoint created by deepspeed=={zero_model_states[0].ds_version}')

    optim_files = get_optim_files(ds_checkpoint_dir)
    zero_stage, world_size, fp32_flat_groups, param_alignment_paddings = parse_optim_states(
        optim_files, ds_checkpoint_dir, dp_world_size=zero_model_states[0].dp_world_size)
    print(f"Detected checkpoint of type zero stage {zero_stage}, world_size: {world_size}")

    if zero_stage <= 2:
        partition_counts = get_partition_counts(optim_files[0])
        expert_files = get_expert_state_files(ds_checkpoint_dir)
        partition_param_names = None
        if any(_is_expert_group(shapes) for shapes in zero_model_states[0].param_shapes):
            partition_param_names = get_partition_param_names(optim_files)
        return _get_fp32_state_dict_from_zero2_checkpoint(world_size,
                                                          fp32_flat_groups,
                                                          zero_model_states,
                                                          exclude_frozen_parameters,
                                                          param_alignment_paddings,
                                                          partition_counts=partition_counts,
                                                          expert_files=expert_files,
                                                          partition_param_names=partition_param_names)
    elif zero_stage == 3:
        return _get_fp32_state_dict_from_zero3_checkpoint(world_size, fp32_flat_groups, zero_model_states,
                                                          exclude_frozen_parameters)


def _zero2_merge_frozen_params(state_dict, zero_model_states):
    if zero_model_states[0].frozen_param_shapes is None or len(zero_model_states[0].frozen_param_shapes) == 0:
        return

    frozen_param_shapes = zero_model_states[0].frozen_param_shapes
    frozen_param_fragments = zero_model_states[0].frozen_param_fragments

    if debug:
        num_elem = sum(math.prod(s) for s in frozen_param_shapes.values())
        print(f'rank 0: {FROZEN_PARAM_SHAPES}.numel = {num_elem}')

        wanted_params = len(frozen_param_shapes)
        wanted_numel = sum(math.prod(s) for s in frozen_param_shapes.values())
        avail_numel = sum([p.numel() for p in frozen_param_fragments.values()])
        print(f'Frozen params: Have {avail_numel} numels to process.')
        print(f'Frozen params: Need {wanted_numel} numels in {wanted_params} params')

    total_params = 0
    total_numel = 0
    for name, shape in frozen_param_shapes.items():
        total_params += 1
        # Shapes can be plain tuples: the native MoE save path used to turn torch.Size into tuple.
        unpartitioned_numel = math.prod(shape)
        total_numel += unpartitioned_numel

        state_dict[name] = frozen_param_fragments[name]

        if debug:
            print(f"{name} full shape: {shape} unpartitioned numel {unpartitioned_numel} ")

    print(f"Reconstructed Frozen fp32 state dict with {total_params} params {total_numel} elements")


def _has_callable(obj, fn):
    attr = getattr(obj, fn, None)
    return callable(attr)


def _expert_layout(zero_model_state, world_size, partition_counts, expert_files):
    """Return, per MoE layer prefix, how many experts each expert parallel rank holds and how many
    expert parallel ranks there are.

    A layer whose params are in an expert param group gets its expert parallel size from that group's
    partition count, and its expert count from the expert files, which hold every expert of the layer.
    Rank 0's names alone can undercount: a local expert that is entirely frozen and was saved with
    exclude_frozen_parameters leaves no name there. Other layers fall back to rank 0's names.
    """
    names = [name for shapes in zero_model_state.param_shapes for name in shapes]
    names += list((zero_model_state.frozen_param_shapes or {}).keys())
    names += list(zero_model_state.buffer_names or [])
    local_ids = {}
    for name in names:
        m = EXPERT_NAME_PATTERN.match(name)
        if m is not None:
            local_ids.setdefault(m.group(1), set()).add(int(m.group(2)))
    num_local_experts = {prefix: len(ids) for prefix, ids in local_ids.items()}

    global_ids = {}
    for file in expert_files:
        for name in _load_expert_file(file):
            m = EXPERT_NAME_PATTERN.match(name)
            if m is not None:
                global_ids.setdefault(m.group(1), set()).add(int(m.group(2)))

    ep_sizes = {}
    for shapes, partition_count in zip(zero_model_state.param_shapes, partition_counts):
        for name in shapes:
            m = EXPERT_NAME_PATTERN.match(name)
            if m is not None and m.group(1) in global_ids:
                prefix = m.group(1)
                ep_sizes[prefix] = world_size // partition_count
                ids = global_ids[prefix]
                # A missing expert file would otherwise shift every global expert id after it.
                if ids != set(range(len(ids))) or len(ids) % ep_sizes[prefix] or \
                        len(ids) // ep_sizes[prefix] <= max(local_ids[prefix]):
                    raise ValueError(f"The expert files of {prefix[:-1]} hold experts {sorted(ids)}, which can't be "
                                     f"split over {ep_sizes[prefix]} expert parallel ranks. "
                                     "Is one of the layer_*_expert_*_model_states.pt files missing?")
                num_local_experts[prefix] = len(ids) // ep_sizes[prefix]

    for prefix, num_local in num_local_experts.items():
        if prefix not in ep_sizes:
            ep_sizes[prefix] = len(global_ids.get(prefix, ())) // num_local or 1
    return num_local_experts, ep_sizes


def _global_expert_name(name, ep_rank, num_local_experts):
    m = EXPERT_NAME_PATTERN.match(name)
    # A layer left out entirely by exclude_frozen_parameters has no layout and nothing to rename.
    if m is None or m.group(1) not in num_local_experts:
        return name
    prefix, local_id, suffix = m.groups()
    return f"{prefix}{ep_rank * num_local_experts[prefix] + int(local_id)}{suffix}"


def _is_expert_group(shapes):
    return any(EXPERT_NAME_PATTERN.match(name) for name in shapes)


def _expert_group_ranks(world_size, partition_count, data_before_expert_parallel):
    """For each expert parallel rank, the ranks that hold its partitions, in partition order.

    Mirrors the groups built by deepspeed.utils.groups._create_expert_and_data_parallel without
    tensor or pipeline parallelism. The default E + D topology puts expert parallel ranks next to
    each other ([0, 1], [2, 3] for ep_size 2), so the partitions of ep_rank e live on ranks e, e + ep_size,
    ... The D + E topology (use_data_before_expert_parallelism) puts them on a contiguous range.
    """
    ep_size = world_size // partition_count
    if data_before_expert_parallel:
        return [[ep_rank * partition_count + i for i in range(partition_count)] for ep_rank in range(ep_size)]
    return [[ep_rank + i * ep_size for i in range(partition_count)] for ep_rank in range(ep_size)]


def _data_before_expert_parallel(ds_config):
    """Read use_data_before_expert_parallelism from the saved config, or return None if it can't be read.

    Older checkpoints save the config as it was passed to deepspeed.initialize, which can be a path to
    a json file or a base64 encoded json string instead of a dict.
    """
    if ds_config is None:
        return False
    if isinstance(ds_config, str):
        try:
            if os.path.isfile(ds_config):
                with open(ds_config) as f:
                    ds_config = json.load(f)
            else:
                ds_config = json.loads(base64.urlsafe_b64decode(ds_config).decode('utf-8'))
        except (OSError, ValueError, UnicodeDecodeError):
            return None
    if not isinstance(ds_config, dict):
        return None
    return bool(ds_config.get(USE_DATA_BEFORE_EXPERT_PARALLEL, False))


def _zero2_merge_trainable_params(state_dict,
                                  world_size,
                                  fp32_flat_groups,
                                  zero_model_states,
                                  param_alignment_paddings=None,
                                  partition_counts=None,
                                  num_local_experts=None,
                                  partition_param_names=None):
    param_shapes = zero_model_states[0].param_shapes
    if partition_counts is None:
        partition_counts = [world_size] * len(param_shapes)

    # Reconstruction protocol:
    #
    # Each rank's optimizer state holds one flat fp32 partition per param group. Concatenating the
    # partitions of a group in rank order gives back the group's params, in param_shapes order. For a
    # native MoE expert group every expert parallel rank holds different experts, so its partitions are
    # only concatenated with the other ranks of its expert data parallel group.

    if debug:
        for i in range(world_size):
            for j in range(len(fp32_flat_groups[0])):
                print(f"{FP32_FLAT_GROUPS}[{i}][{j}].shape={fp32_flat_groups[i][j].shape}")

    data_before_expert_parallel = _data_before_expert_parallel(zero_model_states[0].ds_config)

    if debug:
        wanted_params = sum([len(shapes) for shapes in param_shapes])
        wanted_numel = sum([sum(math.prod(shape) for shape in shapes.values()) for shapes in param_shapes])
        print(f"Need {wanted_numel} numels in {wanted_params} params per expert parallel rank.")

    # params
    # XXX: for huge models that can't fit into the host's RAM we will have to recode this to support
    # out-of-core computing solution
    total_numel = 0
    total_params = 0
    for group_idx, shapes in enumerate(param_shapes):
        group_alignment_paddings = None
        if param_alignment_paddings is not None:
            group_alignment_paddings = param_alignment_paddings[group_idx]
            if len(group_alignment_paddings) != len(shapes):
                raise ValueError(f"Expected {len(shapes)} parameter alignment paddings for group {group_idx}, "
                                 f"but found {len(group_alignment_paddings)}")

        expert_group = _is_expert_group(shapes)
        if expert_group:
            if zero_model_states[0].tp_degree > 1 or zero_model_states[0].pp_degree > 1:
                raise NotImplementedError("zero_to_fp32 cannot rebuild MoE expert params from a checkpoint that "
                                          "also uses tensor or pipeline parallelism")
            partition_count = partition_counts[group_idx]
            # The rank order only matters with both expert parallel and expert data parallel ranks.
            if data_before_expert_parallel is None and 1 < partition_count < world_size:
                raise ValueError("Can't tell the expert parallel topology: the ds_config saved in the checkpoint "
                                 f"is neither a dict nor a readable json path or base64 string. Make "
                                 f"'{USE_DATA_BEFORE_EXPERT_PARALLEL}' readable from it and run again.")
            rank_lists = _expert_group_ranks(world_size, partition_count, bool(data_before_expert_parallel))
        else:
            rank_lists = [list(range(world_size))]

        for ep_rank, ranks in enumerate(rank_lists):
            # Only rank 0's param names are saved, so every expert parallel rank has to train the same
            # local expert params for them to apply.
            if expert_group and partition_param_names is not None:
                held = set().union(*(partition_param_names[rank][group_idx] for rank in ranks))
                if held != set(shapes):
                    raise NotImplementedError(f"Expert parallel rank {ep_rank} trains different expert params than "
                                              f"rank 0 in param group {group_idx}, so they can't be placed with "
                                              "rank 0's param names.")
            # XXX: memory usage doubles here (zero2)
            full_single_fp32_vector = torch.cat([fp32_flat_groups[rank][group_idx] for rank in ranks], 0)
            avail_numel = full_single_fp32_vector.numel()
            offset = 0
            for param_idx, (name, shape) in enumerate(shapes.items()):

                unpartitioned_numel = shape.numel() if _has_callable(shape, 'numel') else math.prod(shape)
                total_numel += unpartitioned_numel
                total_params += 1

                if expert_group:
                    name = _global_expert_name(name, ep_rank, num_local_experts)
                if debug:
                    print(f"{name} full shape: {shape} unpartitioned numel {unpartitioned_numel} ")
                state_dict[name] = full_single_fp32_vector.narrow(0, offset, unpartitioned_numel).view(shape)
                offset += unpartitioned_numel
                if group_alignment_paddings is not None:
                    offset += group_alignment_paddings[param_idx]

            # Z2 started to align to 2*world_size to improve nccl performance. Therefore both offset and
            # avail_numel can differ by anywhere between 0..2*world_size. Due to two unrelated complex
            # paddings performed in the code it's almost impossible to predict the exact numbers w/o the
            # live optimizer object, so we are checking that the numbers are within the right range.
            # The world size here is the number of ranks the group is partitioned over.
            align_to = 2 * len(ranks)

            def zero2_align(x):
                return align_to * math.ceil(x / align_to)

            if debug:
                print(f"original offset={offset}, avail_numel={avail_numel}")

            offset = zero2_align(offset)
            avail_numel = zero2_align(avail_numel)

            if debug:
                print(f"aligned  offset={offset}, avail_numel={avail_numel}")

            # Sanity check
            if offset != avail_numel:
                raise ValueError(f"consumed {offset} numels out of {avail_numel} - something is wrong")

    print(f"Reconstructed fp32 state dict with {total_params} params {total_numel} elements")


def _zero2_merge_expert_files(state_dict, expert_files, zero_model_states, exclude_frozen_parameters,
                              num_local_experts):
    """Add the expert buffers and frozen expert params, which only the expert files hold.

    The optimizer partitions only carry trainable params, and the main model states file leaves the
    experts out of its module state and describes only rank 0's experts.
    """
    if not expert_files:
        return

    frozen_names = set((zero_model_states[0].frozen_param_shapes or {}).keys())
    buffer_names = set(zero_model_states[0].buffer_names or [])

    total_entries = 0
    for file in expert_files:
        for name, value in _load_expert_file(file).items():
            if name in state_dict:
                continue
            m = EXPERT_NAME_PATTERN.match(name)
            if m is None or m.group(1) not in num_local_experts:
                continue
            prefix, global_id, suffix = m.groups()
            local_name = f"{prefix}{int(global_id) % num_local_experts[prefix]}{suffix}"
            if local_name in buffer_names:
                state_dict[name] = value.float() if value.is_floating_point() else value
            elif local_name in frozen_names and not exclude_frozen_parameters:
                state_dict[name] = value
            else:
                continue
            total_entries += 1

    if total_entries:
        print(f"Added {total_entries} expert buffers and frozen expert params from {len(expert_files)} expert files")


def _get_fp32_state_dict_from_zero2_checkpoint(world_size,
                                               fp32_flat_groups,
                                               zero_model_states,
                                               exclude_frozen_parameters,
                                               param_alignment_paddings=None,
                                               partition_counts=None,
                                               expert_files=None,
                                               partition_param_names=None):
    state_dict = OrderedDict()

    # buffers
    buffers = zero_model_states[0].buffers
    state_dict.update(buffers)
    if debug:
        print(f"added {len(buffers)} buffers")

    if not exclude_frozen_parameters:
        _zero2_merge_frozen_params(state_dict, zero_model_states)

    if partition_counts is None:
        partition_counts = [world_size] * len(zero_model_states[0].param_shapes)
    if expert_files is None:
        expert_files = []
    num_local_experts, ep_sizes = _expert_layout(zero_model_states[0], world_size, partition_counts, expert_files)

    _zero2_merge_trainable_params(state_dict, world_size, fp32_flat_groups, zero_model_states,
                                  param_alignment_paddings, partition_counts, num_local_experts, partition_param_names)

    _zero2_merge_expert_files(state_dict, expert_files, zero_model_states, exclude_frozen_parameters,
                              num_local_experts)

    # recover shared parameters
    for alias, source in zero_model_states[0].shared_params:
        # The saved pairs use rank 0's local expert names. Every expert parallel rank has the same ties,
        # so an expert's pair is replayed for the experts of every expert parallel rank.
        m = EXPERT_NAME_PATTERN.match(alias)
        num_ep_ranks = ep_sizes.get(m.group(1), 1) if m is not None else 1
        for ep_rank in range(num_ep_ranks):
            alias_name = _global_expert_name(alias, ep_rank, num_local_experts)
            source_name = _global_expert_name(source, ep_rank, num_local_experts)
            if source_name in state_dict:
                state_dict[alias_name] = state_dict[source_name]

    return state_dict


def zero3_partitioned_param_info(unpartitioned_numel, world_size):
    remainder = unpartitioned_numel % world_size
    padding_numel = (world_size - remainder) if remainder else 0
    partitioned_numel = math.ceil(unpartitioned_numel / world_size)
    return partitioned_numel, padding_numel


def _zero3_merge_frozen_params(state_dict, world_size, zero_model_states):
    if zero_model_states[0].frozen_param_shapes is None or len(zero_model_states[0].frozen_param_shapes) == 0:
        return

    if debug:
        for i in range(world_size):
            num_elem = sum(s.numel() for s in zero_model_states[i].frozen_param_fragments.values())
            print(f'rank {i}: {FROZEN_PARAM_SHAPES}.numel = {num_elem}')

        frozen_param_shapes = zero_model_states[0].frozen_param_shapes
        wanted_params = len(frozen_param_shapes)
        wanted_numel = sum(s.numel() for s in frozen_param_shapes.values())
        avail_numel = sum([p.numel() for p in zero_model_states[0].frozen_param_fragments.values()]) * world_size
        print(f'Frozen params: Have {avail_numel} numels to process.')
        print(f'Frozen params: Need {wanted_numel} numels in {wanted_params} params')

    total_params = 0
    total_numel = 0
    for name, shape in zero_model_states[0].frozen_param_shapes.items():
        total_params += 1
        unpartitioned_numel = shape.numel()
        total_numel += unpartitioned_numel

        param_frags = tuple(model_state.frozen_param_fragments[name] for model_state in zero_model_states)
        state_dict[name] = torch.cat(param_frags, 0).narrow(0, 0, unpartitioned_numel).view(shape)

        partitioned_numel, partitioned_padding_numel = zero3_partitioned_param_info(unpartitioned_numel, world_size)

        if debug:
            print(
                f"Frozen params: {total_params} {name} full shape: {shape} partition0 numel={partitioned_numel} partitioned_padding_numel={partitioned_padding_numel}"
            )

    print(f"Reconstructed Frozen fp32 state dict with {total_params} params {total_numel} elements")


class GatheredTensor:
    """
    A pseudo tensor that collects partitioned weights.
    It is more memory efficient when there are multiple groups.
    """

    def __init__(self, flat_groups, flat_groups_offset, offset, partitioned_numel, shape):
        self.flat_groups = flat_groups
        self.flat_groups_offset = flat_groups_offset
        self.offset = offset
        self.partitioned_numel = partitioned_numel
        self.shape = shape
        self.dtype = self.flat_groups[0][0].dtype

    def contiguous(self):
        """
        Merge partitioned weights from flat_groups into a single tensor.
        """
        end_idx = self.offset + self.partitioned_numel
        world_size = len(self.flat_groups)
        pad_flat_param_chunks = []

        for rank_i in range(world_size):
            # for each rank, we need to collect weights from related group/groups
            flat_groups_at_rank_i = self.flat_groups[rank_i]
            start_group_id = None
            end_group_id = None
            for group_id in range(len(self.flat_groups_offset)):
                if self.flat_groups_offset[group_id] <= self.offset < self.flat_groups_offset[group_id + 1]:
                    start_group_id = group_id
                if self.flat_groups_offset[group_id] < end_idx <= self.flat_groups_offset[group_id + 1]:
                    end_group_id = group_id
                    break
            # collect weights from related group/groups
            for group_id in range(start_group_id, end_group_id + 1):
                flat_tensor = flat_groups_at_rank_i[group_id]
                start_offset = self.offset - self.flat_groups_offset[group_id]
                end_offset = min(end_idx, self.flat_groups_offset[group_id + 1]) - self.flat_groups_offset[group_id]
                pad_flat_param_chunks.append(flat_tensor[start_offset:end_offset])

        # collect weights from all ranks
        pad_flat_param = torch.cat(pad_flat_param_chunks, dim=0)
        param = pad_flat_param[:self.shape.numel()].view(self.shape).contiguous()
        return param


def _zero3_merge_trainable_params(state_dict, world_size, fp32_flat_groups, zero_model_states):
    param_shapes = zero_model_states[0].param_shapes
    avail_numel = sum([flat_group.numel() for flat_group in fp32_flat_groups[0]]) * world_size

    # Reconstruction protocol: For zero3 we need to zip the partitions together at boundary of each
    # param, re-consolidating each param, while dealing with padding if any

    # merge list of dicts, preserving order
    param_shapes = {k: v for d in param_shapes for k, v in d.items()}

    if debug:
        for i in range(world_size):
            print(f"{FP32_FLAT_GROUPS}[{i}].shape={fp32_flat_groups[i].shape}")

        wanted_params = len(param_shapes)
        wanted_numel = sum(shape.numel() for shape in param_shapes.values())
        # not asserting if there is a mismatch due to possible padding
        avail_numel = fp32_flat_groups[0].numel() * world_size
        print(f"Trainable params: Have {avail_numel} numels to process.")
        print(f"Trainable params: Need {wanted_numel} numels in {wanted_params} params.")

    # params
    # XXX: for huge models that can't fit into the host's RAM we will have to recode this to support
    # out-of-core computing solution
    offset = 0
    total_numel = 0
    total_params = 0
    flat_groups_offset = [0] + list(np.cumsum([flat_tensor.numel() for flat_tensor in fp32_flat_groups[0]]))
    for name, shape in tqdm(param_shapes.items(), desc='Gathering sharded weights'):
        unpartitioned_numel = shape.numel()
        total_numel += unpartitioned_numel
        total_params += 1
        partitioned_numel, partitioned_padding_numel = zero3_partitioned_param_info(unpartitioned_numel, world_size)

        if debug:
            print(
                f"Trainable params: {total_params} {name} full shape: {shape} partition0 numel={partitioned_numel} partitioned_padding_numel={partitioned_padding_numel}"
            )

        # memory efficient tensor
        tensor = GatheredTensor(fp32_flat_groups, flat_groups_offset, offset, partitioned_numel, shape)
        state_dict[name] = tensor
        offset += partitioned_numel

    offset *= world_size

    # Sanity check
    if offset != avail_numel:
        raise ValueError(f"consumed {offset} numels out of {avail_numel} - something is wrong")

    print(f"Reconstructed Trainable fp32 state dict with {total_params} params {total_numel} elements")


def _get_fp32_state_dict_from_zero3_checkpoint(world_size, fp32_flat_groups, zero_model_states,
                                               exclude_frozen_parameters):
    state_dict = OrderedDict()

    # buffers
    buffers = zero_model_states[0].buffers
    state_dict.update(buffers)
    if debug:
        print(f"added {len(buffers)} buffers")

    if not exclude_frozen_parameters:
        _zero3_merge_frozen_params(state_dict, world_size, zero_model_states)

    _zero3_merge_trainable_params(state_dict, world_size, fp32_flat_groups, zero_model_states)

    # recover shared parameters
    for pair in zero_model_states[0].shared_params:
        if pair[1] in state_dict:
            state_dict[pair[0]] = state_dict[pair[1]]

    return state_dict


def to_torch_tensor(state_dict, return_empty_tensor=False, dtype=None, share_tensors=True):
    """
    Convert state_dict of GatheredTensor to torch tensor

    ``share_tensors=False`` gives every entry its own storage, copying tied parameters instead of
    mapping them onto one tensor. safetensors refuses to serialize tensors that share storage, so the
    ``safe_serialization`` path needs the copies; the pickle path keeps sharing them.
    """
    if dtype is not None:
        dtype = _resolve_output_dtype(dtype)

    torch_state_dict = {}
    converted_tensors = {}
    for name, tensor in state_dict.items():
        tensor_id = id(tensor)
        if tensor_id in converted_tensors:  # shared tensors
            shared_tensor = torch_state_dict[converted_tensors[tensor_id]]
            if share_tensors:
                torch_state_dict[name] = shared_tensor
            elif return_empty_tensor:
                # The sizing pass only needs shapes, and a shared entry still has to
                # count separately because the copies really are written. Allocate a
                # placeholder rather than cloning one, so planning a sharded save of a
                # tied GB-scale embedding does not touch a second full-size buffer.
                torch_state_dict[name] = torch.empty(shared_tensor.shape, dtype=shared_tensor.dtype)
            else:
                torch_state_dict[name] = shared_tensor.clone()
        else:
            converted_tensors[tensor_id] = name
            # Keep exact buffer values (such as integer indices and boolean masks) in
            # both the shard-size estimate and the materialized checkpoint.
            target_dtype = dtype if tensor.dtype.is_floating_point else None
            if return_empty_tensor:
                torch_state_dict[name] = torch.empty(tensor.shape, dtype=target_dtype or tensor.dtype)
            else:
                contiguous_tensor = tensor.contiguous()
                torch_state_dict[name] = contiguous_tensor.to(
                    dtype=target_dtype) if target_dtype else contiguous_tensor
    return torch_state_dict


def get_fp32_state_dict_from_zero_checkpoint(checkpoint_dir,
                                             tag=None,
                                             exclude_frozen_parameters=False,
                                             lazy_mode=False):
    """
    Convert ZeRO 2 or 3 checkpoint into a single fp32 consolidated state_dict that can be loaded with
    ``load_state_dict()`` and used for training without DeepSpeed or shared with others, for example
    via a model hub.

    Args:
        - ``checkpoint_dir``: path to the desired checkpoint folder
        - ``tag``: checkpoint tag used as a unique identifier for checkpoint. If not provided will attempt to load tag in 'latest' file. e.g., ``global_step14``
        - ``exclude_frozen_parameters``: exclude frozen parameters
        - ``lazy_mode``: get state_dict in lazy mode. It returns a dict of pesduo tensor instead of torch tensor, which is more memory efficient.
          Convert the pesduo tensor to torch tensor by ``.contiguous()``

    Returns:
        - pytorch ``state_dict``

    A typical usage might be ::

        from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
        # do the training and checkpoint saving
        state_dict = get_fp32_state_dict_from_zero_checkpoint(checkpoint_dir) # already on cpu
        model = model.cpu() # move to cpu
        model.load_state_dict(state_dict)
        # submit to model hub or save the model to share with others

    In this example the ``model`` will no longer be usable in the deepspeed context of the same
    application. i.e. you will need to re-initialize the deepspeed engine, since
    ``model.load_state_dict(state_dict)`` will remove all the deepspeed magic from it.

    If you want it all done for you, use ``load_state_dict_from_zero_checkpoint`` instead.

    Note: the above usage may not work if your application doesn't have sufficient free CPU memory.
    You may need to use the offline approach using the ``zero_to_fp32.py`` script that is saved with
    the checkpoint. Or you can load state_dict in lazy mode ::

        from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
        state_dict = get_fp32_state_dict_from_zero_checkpoint(checkpoint_dir, lazy_mode=True) # not on cpu
        for name, lazy_tensor in state_dict.item():
            tensor = lazy_tensor.contiguous()  # to cpu
            print(name, tensor)
            # del tensor to release memory if it no longer in use
    """
    if tag is None:
        latest_path = os.path.join(checkpoint_dir, 'latest')
        if os.path.isfile(latest_path):
            with open(latest_path, 'r') as fd:
                tag = fd.read().strip()
        else:
            raise ValueError(f"Unable to find 'latest' file at {latest_path}")

    ds_checkpoint_dir = os.path.join(checkpoint_dir, tag)

    if not os.path.isdir(ds_checkpoint_dir):
        raise FileNotFoundError(f"Directory '{ds_checkpoint_dir}' doesn't exist")

    state_dict = _get_fp32_state_dict_from_zero_checkpoint(ds_checkpoint_dir, exclude_frozen_parameters)
    if lazy_mode:
        return state_dict
    else:
        return to_torch_tensor(state_dict)


def convert_zero_checkpoint_to_state_dict(checkpoint_dir,
                                          output_dir,
                                          dtype=torch.float32,
                                          max_shard_size="5GB",
                                          safe_serialization=False,
                                          tag=None,
                                          exclude_frozen_parameters=False):
    """
    Convert ZeRO 2 or 3 checkpoint into a consolidated ``state_dict`` file that can be
    loaded with ``torch.load(file)`` + ``load_state_dict()`` and used for training without DeepSpeed.

    Args:
        - ``checkpoint_dir``: path to the desired checkpoint folder. (one that contains the tag-folder, like ``global_step14``)
        - ``output_dir``: directory for the output files. Previous converter-generated
          weights, indexes, and shards in either format are replaced; unrelated files are preserved.
        - ``dtype``: output floating-point tensor dtype. Supports float32, float16, and bfloat16 as strings or torch dtypes.
          Non-floating-point buffers retain their dtype.
        - ``max_shard_size``: the maximum size for a checkpoint before being sharded, default value is 5GB
        - ``safe_serialization``:  whether to save the model using `safetensors` or the traditional PyTorch way (that uses `pickle`).
        - ``tag``: checkpoint tag used as a unique identifier for checkpoint. If not provided will attempt to load tag in the file named ``latest`` in the checkpoint folder, e.g., ``global_step14``
        - ``exclude_frozen_parameters``: exclude frozen parameters
    """

    dtype = _resolve_output_dtype(dtype)

    # Dependency pre-check
    if safe_serialization:
        try:
            from safetensors.torch import save_file
        except ImportError:
            print('If you want to use `safe_serialization`, please `pip install safetensors`')
            raise
    if max_shard_size is not None:
        try:
            from huggingface_hub import split_torch_state_dict_into_shards
        except ImportError:
            print('If you want to use `max_shard_size`, please `pip install huggingface_hub`')
            raise

    # Convert zero checkpoint to state_dict
    state_dict = get_fp32_state_dict_from_zero_checkpoint(checkpoint_dir,
                                                          tag,
                                                          exclude_frozen_parameters,
                                                          lazy_mode=True)

    # Shard the model if it is too big.
    weights_name = "model.safetensors" if safe_serialization else "pytorch_model.bin"
    if max_shard_size is not None:
        filename_pattern = weights_name.replace(".bin", "{suffix}.bin").replace(".safetensors", "{suffix}.safetensors")
        # an memory-efficient approach for sharding
        empty_state_dict = to_torch_tensor(state_dict,
                                           return_empty_tensor=True,
                                           dtype=dtype,
                                           share_tensors=not safe_serialization)
        state_dict_split = split_torch_state_dict_into_shards(empty_state_dict,
                                                              filename_pattern=filename_pattern,
                                                              max_shard_size=max_shard_size)
    else:
        from collections import namedtuple
        StateDictSplit = namedtuple("StateDictSplit", ["is_sharded", "filename_to_tensors"])
        state_dict_split = StateDictSplit(is_sharded=False,
                                          filename_to_tensors={weights_name: list(state_dict.keys())})

    # Save the model by shard
    os.makedirs(output_dir, exist_ok=True)
    filename_to_tensors = state_dict_split.filename_to_tensors.items()
    for shard_file, tensors in tqdm(filename_to_tensors, desc="Saving checkpoint shards"):
        shard_state_dict = {tensor_name: state_dict[tensor_name] for tensor_name in tensors}
        shard_state_dict = to_torch_tensor(shard_state_dict, dtype=dtype, share_tensors=not safe_serialization)
        output_path = os.path.join(output_dir, shard_file)
        if safe_serialization:
            save_file(shard_state_dict, output_path, metadata={"format": "pt"})
        else:
            torch.save(shard_state_dict, output_path)
        # release the memory of current shard
        for tensor_name in list(shard_state_dict.keys()):
            del state_dict[tensor_name]
            del shard_state_dict[tensor_name]
        del shard_state_dict
        gc.collect()

    # Save index if sharded
    output_files = set(state_dict_split.filename_to_tensors)
    if state_dict_split.is_sharded:
        index = {
            "metadata": state_dict_split.metadata,
            "weight_map": state_dict_split.tensor_to_filename,
        }
        index_name = "model.safetensors.index.json" if safe_serialization else "pytorch_model.bin.index.json"
        output_files.add(index_name)
        with open(os.path.join(output_dir, index_name), "w", encoding="utf-8") as f:
            content = json.dumps(index, indent=2, sort_keys=True) + "\n"
            f.write(content)

    # Retire old exports only after all new shards and their index have been saved.
    # Both formats must be cleaned up because readers may prefer the other format.
    weights_files = {
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
        "model.safetensors",
        "model.safetensors.index.json",
    }
    shard_pattern = re.compile(
        r"(?:pytorch_model-[0-9]{5,}-of-[0-9]{5,}\.bin|model-[0-9]{5,}-of-[0-9]{5,}\.safetensors)")
    with os.scandir(output_dir) as entries:
        for entry in entries:
            if entry.name in output_files or not entry.is_file():
                continue
            if entry.name in weights_files or shard_pattern.fullmatch(entry.name):
                os.remove(entry.path)


def convert_zero_checkpoint_to_fp32_state_dict(checkpoint_dir,
                                               output_dir,
                                               max_shard_size="5GB",
                                               safe_serialization=False,
                                               tag=None,
                                               exclude_frozen_parameters=False):
    """Backward-compatible fp32 checkpoint conversion."""
    return convert_zero_checkpoint_to_state_dict(checkpoint_dir,
                                                 output_dir,
                                                 dtype=torch.float32,
                                                 max_shard_size=max_shard_size,
                                                 safe_serialization=safe_serialization,
                                                 tag=tag,
                                                 exclude_frozen_parameters=exclude_frozen_parameters)


def load_state_dict_from_zero_checkpoint(model, checkpoint_dir, tag=None):
    """
    1. Put the provided model to cpu
    2. Convert ZeRO 2 or 3 checkpoint into a single fp32 consolidated ``state_dict``
    3. Load it into the provided model

    Args:
        - ``model``: the model object to update
        - ``checkpoint_dir``: path to the desired checkpoint folder. (one that contains the tag-folder, like ``global_step14``)
        - ``tag``: checkpoint tag used as a unique identifier for checkpoint. If not provided will attempt to load tag in the file named ``latest`` in the checkpoint folder, e.g., ``global_step14``

    Returns:
        - ``model`: modified model

    Make sure you have plenty of CPU memory available before you call this function. If you don't
    have enough use the ``zero_to_fp32.py`` utility to do the conversion. You will find it
    conveniently placed for you in the checkpoint folder.

    A typical usage might be ::

        from deepspeed.utils.zero_to_fp32 import load_state_dict_from_zero_checkpoint
        model = load_state_dict_from_zero_checkpoint(trainer.model, checkpoint_dir)
        # submit to model hub or save the model to share with others

    Note, that once this was run, the ``model`` will no longer be usable in the deepspeed context
    of the same application. i.e. you will need to re-initialize the deepspeed engine, since
    ``model.load_state_dict(state_dict)`` will remove all the deepspeed magic from it.

    """
    logger.info("Extracting fp32 weights")
    state_dict = get_fp32_state_dict_from_zero_checkpoint(checkpoint_dir, tag)

    logger.info("Overwriting model with fp32 weights")
    model = model.cpu()
    model.load_state_dict(state_dict, strict=False)

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint_dir",
                        type=str,
                        help="path to the desired checkpoint folder, e.g., path/checkpoint-12")
    parser.add_argument("output_dir",
                        type=str,
                        help="directory to the pytorch fp32 state_dict output files"
                        "(e.g. path/checkpoint-12-output/)")
    parser.add_argument(
        "--max_shard_size",
        type=str,
        default="5GB",
        help="The maximum size for a checkpoint before being sharded. Checkpoints shard will then be each of size"
        "lower than this size. If expressed as a string, needs to be digits followed by a unit (like `5MB`"
        "We default it to 5GB in order for models to be able to run easily on free-tier google colab instances"
        "without CPU OOM issues.")
    parser.add_argument(
        "--safe_serialization",
        default=False,
        action='store_true',
        help="Whether to save the model using `safetensors` or the traditional PyTorch way (that uses `pickle`).")
    parser.add_argument("-t",
                        "--tag",
                        type=str,
                        default=None,
                        help="checkpoint tag used as a unique identifier for checkpoint. e.g., global_step1")
    parser.add_argument("--exclude_frozen_parameters", action='store_true', help="exclude frozen parameters")
    parser.add_argument("-d", "--debug", action='store_true', help="enable debug")
    args = parser.parse_args()

    debug = args.debug

    convert_zero_checkpoint_to_fp32_state_dict(args.checkpoint_dir,
                                               args.output_dir,
                                               max_shard_size=args.max_shard_size,
                                               safe_serialization=args.safe_serialization,
                                               tag=args.tag,
                                               exclude_frozen_parameters=args.exclude_frozen_parameters)
