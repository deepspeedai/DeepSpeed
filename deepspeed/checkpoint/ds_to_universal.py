#!/usr/bin/env python

# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from functools import partial
from itertools import chain
from pathlib import Path
import argparse
import glob
import itertools
import math
from concurrent.futures import ProcessPoolExecutor
import os
import re
import shutil
import sys
import time
import torch
import tqdm

from deepspeed.checkpoint import DeepSpeedCheckpoint
from deepspeed.checkpoint import aio_io
from deepspeed.checkpoint.utils import copy_file, glob_checkpoint_files, torch_load_mmap
from deepspeed.runtime.constants import (CHECKPOINT, UNIVERSAL_SKIP_EXPERT_FP32, UNIVERSAL_SKIP_EXPERT_FP32_DEFAULT)
from deepspeed.checkpoint import (
    DS_VERSION,
    OPTIMIZER_STATE_DICT,
    ZERO_STAGE,
    ZERO3_SUB_GROUP_PARAMS,
    PARAM_GROUP_PARAM_NAMES,
    BUFFER_NAMES,
    BASE_OPTIMIZER_STATE,
    SINGLE_PARTITION_OF_FP32_GROUPS,
    PARAM_GROUPS,
    PARAM_SLICE_MAPPINGS,
    PARAM_ALIGNMENT_PADDINGS,
    PARTITION_COUNT,
    ROUND_ROBIN_FLAT_ORDER,
    SLICE_MAPPINGS_FOLLOW_FLAT_BUFFER,
    PARAM_SHAPES,
    PARAM,
    CAT_DIM,
    PARAM_N_SUB_PARAMS,
    SUB_PARAM_SHAPE,
    SUB_PARAM_SHARD_WIDTHS,
    VOCAB_TENSOR,
    UNIVERSAL_CHECKPOINT_INFO,
    UNIVERSAL_CHECKPOINT_VERSION_KEY,
    UNIVERSAL_CHECKPOINT_VERSION_VALUE,
    VOCABULARY_PARAMETER_PATTERNS,
    PIPELINE_REPLICATED_PARAMETER_PATTERNS,
    TP_REPLICATED_PARAMETER_PATTERNS,
    PARAMETER_TO_AVERAGE_PATTERNS,
    AFFINE_MAP,
    AFFINE_MAP_PARAMS,
    AFFINE_MAP_VERSION,
    PARAMETER_WITH_ROW_PARALLELISM_PATTERNS,
    PARAMETER_WITH_2_SUB_PARAMS_CAT_DIM_0,
    PARAMETER_WITH_SUB_PARAMS,
    AUTOTP_UNSUPPORTED_PARAMETER_PATTERNS,
    AUTOEP_LAYERS_KEY,
    AUTOEP_LAYERS_KEY_LEGACY,
    AUTOEP_EXPERT_PLACEMENT,
    AUTOEP_EXPERT_KEY_PREFIX,
    AUTOEP_PLACEMENT_EXPERTS,
    AUTOEP_PLACEMENT_RANK,
    AUTOEP_PLACEMENT_RANKS,
    EP_IS_EXPERT_PARAM,
    EP_NUM_EXPERTS,
    EXPERT_PARAMETER_PATTERNS,
    SubparamShape,
)
from deepspeed.checkpoint.autoep_zero3_metadata import (
    is_autoep_zero3_partitioned_entry,
    validate_autoep_zero3_partitioned_metadata,
)
from deepspeed.checkpoint.affine import ParamAffineMap, AFFINE_MAP_FORMAT_VERSION, SCALE_POWER_BY_STATE
from deepspeed.checkpoint.autoep_affine import autoep_metadata_to_affine_map, validate_autoep_placement_descriptor
from deepspeed.utils import fragment_address


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_folder', type=str, required=True, help='Input DeepSpeed Checkpoint folder')
    parser.add_argument('--output_folder', type=str, required=True, help='Output DeepSpeed checkpoint folder')
    parser.add_argument('--num_extract_workers',
                        default=4,
                        type=int,
                        help='How many parallel processes to extract zero shards')
    parser.add_argument(
        '--num_merge_workers',
        default=2,
        type=int,
        help=
        'How many parallel processes to merge tp slices (more memory intensive, use much fewer than --num_extract_workers))'
    )
    parser.add_argument('--keep_temp_folder',
                        action='store_true',
                        help='Preserve temporary folder of intermediate checkpoint slice files. Useful for debugging.')
    parser.add_argument('--no_strict',
                        dest='strict',
                        action='store_false',
                        help='Do not perform validity checks on converted checkpoint.')
    parser.add_argument('--aio_block_size',
                        type=int,
                        default=None,
                        help=f'DeepNVMe block size in bytes, a multiple of {aio_io.BLOCK} (default: tuned)')
    parser.add_argument('--aio_queue_depth',
                        type=int,
                        default=None,
                        help='queue_depth of the DeepNVMe handles (default: tuned for the converter)')
    parser.add_argument('--aio_intra_op_parallelism',
                        type=int,
                        default=None,
                        help='Threads per DeepNVMe handle; replaces the default derived from the number of workers')
    parser.add_argument('--inject_missing_state',
                        action='store_true',
                        help='Inject missing checkpoint state into the checkpoint if it is absent.')
    args = parser.parse_args()
    print(f'args = {args}')
    return args


def atoi(text):
    return int(text) if text.isdigit() else text


def natural_keys(text):
    '''
    alist.sort(key=natural_keys) sorts in human order
    http://nedbatchelder.com/blog/200712/human_sorting.html
    (See Toothy's implementation in the comments)
    '''
    return [atoi(c) for c in re.split(r'(\d+)', text)]


def _create_checkpoint_paths(base_folder, iteration, tp_degree, pp_degree):
    path_list = []
    iter_folder = f'iter_{iteration:07d}'
    for i in range(0, tp_degree):
        path_list.append([])
        for j in range(0, pp_degree):
            rank_folder = f'mp_rank_{i:02d}' if pp_degree == 1 else f'mp_rank_{i:02d}_{j:03d}'
            ckpt_path = os.path.join(rank_folder, 'model_optim_rng.pt')
            path_list[i].append(os.path.join(base_folder, iter_folder, ckpt_path))

    return path_list


def _save_checkpoint(file_path, chkpt_sd):
    dir, _ = os.path.split(file_path)
    os.makedirs(dir, exist_ok=True)
    torch.save(chkpt_sd, file_path)


def _fragment_path(dir, tp_index, dp_index, state_name, param_name):
    return os.path.join(dir, param_name, str(tp_index), f"{state_name}.{dp_index_to_str(dp_index)}")


def _slice_mapping_of_partition(flat_order, partition_index, partition_count):
    """Where the parameters of one ZeRO-1/2 optimizer group sit in one partition of its flat buffer."""
    alignment = 2 * partition_count  # as ZeRO-1/2 aligns the flat buffer
    partition_size = math.ceil(sum(numel for _, numel in flat_order) / alignment) * alignment // partition_count
    partition_start = partition_size * partition_index
    mapping, offset = {}, 0
    for name, numel in flat_order:
        start, end = max(offset, partition_start), min(offset + numel, partition_start + partition_size)
        if start < end:
            mapping[name] = fragment_address(start=start - partition_start, numel=end - start)
        offset += numel
    return mapping


def _undo_round_robin(flat_order, partition_count):
    """The parameter order that ZeRO-1/2's _round_robin_reorder() turned into ``flat_order``."""
    count = len(flat_order)
    positions = [i for first in range(partition_count) for i in range(first, count, partition_count)]
    return [flat_order[k] for k in sorted(range(count), key=positions.__getitem__)]


def _round_robin_slice_mappings(param_slice_mappings, flat_orders, optim_sd, dp_index, dp_degree,
                                use_data_before_expert_parallel):
    """Return param_slice_mappings with every fragment under the name of the parameter that owns it.

    For checkpoints of earlier versions, which hold a mapping in parameter order although the flat buffer is in
    round-robin order. ``flat_orders`` is the buffer's real order, so the mapping is computed again from it.
    """
    alignment_paddings = optim_sd.get(PARAM_ALIGNMENT_PADDINGS)
    mappings = []
    for group_id, saved in enumerate(param_slice_mappings):
        if alignment_paddings and any(alignment_paddings[group_id]):
            mappings.append(saved)  # with alignment padding the real offsets were always used
            continue
        partition_count = optim_sd[PARTITION_COUNT]
        if isinstance(partition_count, (list, tuple)):
            partition_count = partition_count[group_id]
        if dp_degree % partition_count != 0:
            raise RuntimeError(f"ZeRO DP degree {dp_degree} is not divisible by the {partition_count} partitions of "
                               f"optimizer group {group_id}.")
        # An expert group is partitioned over the ranks that hold the same experts, see _autoep_zero12_dp_ranks().
        if use_data_before_expert_parallel:
            partition_index = dp_index % partition_count
        else:
            partition_index = dp_index // (dp_degree // partition_count)
        # The model file has the order of another run if the client state that load_checkpoint() returned was saved.
        flat_order = flat_orders[group_id]
        parameter_order = _undo_round_robin(flat_order, partition_count)
        if dict(saved) != _slice_mapping_of_partition(parameter_order, partition_index, partition_count):
            raise RuntimeError(f"The saved mapping of optimizer group {group_id} on dp {dp_index} does not match "
                               f"the {PARAM_SHAPES} in the model file, so the order of the flat buffer is unknown.")
        mappings.append(_slice_mapping_of_partition(flat_order, partition_index, partition_count))
    return mappings


def extract_zero_shards(dir,
                        ds_checkpoint,
                        indices_3D,
                        pointers=False,
                        round_robin_flat_orders=None,
                        use_data_before_expert_parallel=False):
    """``pointers``: leave the fp32 and Adam fragments in the shard file and write a pointer file for each instead (see
    ``aio_io.write_pointers``), which only a conversion that uses DeepNVMe reads. Fragments of tensors that cannot be
    located in the file are written as usual.

    ``round_robin_flat_orders``: for each model file in the order of its rank, the parameter order of the flat buffers if
    the checkpoint was saved with round_robin_gradients (see ``_round_robin_slice_mappings``), else None."""
    pp_index, tp_index, dp_index = indices_3D
    _t = {"start": time.perf_counter()}
    _cpu0 = os.times()
    sd = ds_checkpoint.get_zero_checkpoint_state(pp_index=pp_index, tp_index=tp_index, dp_index=dp_index)
    _t["load"] = time.perf_counter()

    optim_sd = sd[OPTIMIZER_STATE_DICT]
    param_slice_mappings = optim_sd[PARAM_SLICE_MAPPINGS]
    # The ranks are pp-major, see _convert().
    flat_orders = round_robin_flat_orders[pp_index * ds_checkpoint.tp_degree +
                                          tp_index] if round_robin_flat_orders else None
    if flat_orders is not None and SLICE_MAPPINGS_FOLLOW_FLAT_BUFFER not in optim_sd:
        param_slice_mappings = _round_robin_slice_mappings(param_slice_mappings, flat_orders, optim_sd, dp_index,
                                                           ds_checkpoint.dp_degree, use_data_before_expert_parallel)
    universal_checkpoint_info = ds_checkpoint.get_checkpoint_info(UNIVERSAL_CHECKPOINT_INFO)
    pipeline_replicated_params = universal_checkpoint_info.get(PIPELINE_REPLICATED_PARAMETER_PATTERNS, [])

    # dict of this rank's optimizer state, keyed by the saved group (param) id
    state_groups = optim_sd[BASE_OPTIMIZER_STATE]["state"]
    # list indexed by group id
    fp32_groups = optim_sd[SINGLE_PARTITION_OF_FP32_GROUPS]

    # Offsets of the flat tensors in the shard file, for the pointer files.
    aio_offsets, aio_file = {}, None
    if pointers:
        try:
            files = ds_checkpoint.get_zero_files(pp_index, tp_index, dp_index)
            if len(files) == 1:
                aio_file, file_size = files[0], os.path.getsize(files[0])
                base = aio_io.mapping_base(aio_file)
                for group_id, fp32_group in enumerate(fp32_groups):
                    group_state = state_groups.get(group_id, {})
                    for state_key, tensor in (("fp32", fp32_group), ("exp_avg", group_state.get("exp_avg")),
                                              ("exp_avg_sq", group_state.get("exp_avg_sq"))):
                        if tensor is None:
                            continue
                        offset = aio_io.tensor_file_offset(aio_file, tensor, base, file_size)
                        if offset is not None:
                            aio_offsets[(group_id, state_key)] = offset
        except Exception as e:
            print(
                f"[universal checkpoint] locating tensors in the shard failed ({type(e).__name__}: {e}); writing "
                f"the fragments",
                flush=True)
            aio_offsets = {}
    pointer_items = []  # (file offset, nbytes, output path, flat tensor, param name, fragment start, numel, state key)
    _t["locate"] = time.perf_counter()

    # The names each of this rank's optimizer groups holds, so the loaders can match groups by membership.
    group_param_names = {}
    # Every group has fp32 weights, but Adam state exists only after the first step, and only on a rank that owns
    # a fragment of the group -- e.g. not on the wider of several DP ranks for a group whose parameter is one
    # element. Such a group is missing from state_groups, so only fp32 is written for it.
    for param_group_id, fp32_group in enumerate(fp32_groups):
        flat_state = dict(fp32=fp32_group)
        group_state = state_groups.get(param_group_id, {})
        if group_state and not {"exp_avg", "exp_avg_sq"}.issubset(group_state):
            raise ValueError(f"Cannot convert optimizer group {param_group_id} with state {list(group_state)}: "
                             "expected both Adam moments or an empty state.")
        for state_key in ("exp_avg", "exp_avg_sq", "step"):
            if state_key in group_state:
                flat_state[state_key] = group_state[state_key]

        group_names = []
        group_param_names[param_group_id] = group_names
        for name, fragment_mapping in param_slice_mappings[param_group_id].items():
            if pp_index > 0 and any(re.match(pattern, name) for pattern in pipeline_replicated_params):
                # Skip tied weights that are replicated in first and last pp stages
                continue
            group_names.append(name)

            for state_key in flat_state.keys():
                if (param_group_id, state_key) in aio_offsets and fragment_mapping.numel > 0:
                    path = _fragment_path(dir, tp_index, dp_index, state_key, name)
                    pointer_items.append((aio_offsets[(param_group_id, state_key)] + fragment_mapping.start * 4,
                                          fragment_mapping.numel * 4, path, flat_state[state_key], name,
                                          fragment_mapping.start, fragment_mapping.numel, state_key))
                    continue
                dump_param_fragment(dir, tp_index, dp_index, state_key, flat_state[state_key], name,
                                    fragment_mapping.start, fragment_mapping.numel)

    _t["general"] = time.perf_counter()
    if pointer_items:
        try:  # the later stages read these fragments from the shard (see aio_io.read_fragments)
            aio_io.write_pointers(aio_file, [item[:3] for item in pointer_items])
        except Exception as e:
            print(
                f"[universal checkpoint] fragment pointers not written ({type(e).__name__}: {e}); "
                f"writing the fragments",
                flush=True)
            for _, _, _, flat, name, start, numel, state_key in pointer_items:
                dump_param_fragment(dir, tp_index, dp_index, state_key, flat, name, start, numel)
    _end, _cpu1 = time.perf_counter(), os.times()
    print(
        f"[universal checkpoint] extract shard timing pid {os.getpid()} dp {dp_index}: total {_end - _t['start']:.1f}s | "
        f"load shard state {_t['load'] - _t['start']:.1f} | locate tensors in file {_t['locate'] - _t['load']:.1f} | "
        f"general path items {_t['general'] - _t['locate']:.1f} | pointer files {_end - _t['general']:.1f} | "
        f"process cpu user={_cpu1.user - _cpu0.user:.1f}s sys={_cpu1.system - _cpu0.system:.1f}s",
        flush=True)
    return pp_index, optim_sd[BASE_OPTIMIZER_STATE][PARAM_GROUPS], group_param_names


def _zero3_flat_state(optim_sd, sub_group_id):
    flat_state = {"fp32": optim_sd["fp32_flat_groups"][sub_group_id]}
    # Adam creates moments lazily. Only a completely empty state can omit them for all sub-groups.
    state = optim_sd[OPTIMIZER_STATE_DICT]["state"]
    if state:
        group = state[sub_group_id]
        flat_state["exp_avg"] = group["exp_avg"]
        flat_state["exp_avg_sq"] = group["exp_avg_sq"]
    return flat_state


def extract_zero_shards_stage3(optim_files_grid,
                               param_shapes_grid,
                               dp_degree,
                               temp_dir,
                               indices,
                               exclude_param_names=None):
    # indices is a (tp_index, dp_index) work item. With AutoTP the optimizer files
    # span a (tp, dp) grid; each holds the ZeRO-DP partition of one tensor-parallel
    # shard, so fragments must be dumped under the real tp_index (not 0) to allow the
    # TP-aware merge to reassemble the full parameter afterwards.
    tp_index, dp_index = indices
    exclude_param_names = exclude_param_names or set()
    optim_file = optim_files_grid[tp_index][dp_index]
    state_dict = torch_load_mmap(optim_file, map_location='cpu', weights_only=False)
    optim_sd = state_dict[OPTIMIZER_STATE_DICT]
    partition_groups = optim_sd.get('ds_zero_partition_groups') or []

    # param_shapes are per tensor-parallel rank (the TP shard shapes), since each TP
    # rank stores the shapes of its own shard in its model_states file.
    param_shapes = param_shapes_grid[tp_index]

    for idx, sub_group_shape in enumerate(param_shapes):
        flat_state = _zero3_flat_state(optim_sd, idx)
        partition_metadata = partition_groups[idx] if idx < len(partition_groups) else {}
        partition_count = partition_metadata.get('partition_count', dp_degree)
        partition_rank = partition_metadata.get('partition_rank', dp_index)
        offset = 0
        for name, shape in sub_group_shape.items():
            unpartitioned_numel = _shape_numel(shape)
            partitioned_numel, _ = _zero_partitioned_param_info(unpartitioned_numel, partition_count)
            padding_free_numel = max(0, min(partitioned_numel,
                                            unpartitioned_numel - partition_rank * partitioned_numel))
            if name not in exclude_param_names:
                for state_key in flat_state.keys():
                    dump_param_fragment(temp_dir, tp_index, dp_index, state_key, flat_state[state_key], name, offset,
                                        padding_free_numel)
            offset += partitioned_numel
    if param_shapes:
        return bool(optim_sd[OPTIMIZER_STATE_DICT]["state"])


cnt = 0


def dp_index_to_str(dp_index):
    return f"{dp_index:0>2d}"


def dump_param_fragment(dir, tp_index, dp_index, state_name, state_flat_tensor, param_name, offset, numel):

    global cnt  # temp hack

    param_base_path = os.path.join(dir, param_name, str(tp_index))
    os.makedirs(param_base_path, exist_ok=True)

    cnt += 1

    path = os.path.join(param_base_path, f"{state_name}.{dp_index_to_str(dp_index)}")

    # State might be a python int or a tensor
    if state_name != "step" and torch.is_tensor(state_flat_tensor):
        state_flat_tensor = state_flat_tensor.narrow(0, offset, numel).clone()
    _save_checkpoint(path, state_flat_tensor)


def _load_fragments(paths):
    """The fragment tensors in ``paths``. Pointer files are read from their shards with DeepNVMe,
    as views of a page-locked buffer that the next read reuses: callers copy them (``torch.cat``) before reading more."""
    pointers = [aio_io.read_pointer(p) if aio_io.enabled() else None for p in paths]
    if not any(pointers):
        return [torch_load_mmap(p, weights_only=False) for p in paths]
    read = iter(aio_io.read_fragments([info for info in pointers if info is not None]))
    return [torch_load_mmap(p, weights_only=False) if info is None else next(read) for p, info in zip(paths, pointers)]


def _save_universal(file_path, chkpt_sd):
    """``_save_checkpoint`` through DeepNVMe when the conversion uses it (see ``aio_io.save``)."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    aio_io.save(chkpt_sd, file_path)


def _save_fp32_copy(tensor, path, model_file):
    """``torch.save({PARAM: tensor.float()}, path)`` for a tensor of the memory-mapped ``model_file``. With
    DeepNVMe the tensor is read from the file rather than through its mapping."""
    if not aio_io.enabled():
        torch.save({PARAM: tensor.float()}, path)
    elif tensor.dtype == torch.float32:  # .float() is the tensor itself, whose whole storage torch.save writes
        aio_io.save({PARAM: tensor}, path, src_path=model_file)
    else:
        staged = aio_io.read_tensors([tensor], model_file)[0]
        aio_io.save({PARAM: (tensor if staged is None else staged).float()}, path)


def _merge_zero_shards(param_base_path, state, tp_degree, slice_shapes=None):
    # slice_shapes, when provided, is a per-tp list of shapes (one entry per tp_index) so
    # that uneven TP shards -- e.g. a partition dim not divisible by tp_degree, or uneven
    # GQA sub-params -- reshape to the correct per-rank shape instead of a single shape
    # taken from one rank. None keeps each merged fragment flat.
    slices = []
    empty_tp_indices = []
    for tp_index in range(tp_degree):
        prefix_path = os.path.join(param_base_path, str(tp_index), f"{state}")
        paths = glob.glob(f"{glob.escape(prefix_path)}.*")

        if len(paths) == 0:
            # A rank holding none of an uneven parameter writes no fragment at all. Record the
            # gap so it can be filled below, because callers pair slices with per-rank shard
            # widths by position and a hole would shift every later rank onto the wrong widths.
            empty_tp_indices.append((tp_index, len(slices)))
            continue

        pattern = re.compile(f"{re.escape(prefix_path)}\\.([0-9]+)")
        dp_indices = set()
        for p in paths:
            m = pattern.match(p)
            if m:
                dp_indices.add(int(m.group(1)))
            else:
                raise ValueError(f"Cannot parse dp_rank from {p}")

        paths = [f"{prefix_path}.{dp_index_to_str(dp_index)}" for dp_index in sorted(list(dp_indices))]
        shards = _load_fragments(paths) if state != "step" else [torch_load_mmap(p, weights_only=False) for p in paths]

        if state == "step":
            assert all(v == shards[0] for v in shards), "All shards must have the same step value"
            slice = shards[0]
        else:
            if slice_shapes is None:
                slice = torch.cat(shards, dim=0)
            else:
                slice = torch.cat(shards, dim=0).reshape(slice_shapes[tp_index])

        slices.append(slice)

    # Only a recorded per-rank shape can describe the missing slice, and only tensor states can
    # stand in for it, so leave step and shape-less merges as they are.
    if empty_tp_indices and slice_shapes is not None and slices and torch.is_tensor(slices[0]):
        for tp_index, position in reversed(empty_tp_indices):
            missing_shape = slice_shapes[tp_index]
            # A rank that owns real elements but wrote no fragment means the extraction lost
            # data, which a zero-sized placeholder would hide.
            assert math.prod(missing_shape) == 0, (
                f"No fragment files for tp rank {tp_index} of a parameter whose recorded shape "
                f"{tuple(missing_shape)} is not empty.")
            slices.insert(position, torch.empty(missing_shape, dtype=slices[0].dtype))

    return slices


def merge_tp_slices(uc_info, dir, slice_dir, tp_degree, name_and_shapes):

    name, per_tp_shapes = name_and_shapes
    slice_base_path = os.path.join(slice_dir, name)
    param_base_path = os.path.join(dir, name)

    universal_checkpoint_info = uc_info
    replicated_parameters = universal_checkpoint_info.get(TP_REPLICATED_PARAMETER_PATTERNS, [])
    parameters_to_average = universal_checkpoint_info.get(PARAMETER_TO_AVERAGE_PATTERNS, [])
    parameters_with_row_parallelism = universal_checkpoint_info.get(PARAMETER_WITH_ROW_PARALLELISM_PATTERNS, [])
    vocabulary_parameters = universal_checkpoint_info.get(VOCABULARY_PARAMETER_PATTERNS, [])
    parameters_with_2_sub_params_cat_dim_0 = universal_checkpoint_info.get(PARAMETER_WITH_2_SUB_PARAMS_CAT_DIM_0, [])
    parameter_with_sub_params = universal_checkpoint_info.get(PARAMETER_WITH_SUB_PARAMS, [])
    sub_param_shard_widths = universal_checkpoint_info.get(SUB_PARAM_SHARD_WIDTHS, {})
    affine_map_info = universal_checkpoint_info.get(AFFINE_MAP, {})
    affine_map_version = affine_map_info.get(AFFINE_MAP_VERSION, AFFINE_MAP_FORMAT_VERSION)
    if affine_map_version > AFFINE_MAP_FORMAT_VERSION:
        raise RuntimeError(
            f"Checkpoint records affine map format version {affine_map_version}, but this DeepSpeed understands "
            f"up to {AFFINE_MAP_FORMAT_VERSION}. Reading it could misinterpret fields added since.")
    affine_params = affine_map_info.get(AFFINE_MAP_PARAMS, {})
    uc_version = universal_checkpoint_info.get(UNIVERSAL_CHECKPOINT_VERSION_KEY, 0.0)

    unmatched_patterns = set(replicated_parameters + parameters_to_average + parameters_with_row_parallelism +
                             vocabulary_parameters + parameters_with_2_sub_params_cat_dim_0)
    unmatched_patterns.update(chain.from_iterable(SubparamShape(**s).patterns for s in parameter_with_sub_params))

    def get_matched_pattern(patterns_, name_):
        matched_ = [pattern_ for pattern_ in patterns_ if re.match(pattern_, name_)]
        assert len(matched_) <= 1, f'Got more than one matching patterns={matched_} for {name_}'
        if matched_:
            pattern_ = matched_[0]
            unmatched_patterns.discard(pattern_)
            return pattern_
        return None

    def get_matched_sub_params_pattern(name_):
        for subparam_shape_dict in parameter_with_sub_params:
            subparam_shape = SubparamShape(**subparam_shape_dict)
            for pattern_ in subparam_shape.patterns:
                if re.match(pattern_, name_):
                    unmatched_patterns.discard(pattern_)
                    return subparam_shape, pattern_
        return None, None

    def get_matched_affine_map(name_):
        """An affine map describes the layout geometrically, so it needs no category.

        Its patterns are a separate namespace from the category lists, and are not part of
        `unmatched_patterns`: a map covers only the parameters it was written for, and the
        rest still take the branches below.
        """
        matched_ = [pattern_ for pattern_ in affine_params if re.match(pattern_, name_)]
        assert len(matched_) <= 1, f'Got more than one matching affine map patterns={matched_} for {name_}'
        return ParamAffineMap.from_dict(affine_params[matched_[0]]) if matched_ else None

    def consume_superseded_patterns(name_):
        """Mark the category patterns for this parameter as used.

        A checkpoint carrying an affine map also carries the category patterns, so an older
        converter can still read it. This converter prefers the map and never consults those
        branches, which would otherwise leave their patterns looking unused and fail the
        strict check. They are superseded here, not unused.
        """
        for patterns_ in (replicated_parameters, parameters_to_average, parameters_with_row_parallelism,
                          vocabulary_parameters, parameters_with_2_sub_params_cat_dim_0):
            get_matched_pattern(patterns_, name_)
        get_matched_sub_params_pattern(name_)

    matched_affine_map = get_matched_affine_map(name)
    if matched_affine_map is not None:
        consume_superseded_patterns(name)
    matched_sub_params_shape, matched_sub_params_pattern = get_matched_sub_params_pattern(name)

    step_merged = _merge_zero_shards(slice_base_path, "step", tp_degree, per_tp_shapes)
    step_path = os.path.join(param_base_path, "step.pt")
    if step_merged:
        _save_universal(step_path, step_merged[0])
    elif os.path.exists(step_path):
        # Left by an earlier conversion into this folder; it would attach that run's history to these weights.
        os.remove(step_path)

    # How a piece's scale applies to each state. Scaling a parameter by `s` scales its
    # gradient by `1 / s`, so Adam's first moment carries the inverse and its second moment
    # the inverse square. Using the parameter's factor for all three would corrupt the
    # optimizer state and change the trajectory after a resume.

    for state in ("fp32", "exp_avg", "exp_avg_sq"):
        slices = _merge_zero_shards(slice_base_path, state, tp_degree, per_tp_shapes)
        final_path = os.path.join(param_base_path, f"{state}.pt")

        if not slices:
            # ZeRO creates Adam state only on the first step, and none for parameters that never
            # received a gradient, so there may be nothing to merge for this state. A file left by an
            # earlier conversion into this folder would pass as this run's state.
            if os.path.exists(final_path):
                os.remove(final_path)
            continue

        ckpt_dict = {}
        if matched_affine_map is not None:
            # The pieces say where every element of the parameter lives, so none of the
            # category branches below are consulted. This branch only decides `param`; it
            # writes none of the per-category keys those branches add to `ckpt_dict`,
            # because the geometry is what a restoring job needs and it is not tied to a
            # category.
            param = matched_affine_map.rebuild(dict(enumerate(slices)), SCALE_POWER_BY_STATE[state])
        elif get_matched_pattern(replicated_parameters, name):
            if len(slices) > 1:
                assert all([slices[0].equal(other_slice) for other_slice in slices[1:]])
            param = slices[0]
        elif get_matched_pattern(parameters_to_average, name):
            param = sum(slices) / len(slices)
        elif get_matched_pattern(parameters_with_2_sub_params_cat_dim_0, name):
            cat_dim = 0
            chunked_slices = [torch.chunk(s, 2, dim=cat_dim) for s in slices]
            merged_chunks_0 = torch.cat([s[0] for s in chunked_slices], dim=cat_dim)
            merged_chunks_1 = torch.cat([s[1] for s in chunked_slices], dim=cat_dim)
            param = torch.cat([merged_chunks_0, merged_chunks_1], dim=cat_dim)
            ckpt_dict[CAT_DIM] = cat_dim
            ckpt_dict[PARAM_N_SUB_PARAMS] = 2
        elif matched_sub_params_shape:
            partition_dim = matched_sub_params_shape.partition_dim

            sub_dim_spec = matched_sub_params_shape.shape[partition_dim]
            if uc_version >= 0.4:
                sub_dim_sizes = sub_dim_spec
                normalized_subparam_shape = matched_sub_params_shape
                # This process cannot recompute the widths: the head counts that decide them live
                # in the model config, not in the checkpoint.
                assert matched_sub_params_pattern in sub_param_shard_widths, (
                    f"Universal checkpoint version {uc_version} records no {SUB_PARAM_SHARD_WIDTHS} for {name}, "
                    f"whose pattern {matched_sub_params_pattern} declares sub-parameters.")
                shard_widths = sub_param_shard_widths[matched_sub_params_pattern]
            else:
                # Metadata written before UCP version 0.4 used a scalar at partition_dim as the
                # number of equal sub-parameters (for example shape=(3, -1) for fused QKV). Newer
                # metadata publishes their physical widths as a tuple. Recover the old
                # representation before applying divisibility checks.
                if isinstance(sub_dim_spec, tuple):
                    sub_dim_sizes = sub_dim_spec
                    normalized_subparam_shape = matched_sub_params_shape
                else:
                    num_sub_params = sub_dim_spec
                    assert all(tp_slice.dim() > partition_dim for tp_slice in slices), (
                        f"Legacy sub-parameter metadata for {name} needs per-rank shapes to recover its "
                        f"sub-parameter widths, but the merged slices are flat.")
                    full_partition_size = sum(tp_slice.shape[partition_dim] for tp_slice in slices)
                    assert num_sub_params > 0 and full_partition_size % num_sub_params == 0, (
                        f"Legacy sub-parameter count {num_sub_params} for {name} does not evenly divide its full "
                        f"partition dimension {full_partition_size}.")
                    sub_dim_size = full_partition_size // num_sub_params
                    sub_dim_sizes = (sub_dim_size, ) * num_sub_params
                    normalized_shape = list(matched_sub_params_shape.shape)
                    normalized_shape[partition_dim] = sub_dim_sizes
                    normalized_subparam_shape = SubparamShape(patterns=matched_sub_params_shape.patterns,
                                                              shape=tuple(normalized_shape),
                                                              partition_dim=partition_dim)

                # Such a checkpoint records no widths and could only have been split evenly.
                # Assuming an even split for an uneven sub-parameter shifts every offset and
                # silently drops the tail, so refuse rather than write a wrong checkpoint.
                uneven_sizes = [size for size in sub_dim_sizes if size % tp_degree != 0]
                assert not uneven_sizes, (
                    f"Sub-parameter sizes {uneven_sizes} of {name} are not divisible by tp_degree {tp_degree}, "
                    f"and universal checkpoint version {uc_version} predates {SUB_PARAM_SHARD_WIDTHS}, so its "
                    "uneven layout cannot be reconstructed.")
                shard_widths = [[size // tp_degree] * tp_degree for size in sub_dim_sizes]

            assert len(shard_widths) == len(sub_dim_sizes), (
                f"Got {len(shard_widths)} shard width entries for {len(sub_dim_sizes)} sub-parameters of {name}.")
            for sub_dim_size, widths in zip(sub_dim_sizes, shard_widths):
                assert len(widths) == tp_degree, (
                    f"Sub-parameter of size {sub_dim_size} in {name} has {len(widths)} shard widths, expected "
                    f"one per tp rank ({tp_degree}).")
                assert sum(widths) == sub_dim_size, (
                    f"Shard widths {list(widths)} for a sub-parameter of {name} sum to {sum(widths)}, expected "
                    f"{sub_dim_size}.")

            logical_shape = [sum(d) if isinstance(d, tuple) else d for d in matched_sub_params_shape.shape]
            logical_shape[partition_dim] = sum(sub_dim_sizes)
            # A rank that holds none of an uneven sub-parameter has an empty slice, and an empty
            # slice cannot infer a placeholder dimension. Resolve the view spec up front, from
            # the full parameter, so every rank reshapes against concrete sizes.
            logical_shape = _resolve_logical_shape(logical_shape, sum(s.numel() for s in slices), name)
            rank_views = []
            for tp_index, tp_slice in enumerate(slices):
                # Every rank holds one piece of each sub-parameter, so its own widths give its shape.
                rank_shape = list(logical_shape)
                rank_shape[partition_dim] = sum(widths[tp_index] for widths in shard_widths)
                # The widths describe how this rank's slice was cut, so they must account for exactly
                # the elements it holds. A mismatch means the metadata describes a different parameter.
                assert math.prod(rank_shape) == tp_slice.numel(), (
                    f"tp rank {tp_index} of {name} holds {tp_slice.numel()} elements, but its recorded "
                    f"shard widths describe a shape of {tuple(rank_shape)}.")
                rank_views.append(tp_slice.view(rank_shape))

            merged_chunks = []
            offsets = [0] * len(rank_views)
            for widths in shard_widths:
                pieces = []
                for tp_index, rank_view in enumerate(rank_views):
                    pieces.append(rank_view.narrow(partition_dim, offsets[tp_index], widths[tp_index]))
                    offsets[tp_index] += widths[tp_index]
                merged_chunks.append(torch.cat(pieces, dim=partition_dim))
            param = torch.cat(merged_chunks, dim=partition_dim)
            ckpt_dict[SUB_PARAM_SHAPE] = normalized_subparam_shape
        else:
            cat_dim = 1 if get_matched_pattern(parameters_with_row_parallelism, name) else 0
            if len(slices) == 1:
                # cat rejects a 0-D tensor, such as a scalar parameter.
                param = slices[0]
            else:
                param = torch.cat(slices, dim=cat_dim)
            ckpt_dict[CAT_DIM] = cat_dim

        if get_matched_pattern(vocabulary_parameters, name):
            # A map already rebuilds the tensor at its own size, while original_vocab_size is the first
            # vocabulary tensor's: an untied input embedding and output head may have different vocabularies.
            if matched_affine_map is None:
                # strip padding
                original_vocab_size = universal_checkpoint_info['original_vocab_size']
                param = param[:original_vocab_size, :]
            ckpt_dict[VOCAB_TENSOR] = True

        ckpt_dict[PARAM] = param
        _save_universal(final_path, ckpt_dict)

    return unmatched_patterns


def _resolve_logical_shape(logical_shape, total_numel, name):
    """Replace any placeholder dimension in a sub-parameter view spec with its real size."""
    placeholders = [idx for idx, dim in enumerate(logical_shape) if dim is not None and dim < 0]
    if not placeholders:
        return logical_shape
    assert len(placeholders) == 1, (
        f"Sub-parameter shape {logical_shape} of {name} has {len(placeholders)} placeholder dimensions, "
        "so it cannot be resolved.")
    known_product = 1
    for idx, dim in enumerate(logical_shape):
        if idx not in placeholders:
            known_product *= dim
    assert known_product > 0 and total_numel % known_product == 0, (
        f"Sub-parameter shape {logical_shape} of {name} cannot be resolved for a parameter with "
        f"{total_numel} elements.")
    resolved = list(logical_shape)
    resolved[placeholders[0]] = total_numel // known_product
    return resolved


def merge_zero3_slices(dp_degree, dir, slice_dir, name):
    slice_base_path = os.path.join(slice_dir, name)
    param_base_path = os.path.join(dir, name)

    for state in ("fp32", "exp_avg", "exp_avg_sq"):
        slices = _merge_zero_shards(slice_base_path, state, 1)
        if not slices and state != "fp32":
            continue
        final_path = os.path.join(param_base_path, f"{state}.pt")
        _save_checkpoint(final_path, slices[0])


def _init_worker(aio_settings):
    aio_io.configure(**aio_settings)


def _do_parallel_work(do_work, work_chunks, num_workers):
    results = []
    if num_workers > 1:
        # A worker started with spawn or forkserver does not inherit the I/O this conversion chose (see _choose_io).
        with ProcessPoolExecutor(max_workers=num_workers, initializer=_init_worker,
                                 initargs=(aio_io.settings(), )) as executor:
            future_list = [executor.submit(do_work, work) for work in work_chunks]
            for f in tqdm.tqdm(future_list):
                results.append(f.result())
    else:
        # No parallel pass for unit testing
        # We can't create child processes in tests
        for work in tqdm.tqdm(work_chunks):
            results.append(do_work(work))
    return results


def _extract_zero_shard_files(args, ds_checkpoint, temp_dir, pointers=False, use_data_before_expert_parallel=False):
    _3d_range_list = list(
        itertools.product(range(ds_checkpoint.pp_degree), range(ds_checkpoint.tp_degree),
                          range(ds_checkpoint.dp_degree)))

    # The model files are listed as text, where rank 100 comes before rank 11; the ZeRO files are ordered by number.
    model_files = sorted(ds_checkpoint.model_state_metadata, key=lambda item: natural_keys(item[0]))
    do_work = partial(extract_zero_shards,
                      temp_dir,
                      ds_checkpoint,
                      pointers=pointers,
                      round_robin_flat_orders=[metadata[ROUND_ROBIN_FLAT_ORDER] for _, metadata in model_files],
                      use_data_before_expert_parallel=use_data_before_expert_parallel)
    return _do_parallel_work(do_work, _3d_range_list, args.num_extract_workers)


def _extract_zero_shard_files_stage3(args,
                                     optim_files_grid,
                                     param_shapes_grid,
                                     dp_degree,
                                     tp_degree,
                                     temp_dir,
                                     exclude_param_names=None):
    work_items = [(tp_index, dp_index) for tp_index in range(tp_degree) for dp_index in range(dp_degree)]
    do_work = partial(extract_zero_shards_stage3,
                      optim_files_grid,
                      param_shapes_grid,
                      dp_degree,
                      temp_dir,
                      exclude_param_names=exclude_param_names)
    has_state = _do_parallel_work(do_work, work_items, args.num_extract_workers)
    if True in has_state and False in has_state:
        raise ValueError("ZeRO-3 optimizer state is empty on only some checkpoint ranks.")


def _merge_tp_slice_files(args, uc_info, tp_degree, slice_shapes, temp_dir, exclude_param_names=None):
    exclude_param_names = exclude_param_names or set()
    zero_output_folder = os.path.join(args.output_folder, "zero")
    do_work = partial(merge_tp_slices, uc_info, zero_output_folder, temp_dir, tp_degree)
    merge_shapes = [(name, shape) for name, shape in slice_shapes.items() if name not in exclude_param_names]
    unmatched_patterns_lists = _do_parallel_work(do_work, merge_shapes, args.num_merge_workers)
    if not unmatched_patterns_lists:
        return

    # verify that all patterns were used
    # if a pattern was not used by any of the workers, then it was not used at all -> assert/alert
    sets = [set(lst) for lst in unmatched_patterns_lists]
    unmatched_patterns = list(set.intersection(*sets))
    # A pattern for a parameter merged elsewhere (AutoEP experts) has nothing to match here.
    unmatched_patterns = [
        pattern for pattern in unmatched_patterns if not any(re.match(pattern, name) for name in exclude_param_names)
    ]
    if args.strict:
        assert not unmatched_patterns, f'Unused patterns={unmatched_patterns} while merging tp slices'
    elif unmatched_patterns:
        print(f'Warning: Unused patterns={unmatched_patterns} while merging tp slices')


def _merge_zero3_slice_files(args, param_keys, dp_degree, temp_dir):
    zero_output_folder = os.path.join(args.output_folder, "zero")
    do_work = partial(merge_zero3_slices, dp_degree, zero_output_folder, temp_dir)
    _do_parallel_work(do_work, param_keys, args.num_merge_workers)


def _zero_partitioned_param_info(unpartitioned_numel, world_size):
    remainder = unpartitioned_numel % world_size
    padding_numel = (world_size - remainder) if remainder else 0
    partitioned_numel = math.ceil(unpartitioned_numel / world_size)
    return partitioned_numel, padding_numel


def _shape_numel(shape):
    if hasattr(shape, "numel"):
        return shape.numel()
    return math.prod(shape)


def _zero3_tp_dp_ranks_from_file(path):
    # A ZeRO-3 checkpoint file is named zero_pp_rank_{dp_rank}_mp_rank_{tp_rank}_*.
    # Under AutoTP, the mp_rank enumerates tensor-parallel ranks and the pp_rank
    # enumerates the ZeRO data-parallel partition ranks, so both dimensions must be
    # recovered to reassemble a full parameter.
    match = re.search(r'(?:bf16_)?zero_pp_rank_([0-9]+)_mp_rank_([0-9]+)', os.path.basename(path))
    if match is None:
        raise ValueError(f"Cannot parse ZeRO-3 tp/dp ranks from checkpoint file name: {path}")
    return int(match.group(2)), int(match.group(1))  # (tp_rank, dp_rank)


def _build_zero3_rank_grid(files):
    # Group files into grid[tp_rank][dp_rank] = path and infer tp/dp degrees.
    # Returns (grid_as_list_of_lists, tp_degree, dp_degree) and validates that the
    # grid is complete (every (tp, dp) pair present), which catches corruption that
    # would otherwise silently produce incomplete weights during conversion.
    grid = {}
    for path in files:
        tp_rank, dp_rank = _zero3_tp_dp_ranks_from_file(path)
        grid.setdefault(tp_rank, {})[dp_rank] = path
    tp_degree = max(grid) + 1
    dp_degree = max(max(dp_map) for dp_map in grid.values()) + 1
    for tp_rank in range(tp_degree):
        for dp_rank in range(dp_degree):
            if tp_rank not in grid or dp_rank not in grid[tp_rank]:
                raise RuntimeError(f"Missing ZeRO-3 checkpoint file for tp_rank={tp_rank}, dp_rank={dp_rank}")
    return [[grid[tp_rank][dp_rank] for dp_rank in range(dp_degree)]
            for tp_rank in range(tp_degree)], tp_degree, dp_degree


def _get_autoep_metadata(model_state):
    autoep_metadata = model_state.get(AUTOEP_LAYERS_KEY)
    if autoep_metadata is None:
        autoep_metadata = model_state.get(AUTOEP_LAYERS_KEY_LEGACY)
    return autoep_metadata


def _uses_zero3_partitioned_autoep_metadata(autoep_metadata):
    if not isinstance(autoep_metadata, list):
        return False
    _validate_zero3_partitioned_autoep_metadata(autoep_metadata, require_partitioned=False)
    return any(is_autoep_zero3_partitioned_entry(entry) for entry in autoep_metadata)


def _validate_zero3_partitioned_autoep_metadata(autoep_metadata, require_partitioned=True):
    validate_autoep_zero3_partitioned_metadata(autoep_metadata,
                                               require_partitioned=require_partitioned,
                                               version_context="This converter")


def _autoep_expert_param_info(autoep_metadata):
    info = {}
    if not isinstance(autoep_metadata, list):
        return info
    _validate_zero3_partitioned_autoep_metadata(autoep_metadata)
    for entry in autoep_metadata:
        if not isinstance(entry, dict):
            continue
        if not is_autoep_zero3_partitioned_entry(entry):
            continue
        prefix = entry.get('expert_key_prefix')
        if not prefix:
            continue
        for wname in ('w1', 'w2', 'w3'):
            info[f"{prefix}.{wname}"] = entry
    return info


def _autoep_expert_param_names_by_rank(model_files):
    """Return the AutoEP expert parameter names and each model-state file's AutoEP metadata.

    The metadata is keyed by ``(tp_rank, dp_rank)``, read from the file name
    ``zero_pp_rank_{dp_rank}_mp_rank_{tp_rank}``: under AutoEP + AutoTP folding the files of
    different tensor-parallel ranks share a data-parallel rank.
    """
    expert_param_names = set()
    metadata_by_rank = {}
    for model_file in model_files:
        rank = _zero3_tp_dp_ranks_from_file(model_file)
        model_state = torch_load_mmap(model_file, map_location=torch.device('cpu'), weights_only=False)
        autoep_metadata = _get_autoep_metadata(model_state)
        if autoep_metadata is not None:
            metadata_by_rank[rank] = autoep_metadata
            if _uses_zero3_partitioned_autoep_metadata(autoep_metadata):
                expert_param_names.update(_autoep_expert_param_info(autoep_metadata))
    return expert_param_names, metadata_by_rank


def _rank_map_from_files(files, description):
    # Keyed by (tp_rank, dp_rank): under AutoEP + AutoTP folding the files of different
    # tensor-parallel ranks share a data-parallel rank.
    rank_map = {}
    for path in files:
        rank = _zero3_tp_dp_ranks_from_file(path)
        if rank in rank_map:
            raise RuntimeError(f"Duplicate ZeRO rank {rank} in {description} files: "
                               f"{rank_map[rank]} and {path}")
        rank_map[rank] = path
    return rank_map


def _validate_zero3_model_optim_rank_sets(model_files, optim_files):
    model_rank_map = _rank_map_from_files(model_files, "model-state")
    optim_rank_map = _rank_map_from_files(optim_files, "optimizer-state")
    model_ranks = set(model_rank_map)
    optim_ranks = set(optim_rank_map)
    if model_ranks != optim_ranks:
        raise RuntimeError("ZeRO-3 checkpoint model/optimizer rank sets do not match: "
                           f"model_only={sorted(model_ranks - optim_ranks)}, "
                           f"optim_only={sorted(optim_ranks - model_ranks)}")
    if not model_ranks:
        raise RuntimeError("ZeRO-3 checkpoint has no model/optimizer rank files")
    return model_rank_map, optim_rank_map


def _validate_autoep_expert_shapes(model_states_by_rank, metadata_by_rank):
    for rank, autoep_metadata in metadata_by_rank.items():
        if not _uses_zero3_partitioned_autoep_metadata(autoep_metadata):
            continue
        expert_info = _autoep_expert_param_info(autoep_metadata)
        param_shapes = model_states_by_rank[rank][PARAM_SHAPES]
        zero_shape_names = {name for sub_group_shape in param_shapes for name in sub_group_shape}
        missing = set(expert_info) - zero_shape_names
        missing_nonempty = []
        for param_name in missing:
            layer_info = expert_info[param_name]
            placement = layer_info.get(AUTOEP_EXPERT_PLACEMENT)
            if placement is None:
                missing_nonempty.append(param_name)
                continue
            entries_by_rank = {entry[AUTOEP_PLACEMENT_RANK]: entry for entry in placement[AUTOEP_PLACEMENT_RANKS]}
            rank_entry = entries_by_rank[layer_info['ep_rank']]
            if rank_entry[AUTOEP_PLACEMENT_EXPERTS]:
                missing_nonempty.append(param_name)
        if missing_nonempty:
            raise RuntimeError(f"AutoEP expert parameters are missing from rank {rank} ZeRO param_shapes: "
                               f"{sorted(missing_nonempty)}")
        frozen_shapes = model_states_by_rank[rank].get('frozen_param_shapes') or {}
        frozen_experts = set(expert_info).intersection(frozen_shapes)
        if frozen_experts:
            raise RuntimeError("AutoEP frozen expert parameters cannot be converted from the ZeRO-3 "
                               f"partition-native format yet: {sorted(frozen_experts)}")


def _save_zero3_autoep_universal_tensor(output_dir, param_name, state_key, tensor, num_experts):
    param_dir = os.path.join(output_dir, "zero", param_name)
    os.makedirs(param_dir, exist_ok=True)
    _save_checkpoint(
        os.path.join(param_dir, f"{state_key}.pt"),
        {
            PARAM: tensor,
            CAT_DIM: 0,
            EP_IS_EXPERT_PARAM: True,
            EP_NUM_EXPERTS: num_experts,
        },
    )


def _rebuild_zero3_autoep_rank_tensors(ep_tensors, affine_map_or_placement, logical_shape, context):
    if affine_map_or_placement is None:
        return torch.cat([ep_tensors[rank] for rank in sorted(ep_tensors)], dim=0)

    if hasattr(affine_map_or_placement, 'shard_shapes'):
        affine_map = affine_map_or_placement
    else:
        affine_map = autoep_metadata_to_affine_map(
            {AUTOEP_EXPERT_PLACEMENT: affine_map_or_placement},
            logical_shape,
        )
    expected_ranks = set(affine_map.shard_shapes)
    actual_ranks = set(ep_tensors)
    unexpected_ranks = actual_ranks - expected_ranks
    missing_nonempty_ranks = {
        rank
        for rank in expected_ranks - actual_ranks if torch.Size(affine_map.shard_shapes[rank]).numel() != 0
    }
    if unexpected_ranks or missing_nonempty_ranks:
        raise RuntimeError(
            f"Incomplete AutoEP EP-rank tensors for {context}: got {sorted(actual_ranks)}, "
            f"expected nonempty ranks "
            f"{sorted(rank for rank in expected_ranks if torch.Size(affine_map.shard_shapes[rank]).numel())}.")
    for rank, tensor in ep_tensors.items():
        expected_shape = affine_map.shard_shapes[rank]
        if tuple(tensor.shape) != expected_shape:
            raise RuntimeError(f"AutoEP EP-rank tensor shape mismatch for {context}, rank {rank}: "
                               f"got {tuple(tensor.shape)}, expected {expected_shape}.")
    try:
        return affine_map.rebuild(ep_tensors)
    except ValueError as exc:
        raise RuntimeError(f"Failed to rebuild AutoEP universal tensor for {context}: {exc}") from exc


def _consolidate_zero3_autoep_expert_states(output_dir, model_files, optim_files):
    model_rank_map, optim_rank_map = _validate_zero3_model_optim_rank_sets(model_files, optim_files)
    model_states_by_rank = {
        rank: torch_load_mmap(model_file, map_location=torch.device('cpu'), weights_only=False)
        for rank, model_file in model_rank_map.items()
    }
    metadata_by_rank = {
        rank: _get_autoep_metadata(model_state)
        for rank, model_state in model_states_by_rank.items() if _get_autoep_metadata(model_state) is not None
    }
    _validate_autoep_expert_shapes(model_states_by_rank, metadata_by_rank)
    # Together the optimizer files hold every optimizer state of the model, more than one host holds for a large
    # model, so they are read one at a time and the expert fragments wait in files until every rank is read.
    fragment_dir = os.path.join(output_dir, "tmp", "autoep_expert_fragments")
    os.makedirs(fragment_dir, exist_ok=True)

    expert_fragments = {}
    num_experts_by_param = {}
    expected_dp_world_by_param_rank = {}
    expected_ep_ranks_by_param = {}
    placement_by_param = {}
    logical_shape_by_param = {}
    affine_map_by_param = {}

    for rank, model_state in model_states_by_rank.items():
        optim_file = optim_rank_map.get(rank)
        if optim_file is None:
            raise FileNotFoundError(f"Missing ZeRO optimizer checkpoint for rank {rank}")

        autoep_metadata = _get_autoep_metadata(model_state)
        if not _uses_zero3_partitioned_autoep_metadata(autoep_metadata):
            continue

        optim_state = torch_load_mmap(optim_file, map_location=torch.device('cpu'), weights_only=False)

        expert_info = _autoep_expert_param_info(autoep_metadata)
        param_shapes = model_state[PARAM_SHAPES]
        zero_optim_state = optim_state[OPTIMIZER_STATE_DICT]
        partition_groups = zero_optim_state.get('ds_zero_partition_groups') or []

        for sub_group_id, sub_group_shape in enumerate(param_shapes):
            flat_state = _zero3_flat_state(zero_optim_state, sub_group_id)
            # Expert sub-groups are partitioned over the expert-data-parallel group, not the dense one, so no
            # default can stand in for the recorded partition. Every partition-native AutoEP ZeRO-3 checkpoint
            # records it.
            partition_metadata = partition_groups[sub_group_id] if sub_group_id < len(partition_groups) else {}
            if 'partition_count' not in partition_metadata or 'partition_rank' not in partition_metadata:
                raise RuntimeError(f"ZeRO rank {rank} optimizer state has no ds_zero_partition_groups entry for "
                                   f"sub-group {sub_group_id}; cannot locate its AutoEP expert partitions.")
            partition_count = partition_metadata['partition_count']
            partition_rank = partition_metadata['partition_rank']

            offset = 0
            for param_name, shape in sub_group_shape.items():
                unpartitioned_numel = _shape_numel(shape)
                partitioned_numel, _ = _zero_partitioned_param_info(unpartitioned_numel, partition_count)
                padding_free_numel = max(
                    0, min(partitioned_numel, unpartitioned_numel - partition_rank * partitioned_numel))

                layer_info = expert_info.get(param_name)
                if layer_info is not None:
                    ep_rank = layer_info['ep_rank']
                    num_experts_by_param[param_name] = layer_info['num_experts']
                    placement = layer_info.get(AUTOEP_EXPERT_PLACEMENT)
                    if placement is not None:
                        try:
                            validate_autoep_placement_descriptor(placement)
                        except (TypeError, ValueError) as exc:
                            raise RuntimeError(f"Invalid AutoEP expert placement for {param_name}: {exc}") from exc
                        existing_placement = placement_by_param.setdefault(param_name, placement)
                        if existing_placement != placement:
                            raise RuntimeError(f"AutoEP expert placement disagrees across ranks for {param_name}.")
                        logical_shape = (layer_info['num_experts'], ) + tuple(shape)[1:]
                        existing_logical_shape = logical_shape_by_param.setdefault(param_name, logical_shape)
                        if existing_logical_shape != logical_shape:
                            raise RuntimeError(f"AutoEP expert logical shape disagrees across ranks for {param_name}: "
                                               f"{existing_logical_shape} != {logical_shape}.")
                        affine_map = autoep_metadata_to_affine_map(layer_info, logical_shape)
                        existing_map = affine_map_by_param.setdefault(param_name, affine_map)
                        if existing_map.to_dict() != affine_map.to_dict():
                            raise RuntimeError(f"AutoEP affine map disagrees across ranks for {param_name}.")
                        expected_shape = affine_map.shard_shapes.get(ep_rank)
                        if expected_shape is None or tuple(shape) != expected_shape:
                            raise RuntimeError(f"AutoEP expert shard shape mismatch for {param_name}, EP rank "
                                               f"{ep_rank}: got {tuple(shape)}, expected {expected_shape}.")
                    expected_dp_world_by_param_rank[(param_name,
                                                     ep_rank)] = layer_info['expert_data_parallel_world_size']
                    expected_ep_ranks_by_param[param_name] = (set(affine_map.shard_shapes) if placement is not None
                                                              else set(range(layer_info['ep_size'])))
                    for state_key, flat_tensor in flat_state.items():
                        if flat_tensor is None:
                            raise RuntimeError(f"Missing optimizer state '{state_key}' for AutoEP expert "
                                               f"parameter {param_name} on ZeRO rank {rank}")
                        # clone(): saving the narrowed view would write the whole flat tensor behind it.
                        fragment = flat_tensor.narrow(0, offset, padding_free_numel).clone()
                        # One directory per parameter and EP rank, created first, as for the dense fragments: a
                        # parameter name may contain "/" (a registered module name may).
                        fragment_param_dir = os.path.join(fragment_dir, param_name, f"ep{ep_rank}")
                        os.makedirs(fragment_param_dir, exist_ok=True)
                        fragment_path = os.path.join(fragment_param_dir, f"{state_key}.part{partition_rank}.pt")
                        torch.save(fragment, fragment_path)
                        key = (param_name, state_key, ep_rank)
                        expert_fragments.setdefault(key, []).append((partition_rank, fragment_path, shape))

                offset += partitioned_numel
        # Drop every reference into this rank's optimizer state, including the loop variables, before the
        # next file is read.
        optim_state = zero_optim_state = flat_state = flat_tensor = None

    grouped_by_param = {}
    for (param_name, state_key, ep_rank), fragments in expert_fragments.items():
        grouped_by_param.setdefault((param_name, state_key), {})[ep_rank] = fragments

    for (param_name, state_key), ep_rank_fragments in grouped_by_param.items():
        missing_ep_ranks = expected_ep_ranks_by_param[param_name] - set(ep_rank_fragments)
        affine_map = affine_map_by_param.get(param_name)
        if affine_map is not None:
            missing_ep_ranks = {
                rank
                for rank in missing_ep_ranks if torch.Size(affine_map.shard_shapes[rank]).numel() != 0
            }
        if missing_ep_ranks:
            raise RuntimeError(f"Missing AutoEP universal fragments for {param_name}/{state_key} EP ranks: "
                               f"{sorted(missing_ep_ranks)}")
        ep_tensors = {}
        for ep_rank in sorted(ep_rank_fragments):
            fragments = sorted(ep_rank_fragments[ep_rank], key=lambda item: item[0])
            expected_dp_world = expected_dp_world_by_param_rank[(param_name, ep_rank)]
            partition_ranks = [partition_rank for partition_rank, _, _ in fragments]
            if len(partition_ranks) != len(set(partition_ranks)):
                raise RuntimeError(f"Duplicate AutoEP expert-DP partition ranks for {param_name}/{state_key} "
                                   f"EP rank {ep_rank}: {partition_ranks}")
            if set(partition_ranks) != set(range(expected_dp_world)):
                raise RuntimeError(f"Incomplete AutoEP expert-DP fragments for {param_name}/{state_key} "
                                   f"EP rank {ep_rank}: got {sorted(partition_ranks)}, "
                                   f"expected {list(range(expected_dp_world))}")
            shape = fragments[0][2]
            if any(tuple(fragment_shape) != tuple(shape) for _, _, fragment_shape in fragments):
                raise RuntimeError(f"Inconsistent AutoEP expert fragment shapes for {param_name}/{state_key} "
                                   f"EP rank {ep_rank}")
            fragment_paths = [path for _, path, _ in fragments]
            full_flat = torch.cat([torch_load_mmap(path, weights_only=True) for path in fragment_paths],
                                  dim=0)[:_shape_numel(shape)]
            ep_tensors[ep_rank] = full_flat.view(shape)
            # Each fragment is read only once. Removing it now means the disk never holds every fragment and
            # every universal file at the same time.
            for path in fragment_paths:
                os.remove(path)

        if not ep_tensors:
            continue
        full_expert_tensor = _rebuild_zero3_autoep_rank_tensors(ep_tensors, affine_map,
                                                                logical_shape_by_param.get(param_name),
                                                                f"{param_name}/{state_key}")
        if full_expert_tensor.shape[0] != num_experts_by_param[param_name]:
            raise RuntimeError(f"AutoEP universal tensor for {param_name}/{state_key} has wrong expert dimension: "
                               f"got {full_expert_tensor.shape[0]}, expected {num_experts_by_param[param_name]}")
        _save_zero3_autoep_universal_tensor(output_dir, param_name, state_key, full_expert_tensor,
                                            num_experts_by_param[param_name])


def _parse_model_states_stage3(files):
    return torch_load_mmap(files[0], map_location=torch.device('cpu'), weights_only=False)[PARAM_SHAPES]


def _load_universal_checkpoint_info_stage3(model_files):
    # The UNIVERSAL_CHECKPOINT_INFO schema (TP merge patterns, etc.) is identical on
    # every rank, so loading it from any model_states file is sufficient. It is only
    # populated under AutoTP, which is exactly the case that needs the TP-aware merge.
    model_state = torch_load_mmap(model_files[0], map_location=torch.device('cpu'), weights_only=False)
    return model_state.get(UNIVERSAL_CHECKPOINT_INFO) or {}


def _group_per_tp_shapes(slice_shapes_by_tp, pp_degree, tp_degree):
    # mp_rank_files are pp-major (pp0_tp0, pp0_tp1, ..., pp1_tp0, ...), matching
    # meg_2d_parallel_map.simple_init() which maps index i to (pp=i // tp_degree,
    # tp=i % tp_degree). Group slice_shapes_by_tp entries by TP rank, union PP
    # stages within each TP rank so that PP-local parameters are not lost, then
    # build one per-TP shape list per param name.
    per_tp = []
    for tp in range(tp_degree):
        tp_dict = {}
        for pp in range(pp_degree):
            stage_shapes = slice_shapes_by_tp[pp * tp_degree + tp]
            for name in tp_dict.keys() & stage_shapes.keys():
                # A parameter tied across pipeline stages is stored in every stage's file.
                # The replicas must agree, otherwise the tie was partitioned inconsistently
                # and the update below would silently keep the stage that was read last.
                assert tp_dict[name] == stage_shapes[name], (
                    f"Pipeline replicas of {name} on tp rank {tp} disagree on shape: "
                    f"{tp_dict[name]} vs {stage_shapes[name]}.")
            tp_dict.update(stage_shapes)
        per_tp.append(tp_dict)
    all_names = set()
    for d in per_tp:
        all_names.update(d.keys())
    return {name: [d.get(name) for d in per_tp] for name in all_names}


def _get_pipeline_layer_buffers(input_folder, mp_rank_files):
    """The persistent buffers of every pipeline stage, keyed by tensor-parallel rank.

    A pipeline checkpoint keeps the module state, buffers included, in per-layer files rather than the
    mp_rank files. The universal loader reads buffers only from an mp_rank file, which any target rank may
    pick regardless of its stage, so each TP rank's buffers are gathered from all stages. Layer files saved
    without a model-parallel axis are keyed by None.
    """
    layer_files = []
    for path in glob_checkpoint_files(input_folder, 'layer_*-model_states.pt'):
        match = re.fullmatch(r'layer_(\d+)(?:-model_(\d+))?-model_states\.pt', os.path.basename(path))
        if match:
            tp_index = int(match.group(2)) if match.group(2) is not None else None
            layer_files.append((int(match.group(1)), tp_index, path))
    if not layer_files:
        return {}

    # The engine records each stage's persistent buffer names, named as the PipelineModule names them.
    buffer_names = set()
    for f in mp_rank_files:
        buffer_names.update(torch.load(f, map_location='cpu', weights_only=False).get(BUFFER_NAMES) or ())

    buffers = {}
    for layer_index, tp_index, path in sorted(layer_files, key=lambda item: item[:2]):
        layer_sd = torch.load(path, map_location='cpu', weights_only=False)
        for key, tensor in layer_sd.items():
            name = f'{layer_index}.{key}'
            if name in buffer_names:
                buffers.setdefault(tp_index, {})[name] = tensor
    return buffers


def _get_pipeline_scheduler_state(ds_checkpoint):
    """The learning-rate scheduler state of every pipeline stage merged in saved optimizer group order, or None.

    Each stage steps its own scheduler over its own optimizer's groups, while a universal load reads the state
    from one model file and matches its groups against every stage's saved ones.
    """
    if ds_checkpoint.pp_degree <= 1:
        return None
    stage_states = []
    for pp_index in range(ds_checkpoint.pp_degree):
        mp_file = ds_checkpoint.mp_rank_files[pp_index * ds_checkpoint.tp_degree]
        stage_states.append(torch.load(mp_file, map_location='cpu', weights_only=False).get('lr_scheduler'))
    if all(state is None for state in stage_states):
        return None
    from deepspeed.checkpoint.universal_checkpoint import merge_scheduler_states
    return merge_scheduler_states(stage_states)


def _save_optimizer_state(args, ds_checkpoint, extracted_groups):
    sharded_states = [BASE_OPTIMIZER_STATE, PARAM_SLICE_MAPPINGS, SINGLE_PARTITION_OF_FP32_GROUPS]
    sd = ds_checkpoint.get_zero_checkpoint_state(pp_index=0, tp_index=0, dp_index=0)

    optim_sd = sd[OPTIMIZER_STATE_DICT]
    output_sd = {k: v for k, v in optim_sd.items() if k not in sharded_states}
    output_sd[SLICE_MAPPINGS_FOLLOW_FLAT_BUFFER] = True  # see check_round_robin_conversion()

    # Each pipeline stage runs its own optimizer, whose groups may carry their own settings, so keep every
    # stage's groups along with the parameter names each holds; a loader matches its groups by those names.
    stage_param_groups = {}
    stage_group_names = {}
    for pp_index, param_groups, group_param_names in extracted_groups:
        stage_param_groups[pp_index] = param_groups
        group_names = stage_group_names.setdefault(pp_index, {})
        for group_id, names in group_param_names.items():
            group_names.setdefault(group_id, set()).update(names)
    output_sd[PARAM_GROUPS] = []
    output_sd[PARAM_GROUP_PARAM_NAMES] = []
    for pp_index in sorted(stage_param_groups):
        for group_id, param_group in enumerate(stage_param_groups[pp_index]):
            output_sd[PARAM_GROUPS].append(param_group)
            output_sd[PARAM_GROUP_PARAM_NAMES].append(sorted(stage_group_names[pp_index].get(group_id, ())))
    zero_output_folder = os.path.join(args.output_folder, "zero")
    output_file_path = os.path.join(zero_output_folder, "optimizer_state.pt")
    _save_checkpoint(output_file_path, output_sd)


def _save_optimizer_state_stage3(args, optim_files, model_files):
    sd = torch_load_mmap(optim_files[0], map_location=torch.device('cpu'), weights_only=False)
    output_sd = sd[OPTIMIZER_STATE_DICT]
    output_sd[PARAM_GROUPS] = output_sd[OPTIMIZER_STATE_DICT][PARAM_GROUPS]
    # A loader matches its own parameter groups to the source's fp32 sub-groups by parameter name, not by
    # position, so record which names each sub-group holds; the steps live in this same file, keyed by id.
    output_sd[ZERO3_SUB_GROUP_PARAMS] = {
        sub_group_id: list(sub_group_shape.keys())
        for sub_group_id, sub_group_shape in enumerate(_parse_model_states_stage3(model_files))
    }
    # ZeRO-3 keeps the version beside its optimizer state rather than in it; ZeRO-1/2 targets require it.
    if sd.get(DS_VERSION):
        output_sd[DS_VERSION] = sd[DS_VERSION]
    zero_output_folder = os.path.join(args.output_folder, "zero")
    output_file_path = os.path.join(zero_output_folder, "optimizer_state.pt")
    _save_checkpoint(output_file_path, output_sd)


def _get_optim_files(checkpoint_dir):
    return _get_checkpoint_files(checkpoint_dir, "*_optim_states.pt")


def _filter_zero3_optim_files(optim_files):
    return [f for f in optim_files if re.match(r'(?:bf16_)?zero_pp_rank_', os.path.basename(f))]


def _get_model_state_files(checkpoint_dir):
    return _get_checkpoint_files(checkpoint_dir, "*_model_states.pt")


def _is_expert_model_state_file(checkpoint_file):
    basename = os.path.basename(checkpoint_file)
    return basename.startswith('layer_') and '_expert_' in basename


def _get_zero3_model_state_files(checkpoint_dir):
    model_files = [f for f in _get_model_state_files(checkpoint_dir) if not _is_expert_model_state_file(f)]

    if len(model_files) == 0:
        raise FileNotFoundError(f"can't find ZeRO Stage 3 model state files in directory '{checkpoint_dir}'")

    return model_files


def _raise_if_stage3_autoep_universal_conversion(model_files):
    for model_file in model_files:
        model_state = torch_load_mmap(model_file, map_location=torch.device('cpu'), weights_only=False)
        autoep_metadata = model_state.get(AUTOEP_LAYERS_KEY)
        if autoep_metadata is None:
            autoep_metadata = model_state.get(AUTOEP_LAYERS_KEY_LEGACY)

        if autoep_metadata is not None:
            raise NotImplementedError("Stage 3 universal checkpoint conversion with AutoEP is not supported. "
                                      "Use regular same-topology ZeRO-3 checkpoint load for AutoEP checkpoints.")


def _get_checkpoint_files(checkpoint_dir, glob_pattern):
    ckpt_files = sorted(glob_checkpoint_files(checkpoint_dir, glob_pattern), key=natural_keys)

    if len(ckpt_files) == 0:
        raise FileNotFoundError(f"can't find {glob_pattern} files in directory '{checkpoint_dir}'")

    return ckpt_files


def _get_zero_stage(optim_files):
    state_dict = torch_load_mmap(optim_files[0], map_location=torch.device('cpu'), weights_only=False)
    optimizer_state = state_dict[OPTIMIZER_STATE_DICT]
    zero_stage = optimizer_state.get(ZERO_STAGE, 1)
    return zero_stage


def _inject_missing_state(ds_checkpoint):
    if ds_checkpoint.get_checkpoint_info(UNIVERSAL_CHECKPOINT_INFO) is None:
        ds_checkpoint.global_state[UNIVERSAL_CHECKPOINT_INFO] = {
            UNIVERSAL_CHECKPOINT_VERSION_KEY: UNIVERSAL_CHECKPOINT_VERSION_VALUE
        }


def _check_for_required_state(ds_checkpoint):
    universal_checkpoint_info = ds_checkpoint.get_checkpoint_info(UNIVERSAL_CHECKPOINT_INFO)
    assert universal_checkpoint_info is not None, f'Required {UNIVERSAL_CHECKPOINT_INFO} state is missing in checkpoint. Verify that client creates this state.'
    _validate_autotp_conversion_support(universal_checkpoint_info)


def _validate_autotp_conversion_support(universal_checkpoint_info):
    unsupported = universal_checkpoint_info.get(AUTOTP_UNSUPPORTED_PARAMETER_PATTERNS, {})
    if unsupported:
        details = ", ".join(f"{pattern}: {reason}" for pattern, reason in sorted(unsupported.items()))
        raise ValueError(f"AutoTP universal checkpoint conversion is not supported for {details}.")


def _classify_autoep_expert_file_consolidation(autoep_metadata, expert_files):
    if autoep_metadata is not None:
        return 'autoep'
    if expert_files:
        return 'native_moe'
    return 'none'


def _skip_expert_fp32(model_state_metadata):
    """``checkpoint.universal_skip_expert_fp32`` of the ds_config the source checkpoint was saved with (default true)."""
    values = set()
    for model_file, metadata in model_state_metadata:
        source_ds_config = metadata['ds_config']
        checkpoint_config = source_ds_config.get(CHECKPOINT, {}) if isinstance(source_ds_config, dict) else {}
        value = checkpoint_config.get(UNIVERSAL_SKIP_EXPERT_FP32, UNIVERSAL_SKIP_EXPERT_FP32_DEFAULT)
        if not isinstance(value, bool):
            raise RuntimeError(f"DeepSpeed checkpoint {CHECKPOINT}.{UNIVERSAL_SKIP_EXPERT_FP32} must be a boolean "
                               f"in {model_file}.")
        values.add(value)
    return all(values)


def _aggregate_autoep_zero12_metadata(model_state_metadata):
    slice_shapes_by_tp = []
    metadata_by_prefix = {}
    metadata_source_by_prefix = {}
    use_data_before_expert_parallel_by_file = {}

    for model_file, metadata in model_state_metadata:
        param_shapes = metadata[PARAM_SHAPES]
        if not isinstance(param_shapes, dict):
            raise RuntimeError(f"DeepSpeed checkpoint {PARAM_SHAPES} must contain dictionaries in {model_file}.")
        slice_shapes_by_tp.append(param_shapes)

        autoep_metadata = metadata[AUTOEP_LAYERS_KEY]
        if autoep_metadata is not None:
            if not isinstance(autoep_metadata, list):
                raise RuntimeError(f"AutoEP metadata must be a list in {model_file}.")
            for layer_info in autoep_metadata:
                if not isinstance(layer_info, dict):
                    raise RuntimeError(f"AutoEP layer metadata must contain dictionaries in {model_file}.")
                prefix = layer_info.get(AUTOEP_EXPERT_KEY_PREFIX)
                if not isinstance(prefix, str) or not prefix:
                    raise RuntimeError(f"AutoEP expert_key_prefix must be a non-empty string in {model_file}.")
                existing = metadata_by_prefix.get(prefix)
                if existing is not None and existing != layer_info:
                    raise RuntimeError(f"Conflicting AutoEP metadata for expert_key_prefix {prefix!r} in "
                                       f"{metadata_source_by_prefix[prefix]} and {model_file}.")
                if existing is None:
                    metadata_by_prefix[prefix] = layer_info
                    metadata_source_by_prefix[prefix] = model_file

        source_ds_config = metadata['ds_config']
        if not isinstance(source_ds_config, dict):
            raise RuntimeError(f"DeepSpeed checkpoint ds_config must be a dictionary in {model_file}.")
        use_data_before_expert_parallel = source_ds_config.get('use_data_before_expert_parallelism', False)
        if not isinstance(use_data_before_expert_parallel, bool):
            raise RuntimeError("DeepSpeed checkpoint use_data_before_expert_parallelism must be a boolean "
                               f"in {model_file}.")
        use_data_before_expert_parallel_by_file[model_file] = use_data_before_expert_parallel

    use_data_before_expert_parallel_values = set(use_data_before_expert_parallel_by_file.values())
    if len(use_data_before_expert_parallel_values) != 1:
        raise RuntimeError("DeepSpeed checkpoint use_data_before_expert_parallelism disagrees across model-state "
                           f"files: {use_data_before_expert_parallel_by_file}")

    autoep_metadata = list(metadata_by_prefix.values()) or None
    use_data_before_expert_parallel = next(iter(use_data_before_expert_parallel_values))
    return slice_shapes_by_tp, autoep_metadata, use_data_before_expert_parallel


def _choose_io(args, checkpoint_file):
    """Use DeepNVMe for the whole conversion, or ``torch.save`` and ``torch.load`` for all of it: deciding once, before
    the first stage, means that no stage writes a file that a later one cannot read."""
    os.makedirs(args.output_folder, exist_ok=True)
    aio_io.enable_if_usable(checkpoint_file, args.output_folder)


def main(args):
    try:
        _convert(args)
    finally:  # a pool started early for stage 2.6 that no stage claimed (an error came first) must not outlive the call
        autoep = sys.modules.get('deepspeed.checkpoint.autoep_universal')
        if autoep is not None:
            autoep._stop_prestarted()


def _clean_stale_universal_outputs(input_folder, output_folder):
    """Remove universal checkpoint artifacts left in ``output_folder`` by an earlier conversion.

    Reusing an output directory across conversions (especially across ZeRO stages, which name their
    model-states files differently and only write per-parameter ``step.pt`` under ZeRO-1/2) would otherwise
    leave stale files that a subsequent universal load can pick up ahead of the newly converted state.
    """
    source = Path(input_folder).resolve()
    output = Path(output_folder).resolve()
    cleanup_dirs = (output / 'tmp', output / 'zero')
    # Check both trees before deleting either. The input may itself be a tag inside one of them.
    for directory in cleanup_dirs:
        root = directory.resolve()
        if root == source or root in source.parents:
            raise ValueError(f'Input checkpoint {source} is inside conversion cleanup directory {directory}')
    for directory in cleanup_dirs:
        shutil.rmtree(directory, ignore_errors=True)
    if output != source:
        for stale_file in glob_checkpoint_files(output_folder, '*model_states.pt'):
            if os.path.isfile(stale_file):
                os.remove(stale_file)


def _convert(args):
    print('Convert DeepSpeed Checkpoint to Universal Checkpoint')
    aio_io.configure(block_size=getattr(args, 'aio_block_size', None),
                     queue_depth=getattr(args, 'aio_queue_depth', None),
                     intra_op_parallelism=getattr(args, 'aio_intra_op_parallelism', None))

    print(f'Converting DeepSpeed checkpoint in {args.input_folder} to Universal checkpoint in {args.output_folder}')

    optim_files = _get_optim_files(args.input_folder)
    zero3_optim_files = _filter_zero3_optim_files(optim_files)
    zero_stage = _get_zero_stage(zero3_optim_files or optim_files)
    if zero_stage > 2 and zero3_optim_files:
        optim_files = zero3_optim_files

    if zero_stage <= 2:
        ds_checkpoint = DeepSpeedCheckpoint(args.input_folder)
        if args.inject_missing_state:
            _inject_missing_state(ds_checkpoint)
        _check_for_required_state(ds_checkpoint)
        _choose_io(args, optim_files[0])

        iteration = ds_checkpoint.get_iteration()
        checkpoint_paths = _create_checkpoint_paths(args.output_folder, iteration, ds_checkpoint.tp_degree,
                                                    ds_checkpoint.pp_degree)

        slice_shapes_by_tp, autoep_metadata, use_data_before_expert_parallel = _aggregate_autoep_zero12_metadata(
            ds_checkpoint.model_state_metadata)
        skip_expert_fp32 = _skip_expert_fp32(ds_checkpoint.model_state_metadata)
        # Each mp_rank file stores one TP rank's PARAM_SHAPES for one PP stage.
        # mp_rank_files are ordered pp-major (pp0_tp0, pp0_tp1, ..., pp1_tp0, ...),
        # matching meg_2d_parallel_map.simple_init() (i -> pp=i // tp_degree,
        # tp=i % tp_degree). _group_per_tp_shapes groups them by TP rank, unions
        # the PP stages within each TP rank (so PP-local parameters are not lost),
        # and returns one per-TP shape list per parameter name. The per-TP shapes
        # let _merge_zero_shards reshape each TP rank's slice to its own shape,
        # which matters for uneven TP splits.
        slice_shapes = _group_per_tp_shapes(slice_shapes_by_tp, ds_checkpoint.pp_degree, ds_checkpoint.tp_degree)
        temp_dir = os.path.join(args.output_folder, 'tmp')
        # Clear artifacts (tmp/, zero/, and model-states files) left by any earlier conversion into this folder.
        _clean_stale_universal_outputs(args.input_folder, args.output_folder)

        from deepspeed.checkpoint.autoep_universal import (consolidate_autoep_zero12_expert_states,
                                                           get_autoep_zero12_fp32_fallback_param_names,
                                                           get_autoep_zero12_expert_param_info)

        expert_files = glob_checkpoint_files(args.input_folder, 'layer_*_expert_*_model_states.pt')
        autoep_expert_file_type = _classify_autoep_expert_file_consolidation(autoep_metadata, expert_files)
        autoep_expert_param_info = (get_autoep_zero12_expert_param_info(autoep_metadata)
                                    if autoep_expert_file_type == 'autoep' else {})
        if autoep_expert_param_info:
            from deepspeed.checkpoint.autoep_universal import prestart_zero12_pool
            prestart_zero12_pool(autoep_expert_param_info, {
                name: per_tp_shapes[0]
                for name, per_tp_shapes in slice_shapes.items()
            }, ds_checkpoint.dp_degree, args.num_merge_workers)

        print('*** 1. Extracting ZeRO fragments')
        extracted_groups = _extract_zero_shard_files(args,
                                                     ds_checkpoint,
                                                     temp_dir,
                                                     pointers=bool(autoep_expert_param_info) and aio_io.enabled(),
                                                     use_data_before_expert_parallel=use_data_before_expert_parallel)

        print('*** 2. Merging slices .....')
        _merge_tp_slice_files(args,
                              ds_checkpoint.get_checkpoint_info(UNIVERSAL_CHECKPOINT_INFO),
                              ds_checkpoint.tp_degree,
                              slice_shapes,
                              temp_dir,
                              exclude_param_names=set(autoep_expert_param_info))

        # ZeRO may not create optimizer fragments for parameters that have not
        # received a gradient. Universal restore still needs their model values.
        zero_output_folder = os.path.join(args.output_folder, "zero")
        # 2.6 writes the fp32.pt of every AutoEP expert weight (from the masters or the per-expert fallback), so a copy
        # of the expert stack the model states hold (EP rank 0's) would only be overwritten.
        consolidated_later = (set(autoep_expert_param_info)
                              if autoep_expert_file_type == 'autoep' and skip_expert_fp32 else set())
        t_fill, filled, skipped = time.perf_counter(), 0, 0
        for model_file in ds_checkpoint.mp_rank_files:
            model_state = torch_load_mmap(model_file, map_location="cpu", weights_only=False)
            module_state = model_state.get("module")
            if module_state is None:
                # Pipeline checkpoints store model weights in separate layer files.
                continue
            for name, tensor in module_state.items():
                param_dir = os.path.join(zero_output_folder, name)
                fp32_path = os.path.join(param_dir, "fp32.pt")
                if os.path.isfile(fp32_path):
                    continue
                if name in consolidated_later:
                    skipped += tensor.numel() * 4
                    continue
                os.makedirs(param_dir, exist_ok=True)
                _save_fp32_copy(tensor, fp32_path, model_file)
                filled += tensor.numel() * 4
        print(f'    fp32 copies for parameters without optimizer fragments: {filled / 1e9:.1f} GB written, '
              f'{skipped / 1e9:.1f} GB of AutoEP expert weights left to 2.6, {time.perf_counter() - t_fill:.1f}s')

        if autoep_expert_file_type == 'autoep':
            print('*** 2.5. Consolidating AutoEP expert model states')
            from deepspeed.checkpoint.autoep_universal import consolidate_autoep_expert_files
            autoep_slice_shapes = {name: per_tp_shapes[0] for name, per_tp_shapes in slice_shapes.items()}
            fp32_fallback_param_names = get_autoep_zero12_fp32_fallback_param_names(
                temp_dir, autoep_expert_param_info, autoep_slice_shapes, ds_checkpoint.dp_degree,
                use_data_before_expert_parallel)
            consolidate_autoep_expert_files(args.input_folder,
                                            args.output_folder,
                                            autoep_metadata,
                                            fp32_fallback_param_names=fp32_fallback_param_names,
                                            fp32_fallback_dir=temp_dir)
            print(f'    Consolidated {len(autoep_metadata)} AutoEP layer(s)')
            print('*** 2.6. Consolidating AutoEP ZeRO-1/2 expert states')
            consolidate_autoep_zero12_expert_states(temp_dir,
                                                    args.output_folder,
                                                    autoep_expert_param_info,
                                                    autoep_slice_shapes,
                                                    ds_checkpoint.dp_degree,
                                                    ds_checkpoint.tp_degree,
                                                    use_data_before_expert_parallel,
                                                    fp32_fallback_dir=temp_dir,
                                                    num_workers=args.num_merge_workers)
        elif autoep_expert_file_type == 'native_moe':
            print(f'    Found {len(expert_files)} expert checkpoint file(s) but no AutoEP metadata; '
                  'assuming native DeepSpeed MoE and skipping AutoEP consolidation')
        else:
            print('    No AutoEP layers found, skipping')

        print('*** 3. Saving common optimizer states')
        _save_optimizer_state(args, ds_checkpoint, extracted_groups)

        if not args.keep_temp_folder:
            shutil.rmtree(temp_dir, ignore_errors=True)

        pipeline_buffers = _get_pipeline_layer_buffers(args.input_folder, ds_checkpoint.mp_rank_files)
        pipeline_scheduler = _get_pipeline_scheduler_state(ds_checkpoint)

        # Copy mp* files into output folder, injecting AutoEP metadata into UNIVERSAL_CHECKPOINT_INFO and a
        # pipeline checkpoint's persistent buffers into the module state, where a universal load reads them.
        for mp_index, f in enumerate(ds_checkpoint.mp_rank_files):
            if autoep_metadata is not None or pipeline_buffers or pipeline_scheduler is not None:
                # Not memory-mapped: out_path may be f itself, which torch.save truncates before reading the tensors.
                mp_sd = torch.load(f, map_location=torch.device('cpu'), weights_only=False)
                if autoep_metadata is not None:
                    if UNIVERSAL_CHECKPOINT_INFO not in mp_sd:
                        mp_sd[UNIVERSAL_CHECKPOINT_INFO] = {}
                    mp_sd[UNIVERSAL_CHECKPOINT_INFO][EXPERT_PARAMETER_PATTERNS] = [r'\.experts\.w[123]$']
                    mp_sd[UNIVERSAL_CHECKPOINT_INFO][AUTOEP_LAYERS_KEY] = autoep_metadata
                if pipeline_scheduler is not None:
                    mp_sd['lr_scheduler'] = pipeline_scheduler
                if pipeline_buffers and mp_sd.get('module') is None:
                    # A universal load of N files by T model-parallel ranks reads file r * N // T on rank r, so
                    # file i must hold the buffers of the TP rank that reads it, whatever stage wrote it.
                    tp_index = mp_index * ds_checkpoint.tp_degree // len(ds_checkpoint.mp_rank_files)
                    mp_sd['module'] = pipeline_buffers.get(tp_index, pipeline_buffers.get(None, {}))
                out_path = os.path.join(args.output_folder, os.path.basename(f))
                t_copy = time.perf_counter()
                aio_io.save(mp_sd, out_path, src_path=f)  # module tensors read from f with DeepNVMe
                print(f'    {os.path.basename(f)} written with AutoEP metadata in {time.perf_counter() - t_copy:.1f}s')
            else:
                copy_file(f, args.output_folder)

    else:
        # Stage 3 path
        model_files = _get_zero3_model_state_files(args.input_folder)
        autoep_expert_param_names, autoep_metadata_by_rank = _autoep_expert_param_names_by_rank(model_files)
        has_autoep_metadata = any(metadata is not None for metadata in autoep_metadata_by_rank.values())
        has_zero3_partitioned_autoep = any(
            _uses_zero3_partitioned_autoep_metadata(metadata) for metadata in autoep_metadata_by_rank.values())
        if has_autoep_metadata and not has_zero3_partitioned_autoep:
            raise NotImplementedError("Stage 3 universal checkpoint conversion for AutoEP requires the "
                                      "partition-native AutoEP ZeRO-3 checkpoint format.")
        if not has_zero3_partitioned_autoep:
            autoep_expert_param_names = set()
        else:
            _validate_zero3_model_optim_rank_sets(model_files, optim_files)
        param_shapes = _parse_model_states_stage3(model_files)
        # Recover the tensor-parallel / data-parallel grid from the file names. With
        # AutoTP, mp_rank enumerates TP ranks and pp_rank enumerates the ZeRO-DP
        # partition ranks, so len(model_files) over-counts dp_degree by tp_degree.
        model_files_grid, tp_degree, dp_degree = _build_zero3_rank_grid(model_files)
        optim_files_grid, tp_degree_optim, dp_degree_optim = _build_zero3_rank_grid(optim_files)
        if tp_degree != tp_degree_optim or dp_degree != dp_degree_optim:
            raise RuntimeError("ZeRO-3 model/optimizer tp_degree or dp_degree mismatch: "
                               f"model=({tp_degree},{dp_degree}), optim=({tp_degree_optim},{dp_degree_optim})")
        # param_shapes are per TP rank (each rank stores its own shard shapes).
        param_shapes_grid = [
            _parse_model_states_stage3([model_files_grid[tp_index][0]]) for tp_index in range(tp_degree)
        ]

        # Fail before the extraction pass so an unconvertible checkpoint does not pay the
        # cost of loading every optimizer shard and writing fragments into temp_dir.
        if tp_degree > 1:
            uc_info = _load_universal_checkpoint_info_stage3(model_files)
            _validate_autotp_conversion_support(uc_info)

        temp_dir = os.path.join(args.output_folder, 'tmp')
        # Clear artifacts (tmp/, zero/, and model-states files) left by any earlier conversion into this folder.
        _clean_stale_universal_outputs(args.input_folder, args.output_folder)
        _choose_io(args, optim_files[0])

        print('*** 1. Extracting ZeRO fragments')
        _extract_zero_shard_files_stage3(args,
                                         optim_files_grid,
                                         param_shapes_grid,
                                         dp_degree,
                                         tp_degree,
                                         temp_dir,
                                         exclude_param_names=autoep_expert_param_names)

        print('*** 2. Merging slices .....')
        param_keys = {key for sub_group_shapes in param_shapes for key in sub_group_shapes.keys()}
        param_keys -= autoep_expert_param_names
        if tp_degree > 1:
            # Reassemble both the ZeRO data-parallel and tensor-parallel dimensions by
            # reusing the stage<=2 TP-aware merge machinery. Use the per-TP-rank shapes from
            # param_shapes_grid (not a single rank's shape) so uneven TP shards -- e.g. a
            # partition dim not divisible by tp_degree, or uneven GQA sub-params -- merge
            # under their correct per-rank shape instead of the first rank's shape.
            param_shapes_by_tp = [
                dict((k, v) for sub in grid_tp for k, v in sub.items()) for grid_tp in param_shapes_grid
            ]
            slice_shapes = {name: [param_shapes_by_tp[tp][name] for tp in range(tp_degree)] for name in param_keys}
            _merge_tp_slice_files(args,
                                  uc_info,
                                  tp_degree,
                                  slice_shapes,
                                  temp_dir,
                                  exclude_param_names=autoep_expert_param_names)
        else:
            # Plain ZeRO-3 (no tensor parallelism): DP-only merge, unchanged behavior.
            _merge_zero3_slice_files(args, param_keys, dp_degree, temp_dir)

        if has_zero3_partitioned_autoep:
            print('*** 2.5. Consolidating AutoEP ZeRO-3 expert states')
            _consolidate_zero3_autoep_expert_states(args.output_folder, model_files, optim_files)

        print('*** 3. Saving common optimizer states')
        _save_optimizer_state_stage3(args, optim_files, model_files)

        if not args.keep_temp_folder:
            shutil.rmtree(temp_dir, ignore_errors=True)

        # Copy *model_states files into output folder, filtering out expert files
        for f in glob_checkpoint_files(args.input_folder, '*model_states.pt'):
            if _is_expert_model_state_file(f):
                continue
            if has_zero3_partitioned_autoep:
                # Not memory-mapped, for the same reason as the ZeRO-1/2 rewrite above.
                model_state = torch.load(f, map_location=torch.device('cpu'), weights_only=False)
                autoep_metadata = _get_autoep_metadata(model_state)
                if UNIVERSAL_CHECKPOINT_INFO not in model_state:
                    model_state[UNIVERSAL_CHECKPOINT_INFO] = {}
                model_state[UNIVERSAL_CHECKPOINT_INFO][EXPERT_PARAMETER_PATTERNS] = [r'.*\.experts\.w[123]$']
                model_state[UNIVERSAL_CHECKPOINT_INFO][AUTOEP_LAYERS_KEY] = autoep_metadata
                torch.save(model_state, os.path.join(args.output_folder, os.path.basename(f)))
            else:
                copy_file(f, args.output_folder)

    # Update latest to output folder
    checkpoint_root_folder, step_folder = os.path.split(args.output_folder)
    latest_file = os.path.join(checkpoint_root_folder, 'latest_universal')
    with open(latest_file, "w") as f:
        f.write(step_folder)

    print('*** Done!')


if __name__ == "__main__":
    args = parse_arguments()
    main(args)
