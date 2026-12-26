# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""AutoEP universal checkpoint conversion utilities.

Consolidates per-expert checkpoint files (and their optimizer states) into
topology-agnostic universal format for EP resharding support.
"""

import os
import pickle
import re
import zipfile
from concurrent.futures import ProcessPoolExecutor

import torch
from . import aio_io
from .affine import AFFINE_MAP_FORMAT_VERSION

from .constants import (
    AUTOEP_AFFINE_MAPS,
    AUTOEP_EP_SIZE,
    AUTOEP_EXPERT_PLACEMENT,
    AUTOEP_EXPERT_KEY_PREFIX,
    AUTOEP_NUM_EXPERTS,
    AUTOEP_NUM_LOCAL_EXPERTS,
    AUTOEP_PLACEMENT_EP_SIZE,
    AUTOEP_PLACEMENT_EXPERTS,
    AUTOEP_PLACEMENT_NUM_EXPERTS,
    AUTOEP_PLACEMENT_RANK,
    AUTOEP_PLACEMENT_RANKS,
    AUTOEP_ZERO12_REQUIRED_FIELDS,
    AFFINE_MAP_PARAMS,
    AFFINE_MAP_VERSION,
    PARAM,
    CAT_DIM,
    EP_IS_EXPERT_PARAM,
    EP_NUM_EXPERTS,
    FOLDING_METADATA_KEY,
    FOLDING_METADATA_VERSION,
    FOLDING_TP_SIZE,
    FOLDING_TP_RANK,
    FOLDING_EP_SIZE,
    FOLDING_EP_RANK,
    FOLDING_ETP_SIZE,
    FOLDING_ETP_RANK,
    FOLDING_ZERO_PARTITION_GROUP,
    FOLDING_ZERO_PARTITION_RANK,
    FOLDING_ZERO_PARTITION_COUNT,
    FOLDING_DISPATCH_STRATEGY,
    FOLDING_SHARED_EXPERT_PLACEMENT,
    FOLDING_FAMILY,
    FOLDING_PARAM_FAMILIES,
)
from .autoep_affine import autoep_metadata_to_affine_map, validate_autoep_placement_descriptor
from .utils import glob_checkpoint_files, torch_load_mmap


def make_folding_metadata(*,
                          tp_size,
                          tp_rank,
                          ep_size,
                          ep_rank,
                          zero_partition_group,
                          zero_partition_rank,
                          zero_partition_count,
                          family,
                          param_families=None):
    metadata = {
        "version": FOLDING_METADATA_VERSION,
        FOLDING_TP_SIZE: tp_size,
        FOLDING_TP_RANK: tp_rank,
        FOLDING_EP_SIZE: ep_size,
        FOLDING_EP_RANK: ep_rank,
        FOLDING_ETP_SIZE: 1,
        FOLDING_ETP_RANK: 0,
        FOLDING_ZERO_PARTITION_GROUP: zero_partition_group,
        FOLDING_ZERO_PARTITION_RANK: zero_partition_rank,
        FOLDING_ZERO_PARTITION_COUNT: zero_partition_count,
        FOLDING_DISPATCH_STRATEGY: "route_full_partition_dispatch",
        FOLDING_SHARED_EXPERT_PLACEMENT: "tp_sharded",
        FOLDING_FAMILY: family,
    }
    if param_families is not None:
        metadata[FOLDING_PARAM_FAMILIES] = dict(param_families)
    return metadata


def validate_folding_metadata(metadata,
                              *,
                              tp_size,
                              ep_size,
                              etp_size=1,
                              tp_rank=None,
                              ep_rank=None,
                              etp_rank=None,
                              zero_partition_group=None,
                              zero_partition_rank=None,
                              zero_partition_count=None,
                              family=None,
                              param_families=None,
                              shared_expert_placement=None,
                              dispatch_strategy=None):
    if not isinstance(metadata, dict) or FOLDING_METADATA_KEY not in metadata:
        raise RuntimeError("Missing AutoEP+AutoTP folding metadata in folded checkpoint.")
    folding = metadata[FOLDING_METADATA_KEY]
    if folding.get("version") != FOLDING_METADATA_VERSION:
        raise RuntimeError(f"Unsupported folding metadata version: {folding.get('version')}")
    expected = {
        FOLDING_TP_SIZE: tp_size,
        FOLDING_EP_SIZE: ep_size,
        FOLDING_ETP_SIZE: etp_size,
    }
    optional_expected = {
        FOLDING_TP_RANK: tp_rank,
        FOLDING_EP_RANK: ep_rank,
        FOLDING_ETP_RANK: etp_rank,
        FOLDING_ZERO_PARTITION_GROUP: zero_partition_group,
        FOLDING_ZERO_PARTITION_RANK: zero_partition_rank,
        FOLDING_ZERO_PARTITION_COUNT: zero_partition_count,
        FOLDING_FAMILY: family,
        FOLDING_PARAM_FAMILIES: param_families,
        FOLDING_SHARED_EXPERT_PLACEMENT: shared_expert_placement,
        FOLDING_DISPATCH_STRATEGY: dispatch_strategy,
    }
    expected.update({key: value for key, value in optional_expected.items() if value is not None})
    for key, value in expected.items():
        if folding.get(key) != value:
            raise RuntimeError(f"Folding metadata mismatch for {key}: saved={folding.get(key)} runtime={value}")
    return folding


def resolve_expert_ckpt_path(checkpoint_dir, moe_layer_id, global_expert_id):
    """Find the expert checkpoint file for a given (layer, expert) pair.

    Resolves using glob pattern without assuming mp_rank=0.

    Returns:
        Path to the single matching expert checkpoint file.

    Raises:
        FileNotFoundError: No matching file found.
        NotImplementedError: Multiple matching files found (multi-mp_rank).
    """
    pattern = f'layer_{moe_layer_id}_expert_{global_expert_id}_mp_rank_*_model_states.pt'
    matches = glob_checkpoint_files(checkpoint_dir, pattern)
    if len(matches) == 0:
        raise FileNotFoundError(f"Expert checkpoint file not found: layer_{moe_layer_id} "
                                f"expert_{global_expert_id} in {checkpoint_dir}")
    if len(matches) > 1:
        for match in matches:
            state = torch.load(match, map_location='cpu', weights_only=False)
            if FOLDING_METADATA_KEY in state:
                raise NotImplementedError("Universal checkpoint conversion for folded AutoEP+AutoTP expert shards "
                                          "is not supported yet. Load this checkpoint with a matching folded "
                                          "runtime, or consolidate the tensor-parallel expert shards before "
                                          "running ds_to_universal.")
        raise NotImplementedError(f"Multiple expert checkpoint files found for layer_{moe_layer_id} "
                                  f"expert_{global_expert_id}: {matches}. Multi-mp_rank expert files "
                                  f"are not yet supported.")
    return matches[0]


def get_autoep_zero12_expert_param_info(autoep_layers_metadata):
    """Validate AutoEP metadata and map fused expert parameter names to layer metadata."""
    if not isinstance(autoep_layers_metadata, list) or not autoep_layers_metadata:
        raise RuntimeError("AutoEP metadata must be a non-empty list for ZeRO-1/2 universal conversion.")

    param_info = {}
    for layer_info in autoep_layers_metadata:
        if not isinstance(layer_info, dict):
            raise RuntimeError("AutoEP layer metadata must contain dictionaries.")

        missing_fields = [field for field in AUTOEP_ZERO12_REQUIRED_FIELDS if field not in layer_info]
        if missing_fields:
            raise RuntimeError(f"AutoEP layer metadata is missing fields: {missing_fields}")

        prefix = layer_info[AUTOEP_EXPERT_KEY_PREFIX]
        if not isinstance(prefix, str) or not prefix:
            raise RuntimeError("AutoEP expert_key_prefix must be a non-empty string.")

        for field in (AUTOEP_NUM_EXPERTS, AUTOEP_EP_SIZE):
            value = layer_info[field]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise RuntimeError(f"AutoEP {field} must be a positive integer, got {value!r}.")

        num_experts = layer_info[AUTOEP_NUM_EXPERTS]
        num_local_experts = layer_info[AUTOEP_NUM_LOCAL_EXPERTS]
        ep_size = layer_info[AUTOEP_EP_SIZE]
        placement = layer_info.get(AUTOEP_EXPERT_PLACEMENT)
        if isinstance(num_local_experts, bool) or not isinstance(num_local_experts, int):
            raise RuntimeError(f"AutoEP {AUTOEP_NUM_LOCAL_EXPERTS} must be an integer, got "
                               f"{num_local_experts!r}.")
        minimum_local_experts = 0 if placement is not None else 1
        if num_local_experts < minimum_local_experts:
            qualifier = "non-negative" if placement is not None else "positive"
            raise RuntimeError(f"AutoEP {AUTOEP_NUM_LOCAL_EXPERTS} must be a {qualifier} integer, got "
                               f"{num_local_experts!r}.")
        if placement is not None:
            try:
                validate_autoep_placement_descriptor(placement)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"Invalid AutoEP expert placement for {prefix}: {exc}") from exc
            if (placement[AUTOEP_PLACEMENT_NUM_EXPERTS] != num_experts
                    or placement[AUTOEP_PLACEMENT_EP_SIZE] != ep_size):
                raise RuntimeError(f"AutoEP expert placement disagrees with layer metadata for {prefix}.")
            ep_rank = layer_info.get('ep_rank')
            if ep_rank is not None:
                rank_entries = {entry[AUTOEP_PLACEMENT_RANK]: entry for entry in placement[AUTOEP_PLACEMENT_RANKS]}
                if ep_rank not in rank_entries:
                    raise RuntimeError(f"AutoEP expert placement does not contain metadata ep_rank {ep_rank}.")
                expected_local_experts = len(rank_entries[ep_rank][AUTOEP_PLACEMENT_EXPERTS])
                if num_local_experts != expected_local_experts:
                    raise RuntimeError("AutoEP num_local_experts disagrees with the placement entry for "
                                       f"EP rank {ep_rank}: {num_local_experts} != {expected_local_experts}.")
        elif num_experts != num_local_experts * ep_size:
            raise RuntimeError(f"AutoEP expert count mismatch for {prefix}: num_experts={num_experts}, "
                               f"num_local_experts={num_local_experts}, ep_size={ep_size}.")

        normalized = {
            'num_experts': num_experts,
            'num_local_experts': num_local_experts,
            'ep_size': ep_size,
            'expert_placement': placement,
        }
        for weight_name in ('w1', 'w2', 'w3'):
            param_name = f"{prefix}.{weight_name}"
            if param_name in param_info:
                raise RuntimeError(f"Duplicate AutoEP expert parameter metadata for {param_name}.")
            param_metadata = dict(normalized)
            affine_maps = layer_info.get(AUTOEP_AFFINE_MAPS, {})
            if affine_maps:
                try:
                    if affine_maps.get(AFFINE_MAP_VERSION) != AFFINE_MAP_FORMAT_VERSION:
                        raise RuntimeError(f"Unsupported AutoEP affine map format version "
                                           f"{affine_maps.get(AFFINE_MAP_VERSION)!r}.")
                    param_metadata['affine_map'] = affine_maps[AFFINE_MAP_PARAMS][param_name]
                except KeyError as exc:
                    raise RuntimeError(f"AutoEP layer metadata is missing affine map for {param_name}.") from exc
            param_info[param_name] = param_metadata

    return param_info


def _zero12_fragment_path(temp_dir, param_name, state_name, dp_rank):
    return os.path.join(temp_dir, param_name, "0", f"{state_name}.{dp_rank:0>2d}")


def _autoep_zero12_dp_ranks(ep_rank, dp_degree, ep_size, use_data_before_expert_parallel):
    """Return stage-local ZeRO DP ranks that own one EP rank's fragments."""
    if dp_degree % ep_size != 0:
        raise RuntimeError(f"ZeRO DP degree {dp_degree} is not divisible by AutoEP size {ep_size}.")
    if use_data_before_expert_parallel:
        edp_size = dp_degree // ep_size
        return range(ep_rank * edp_size, (ep_rank + 1) * edp_size)
    return range(ep_rank, dp_degree, ep_size)


def _zero12_fragment_numel(path):
    """Element count of one ZeRO-1/2 fragment, read from its pointer file or the header of its ``torch.save`` file."""
    try:
        pointer = aio_io.read_pointer(path) if aio_io.enabled() else None
        if pointer is not None:
            return pointer["numel"]
        fragment = torch_load_mmap(path, map_location='cpu', weights_only=False)
    except Exception as e:
        raise RuntimeError(f"Cannot read AutoEP fp32 fragment {path}: {e!r}") from e
    # Report a malformed fragment here, as the merge would: counted as empty it would send the weight to the fallback,
    # whose own error (or the per-expert load) would hide the cause.
    if not torch.is_tensor(fragment):
        raise RuntimeError(f"AutoEP fp32 fragment is not a tensor: {path}")
    if fragment.dtype != torch.float32:
        raise RuntimeError(f"AutoEP fp32 fragment must be FP32, got {fragment.dtype} in {path}.")
    return fragment.numel()


def get_autoep_zero12_fp32_fallback_param_names(temp_dir, expert_param_info, slice_shapes, dp_degree,
                                                use_data_before_expert_parallel):
    """Find parameters whose fp32 master fragments do not cover an EP rank's weights, so that per-expert weights are
    needed in their place.

    A rank may legitimately have no fragment file: when the expert-data-parallel group is larger than one, ZeRO-1/2 can
    place a whole parameter in one rank's partition and leave the others empty. Only a shortfall of elements counts, as
    in the merge that consumes the fallback."""
    fallback_param_names = set()
    for param_name, metadata in expert_param_info.items():
        if param_name not in slice_shapes:
            raise RuntimeError(f"AutoEP expert parameter {param_name} is missing from checkpoint parameter shapes.")

        ep_size = metadata['ep_size']
        local_shape = tuple(slice_shapes[param_name])
        affine_map = None
        if metadata.get('expert_placement') is not None:
            logical_shape = (metadata['num_experts'], ) + local_shape[1:]
            affine_map = autoep_metadata_to_affine_map(metadata, logical_shape)

        for ep_rank in range(ep_size):
            expected_shape = affine_map.shard_shapes[ep_rank] if affine_map is not None else local_shape
            expected_numel = torch.Size(expected_shape).numel()
            if expected_numel == 0:
                continue
            dp_ranks = _autoep_zero12_dp_ranks(ep_rank, dp_degree, ep_size, use_data_before_expert_parallel)
            fragment_paths = [_zero12_fragment_path(temp_dir, param_name, "fp32", dp_rank) for dp_rank in dp_ranks]
            fragment_numel = sum(_zero12_fragment_numel(path) for path in fragment_paths if os.path.isfile(path))
            if fragment_numel < expected_numel:
                fallback_param_names.add(param_name)
                break

    return fallback_param_names


def _zero12_values_equal(left, right):
    if torch.is_tensor(left) and torch.is_tensor(right):
        return torch.equal(left, right)
    return left == right


_ZERO12_JOB = None


class _Unwound(SystemExit):
    """Raised by the SIGTERM handler of ``_exit_on_sigterm`` to unwind a worker.

    ``ProcessPoolExecutor`` catches the exception of a running task, pickles it to send it back, and then waits for the
    next task, which never comes once the executor terminates its workers. Pickling happens after the task's stack has
    unwound, so the worker exits there.
    """

    def __reduce__(self):
        os._exit(1)


def _exit_on_sigterm():
    """Make SIGTERM unwind the worker instead of killing it outright: a ``ProcessPoolExecutor`` that loses a worker
    terminates the others.

    A worker killed while it loads the async_io op leaves torch's extension lock behind, and every later load of the op
    waits for that lock forever. Unwinding runs torch's ``finally`` that releases the lock.
    """
    import signal

    def unwind(*_):
        # The executor terminates a worker again before it joins it; that SIGTERM must not interrupt the unwinding.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise _Unwound(1)

    signal.signal(signal.SIGTERM, unwind)


def _init_zero12_worker(info, args, aio_par=None, aio_settings=None):
    global _ZERO12_JOB
    _exit_on_sigterm()
    if aio_settings is not None:
        aio_io.configure(**aio_settings)
    _ZERO12_JOB = (info, args)
    if aio_par is not None:
        aio_io.set_par(aio_par)
    # One thread per worker: the workers already run in parallel, and one thread each avoids oversubscribing cores.
    torch.set_num_threads(1)


def _consolidate_zero12_worker(param_name):
    info, args = _ZERO12_JOB
    _consolidate_zero12_param(param_name, info[param_name], *args)
    return param_name


def _load_zero12_fragment(path):
    """One fragment: a pointer file of a conversion that uses DeepNVMe, or a ``torch.save`` file."""
    pointer = aio_io.read_pointer(path) if aio_io.enabled() else None
    if pointer is None:
        return torch.load(path, map_location='cpu', weights_only=False)
    return aio_io.read_fragments([pointer])[0].clone()  # the next read reuses the buffer


def _zero12_state_reads(param_name, state_name, metadata, local_shape, temp_dir, dp_degree,
                        use_data_before_expert_parallel):
    """Where every EP rank's fragments of one state of a weight (without an expert placement map) go in the consolidated
    tensor: ``([(shard, file_offset, byte_start, nbytes)], total_numel)``, the rows of ``Zero12.plan_pointer_rows``.
    Returns None when the layout is not the one the DeepNVMe paths handle: a fragment is missing, is not a pointer file,
    or has an unexpected size."""
    ep_size, num_experts = metadata['ep_size'], metadata['num_experts']
    if local_shape[0] != metadata['num_local_experts'] or num_experts != ep_size * local_shape[0]:
        return None
    expected_numel = torch.Size(local_shape).numel()
    rows = []
    for ep_rank in range(ep_size):
        numel = 0
        for dp_rank in _autoep_zero12_dp_ranks(ep_rank, dp_degree, ep_size, use_data_before_expert_parallel):
            path = _zero12_fragment_path(temp_dir, param_name, state_name, dp_rank)
            if not os.path.isfile(path):
                continue
            pointer = aio_io.read_pointer(path)
            if pointer is None:
                return None
            n = pointer["numel"]
            rows.append((pointer["shard"], pointer["offset"], (ep_rank * expected_numel + numel) * 4, n * 4))
            numel += n
        if numel != expected_numel:
            return None
    return rows, ep_size * expected_numel


def _consolidate_zero12_state_aio(param_name, state_name, metadata, local_shape, temp_dir, param_dir, dp_degree,
                                  use_data_before_expert_parallel):
    """DeepNVMe path for one state of a weight without an expert placement map: read every EP rank's fragments from the
    shards straight into its rows of one page-locked buffer and save that. Returns False, having written nothing, when
    the conversion does not use DeepNVMe, the fragments are not laid out for it (see ``_zero12_state_reads``) or the
    buffers cannot be locked; the caller then takes the general path."""
    if not aio_io.enabled():
        return False
    layout = _zero12_state_reads(param_name, state_name, metadata, local_shape, temp_dir, dp_degree,
                                 use_data_before_expert_parallel)
    if layout is None:
        return False
    rows, total = layout
    num_experts = metadata['num_experts']
    # Parallel async reads of every fragment into one page-locked buffer, serialization into a second one, and an
    # async write that completes while the next state is read (flushed at the end of the weight).
    z12 = aio_io.zero12()
    try:
        z12.ensure(total * 4)
        z12.read_pointer_rows(rows)  # locks its staging buffer before it queues a read
    except aio_io.Unsupported as e:
        print(f"[universal checkpoint] {param_name}.{state_name} not consolidated with DeepNVMe ({e})", flush=True)
        return False
    z12.save(
        {
            PARAM: z12.tensor(total * 4, (num_experts, *local_shape[1:])),
            CAT_DIM: 0,
            EP_IS_EXPERT_PARAM: True,
            EP_NUM_EXPERTS: num_experts,
        }, os.path.join(param_dir, f"{state_name}.pt"))
    return True


def _consolidate_zero12_param(param_name, metadata, temp_dir, output_dir, slice_shapes, dp_degree,
                              use_data_before_expert_parallel, fp32_fallback_dir):
    """Consolidate one AutoEP expert weight's FP32 and Adam states; independent of every other weight."""
    if param_name not in slice_shapes:
        raise RuntimeError(f"AutoEP expert parameter {param_name} is missing from checkpoint parameter shapes.")

    ep_size = metadata['ep_size']
    num_experts = metadata['num_experts']
    placement = metadata.get('expert_placement')

    local_shape = tuple(slice_shapes[param_name])
    if not local_shape:
        raise RuntimeError(f"AutoEP local shape is empty for {param_name}.")

    affine_map = None
    if placement is not None:
        logical_shape = (num_experts, ) + local_shape[1:]
        affine_map = autoep_metadata_to_affine_map(metadata, logical_shape)
    elif local_shape[0] != metadata['num_local_experts']:
        raise RuntimeError(f"AutoEP local shape mismatch for {param_name}: shape={local_shape}, "
                           f"num_local_experts={metadata['num_local_experts']}.")

    param_dir = os.path.join(output_dir, "zero", param_name)
    os.makedirs(param_dir, exist_ok=True)

    for state_name in ('fp32', 'exp_avg', 'exp_avg_sq'):
        if affine_map is None and _consolidate_zero12_state_aio(param_name, state_name, metadata, local_shape,
                                                                temp_dir, param_dir, dp_degree,
                                                                use_data_before_expert_parallel):
            continue
        ep_tensors = {}
        fp32_fallback_tensor = None
        for ep_rank in range(ep_size):
            expected_shape = affine_map.shard_shapes[ep_rank] if affine_map is not None else local_shape
            fragments = []
            dp_ranks = _autoep_zero12_dp_ranks(ep_rank, dp_degree, ep_size, use_data_before_expert_parallel)
            for dp_rank in dp_ranks:
                fragment_path = _zero12_fragment_path(temp_dir, param_name, state_name, dp_rank)
                if not os.path.isfile(fragment_path):
                    continue
                fragment = _load_zero12_fragment(fragment_path)
                if not torch.is_tensor(fragment):
                    raise RuntimeError(f"AutoEP {state_name} fragment is not a tensor: {fragment_path}")
                if fragment.dtype != torch.float32:
                    raise RuntimeError(f"AutoEP {state_name} fragment must be FP32, got {fragment.dtype} "
                                       f"in {fragment_path}.")
                fragments.append(fragment.flatten())

            expected_numel = torch.Size(expected_shape).numel()
            if not fragments and expected_numel == 0:
                local_tensor = torch.empty(expected_shape, dtype=torch.float32)
                ep_tensors[ep_rank] = local_tensor
                continue
            if not fragments:
                fallback_path = (os.path.join(fp32_fallback_dir, param_name, "fp32.pt")
                                 if fp32_fallback_dir is not None else os.path.join(param_dir, "fp32.pt"))
                if state_name == "fp32" and os.path.isfile(fallback_path):
                    if fp32_fallback_tensor is None:
                        fp32_fallback_state = torch.load(fallback_path, map_location='cpu', weights_only=False)
                        fp32_fallback_tensor = fp32_fallback_state[PARAM]
                    if affine_map is not None:
                        local_tensor = affine_map.extract(fp32_fallback_tensor, ep_rank)
                    else:
                        start = ep_rank * metadata['num_local_experts']
                        end = start + metadata['num_local_experts']
                        local_tensor = fp32_fallback_tensor[start:end]
                    ep_tensors[ep_rank] = local_tensor.reshape(expected_shape)
                    continue
                raise RuntimeError(f"Missing AutoEP {state_name} fragments for {param_name}, EP rank {ep_rank}.")

            local_tensor = torch.cat(fragments, dim=0)
            if local_tensor.numel() != expected_numel:
                fallback_path = (os.path.join(fp32_fallback_dir, param_name, "fp32.pt")
                                 if fp32_fallback_dir is not None else os.path.join(param_dir, "fp32.pt"))
                if (state_name == "fp32" and local_tensor.numel() < expected_numel and os.path.isfile(fallback_path)):
                    if fp32_fallback_tensor is None:
                        fp32_fallback_state = torch.load(fallback_path, map_location='cpu', weights_only=False)
                        fp32_fallback_tensor = fp32_fallback_state[PARAM]
                    if affine_map is not None:
                        local_tensor = affine_map.extract(fp32_fallback_tensor, ep_rank)
                    else:
                        start = ep_rank * metadata['num_local_experts']
                        end = start + metadata['num_local_experts']
                        local_tensor = fp32_fallback_tensor[start:end]
                    ep_tensors[ep_rank] = local_tensor.reshape(expected_shape)
                    continue
                raise RuntimeError(f"AutoEP {state_name} fragment size mismatch for {param_name}, "
                                   f"EP rank {ep_rank}: got {local_tensor.numel()}, expected {expected_numel}.")
            ep_tensors[ep_rank] = local_tensor.reshape(expected_shape)

        if affine_map is not None:
            full_tensor = affine_map.rebuild(ep_tensors)
        else:
            full_tensor = torch.cat([ep_tensors[rank] for rank in range(ep_size)], dim=0)
        if full_tensor.shape[0] != num_experts:
            raise RuntimeError(f"AutoEP consolidated expert count mismatch for {param_name}: "
                               f"got {full_tensor.shape[0]}, expected {num_experts}.")

        torch.save({
            PARAM: full_tensor,
            CAT_DIM: 0,
            EP_IS_EXPERT_PARAM: True,
            EP_NUM_EXPERTS: num_experts,
        }, os.path.join(param_dir, f"{state_name}.pt"))

    aio_io.flush_zero12()  # the last states' writes may still be in flight
    _save_zero12_step(param_name, temp_dir, param_dir, dp_degree)


def _save_zero12_step(param_name, temp_dir, param_dir, dp_degree):
    """The weight's optimizer step, which every expert-DP rank's fragment must agree on."""
    step_values = []
    for dp_rank in range(dp_degree):
        step_path = _zero12_fragment_path(temp_dir, param_name, "step", dp_rank)
        if os.path.isfile(step_path):
            step_values.append(torch.load(step_path, map_location='cpu', weights_only=False))
    if not step_values:
        raise RuntimeError(f"Missing AutoEP optimizer step for {param_name}.")
    if not all(_zero12_values_equal(step_values[0], value) for value in step_values[1:]):
        raise RuntimeError(f"Inconsistent AutoEP optimizer steps for {param_name}.")
    torch.save(step_values[0], os.path.join(param_dir, "step.pt"))


_ZERO12_PHASE = None
_ZERO12_STATES = ('fp32', 'exp_avg', 'exp_avg_sq')
_TENSOR_STUB = object()


class _StubTensorUnpickler(pickle.Unpickler):
    """Unpickles a ``torch.save`` pickle with every tensor replaced by ``_TENSOR_STUB``, without touching the data."""

    def find_class(self, module, name):
        if module.startswith('torch') and name.startswith('_rebuild'):
            return lambda *args, **kwargs: _TENSOR_STUB
        return super().find_class(module, name)

    def persistent_load(self, pid):
        return None


_KEY_PREFETCH_BYTES = 64 * 1024


def _prefetch_key_ranges(paths):
    """Start reading into the page cache what ``_load_keys`` reads: the pickle (the first record) and the zip directory
    (at the end). The kernel reads all files concurrently while the loads parse them one by one."""
    for path in paths:
        try:
            fd = os.open(path, os.O_RDONLY)
        except OSError:
            continue
        try:
            size = os.fstat(fd).st_size
            os.posix_fadvise(fd, 0, _KEY_PREFETCH_BYTES, os.POSIX_FADV_WILLNEED)
            os.posix_fadvise(fd, max(0, size - _KEY_PREFETCH_BYTES), _KEY_PREFETCH_BYTES, os.POSIX_FADV_WILLNEED)
        finally:
            os.close(fd)


def _load_keys(path):
    """The object saved in ``path`` with its tensors stubbed, for key checks. A mapped ``torch.load`` also reads every
    tensor record's header, a disk round trip each when the file is not in the page cache (staged with O_DIRECT), and
    holds the GIL through them; this reads only the pickle and the zip directory, which ``_prefetch_key_ranges`` can
    bring in ahead."""
    try:
        with zipfile.ZipFile(path) as z:
            pkl = [n for n in z.namelist() if n.endswith('/data.pkl') and n.count('/') == 1]
            if len(pkl) == 1:
                with z.open(pkl[0]) as f:
                    return _StubTensorUnpickler(f).load()
    except Exception:  # anything unusual gets the full load, which reports real problems
        pass
    return torch_load_mmap(path, map_location='cpu', weights_only=False)  # not mappable if saved without zip files


_PHASE_TIMEOUT = 3600


def _init_phase_worker(barrier, num_workers, aio_par, nbytes, rows, aio_settings=None):
    """Spawn, imports, DeepNVMe handles and (when the size is known) the page-locked buffers happen here, so a pool started
    early (``prestart_zero12_pool``) has all of it done by the time 2.6 starts."""
    global _ZERO12_PHASE
    _exit_on_sigterm()
    _ZERO12_PHASE = (barrier, num_workers)
    if aio_settings is not None:
        aio_io.configure(**aio_settings)
    aio_io.set_par(aio_par)
    torch.set_num_threads(1)
    if nbytes:
        z12 = aio_io.zero12()
        z12.ensure(nbytes)
        z12.ensure_stage(nbytes + rows * 2 * z12.unit)
        z12.serialize_check()


_PRESTARTED = None  # (pool, barrier, num_workers, aio_par)


def zero12_workers(expert_param_info, num_workers):
    """The worker count and DeepNVMe parallelism ``consolidate_autoep_zero12_expert_states`` uses for these weights."""
    num_workers = max(1, min(num_workers or 1, len(expert_param_info)))
    return num_workers, aio_io.default_par(num_workers)


def prestart_zero12_pool(expert_param_info, slice_shapes, dp_degree, num_workers):
    """Start the phased 2.6 worker pool now, while the earlier stages run, so that its process start-up and buffer
    allocation (about a minute for 16 workers) are off the critical path. A no-op unless phased consolidation applies;
    ``consolidate_autoep_zero12_expert_states`` uses the pool if its worker count matches and stops it otherwise.
    """
    global _PRESTARTED
    _stop_prestarted()  # one left by an earlier conversion is sized for its weights
    work = list(expert_param_info.items())
    if not work or not aio_io.enabled():
        return
    if any(name not in slice_shapes for name, _ in work) or not _phased_eligible(work, slice_shapes):
        return
    num_workers, aio_par = zero12_workers(expert_param_info, num_workers)
    if num_workers < 2:
        return
    nbytes = max(_stacked_bytes(metadata, slice_shapes[name]) for name, metadata in work)
    import atexit
    import multiprocessing
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(num_workers)
    pool = ProcessPoolExecutor(num_workers,
                               mp_context=ctx,
                               initializer=_init_phase_worker,
                               initargs=(barrier, num_workers, aio_par, nbytes, dp_degree, aio_io.settings()))
    for _ in range(num_workers):  # the executor starts a worker for each task that finds none idle
        pool.submit(int)
    _PRESTARTED = (pool, barrier, num_workers, aio_par)
    atexit.register(_stop_prestarted)
    print(
        f"[universal checkpoint] started {num_workers} expert consolidation workers early "
        f"({nbytes / 1e9:.1f} GB states)",
        flush=True)


def _stop_prestarted():
    """Stop the early pool once its workers have finished their initializers, so that none is stopped while it loads
    the async_io op (see ``_exit_on_sigterm``)."""
    global _PRESTARTED
    if _PRESTARTED is not None:
        pool = _PRESTARTED[0]
        _PRESTARTED = None
        pool.shutdown(wait=True)


def _stacked_bytes(metadata, local_shape):
    """Size of one consolidated state of a weight that ``_phased_eligible`` accepts."""
    return torch.Size(tuple(local_shape)).numel() * metadata['ep_size'] * 4


def _phased_eligible(work, slice_shapes):
    """Phased consolidation handles weights without an expert placement map whose local shape matches the metadata."""
    for param_name, metadata in work:
        if metadata.get('expert_placement') is not None:
            return False
        local_shape = tuple(slice_shapes[param_name])
        if not local_shape or local_shape[0] != metadata['num_local_experts']:
            return False
        if metadata['num_experts'] != metadata['ep_size'] * local_shape[0]:
            return False
    return True


def _phased_worker(task):
    """One worker's share of the lock-step schedule. Round r of every worker handles the r-th (weight, state) of its
    weights; weights go to workers round robin. A cycle is a read phase (every worker reads its state from the shards
    into its staging buffer, then all wait for each other), then a write phase (every worker starts the asynchronous
    write of the state it serialized in the previous cycle, and meanwhile copies and serializes this cycle's state into
    the other output buffer; then all wait for each other). Reads and writes therefore reach the device in separate phases,
    and the CPU work of one state overlaps the writes of the one before. Any error aborts the barrier so no worker
    waits forever; the caller then redoes the whole stage without phases."""
    import time
    worker_id, info, args = task
    barrier, nworkers = _ZERO12_PHASE
    temp_dir, output_dir, slice_shapes, dp_degree, use_before, _ = args
    names = list(info)
    rounds = -(-len(names) // nworkers) * len(_ZERO12_STATES)
    z12 = aio_io.zero12()
    mine = names[worker_id::nworkers]
    t = dict(read=0.0, read_barrier=0.0, write_submit=0.0, copy=0.0, save=0.0, write_wait=0.0, write_barrier=0.0)
    pending = None  # (slot, nbytes, path): serialized in the previous cycle, written in this one
    cycles = 0

    def sync(key):
        t0 = time.monotonic()
        barrier.wait(timeout=_PHASE_TIMEOUT)
        t[key] += time.monotonic() - t0

    try:
        if mine:  # growing the buffers in the loop would discard the state serialized in the cycle before
            z12.ensure(max(_stacked_bytes(info[name], slice_shapes[name]) for name in mine))
        for cycle in range(rounds + 1):
            current = None
            if cycle < rounds:
                idx = (cycle // len(_ZERO12_STATES)) * nworkers + worker_id
                if idx < len(names):
                    current = (names[idx], _ZERO12_STATES[cycle % len(_ZERO12_STATES)])
            # --- read phase
            plan = None
            if current is not None:
                name, state = current
                metadata, local_shape = info[name], tuple(slice_shapes[name])
                layout = _zero12_state_reads(name, state, metadata, local_shape, temp_dir, dp_degree, use_before)
                if layout is None:
                    raise aio_io.Unsupported(f"{name}.{state} is not made of pointer files")
                rows, total = layout
                plan, staged = z12.plan_pointer_rows(rows)
                t0 = time.monotonic()
                z12.read_planned(plan, staged)
                t['read'] += time.monotonic() - t0
            sync('read_barrier')
            # --- write phase
            if pending is not None:
                t0 = time.monotonic()
                z12.submit_write(*pending)
                t['write_submit'] += time.monotonic() - t0
            nxt = None
            if current is not None:
                name, state = current
                num_experts = metadata['num_experts']
                param_dir = os.path.join(output_dir, "zero", name)
                os.makedirs(param_dir, exist_ok=True)
                slot = cycle % 2
                t0 = time.monotonic()
                nbytes, copy_s = z12.serialize_planned(
                    {
                        PARAM: z12.tensor(total * 4, (num_experts, *local_shape[1:])),
                        CAT_DIM: 0,
                        EP_IS_EXPERT_PARAM: True,
                        EP_NUM_EXPERTS: num_experts,
                    }, slot, plan)
                t['copy'] += copy_s
                t['save'] += time.monotonic() - t0 - copy_s
                nxt = (slot, nbytes, os.path.join(param_dir, f"{state}.pt"))
                if state == _ZERO12_STATES[-1]:
                    _save_zero12_step(name, temp_dir, param_dir, dp_degree)
            t0 = time.monotonic()
            z12.flush()
            t['write_wait'] += time.monotonic() - t0
            sync('write_barrier')
            pending = nxt
            cycles += 1
    except _Unwound:
        # The executor is terminating every worker. Aborting the barrier would wait for each worker asleep at it to wake
        # up, and one that died there never does.
        raise
    except BaseException:
        barrier.abort()
        raise
    print(f"[universal checkpoint] phased consolidation pid {os.getpid()} worker {worker_id}: {cycles} cycles | " +
          " ".join(f"{k}={v:.1f}s" for k, v in t.items()),
          flush=True)
    return worker_id


def _consolidate_zero12_phased(work, args, aio_par, num_workers, slice_shapes):
    global _PRESTARTED
    import multiprocessing
    tasks = [(i, dict(work), args) for i in range(num_workers)]
    if _PRESTARTED is not None and _PRESTARTED[2:] == (num_workers, aio_par):
        pool, _PRESTARTED = _PRESTARTED[0], None
    else:
        _stop_prestarted()
        ctx = multiprocessing.get_context("spawn")
        barrier = ctx.Barrier(num_workers)
        pool = ProcessPoolExecutor(num_workers,
                                   mp_context=ctx,
                                   initializer=_init_phase_worker,
                                   initargs=(barrier, num_workers, aio_par, 0, 0, aio_io.settings()))
    # Each task waits at the barrier for the others, so the workers take one each. A worker that dies breaks the
    # executor, which then terminates the others and raises; the caller redoes the stage without phases.
    with pool:
        for _ in pool.map(_phased_worker, tasks):
            pass


def consolidate_autoep_zero12_expert_states(temp_dir,
                                            output_dir,
                                            expert_param_info,
                                            slice_shapes,
                                            dp_degree,
                                            tp_degree,
                                            use_data_before_expert_parallel,
                                            fp32_fallback_dir=None,
                                            num_workers=None):
    """Consolidate AutoEP expert FP32 and Adam states from ZeRO-1/2 fragments."""
    if tp_degree != 1:
        raise NotImplementedError("ZeRO-1/2 Universal Checkpoint conversion for AutoEP with tensor parallelism "
                                  "is not supported.")

    work = list(expert_param_info.items())
    for param_name, _ in work:
        if param_name not in slice_shapes:
            raise RuntimeError(f"AutoEP expert parameter {param_name} is missing from checkpoint parameter shapes.")
    num_workers, aio_par = zero12_workers(expert_param_info, num_workers)
    args = (temp_dir, output_dir, slice_shapes, dp_degree, use_data_before_expert_parallel, fp32_fallback_dir)
    if not (aio_io.enabled() and num_workers > 1 and _phased_eligible(work, slice_shapes)):
        _stop_prestarted()
    if num_workers == 1:
        # This runs in the caller's process, so the override must not outlive the call: a later conversion in the
        # same process would otherwise size its handles for one worker.
        previous_par = aio_io.set_par(aio_par)
        try:
            for param_name, metadata in work:
                _consolidate_zero12_param(param_name, metadata, *args)
        finally:
            aio_io.set_par(previous_par)
        return
    if aio_io.enabled() and _phased_eligible(work, slice_shapes):
        try:
            _consolidate_zero12_phased(work, args, aio_par, num_workers, slice_shapes)
            return
        except Exception as e:  # every output is rewritten (O_TRUNC) by the general schedule below
            print(
                f"[universal checkpoint] phased expert consolidation failed ({type(e).__name__}: {e}); "
                "redoing it without phases",
                flush=True)
    # Each weight reads its own fragments and writes its own files, so workers share nothing. Workers are spawned,
    # not forked: this process has already run multi-threaded torch ops and thread pools, and a forked child that
    # enters OpenMP can wait forever for threads that were not copied. The arguments reach each worker once, through
    # its initializer; only the weight's name travels per task. A worker that dies (or whose initializer raises) breaks
    # the executor, which raises instead of starting another.
    import multiprocessing
    with ProcessPoolExecutor(num_workers,
                             mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_zero12_worker,
                             initargs=(dict(work), args, aio_par, aio_io.settings())) as pool:
        for _ in pool.map(_consolidate_zero12_worker, [name for name, _ in work]):
            pass


_EXPERT_FILE_RE = re.compile(r'layer_(\d+)_expert_(\d+)_mp_rank_[^/]*_model_states\.pt')


def _expert_file_index(checkpoint_dir):
    """Map (moe_layer_id, expert id) to its expert checkpoint files, from one listing of ``checkpoint_dir``."""
    index = {}
    with os.scandir(checkpoint_dir) as entries:
        for entry in entries:
            m = _EXPERT_FILE_RE.fullmatch(entry.name)
            if m is not None:
                index.setdefault((int(m.group(1)), int(m.group(2))), []).append(entry.path)
    return index


def _indexed_expert_ckpt_path(index, checkpoint_dir, moe_layer_id, global_expert_id):
    matches = index.get((moe_layer_id, global_expert_id), [])
    if len(matches) == 1:
        return matches[0]
    # Missing or ambiguous: resolve_expert_ckpt_path raises the error for it.
    return resolve_expert_ckpt_path(checkpoint_dir, moe_layer_id, global_expert_id)


def consolidate_autoep_expert_files(checkpoint_dir,
                                    output_dir,
                                    autoep_layers_metadata,
                                    fp32_fallback_param_names=None,
                                    fp32_fallback_dir=None):
    """Consolidate per-expert checkpoint files into full-expert universal format.

    For each AutoEP layer, loads all per-expert files, stacks into
    [E_total, H, D] tensors, and saves in universal checkpoint format.

    Args:
        checkpoint_dir: Path to DeepSpeed checkpoint directory.
        output_dir: Path to universal checkpoint output directory.
        autoep_layers_metadata: AutoEP metadata list from main checkpoint.
        fp32_fallback_param_names: Parameters whose ZeRO FP32 fragments are incomplete; their per-expert weights
            must be float32. ``None`` means the per-expert files are the only source: every weight is stacked as is.
        fp32_fallback_dir: Temporary directory for fallback tensors consumed by ZeRO consolidation.

    Raises:
        FileNotFoundError: If expected expert files are missing.
        NotImplementedError: If multiple mp_rank files match one (layer, expert).
        RuntimeError: If metadata is missing or malformed.
    """
    if autoep_layers_metadata is None:
        raise RuntimeError("AutoEP metadata is missing from checkpoint. Cannot consolidate "
                           "expert files without ds_autoep_layers metadata.")
    if not isinstance(autoep_layers_metadata, list):
        raise RuntimeError(f"AutoEP metadata is malformed: expected list, got "
                           f"{type(autoep_layers_metadata).__name__}")

    index = _expert_file_index(checkpoint_dir)
    if fp32_fallback_param_names is not None:
        try:
            _prefetch_key_ranges([
                _indexed_expert_ckpt_path(index, checkpoint_dir, layer_info['moe_layer_id'], eid)
                for layer_info in autoep_layers_metadata
                if not any(f"{layer_info['expert_key_prefix']}.{wname}" in fp32_fallback_param_names
                           for wname in ('w1', 'w2', 'w3')) for eid in range(layer_info['num_experts'])
            ])
        except Exception:  # only a prefetch: the layer loop reports malformed metadata and missing files
            pass
    for layer_info in autoep_layers_metadata:
        moe_layer_id = layer_info['moe_layer_id']
        num_experts = layer_info['num_experts']
        prefix = layer_info['expert_key_prefix']
        placement = layer_info.get(AUTOEP_EXPERT_PLACEMENT)
        if placement is not None:
            validate_autoep_placement_descriptor(placement)
            if placement[AUTOEP_NUM_EXPERTS] != num_experts:
                raise RuntimeError(f"AutoEP expert placement disagrees with num_experts for {prefix}.")

        wnames = ('w1', 'w2', 'w3')
        saves = {
            wname: fp32_fallback_param_names is None or f"{prefix}.{wname}" in fp32_fallback_param_names
            for wname in wnames
        }
        expert_tensors = {wname: [] for wname in wnames if saves[wname]}
        folding_metadata = None

        paths = [_indexed_expert_ckpt_path(index, checkpoint_dir, moe_layer_id, eid) for eid in range(num_experts)]
        # One load serves all three weights. When none is stacked the file is only checked for its keys.
        if expert_tensors:
            # An explicit fallback only needs selected weights, not every tensor in the file.
            load = torch_load_mmap if len(expert_tensors) < len(wnames) else torch.load
            loads = (load(p, map_location='cpu', weights_only=False) for p in paths)
        else:
            loads = map(_load_keys, paths)
        for global_eid, (ckpt_path, sd) in enumerate(zip(paths, loads)):
            if folding_metadata is None:
                folding_metadata = sd.get(FOLDING_METADATA_KEY)
            for wname in wnames:
                key = f"{prefix}.{wname}.{global_eid}"
                if key not in sd:
                    raise RuntimeError(f"Expected key '{key}' not found in {ckpt_path}")
                if wname in expert_tensors:
                    if fp32_fallback_param_names is not None:
                        # The fallback stands in for fp32 masters; values rounded to a lower precision are not them.
                        if not torch.is_tensor(sd[key]):
                            raise RuntimeError(f"Expected a tensor for key '{key}' in {ckpt_path}, "
                                               f"got {type(sd[key]).__name__}.")
                        if sd[key].dtype != torch.float32:
                            raise RuntimeError(
                                f"The fp32 master fragments of {prefix}.{wname} are short of an expert-parallel shard, "
                                f"and {ckpt_path} holds {sd[key].dtype} values, which cannot replace fp32 masters. "
                                "Convert a checkpoint whose optimizer states hold every fp32 master of this weight.")
                    expert_tensors[wname].append(sd[key])
            del sd

        for wname in wnames:
            if wname not in expert_tensors:
                continue
            param_name = f"{prefix}.{wname}"
            # Stack to full fused tensor [E_total, H, D]
            full_tensor = torch.stack(expert_tensors[wname], dim=0)

            # Store fallbacks separately so the ZeRO merger writes each final fp32.pt once.
            param_dir = (os.path.join(fp32_fallback_dir, param_name) if fp32_fallback_dir is not None
                         and fp32_fallback_param_names is not None else os.path.join(output_dir, "zero", param_name))
            os.makedirs(param_dir, exist_ok=True)
            universal_state = {
                PARAM: full_tensor,
                CAT_DIM: 0,
                EP_IS_EXPERT_PARAM: True,
                EP_NUM_EXPERTS: num_experts,
            }
            if folding_metadata is not None:
                universal_state[FOLDING_METADATA_KEY] = folding_metadata
            aio_io.save(universal_state, os.path.join(param_dir, "fp32.pt"))
