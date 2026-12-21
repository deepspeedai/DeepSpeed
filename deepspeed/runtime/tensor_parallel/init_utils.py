#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import base64
import os
from typing import Optional, Union

import hjson
import torch

from deepspeed.runtime.config_utils import dict_raise_error_on_duplicate_keys

_TP_MODEL_INIT_ARGS = None


def load_ds_config(config: Union[str, dict]) -> dict:
    if isinstance(config, dict):
        return config
    if isinstance(config, str):
        if os.path.exists(config):
            return hjson.load(open(config, "r"), object_pairs_hook=dict_raise_error_on_duplicate_keys)
        try:
            config_decoded = base64.urlsafe_b64decode(config).decode('utf-8')
            return hjson.loads(config_decoded)
        except (UnicodeDecodeError, AttributeError, ValueError) as exc:
            raise ValueError(
                f"Expected a string path to an existing deepspeed config, or a dictionary or a valid base64. "
                f"Received: {config}") from exc
    raise ValueError(f"Expected a string path to an existing deepspeed config, or a dictionary or a valid base64. "
                     f"Received: {config}")


def _validate_same_tp_model_init_args(existing_args, tp_size, dtype, tp_group, dist_module):
    if existing_args["tp_size"] != tp_size or existing_args["dtype"] != dtype:
        raise ValueError("Conflicting tp_model_init arguments detected across multiple calls.")

    existing_group = existing_args.get("tp_group")
    if existing_group is None and tp_group is None:
        return
    if (existing_group is None) != (tp_group is None):
        raise ValueError("Conflicting tp_model_init arguments detected across multiple calls.")

    if _tp_group_ranks(existing_group, dist_module) != _tp_group_ranks(tp_group, dist_module):
        raise ValueError("Conflicting tp_model_init arguments detected across multiple calls.")


def record_tp_model_init_args(tp_size, dtype, tp_group, dist_module, model=None):
    global _TP_MODEL_INIT_ARGS
    new_args = {
        "tp_size": tp_size,
        "dtype": dtype,
        "tp_group": tp_group,
    }

    if model is not None:
        from deepspeed.utils import groups
        existing_args = groups.get_module_handle(model, "_ds_tp_model_init_args")
        if existing_args is not None:
            _validate_same_tp_model_init_args(existing_args, tp_size, dtype, tp_group, dist_module)
            return
        # The arguments may hold a process group, which must not make the model uncopyable.
        groups.set_module_handle(model, "_ds_tp_model_init_args", new_args)
        return

    if _TP_MODEL_INIT_ARGS is None:
        _TP_MODEL_INIT_ARGS = new_args
        return

    _validate_same_tp_model_init_args(_TP_MODEL_INIT_ARGS, tp_size, dtype, tp_group, dist_module)


def tp_group_world_size(tp_group, dist_module):
    if tp_group is None or dist_module is None:
        return None
    return dist_module.get_world_size(group=tp_group)


def _tp_group_ranks(tp_group, dist_module):
    group_size = tp_group_world_size(tp_group, dist_module)
    if group_size is None or group_size < 0:
        # No group, or this rank is not a member of it.
        return group_size
    return [dist_module.get_global_rank(tp_group, group_rank) for group_rank in range(group_size)]


def infer_config_dtype(config_dict: dict) -> Optional[torch.dtype]:
    bf16_config = config_dict.get("bf16", {})
    if isinstance(bf16_config, dict) and bf16_config.get("enabled", False):
        return torch.bfloat16
    fp16_config = config_dict.get("fp16", {})
    if isinstance(fp16_config, dict) and fp16_config.get("enabled", False):
        return torch.float16
    return None


def _find_tp_model_init_args(model, dist_module):
    """Return the tp_model_init arguments recorded for ``model``, and an error if its submodules were given
    different ones."""
    from deepspeed.utils import groups
    found_args = None
    if isinstance(model, torch.nn.Module):
        for module in model.modules():
            args = groups.get_module_handle(module, "_ds_tp_model_init_args")
            if args is None:
                continue
            if found_args is None:
                found_args = args
                continue
            try:
                _validate_same_tp_model_init_args(found_args, args["tp_size"], args["dtype"], args["tp_group"],
                                                  dist_module)
            except ValueError:
                return found_args, "The model's submodules were given conflicting tp_model_init arguments."
    if found_args is None:
        return _TP_MODEL_INIT_ARGS, None
    return found_args, None


def _tp_model_init_dtype_error(config_dict, dtype):
    config_dtype = infer_config_dtype(config_dict)
    if config_dtype is not None and config_dtype != dtype:
        return f"Conflicting dtype: config uses {config_dtype} but tp_model_init requested {dtype}."

    tp_dtype = (config_dict.get("tensor_parallel") or {}).get("dtype")
    if tp_dtype is not None:
        if isinstance(tp_dtype, str):
            tp_dtype_map = {
                "fp16": torch.float16,
                "bf16": torch.bfloat16,
                "fp32": torch.float32,
            }
            tp_dtype_value = tp_dtype_map.get(tp_dtype.lower())
        else:
            tp_dtype_value = tp_dtype
        if tp_dtype_value is not None and tp_dtype_value != dtype:
            return f"Conflicting tensor_parallel.dtype in config ({tp_dtype}) and tp_model_init ({dtype})."
    return None


def _tp_model_init_layout_error(config_dict, recorded_args, dist_module):
    tp_size = recorded_args["tp_size"]
    tp_section = config_dict.get("tensor_parallel") or {}
    config_size = tp_section.get("autotp_size")
    if config_size is not None and config_size != tp_size:
        return f"Conflicting tensor_parallel.autotp_size in config ({config_size}) and tp_model_init ({tp_size})."

    tp_config = tp_section.get("tp") or {}
    if not isinstance(tp_config, dict):
        return "tensor_parallel.tp must be a dict when provided."
    config_size = tp_config.get("tp_size")
    if config_size is not None and config_size != tp_size:
        return f"Conflicting tensor_parallel.tp.tp_size in config ({config_size}) and tp_model_init ({tp_size})."

    tp_group = recorded_args["tp_group"]
    config_group = tp_config.get("tp_group")
    if tp_group is not None and config_group is not None and config_group is not tp_group:
        return "Conflicting tensor_parallel.tp.tp_group in config and tp_model_init."
    group_size = tp_group_world_size(tp_group, dist_module)
    if group_size is not None and group_size != tp_size:
        return f"tp_model_init tp_size ({tp_size}) does not match tp_group size ({group_size})."
    return None


def merge_tp_model_init_into_config(config_dict: dict, mpu, mesh_param, dist_module, model=None, args=None):
    """Return the config with the tp_model_init settings of ``model`` merged into a copy, and the recorded
    ``tp_group``, which is kept out of the config because the config is printed and saved with checkpoints."""
    recorded_args, record_error = _find_tp_model_init_args(model, dist_module)
    layout_error = None
    dtype_error = None
    dtype_id = 0
    if recorded_args is not None:
        dtype = recorded_args["dtype"]
        dtype_error = _tp_model_init_dtype_error(config_dict, dtype)
        dtype_id = {torch.float16: 1, torch.bfloat16: 2, torch.float32: 3, torch.float64: 4}.get(dtype, 0)
        layout_error = _tp_model_init_layout_error(config_dict, recorded_args, dist_module)
    if mpu is None and dist_module is not None and hasattr(dist_module, "is_initialized") \
            and dist_module.is_initialized() and hasattr(dist_module, "all_reduce"):
        # Every rank takes part whether or not it found a record, so that a rank which did not cannot leave the
        # others waiting in a collective.
        from deepspeed.accelerator import get_accelerator
        local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK"))
        arg_device_rank = getattr(args, "device_rank", None)
        device_rank = (arg_device_rank if arg_device_rank is not None else
                       (int(local_rank_env) if local_rank_env is not None else -1))
        if get_accelerator().is_available() and device_rank >= 0:
            get_accelerator().set_device(device_rank)
        # Reducing each value and its negation gives both extrema. A local config error must
        # stop every rank before any peer starts creating groups.
        recorded_size = 0 if recorded_args is None else int(recorded_args["tp_size"])
        local_flags = [
            recorded_args is not None, recorded_args is None, record_error is not None, layout_error is not None,
            recorded_size, -recorded_size, dtype_id, -dtype_id, dtype_error is not None
        ]
        flags = torch.tensor([int(flag) for flag in local_flags], device=get_accelerator().current_device_name())
        dist_module.all_reduce(flags, op=dist_module.ReduceOp.MAX)
        (any_recorded, any_unrecorded, any_record_error, any_layout_error, largest_size, negated_smallest_size,
         largest_dtype, negated_smallest_dtype, any_dtype_error) = flags.tolist()
        if any_recorded and any_unrecorded:
            raise ValueError("tp_model_init was applied to the model on some ranks but not on others.")
        if any_recorded and largest_size != -negated_smallest_size:
            # Group creation sizes its mesh from this, so ranks that disagree would build different groups.
            raise ValueError("tp_model_init was given different tp_size values on different ranks.")
        if largest_dtype != -negated_smallest_dtype:
            raise ValueError("tp_model_init was given different dtype values on different ranks.")
        if any_dtype_error:
            raise ValueError(dtype_error or "Conflicting dtype in config and tp_model_init on another rank.")
        if any_layout_error:
            raise ValueError(
                layout_error
                or "Conflicting tensor_parallel config or tp_group size in tp_model_init on another rank.")
        if any_record_error:
            raise ValueError(record_error or "The model's submodules were given conflicting tp_model_init "
                             "arguments on another rank.")
    elif record_error is not None:
        raise ValueError(record_error)
    elif dtype_error is not None:
        raise ValueError(dtype_error)
    if recorded_args is None:
        return config_dict, None

    tp_size = recorded_args["tp_size"]
    tp_group = recorded_args["tp_group"]

    if tp_group is not None and mpu is not None:
        raise ValueError("tp_model_init provided tp_group; deepspeed.initialize must not receive mpu.")
    if layout_error is not None:
        raise ValueError(layout_error)
    from deepspeed.utils import groups
    if tp_group is None and mpu is None and mesh_param is None and tp_size <= 1 and groups.mpu is None \
            and groups.mesh_device is None and not groups._EXPERT_PARALLEL_GROUP:
        # Auto-create TP groups for compatibility with HF Trainer (mpu is not passed). With tp_size > 1, or after
        # an earlier engine, the engine creates its own groups, which may differ from an earlier engine's (#9081).
        groups._init_tp_mesh_device(tensor_model_parallel_size=tp_size)

    # Merge into copies, so that the caller's dict, which may configure other models, keeps its settings.
    config_dict = dict(config_dict)
    tp_section = dict(config_dict.get("tensor_parallel") or {})
    tp_config = dict(tp_section.get("tp") or {})
    tp_section["autotp_size"] = tp_size
    tp_config["tp_size"] = tp_size
    tp_section["tp"] = tp_config
    config_dict["tensor_parallel"] = tp_section
    return config_dict, tp_group
