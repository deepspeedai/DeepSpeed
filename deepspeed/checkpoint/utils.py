# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import glob
import os
import re
import torch
from .constants import (MODEL_FILE_PREFIX, MODEL_FILE_SUFFIX, OPTIM_FILE_SUFFIX, ZERO_FILE_PREFIX)


def get_model_ckpt_name_for_rank(base_folder, mp_rank_str):
    ckpt_name = os.path.join(
        base_folder,
        MODEL_FILE_PREFIX + mp_rank_str + MODEL_FILE_SUFFIX,
    )
    return ckpt_name


def get_zero_ckpt_name_for_rank(base_folder, dp_rank, mp_rank):
    zero_prefix = f'{ZERO_FILE_PREFIX}{dp_rank}'
    mp_rank_string = f'_{MODEL_FILE_PREFIX}{mp_rank:02d}'
    zero_ckpt_name = os.path.join(
        base_folder,
        zero_prefix + mp_rank_string + OPTIM_FILE_SUFFIX,
    )
    return zero_ckpt_name


def get_layer_ckpt_name_for_rank(base_folder, layer_id, tp_rank):
    ckpt_file = f'{layer_id}-model_{tp_rank:02d}{MODEL_FILE_SUFFIX}'
    ckpt_path = os.path.join(base_folder, ckpt_file)
    return ckpt_path


def raise_missing_ckpt_error(tag_dir,
                             expected_file,
                             all_ranks_pattern=None,
                             dp_rank=None,
                             dp_world_size=None,
                             mp_world_size=None):
    """
    Raises a ``FileNotFoundError`` that explains why no model states file was found for a checkpoint tag.

    Parameters:
        - ``tag_dir``: directory of the checkpoint tag.
        - ``expected_file``: name of the model states file this rank looked for.
        - ``all_ranks_pattern``: for ZeRO-3, a glob pattern matching the model states files of all
          data-parallel and model-parallel ranks. Enables the rank counts and conversion hint.
        - ``dp_rank``, ``dp_world_size``, ``mp_world_size``: this rank's data-parallel rank and the current
          world sizes, used with ``all_ranks_pattern``.
    """
    if not os.path.isdir(tag_dir):
        raise FileNotFoundError(f"Checkpoint directory {tag_dir} does not exist")

    message = f"Checkpoint directory {tag_dir} has no model states file {expected_file} for this rank."

    if all_ranks_pattern is not None:
        # ZeRO-3 writes one model states file per data-parallel and model-parallel rank.
        # Count the ranks that have one, across all model-parallel ranks, from the file names.
        rank_re = re.compile(r"zero_pp_rank_(\d+)_mp_rank_(\d+)_model_states\.pt$")
        matches = [rank_re.search(path) for path in glob.glob(all_ranks_pattern)]
        saved_dp_ranks = {int(m.group(1)) for m in matches if m}
        saved_mp_ranks = {int(m.group(2)) for m in matches if m}
        if saved_dp_ranks:
            message += f" It has files for {len(saved_dp_ranks)} data-parallel and {len(saved_mp_ranks)}" \
                f" model-parallel rank(s); the current world sizes are {dp_world_size} and {mp_world_size}."
            if max(saved_dp_ranks) > dp_rank:
                # A higher rank has a file and this one does not, so a file was lost.
                message += " The checkpoint is incomplete: restore the missing file."
            else:
                # A smaller saved world size and lost files of the last ranks look the same here.
                message += " If it was saved with different world sizes, convert it with ds_to_universal.py" \
                    " and load it with checkpoint.load_universal=true. Otherwise the checkpoint is incomplete."

    raise FileNotFoundError(message)


# We pass cloned tensors to torch.save() to avoid checkpoint bloat that occurs when torch.save()
# saves the underlying storage rather than the slice of the storage corresponding to individual tensors.
# This is a problem in DeepSpeed because we often allocate tensors using slices of large flattened buffers.
# Tensor cloning helps to avoid this problem because the storage of cloned tensors are closer to the true size.
# It is expected that the garbage collector will reclaim the cloned tensor storage to avoid memory bloat.
# See https://pytorch.org/docs/stable/notes/serialization.html#preserve-storage-sharing
def clone_tensors_for_torch_save(item, device=torch.device('cpu')):
    """
    Returns a copy of ``item`` with all enclosed tensors replaced by clones on a specified device.
    Works on individual tensors, and tensors contained/nested in lists, tuples, and dicts.

    Parameters:
        - ``item``: tensor to clone or (possibly nested) container of tensors to clone.
        - ``device``: target device (defaults to 'cpu')

    Returns:
        - copy of ``item`` with cloned tensors on target device
    """
    if torch.is_tensor(item):
        if type(device) is str:
            device = torch.device(device)
        if device == item.device:
            return item.detach().clone()
        else:
            return item.detach().to(device)
    elif isinstance(item, list):
        return [clone_tensors_for_torch_save(v, device) for v in item]
    elif isinstance(item, tuple):
        return tuple([clone_tensors_for_torch_save(v, device) for v in item])
    elif isinstance(item, dict):
        return type(item)({k: clone_tensors_for_torch_save(v, device) for k, v in item.items()})
    else:
        return item
