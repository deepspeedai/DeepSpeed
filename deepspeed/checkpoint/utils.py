# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from copy import deepcopy
import glob
import math
import mmap
import os
import re
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
import torch
from .constants import (MODEL_FILE_PREFIX, MODEL_FILE_SUFFIX, OPTIM_FILE_SUFFIX, ZERO_FILE_PREFIX)

# Copying a file with parallel direct I/O only pays off for large files, e.g. the model-states file.
COPY_WORKERS = 8
PARALLEL_COPY_MIN_BYTES = 1 << 30
COPY_CHUNK_BYTES = 8 << 20
DIRECT_IO_ALIGN = 4096
# Linux ioctl that makes a file share the blocks of another, copy-on-write (XFS, Btrfs).
FICLONE = 0x40049409


def glob_checkpoint_files(directory, pattern):
    """Match file names literally under the given directory except for wildcards in the pattern."""
    return glob.glob(os.path.join(glob.escape(os.fspath(directory)), pattern))


def fast_writer_files(pattern):
    """Resolve each logical checkpoint name to one FAST copy. The wildcard denotes a numeric rank."""
    directory, filename = os.path.split(pattern)
    rank_pattern = re.escape(filename).replace(r'\*', '[0-9]+')
    suffix = re.compile(rf'({rank_pattern})-([0-9]+)\.([0-9]+)')
    replicas = {}
    for path in glob_checkpoint_files(directory, filename + '-*'):
        match = suffix.fullmatch(os.path.basename(path))
        if not match:
            continue
        name, writer, count = match.groups()
        writer, count = int(writer), int(count)
        if writer >= count or not os.path.isfile(path):
            continue
        # Writers save whole files. Node-local storage may lack writer 0, and io_multiplier
        # can make the advertised count larger than the number of actual writers.
        logical = os.path.join(directory, name)
        previous = replicas.get(logical)
        if previous and previous[1] != count:
            raise ValueError(f"Conflicting FAST writer counts for {logical}")
        if not previous or writer < previous[0]:
            replicas[logical] = (writer, count, path)
    return {name: entry[2] for name, entry in replicas.items()}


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


def torch_load_mmap(path, **kwargs):
    """``torch.load`` that memory-maps ``path`` when torch and the file format allow it.

    Checkpoint conversion and universal loading often need only a slice of each tensor, or only the
    non-tensor entries of a file. A mapped file reads just the pages they touch, instead of reading
    and copying the whole file into memory first.
    """
    from deepspeed.utils.torch import required_torch_version
    # torch.load gained mmap in 2.1, and only the zipfile format (torch.save's default since 1.6) can be mapped.
    if required_torch_version(min_version=2.1) and isinstance(path, (str, os.PathLike)) and zipfile.is_zipfile(path):
        kwargs["mmap"] = True
    return torch.load(path, **kwargs)


def copy_state_except(state, keep):
    """A copy of the dict ``state`` that shares nothing with it but the value of ``keep``, so that it does not depend
    on the file ``state`` was memory-mapped from. The values are copied in one operation, so tensors and objects that
    several of them share (or views of one storage) are still shared in the copy, as they are in a normal load."""
    copied = deepcopy({key: value for key, value in state.items() if key != keep})
    return {key: state[key] if key == keep else copied[key] for key in state}


def get_layer_ckpt_name_for_rank(base_folder, layer_id, tp_rank):
    ckpt_file = f'{layer_id}-model_{tp_rank:02d}{MODEL_FILE_SUFFIX}'
    ckpt_path = os.path.join(base_folder, ckpt_file)
    return ckpt_path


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


def detach_tensors(item):
    """
    Returns ``item`` with every enclosed tensor (nested in lists, tuples and dicts) detached: the same storage on the
    same device, without ``requires_grad``. A tensor's ``ds_id``, by which ZeRO-3 NVMe module-only loads find the swap
    file of a saved fp32 partition, is kept.
    """
    if torch.is_tensor(item):
        detached = item.detach()
        if hasattr(item, 'ds_id'):
            detached.ds_id = item.ds_id
        return detached
    elif isinstance(item, list):
        return [detach_tensors(v) for v in item]
    elif isinstance(item, tuple):
        return tuple(detach_tensors(v) for v in item)
    elif isinstance(item, dict):
        return type(item)({k: detach_tensors(v) for k, v in item.items()})
    else:
        return item


def _clone_file(src, dst):
    """Make ``dst`` share the blocks of ``src``; False where the file system cannot."""
    try:
        import fcntl
        with open(src, 'rb') as fin, open(dst, 'wb') as fout:
            fcntl.ioctl(fout.fileno(), FICLONE, fin.fileno())
        return True
    except (ImportError, OSError):
        return False


def _direct_copy(src, dst, size, num_workers):
    """Copy ``src`` to ``dst`` with O_DIRECT, ``num_workers`` threads each taking every ``num_workers``-th chunk.

    Buffered writes into one file serialize on its inode lock in XFS, so a single file takes buffered writes at a
    fraction of the bandwidth of striped NVMe storage; direct writes within the file size do not serialize.
    """
    aligned = size // DIRECT_IO_ALIGN * DIRECT_IO_ALIGN
    num_chunks = math.ceil(aligned / COPY_CHUNK_BYTES)
    with open(dst, 'wb') as fout:
        os.ftruncate(fout.fileno(), size)

    def copy_chunks(first):
        # An anonymous mapping is page aligned, as O_DIRECT requires of its buffers.
        buf = memoryview(mmap.mmap(-1, COPY_CHUNK_BYTES))
        fin = os.open(src, os.O_RDONLY | os.O_DIRECT)
        try:
            fout = os.open(dst, os.O_WRONLY | os.O_DIRECT)
            try:
                for chunk in range(first, num_chunks, num_workers):
                    offset = chunk * COPY_CHUNK_BYTES
                    view = buf[:min(COPY_CHUNK_BYTES, aligned - offset)]
                    if os.preadv(fin, [view], offset) != len(view) or os.pwritev(fout, [view], offset) != len(view):
                        raise OSError(f'short direct I/O copying {src} at byte {offset}')
            finally:
                os.close(fout)
        finally:
            os.close(fin)

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        copies = [executor.submit(copy_chunks, first) for first in range(num_workers)]
        for copy in copies:
            copy.result()
    if size > aligned:
        with open(src, 'rb') as fin, open(dst, 'r+b') as fout:
            fin.seek(aligned)
            fout.seek(aligned)
            fout.write(fin.read())


def copy_file(src, dst_dir, num_workers=COPY_WORKERS):
    """Copy ``src`` into ``dst_dir``: a large file as a reflink where the file system supports it, else with
    ``num_workers`` threads of direct I/O."""
    dst = os.path.join(dst_dir, os.path.basename(src))
    # Opening dst for writing would truncate src before the copy reads it.
    if os.path.exists(dst) and os.path.samefile(src, dst):
        raise shutil.SameFileError(f"{src!r} and {dst!r} are the same file")
    size = os.path.getsize(src)
    if size >= PARALLEL_COPY_MIN_BYTES:
        if _clone_file(src, dst):
            shutil.copystat(src, dst)
            return
        if num_workers > 1 and hasattr(os, 'O_DIRECT') and hasattr(os, 'preadv'):
            try:
                _direct_copy(src, dst, size, num_workers)
                shutil.copystat(src, dst)
                return
            except OSError:
                # Some file systems do not support direct I/O.
                pass
    shutil.copy2(src, dst_dir)
