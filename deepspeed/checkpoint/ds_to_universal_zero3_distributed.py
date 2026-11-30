#!/usr/bin/env python

# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Multi-node parallel ZeRO-3 -> Universal Checkpoint converter.

Upstream `deepspeed/checkpoint/ds_to_universal.py` (stage 3) writes every dp shard out as one small file per
(param, state, dp rank) under tmp/, then reads them all back to concatenate. That moves every byte twice and
puts params x dp x 3 files on the filesystem.

None of that is needed. In ZeRO-3 each sub-group is flattened and every param gets the same
ceil(numel / dp) slot in every dp shard, so the position of every param slice in every shard follows from
(param_shapes, dp_degree). Each rank therefore:

  1. builds that layout (deterministic, identical on all ranks, no communication),
  2. takes its share of (param, state) work items, balanced by numel,
  3. mmaps the dp optimizer shards and copies just its slices into the final tensor,
  4. writes `zero/<param>/<state>.pt` directly.

One read + one write per byte, no tmp dir. Output is loadable by DeepSpeed's ZeRO-3 universal loader
(`load_hp_checkpoint_state_from_checkpoint_dir_stage3`) at any dp degree.

Launch (input and output must be on a filesystem every node can see, e.g. /checkpoint):

    mpirun -np 64 --hostfile hosts python -m deepspeed.checkpoint.ds_to_universal_zero3_distributed \\
        --input_folder  /checkpoint/run/global_step1000 \\
        --output_folder /checkpoint/run/global_step1000_universal

Runs as a single process if started without mpirun.
"""

import argparse
import glob
import heapq
import math
import os
import re
import shutil
import sys
import time
import traceback
from dataclasses import dataclass

import torch
from deepspeed.checkpoint.constants import (FP32_FLAT_GROUPS, OPTIMIZER_STATE_DICT, PARAM_GROUPS, PARAM_SHAPES,
                                            PARTITION_COUNT)

STATES = ("fp32", "exp_avg", "exp_avg_sq")  # what the ZeRO-3 universal loader reads back


# --------------------------------------------------------------------------------------------------------------
# Communication: MPI if launched by mpirun, otherwise a single process.
# --------------------------------------------------------------------------------------------------------------
class Comm:

    def __init__(self):
        try:
            from mpi4py import MPI
            self._comm = MPI.COMM_WORLD
        except ImportError:
            launched = next((os.environ[k] for k in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE") if k in os.environ), "1")
            if int(launched) > 1:
                sys.exit("launched under mpirun but mpi4py is not installed: every process would redo all the work")
            self._comm = None
        self.rank = self._comm.Get_rank() if self._comm else 0
        self.size = self._comm.Get_size() if self._comm else 1

    def barrier(self):
        if self._comm:
            self._comm.Barrier()

    def gather(self, obj):
        return self._comm.gather(obj, root=0) if self._comm else [obj]

    def abort(self):
        if self._comm:
            self._comm.Abort(1)
        sys.exit(1)


def log0(comm, *args):
    if comm.rank == 0:
        print(*args, flush=True)


# --------------------------------------------------------------------------------------------------------------
# Layout: where each param's partition sits inside every dp shard.
# --------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Param:
    name: str
    shape: torch.Size
    group: int  # sub-group index: param_shapes[g] <-> optimizer state[g] <-> fp32_flat_groups[g]
    offset: int  # start of this param's partition in each shard's flat sub-group tensor
    part: int  # partitioned numel = ceil(numel / dp); the last ranks hold padding

    @property
    def numel(self):
        return self.shape.numel()


def build_layout(param_shapes, dp):
    params, group_numels = [], []
    for g, shapes in enumerate(param_shapes):
        offset = 0
        for name, shape in shapes.items():
            part = math.ceil(shape.numel() / dp)
            params.append(Param(name, torch.Size(shape), g, offset, part))
            offset += part
        group_numels.append(offset)
    return params, group_numels


def assign(items, size, rank):
    """Longest-processing-time greedy: biggest items first, each to the least loaded rank. Deterministic."""
    heap = [(0, r) for r in range(size)]
    mine = []
    for item in sorted(items, key=lambda it: (-it[0].numel, it[0].name, it[1])):
        load, r = heapq.heappop(heap)
        if r == rank:
            mine.append(item)
        heapq.heappush(heap, (load + item[0].numel, r))
    # walk each shard tensor front to back for readahead-friendly access
    return sorted(mine, key=lambda it: (it[1], it[0].group, it[0].offset))


# --------------------------------------------------------------------------------------------------------------
# Shards
# --------------------------------------------------------------------------------------------------------------
def dp_sorted_files(folder, suffix):
    files = glob.glob(os.path.join(folder, f"*_{suffix}.pt"))
    if not files:
        raise FileNotFoundError(f"no *_{suffix}.pt files in {folder}")
    pat = re.compile(rf"zero_pp_rank_(\d+)_mp_rank_(\d+)_{suffix}\.pt$")
    ranked = []
    for f in files:
        m = pat.search(os.path.basename(f))
        if not m:
            raise ValueError(f"unexpected file name {f}")
        if int(m.group(2)) != 0:
            raise NotImplementedError(f"ZeRO-3 with model parallelism (mp_rank > 0) is not supported: {f}")
        ranked.append((int(m.group(1)), f))
    ranked.sort()
    if [r for r, _ in ranked] != list(range(len(ranked))):
        raise ValueError(f"dp ranks of *_{suffix}.pt are not contiguous from 0: {[r for r, _ in ranked]}")
    return [f for _, f in ranked]


class Shards:
    """dp optimizer shards, mmapped on first use; only the pages we narrow into are actually read."""

    def __init__(self, files, group_numels):
        self.files, self.group_numels, self._sd = files, group_numels, {}

    def _load(self, dp):
        if dp not in self._sd:
            sd = torch.load(self.files[dp], map_location="cpu", mmap=True, weights_only=False)[OPTIMIZER_STATE_DICT]
            if sd.get(PARTITION_COUNT, len(self.files)) != len(self.files):
                raise ValueError(
                    f"{self.files[dp]}: partition_count={sd[PARTITION_COUNT]}, found {len(self.files)} shards")
            for g, n in enumerate(self.group_numels):
                for key in STATES:
                    got = self._flat(sd, g, key).numel()
                    if got != n:
                        raise ValueError(f"{self.files[dp]}: sub-group {g} {key} has {got} elements, layout says {n}")
            self._sd[dp] = sd
        return self._sd[dp]

    @staticmethod
    def _flat(sd, g, key):
        return sd[FP32_FLAT_GROUPS][g] if key == "fp32" else sd[OPTIMIZER_STATE_DICT]["state"][g][key]

    def flat(self, dp, g, key):
        return self._flat(self._load(dp), g, key)


def gather_param(shards, p, key, dp):
    """Concatenate p's partitions from all dp shards, dropping the padding at the tail."""
    out = None
    for r in range(dp):
        n = min(p.part, p.numel - r * p.part)
        if n <= 0:  # the remaining ranks hold only padding
            break
        src = shards.flat(r, p.group, key).narrow(0, p.offset, n)
        if out is None:
            out = torch.empty(p.numel, dtype=src.dtype)
        out.narrow(0, r * p.part, n).copy_(src)
    return out.view(p.shape)


def atomic_save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def slim_optimizer_state(optim_file):
    """Global optimizer state for zero/optimizer_state.pt.

    The loader reads only `step`, `param_groups` and the loss-scaler fields from it, so the flat tensors are left
    out. Upstream copies all of dp rank 0's shard into this file."""
    sd = torch.load(optim_file, map_location="cpu", mmap=True, weights_only=False)[OPTIMIZER_STATE_DICT]
    osd = sd[OPTIMIZER_STATE_DICT]
    scalar_state = {
        g: {
            k: v
            for k, v in s.items() if not (torch.is_tensor(v) and v.dim() > 0)
        }
        for g, s in osd["state"].items()
    }
    out = {k: v for k, v in sd.items() if k != FP32_FLAT_GROUPS}
    out[OPTIMIZER_STATE_DICT] = {**osd, "state": scalar_state}
    out[PARAM_GROUPS] = osd[PARAM_GROUPS]
    return out


# --------------------------------------------------------------------------------------------------------------
def convert(args, comm):
    t0 = time.time()
    optim_files = dp_sorted_files(args.input_folder, "optim_states")
    model_files = dp_sorted_files(args.input_folder, "model_states")
    dp = len(optim_files)
    if len(model_files) != dp:
        raise ValueError(f"{dp} optim_states files but {len(model_files)} model_states files")

    param_shapes = torch.load(model_files[0], map_location="cpu", mmap=True, weights_only=False)[PARAM_SHAPES]
    params, group_numels = build_layout(param_shapes, dp)
    items = [(p, key) for p in params for key in STATES]
    mine = assign(items, comm.size, comm.rank)
    zero_dir = os.path.join(args.output_folder, "zero")
    log0(
        comm, f"dp={dp} sub_groups={len(group_numels)} params={len(params)} "
        f"numel={sum(p.numel for p in params):,} ranks={comm.size} items={len(items)}")

    # 1. params: every rank copies its share straight from the shards into the final files
    shards = Shards(optim_files, group_numels)
    nbytes = 0
    for i, (p, key) in enumerate(mine):
        path = os.path.join(zero_dir, p.name, f"{key}.pt")
        if args.resume and os.path.exists(path):
            continue
        t = gather_param(shards, p, key, dp)
        atomic_save(t, path)
        nbytes += t.numel() * t.element_size()
        if comm.rank == 0 and (i + 1) % max(1, len(mine) // 20) == 0:
            print(f"  rank0 {i + 1}/{len(mine)} items, {time.time() - t0:.0f}s", flush=True)

    # 2. small files: global optimizer state on rank 0, model_states copies spread over all ranks
    if comm.rank == 0:
        atomic_save(slim_optimizer_state(optim_files[0]), os.path.join(zero_dir, "optimizer_state.pt"))
    for f in model_files[comm.rank::comm.size]:
        shutil.copy2(f, args.output_folder)

    stats = comm.gather((nbytes, time.time() - t0))
    comm.barrier()

    # 3. point latest_universal at the output only once every rank has finished
    if comm.rank == 0:
        root, tag = os.path.split(args.output_folder)
        with open(os.path.join(root, "latest_universal"), "w") as f:
            f.write(tag)
        total = sum(b for b, _ in stats)
        wall = time.time() - t0
        slowest = max(s for _, s in stats)
        print(
            f"*** Done: {total / 2**30:.1f} GiB written in {wall:.1f}s ({total / 2**30 / wall:.2f} GiB/s), "
            f"slowest rank {slowest:.1f}s -> {args.output_folder}",
            flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input_folder", required=True, help="ZeRO-3 checkpoint folder (the global_stepN dir)")
    ap.add_argument("--output_folder", required=True, help="Universal checkpoint folder to create")
    ap.add_argument("--resume", action="store_true", help="Skip param files that already exist (writes are atomic)")
    args = ap.parse_args()
    args.input_folder = os.path.abspath(args.input_folder)
    args.output_folder = os.path.abspath(args.output_folder)  # also strips a trailing '/' for latest_universal
    return args


def main():
    comm = Comm()
    args = parse_args()
    try:
        convert(args, comm)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        comm.abort()  # don't leave the other ranks hanging in the barrier


if __name__ == "__main__":
    main()
