#!/usr/bin/env python

# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Multi-node parallel ZeRO -> Universal Checkpoint converter (ZeRO-1, ZeRO-2, BF16_Optimizer and ZeRO-3).

`ds_to_universal.py` writes every optimizer shard out as one small file per (param, state, rank) under tmp/,
then reads them all back to merge them. That moves every byte twice, puts params x ranks x 4 files on the
filesystem, and runs on one node.

None of that is needed. Where each parameter's slice sits in each shard is known up front: ZeRO-1/2 shards
record it in their param_slice_mappings, and ZeRO-3 gives every param the same ceil(numel / dp) slot in every
dp shard. So every rank:

  1. builds the same plan of (param, state) work items, balanced by size,
  2. mmaps the optimizer shards and reads just the slices of its items,
  3. merges them with the rules `ds_to_universal.py` uses (TP patterns, vocab padding, sub-params, ...),
  4. writes `zero/<param>/<state>.pt` directly.

One read and one write per byte, no tmp dir. For ZeRO-1/2 the output is the same as `ds_to_universal.py`'s.

Launch with the deepspeed launcher, torchrun or mpirun; input and output must be on a filesystem every node can
see, e.g. /checkpoint. No GPU is used.

    deepspeed --hostfile hosts --module deepspeed.checkpoint.ds_to_universal_zero3_distributed \\
        --input_folder  /checkpoint/run/global_step1000 \\
        --output_folder /checkpoint/run/global_step1000_universal

    torchrun --nnodes 4 --nproc_per_node 8 ... -m deepspeed.checkpoint.ds_to_universal_zero3_distributed ...
    mpirun -np 64 --hostfile hosts python -m deepspeed.checkpoint.ds_to_universal_zero3_distributed ...

Started directly, it runs as a single process.
"""

import argparse
import glob
import hashlib
import heapq
import math
import os
import pickle
import re
import shutil
import socket
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from types import SimpleNamespace

import torch
from torch.distributed import TCPStore
from deepspeed.checkpoint import DeepSpeedCheckpoint
from deepspeed.checkpoint import ds_to_universal as d2u
from deepspeed.checkpoint.constants import (BASE_OPTIMIZER_STATE, FP32_FLAT_GROUPS, OPTIMIZER_STATE_DICT, PARAM_GROUPS,
                                            PARAM_SHAPES, PARAM_SLICE_MAPPINGS, PARTITION_COUNT,
                                            PIPELINE_REPLICATED_PARAMETER_PATTERNS, SINGLE_PARTITION_OF_FP32_GROUPS,
                                            UNIVERSAL_CHECKPOINT_INFO)
from deepspeed.checkpoint.utils import load_mmap

STATES = ("fp32", "exp_avg", "exp_avg_sq")  # what the universal loaders read back
COPY_CHUNK_BYTES = 256 << 20


# --------------------------------------------------------------------------------------------------------------
# Communication: the ranks the launcher started (deepspeed, torchrun or mpirun), or a single process.
# --------------------------------------------------------------------------------------------------------------
class Comm:
    """The converter's ranks: every process the deepspeed launcher, torchrun or mpirun started, or just this one.

    Ranks exchange only small metadata (the shard index, a digest of the work list, stats), so they share a TCPStore,
    one key-value server on rank 0, instead of a process group: setting up gloo took 27 s for 32 ranks on one node,
    the store under a second for 64."""

    PREFIX = "ds_to_universal/"

    def __init__(self, timeout_minutes):
        self.rank, self.size, self._store, self._seq, self._serves = 0, 1, None, 0, False
        timeout = timedelta(minutes=timeout_minutes)
        mpi_size = next((int(os.environ[k]) for k in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE") if k in os.environ), 1)
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:  # deepspeed launcher or torchrun
            self.rank, self.size = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
            host, port = os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"])
            # torchrun's agent already serves a store there; the deepspeed launcher serves none
            self._serves = self.rank == 0 and os.environ.get("TORCHELASTIC_USE_AGENT_STORE") != "True"
            self._store = TCPStore(host,
                                   port,
                                   self.size if self._serves else None,
                                   self._serves,
                                   timeout,
                                   wait_for_workers=False)
        elif mpi_size > 1:  # mpirun: MPI only tells rank 0's address to the others
            from mpi4py import MPI
            mpi = MPI.COMM_WORLD
            self.rank, self.size, self._serves = mpi.Get_rank(), mpi.Get_size(), mpi.Get_rank() == 0
            if self._serves:
                host = os.environ.get("MASTER_ADDR") or self._own_address()
                self._store = TCPStore(host,
                                       int(os.environ.get("MASTER_PORT", "0")),
                                       self.size,
                                       True,
                                       timeout,
                                       wait_for_workers=False)
                address = (host, self._store.port)
            host, port = mpi.bcast(address if self._serves else None, root=0)
            if not self._serves:
                self._store = TCPStore(host, port, None, False, timeout)

    @staticmethod
    def _own_address():
        """This host's address on the interface that routes off the node (a UDP connect sends no packet)."""
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect(("10.255.255.255", 1))
                return sock.getsockname()[0]
        except OSError:
            return socket.gethostbyname(socket.gethostname())

    def _key(self, kind):
        self._seq += 1  # every rank makes the same calls in the same order, so the keys agree
        return f"{self.PREFIX}{kind}{self._seq}"

    def barrier(self):
        if self._store is None:
            return
        key = self._key("barrier")
        if self._store.add(key, 1) == self.size:
            self._store.set(key + "/done", b"1")
        self._store.wait([key + "/done"])

    def allgather(self, obj):
        if self._store is None:
            return [obj]
        key = self._key("allgather")
        self._store.set(f"{key}/{self.rank}", pickle.dumps(obj))
        keys = [f"{key}/{r}" for r in range(self.size)]
        self._store.wait(keys)
        return [pickle.loads(v) for v in self._store.multi_get(keys)]

    def close(self):
        """Rank 0 serves the store, so it leaves only after every other rank has made its last request."""
        if self._store is None:
            return
        key = f"{self.PREFIX}exit"
        if not self._serves:
            if self._store.add(key, 1) == self.size - 1:
                self._store.set(key + "/done", b"1")
        elif self.size > 1:
            self._store.wait([key + "/done"])

    def abort(self):
        # The launcher (deepspeed, torchrun or mpirun) takes down the other ranks when one exits with an error;
        # if rank 0 goes, the others lose the store and fail too.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)


def log0(comm, *args):
    if comm.rank == 0:
        print(*args, flush=True)


def assign(items, comm, weight):
    """Longest-processing-time greedy: heaviest items first, each to the least loaded rank. Deterministic as long as
    `items` is in the same order on every rank, which is checked: a disagreement would leave items to no rank."""
    digest = hashlib.sha256(repr([(repr(it), weight(it)) for it in items]).encode()).hexdigest()
    if len(set(comm.allgather(digest))) != 1:
        raise RuntimeError("ranks disagree on the list of work items")
    size, rank = comm.size, comm.rank
    heap = [(0, r) for r in range(size)]
    mine = []
    for _, i in sorted((-weight(it), i) for i, it in enumerate(items)):
        load, r = heapq.heappop(heap)
        if r == rank:
            mine.append(items[i])
        heapq.heappush(heap, (load + weight(items[i]), r))
    return mine


def atomic_save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def parallel_copy(files, out_dir, comm):
    """Copy `files` into `out_dir`, every rank taking its share of COPY_CHUNK_BYTES chunks of every file."""
    dsts = [os.path.join(out_dir, os.path.basename(f)) for f in files]
    for src, dst in zip(files, dsts):
        if os.path.exists(dst) and os.path.samefile(src, dst):
            raise ValueError(f"{dst} is the input file {src}: refusing to overwrite it")
    if comm.rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        for src, dst in zip(files, dsts):
            with open(dst, "wb") as f:
                f.truncate(os.path.getsize(src))
    comm.barrier()
    chunks = [(src, dst, off) for src, dst in zip(files, dsts)
              for off in range(0, os.path.getsize(src), COPY_CHUNK_BYTES)]
    buf = bytearray(64 << 20)
    for src, dst, off in chunks[comm.rank::comm.size]:
        end = min(off + COPY_CHUNK_BYTES, os.path.getsize(src))
        fin, fout = os.open(src, os.O_RDONLY), os.open(dst, os.O_WRONLY)
        try:
            while off < end:
                view = memoryview(buf)[:min(len(buf), end - off)]
                n = os.preadv(fin, [view], off)
                if n <= 0:
                    raise OSError(f"short read copying {src} at byte {off}")
                if os.pwritev(fout, [view[:n]], off) != n:
                    raise OSError(f"short write copying {dst} at byte {off}")
                off += n
        finally:
            os.close(fin)
            os.close(fout)
    comm.barrier()
    if comm.rank == 0:
        for src, dst in zip(files, dsts):
            shutil.copystat(src, dst)


def finish(args, comm, t0, nbytes):
    """Point latest_universal at the output once every rank has finished, and report."""
    stats = comm.allgather((nbytes, time.time() - t0))
    comm.barrier()
    if comm.rank == 0:
        root, tag = os.path.split(args.output_folder)
        with open(os.path.join(root, "latest_universal"), "w") as f:
            f.write(tag)
        total = sum(b for b, _ in stats)
        wall = time.time() - t0
        slowest = max(s for _, s in stats)
        print(
            f"*** Done: {total / 2**30:.1f} GiB of optimizer state written in {wall:.1f}s "
            f"({total / 2**30 / wall:.2f} GiB/s), slowest rank {slowest:.1f}s -> {args.output_folder}",
            flush=True)


def run_items(comm, t0, items, fn, threads):
    """fn(item) for this rank's items, on `threads` threads (the work is reads, copies and writes, which drop the GIL)."""
    done = [0]

    def one(item):
        out = fn(item)
        done[0] += 1
        if comm.rank == 0 and done[0] % max(1, len(items) // 20) == 0:
            print(f"  rank0 {done[0]}/{len(items)} items, {time.time() - t0:.0f}s", flush=True)
        return out

    if threads <= 1:
        return [one(it) for it in items]
    with ThreadPoolExecutor(max_workers=threads) as pool:
        return list(pool.map(one, items))


# --------------------------------------------------------------------------------------------------------------
# ZeRO-3: where each param's partition sits inside every dp shard follows from its shape and the dp degree.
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


class Zero3Shards:
    """dp optimizer shards, mmapped on first use; only the pages we narrow into are actually read."""

    def __init__(self, files, group_numels):
        self.files, self.group_numels, self._sd = files, group_numels, {}

    def _load(self, dp):
        if dp not in self._sd:
            sd = load_mmap(self.files[dp], map_location="cpu", weights_only=False)[OPTIMIZER_STATE_DICT]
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


def gather_zero3_param(shards, p, key, dp):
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


def slim_optimizer_state(optim_file):
    """Global optimizer state for zero/optimizer_state.pt.

    The ZeRO-3 loader reads only `step`, `param_groups` and the loss-scaler fields from it, so the flat tensors are
    left out. ds_to_universal.py copies all of dp rank 0's shard into this file."""
    sd = load_mmap(optim_file, map_location="cpu", weights_only=False)[OPTIMIZER_STATE_DICT]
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


def convert_zero3(args, comm, t0):
    optim_files = dp_sorted_files(args.input_folder, "optim_states")
    model_files = dp_sorted_files(args.input_folder, "model_states")
    dp = len(optim_files)
    if len(model_files) != dp:
        raise ValueError(f"{dp} optim_states files but {len(model_files)} model_states files")

    param_shapes = load_mmap(model_files[0], map_location="cpu", weights_only=False)[PARAM_SHAPES]
    params, group_numels = build_layout(param_shapes, dp)
    items = [(p, key) for p in params for key in STATES]
    mine = assign(items, comm, weight=lambda it: it[0].numel)
    mine.sort(key=lambda it: (it[1], it[0].group, it[0].offset))  # walk each shard tensor front to back
    zero_dir = os.path.join(args.output_folder, "zero")
    log0(
        comm, f"ZeRO-3 dp={dp} sub_groups={len(group_numels)} params={len(params)} "
        f"numel={sum(p.numel for p in params):,} ranks={comm.size} items={len(items)}")

    shards = Zero3Shards(optim_files, group_numels)

    def work(item):
        p, key = item
        path = os.path.join(zero_dir, p.name, f"{key}.pt")
        if args.resume and os.path.exists(path):
            return 0
        t = gather_zero3_param(shards, p, key, dp)
        atomic_save(t, path)
        return t.numel() * t.element_size()

    nbytes = sum(run_items(comm, t0, mine, work, args.threads))

    if comm.rank == 0:
        atomic_save(slim_optimizer_state(optim_files[0]), os.path.join(zero_dir, "optimizer_state.pt"))
    for f in model_files[comm.rank::comm.size]:
        shutil.copy2(f, args.output_folder)
    finish(args, comm, t0, nbytes)


# --------------------------------------------------------------------------------------------------------------
# ZeRO-1/2 and BF16_Optimizer: each (pp, tp, dp) shard records where its fragment of each param sits.
# --------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Fragment:
    dp: int
    shard: int  # index into the shard file list
    group: int  # optimizer param group
    start: int
    numel: int
    has_step: bool


def zero12_group_state(osd, group, state):
    if state == "fp32":
        return osd[SINGLE_PARTITION_OF_FP32_GROUPS][group]
    return osd[BASE_OPTIMIZER_STATE]["state"][group][state]


def index_shard(shard_file, pp_index, replicated_patterns):
    """(name, group, start, numel, has_step) of every fragment ds_to_universal.extract_zero_shards would dump."""
    osd = load_mmap(shard_file, map_location="cpu", weights_only=False)[OPTIMIZER_STATE_DICT]
    state_groups = osd[BASE_OPTIMIZER_STATE]["state"]
    out = []
    for g in range(len(state_groups)):
        has_step = "step" in state_groups[g]
        for name, frag in osd[PARAM_SLICE_MAPPINGS][g].items():
            if pp_index > 0 and any(re.match(pattern, name) for pattern in replicated_patterns):
                continue  # tied weights replicated in first and last pp stages
            out.append((name, g, frag.start, frag.numel, has_step))
    return out


class Zero12Shards:

    def __init__(self, files):
        self.files, self._osd = files, {}

    def osd(self, i):
        if i not in self._osd:
            self._osd[i] = load_mmap(self.files[i], map_location="cpu", weights_only=False)[OPTIMIZER_STATE_DICT]
        return self._osd[i]


def zero12_slices(shards, frags_by_tp, per_tp_shapes):
    """get_slices for ds_to_universal.merge_tp_param_states, reading fragments straight from the mmapped shards."""

    def get(state):
        shards_by_tp = []
        for frags in frags_by_tp:
            if state == "step":
                shards_by_tp.append(
                    [shards.osd(f.shard)[BASE_OPTIMIZER_STATE]["state"][f.group]["step"] for f in frags if f.has_step])
            else:
                shards_by_tp.append([
                    zero12_group_state(shards.osd(f.shard), f.group, state).narrow(0, f.start, f.numel) for f in frags
                ])
        return d2u._assemble_tp_slices(state, shards_by_tp, per_tp_shapes)

    return get


def convert_zero12(args, comm, t0):
    ds_checkpoint = DeepSpeedCheckpoint(args.input_folder)
    if args.inject_missing_state:
        d2u._inject_missing_state(ds_checkpoint)
    d2u._check_for_required_state(ds_checkpoint)
    uc_info = ds_checkpoint.get_checkpoint_info(UNIVERSAL_CHECKPOINT_INFO)
    pp_degree, tp_degree, dp_degree = ds_checkpoint.pp_degree, ds_checkpoint.tp_degree, ds_checkpoint.dp_degree

    slice_shapes_by_tp, autoep_metadata, _ = d2u._aggregate_autoep_zero12_metadata(ds_checkpoint.model_state_metadata)
    expert_files = glob.glob(os.path.join(args.input_folder, 'layer_*_expert_*_model_states.pt'))
    if autoep_metadata is not None or d2u._classify_autoep_expert_file_consolidation(autoep_metadata,
                                                                                     expert_files) == 'autoep':
        raise NotImplementedError("AutoEP checkpoints are not supported yet: convert them with ds_to_universal.py")
    slice_shapes = d2u._group_per_tp_shapes(slice_shapes_by_tp, pp_degree, tp_degree)

    # 1. index: each rank reads the fragment mappings of its share of the shards; everyone gets the whole index
    shard_keys, shard_files = [], []
    for pp in range(pp_degree):
        for tp in range(tp_degree):
            for dp in range(dp_degree):
                files = ds_checkpoint.get_zero_files(pp, tp, dp)
                assert len(files) == 1, f"expected one optimizer shard for pp={pp} tp={tp} dp={dp}, got {files}"
                shard_keys.append((pp, tp, dp))
                shard_files.append(files[0])
    replicated = uc_info.get(PIPELINE_REPLICATED_PARAMETER_PATTERNS, [])
    mine = {
        i: index_shard(shard_files[i], shard_keys[i][0], replicated)
        for i in range(comm.rank, len(shard_files), comm.size)
    }
    index = {}
    for part in comm.allgather(mine):
        index.update(part)
    frags = {}  # name -> tp -> [Fragment] in dp order
    for i in range(len(shard_files)):
        pp, tp, dp = shard_keys[i]
        for name, g, start, numel, has_step in index[i]:
            frags.setdefault(name,
                             [[] for _ in range(tp_degree)])[tp].append(Fragment(dp, i, g, start, numel, has_step))
    for name, by_tp in frags.items():
        for tp, fl in enumerate(by_tp):
            fl.sort(key=lambda f: f.dp)
            dps = [f.dp for f in fl]
            assert len(dps) == len(set(dps)), f"{name}: tp={tp} has several fragments for one dp rank: {dps}"

    # 2. params: (param, state) items over the parameters ds_to_universal.py merges
    # Sorted: every rank must list the items in the same order for assign() to agree, and slice_shapes comes from a
    # set, whose order differs between processes.
    items = [(name, state) for name in sorted(slice_shapes) for state in STATES]
    numels = {name: sum(f.numel for fl in frags.get(name, []) for f in fl) for name in slice_shapes}
    mine = assign(items, comm, weight=lambda it: numels[it[0]] + 1)
    mine.sort(key=lambda it: (it[1], [(f.shard, f.start) for fl in frags.get(it[0], []) for f in fl[:1]]))
    zero_dir = os.path.join(args.output_folder, "zero")
    log0(
        comm, f"ZeRO-1/2 pp={pp_degree} tp={tp_degree} dp={dp_degree} shards={len(shard_files)} "
        f"params={len(slice_shapes)} numel={sum(numels.values()):,} ranks={comm.size} items={len(items)}")

    shards = Zero12Shards(shard_files)
    empty = [[] for _ in range(tp_degree)]

    def work(item):
        name, state = item
        if args.resume and os.path.exists(os.path.join(zero_dir, name, f"{state}.pt")):
            return None, 0
        unmatched = d2u.merge_tp_param_states(uc_info,
                                              os.path.join(zero_dir, name),
                                              name,
                                              tp_degree,
                                              zero12_slices(shards, frags.get(name, empty), slice_shapes[name]),
                                              states=(state, ),
                                              save_step=state == "fp32",
                                              save=lambda p, obj: atomic_save(obj, p))
        return unmatched, numels[name] * 4

    results = run_items(comm, t0, mine, work, args.threads)
    unmatched = [u for u, _ in results if u is not None]
    nbytes = sum(b for _, b in results)

    # a pattern that matched nothing on any item was not used at all
    gathered = comm.allgather(unmatched)
    comm.barrier()
    if comm.rank == 0:
        sets = [set(s) for part in gathered for s in part]
        unused = sorted(set.intersection(*sets)) if sets else []
        if args.strict:
            assert not unused, f'Unused patterns={unused} while merging tp slices'
        elif unused:
            print(f'Warning: Unused patterns={unused} while merging tp slices')

    # 3. small files: parameters without optimizer state and the common optimizer state on rank 0 (after the
    #    barrier above, so every fp32.pt the merge writes exists), the model-states files copied by all ranks
    if comm.rank == 0:
        d2u._save_model_values_without_optimizer_state(ds_checkpoint.mp_rank_files,
                                                       zero_dir,
                                                       save=lambda obj, p: atomic_save(obj, p))
        d2u._save_optimizer_state(SimpleNamespace(output_folder=args.output_folder), ds_checkpoint)
    parallel_copy(ds_checkpoint.mp_rank_files, args.output_folder, comm)
    finish(args, comm, t0, nbytes)


# --------------------------------------------------------------------------------------------------------------
def convert(args, comm):
    t0 = time.time()
    optim_files = d2u._get_optim_files(args.input_folder)
    zero_stage = d2u._get_zero_stage(d2u._filter_zero3_optim_files(optim_files) or optim_files)
    if zero_stage <= 2:
        convert_zero12(args, comm, t0)
    else:
        convert_zero3(args, comm, t0)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input_folder", required=True, help="DeepSpeed checkpoint folder (the global_stepN dir)")
    ap.add_argument("--output_folder", required=True, help="Universal checkpoint folder to create")
    ap.add_argument("--resume", action="store_true", help="Skip param files that already exist (writes are atomic)")
    ap.add_argument('--no_strict',
                    dest='strict',
                    action='store_false',
                    help='Do not perform validity checks on converted checkpoint (ZeRO-1/2).')
    ap.add_argument('--inject_missing_state',
                    action='store_true',
                    help='Inject missing checkpoint state into the checkpoint if it is absent (ZeRO-1/2).')
    ap.add_argument("--threads",
                    type=int,
                    default=1,
                    help="Worker threads per rank. On Lustre, threads copying out of the mapped shards slow each "
                    "other down (4 or 8 per rank made an 8B conversion 2x slower): add ranks instead")
    ap.add_argument("--torch_threads",
                    type=int,
                    default=1,
                    help="Intra-op threads per rank. More than one slows the copies out of the mapped shards: on "
                    "Lustre, 6 per rank made an 8B conversion 3x slower. Set here because launchers differ, "
                    "mpirun leaving each rank one thread and the deepspeed launcher all of the node's CPUs")
    ap.add_argument("--timeout_minutes",
                    type=int,
                    default=24 * 60,
                    help="How long a rank waits for the others at a barrier")
    ap.add_argument("--local_rank", type=int, default=-1, help=argparse.SUPPRESS)  # passed by the deepspeed launcher
    args = ap.parse_args()
    args.input_folder = os.path.abspath(args.input_folder)
    args.output_folder = os.path.abspath(args.output_folder)  # also strips a trailing '/' for latest_universal
    if os.path.exists(args.output_folder) and os.path.samefile(args.input_folder, args.output_folder):
        ap.error("--output_folder must differ from --input_folder")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(args.torch_threads)
    comm = Comm(args.timeout_minutes)
    try:
        convert(args, comm)
        comm.close()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        comm.abort()  # don't leave the other ranks hanging in a collective


if __name__ == "__main__":
    main()
