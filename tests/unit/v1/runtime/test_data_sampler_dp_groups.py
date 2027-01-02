# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import copy
import json
import os
import shutil
import pytest

import deepspeed
from deepspeed.runtime.data_pipeline.constants import CURRICULUM_LEARNING_CLUSTER_STORAGE_NS
from deepspeed.runtime.data_pipeline.data_sampling import data_sampler
from unit.common import DistributedTest


class MPU():

    def __init__(self, tp_world_size):
        self.rank = deepspeed.comm.get_rank()
        self.world_size = deepspeed.comm.get_world_size()
        self.tp_world_size = tp_world_size

        for i in range(0, self.world_size, tp_world_size):
            ranks = range(i, i + tp_world_size)
            group = deepspeed.comm.new_group(ranks)
            if self.rank in ranks:
                self.tp_group = group

        for i in range(0, tp_world_size):
            ranks = range(i, self.world_size, tp_world_size)
            group = deepspeed.comm.new_group(ranks)
            if self.rank in ranks:
                self.dp_group = group

    def get_model_parallel_rank(self):
        return self.rank % self.tp_world_size

    def get_model_parallel_world_size(self):
        return self.tp_world_size

    def get_data_parallel_rank(self):
        return self.rank // self.tp_world_size

    def get_data_parallel_world_size(self):
        return self.world_size // self.tp_world_size

    def get_data_parallel_group(self):
        return self.dp_group

    def get_model_parallel_group(self):
        return self.tp_group


def _make_curriculum_config(cluster_dir):
    return {
        "seed": 1234,
        "data_sampling": {
            "num_epochs": 5,
            "curriculum_learning": {
                "enabled": True,
                "data_cluster_path": cluster_dir,
                "curriculum_metrics": {
                    "seqlen": {
                        "index_to_sample_path": "unused",
                        "index_to_metric_path": "unused",
                        "difficulty_type": "value",
                        "clustering_type": "single_cluster",
                        "min_difficulty": 2,
                        "max_difficulty": 10,
                        "schedule_type": "fixed_root",
                        "schedule_config": {
                            "total_curriculum_step": 8,
                            "difficulty_step": 2,
                            "root_degree": 1
                        }
                    }
                }
            }
        }
    }


@pytest.mark.parametrize("mode", ["interleaved", "nonzero_group_only", "legacy_restore", "root_migration"])
class TestDataSamplerNonZeroDPGroups(DistributedTest):
    world_size = 4
    requires_cuda_env = False

    def test_non_zero_dp_groups_and_interleaved_reshuffle(self, tmpdir, mode):
        rank = deepspeed.comm.get_rank()
        cluster_dir = str(tmpdir.join("clusters"))
        out_prefix = str(tmpdir.join("out"))

        # 2D layout (TP=2, DP=2): TP groups = [0, 1] and [2, 3]; DP groups = [0, 2] and [1, 3]
        mpu = MPU(2)
        my_dp_group = mpu.get_data_parallel_group()
        my_tp_group = mpu.get_model_parallel_group()
        dp_rank = mpu.get_data_parallel_rank()
        dp_size = mpu.get_data_parallel_world_size()
        tp_group_ranks = deepspeed.comm.get_all_ranks_from_group(my_tp_group)
        dp_group_ranks = deepspeed.comm.get_all_ranks_from_group(my_dp_group)
        dp_group_root = deepspeed.comm.get_global_rank(my_dp_group, 0)
        is_group_0 = (dp_group_root == 0)

        config = _make_curriculum_config(cluster_dir)
        steps = []
        second_restore_steps = None
        ref_resumed_steps = None
        legacy_bin_before = None

        if mode == "legacy_restore":
            ref_dir = str(tmpdir.join("ref_clusters"))
            ckpt_file = str(tmpdir.join("legacy_state.pt"))
            os.makedirs(cluster_dir, exist_ok=True)
            if is_group_0:
                ref_sampler = data_sampler.DeepSpeedDataSampler(_make_curriculum_config(ref_dir),
                                                                one_epoch_total_samples=20,
                                                                micro_batch_size=2,
                                                                data_parallel_rank=dp_rank,
                                                                data_parallel_size=dp_size,
                                                                data_parallel_group=my_dp_group,
                                                                gradient_accumulation_steps=1,
                                                                global_rank=rank)
                ref_it = iter(ref_sampler)
                for _ in range(3):
                    next(ref_it)
                if rank == 0:
                    import torch
                    state = ref_sampler.state_dict()
                    # Omit per-group namespace to emulate a pre-isolation legacy checkpoint.
                    state.pop(CURRICULUM_LEARNING_CLUSTER_STORAGE_NS, None)
                    torch.save(state, ckpt_file)
                    for fname in state["data_cluster_paths"]:
                        for ext in (".bin", ".idx"):
                            shutil.copy2(os.path.join(ref_sampler.cluster_root_path, f"{fname}{ext}"),
                                         os.path.join(cluster_dir, f"{fname}{ext}"))
                    legacy_bin_path = os.path.join(cluster_dir, f"{state['data_cluster_paths'][0]}.bin")
                    with open(legacy_bin_path, "rb") as bf:
                        legacy_bin_before = bf.read()
                ref_resumed_steps = [next(ref_it) for _ in range(9)]
            deepspeed.comm.barrier()

            import torch
            saved_state = torch.load(ckpt_file, weights_only=False)
            assert CURRICULUM_LEARNING_CLUSTER_STORAGE_NS not in saved_state
            # Group [0, 2] restores and reshuffles across epoch boundaries BEFORE group [1, 3]
            # calls load_state_dict(), verifying legacy base files stay immutable.
            if is_group_0:
                sampler = data_sampler.DeepSpeedDataSampler(config,
                                                            one_epoch_total_samples=20,
                                                            micro_batch_size=2,
                                                            data_parallel_rank=dp_rank,
                                                            data_parallel_size=dp_size,
                                                            data_parallel_group=my_dp_group,
                                                            gradient_accumulation_steps=1,
                                                            global_rank=rank)
                sampler.load_state_dict(copy.deepcopy(saved_state))
                it = iter(sampler)
                steps.extend(next(it) for _ in range(9))
            deepspeed.comm.barrier()
            if not is_group_0:
                sampler = data_sampler.DeepSpeedDataSampler(config,
                                                            one_epoch_total_samples=20,
                                                            micro_batch_size=2,
                                                            data_parallel_rank=dp_rank,
                                                            data_parallel_size=dp_size,
                                                            data_parallel_group=my_dp_group,
                                                            gradient_accumulation_steps=1,
                                                            global_rank=rank)
                sampler.load_state_dict(copy.deepcopy(saved_state))
                it = iter(sampler)
                steps.extend(next(it) for _ in range(9))
            deepspeed.comm.barrier()

            # Restart a second time from the same legacy checkpoint after both per-group
            # directories have already reshuffled across epoch boundaries.
            sampler_retry = data_sampler.DeepSpeedDataSampler(config,
                                                              one_epoch_total_samples=20,
                                                              micro_batch_size=2,
                                                              data_parallel_rank=dp_rank,
                                                              data_parallel_size=dp_size,
                                                              data_parallel_group=my_dp_group,
                                                              gradient_accumulation_steps=1,
                                                              global_rank=rank)
            sampler_retry.load_state_dict(copy.deepcopy(saved_state))
            retry_it = iter(sampler_retry)
            second_restore_steps = [next(retry_it) for _ in range(9)]
        elif mode == "root_migration":
            import torch
            ckpt_file = str(tmpdir.join("migrated_state.pt"))
            # Group [0, 2] saves a checkpoint under a prior topology namespace (e.g. PP=2, DP=1 or old root 2)
            # with no files in the legacy base directory; group [1, 3] (root 1) then restores from it.
            if is_group_0:
                src_sampler = data_sampler.DeepSpeedDataSampler(config,
                                                                one_epoch_total_samples=20,
                                                                micro_batch_size=2,
                                                                data_parallel_rank=dp_rank,
                                                                data_parallel_size=dp_size,
                                                                data_parallel_group=my_dp_group,
                                                                gradient_accumulation_steps=1,
                                                                global_rank=rank)
                src_it = iter(src_sampler)
                for _ in range(3):
                    next(src_it)
                if rank == 0:
                    old_ns = "dp_group_ws2_dp1_src_2"
                    old_ns_dir = os.path.join(cluster_dir, old_ns)
                    os.makedirs(old_ns_dir, exist_ok=True)
                    state = src_sampler.state_dict()
                    for fname in state["data_cluster_paths"]:
                        for ext in (".bin", ".idx"):
                            shutil.copy2(os.path.join(src_sampler.cluster_root_path, f"{fname}{ext}"),
                                         os.path.join(old_ns_dir, f"{fname}{ext}"))
                    state[CURRICULUM_LEARNING_CLUSTER_STORAGE_NS] = old_ns
                    torch.save(state, ckpt_file)
                ref_resumed_steps = [next(src_it) for _ in range(9)]
            deepspeed.comm.barrier()

            saved_state = torch.load(ckpt_file, weights_only=False)
            if not is_group_0:
                dst_sampler = data_sampler.DeepSpeedDataSampler(config,
                                                                one_epoch_total_samples=20,
                                                                micro_batch_size=2,
                                                                data_parallel_rank=dp_rank,
                                                                data_parallel_size=dp_size,
                                                                data_parallel_group=my_dp_group,
                                                                gradient_accumulation_steps=1,
                                                                global_rank=rank)
                dst_sampler.load_state_dict(copy.deepcopy(saved_state))
                dst_it = iter(dst_sampler)
                steps.extend(next(dst_it) for _ in range(9))
        elif not (mode == "nonzero_group_only" and is_group_0):
            sampler = data_sampler.DeepSpeedDataSampler(config,
                                                        one_epoch_total_samples=20,
                                                        micro_batch_size=2,
                                                        data_parallel_rank=dp_rank,
                                                        data_parallel_size=dp_size,
                                                        data_parallel_group=my_dp_group,
                                                        gradient_accumulation_steps=1,
                                                        global_rank=rank)
            it = iter(sampler)
            if mode == "interleaved":
                # 5 steps of (micro_batch_size=2 * dp_size=2) = 20 samples = 1 epoch.
                # Advance both DP groups 2 steps so both hold open mmaps in epoch 0,
                # then let group [1, 3] cross the epoch boundary and reshuffle on disk
                # before group [0, 2] reads the rest of epoch 0 from its mmap.
                steps.extend(next(it) for _ in range(2))
                deepspeed.comm.barrier()
                if not is_group_0:
                    steps.extend(next(it) for _ in range(5))
                deepspeed.comm.barrier()
                steps.extend(next(it) for _ in range(20 - len(steps)))
            else:
                steps.extend(next(it) for _ in range(20))

        with open(f"{out_prefix}_rank{rank}.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "rank": rank,
                    "dp_rank": dp_rank,
                    "tp_rank": mpu.get_model_parallel_rank(),
                    "tp_group_ranks": tp_group_ranks,
                    "dp_group_ranks": dp_group_ranks,
                    "dp_group_root": dp_group_root,
                    "steps": steps,
                    "second_restore_steps": second_restore_steps,
                    "ref_resumed_steps": ref_resumed_steps,
                }, f)

        deepspeed.comm.barrier()
        if rank == 0:
            r1 = json.loads(open(f"{out_prefix}_rank1.json", encoding="utf-8").read())
            r3 = json.loads(open(f"{out_prefix}_rank3.json", encoding="utf-8").read())
            assert r1["dp_group_ranks"] == [1, 3] and r3["dp_group_ranks"] == [1, 3]
            assert r1["dp_group_root"] == 1 and r3["dp_group_root"] == 1
            expected_len = 9 if mode in ("legacy_restore", "root_migration") else 20
            assert len(r1["steps"]) == expected_len and len(r3["steps"]) == expected_len
            if mode == "root_migration":
                r0 = json.loads(open(f"{out_prefix}_rank0.json", encoding="utf-8").read())
                r2 = json.loads(open(f"{out_prefix}_rank2.json", encoding="utf-8").read())
                assert r1["steps"] == r0["ref_resumed_steps"]
                assert r3["steps"] == r2["ref_resumed_steps"]
            elif mode in ("interleaved", "legacy_restore"):
                r0 = json.loads(open(f"{out_prefix}_rank0.json", encoding="utf-8").read())
                r2 = json.loads(open(f"{out_prefix}_rank2.json", encoding="utf-8").read())
                assert r0["tp_group_ranks"] == [0, 1] and r1["tp_group_ranks"] == [0, 1]
                assert r2["tp_group_ranks"] == [2, 3] and r3["tp_group_ranks"] == [2, 3]
                assert r0["dp_group_ranks"] == [0, 2] and r2["dp_group_ranks"] == [0, 2]
                for step_idx in range(expected_len):
                    assert r0["steps"][step_idx] == r1["steps"][step_idx]
                    assert r2["steps"][step_idx] == r3["steps"][step_idx]
                if mode == "legacy_restore":
                    assert r0["steps"] == r0["ref_resumed_steps"]
                    assert r2["steps"] == r2["ref_resumed_steps"]
                    assert r1["steps"] == r0["ref_resumed_steps"]
                    assert r3["steps"] == r2["ref_resumed_steps"]
                    assert r0["second_restore_steps"] == r0["ref_resumed_steps"]
                    assert r2["second_restore_steps"] == r2["ref_resumed_steps"]
                    assert r1["second_restore_steps"] == r0["ref_resumed_steps"]
                    assert r3["second_restore_steps"] == r2["ref_resumed_steps"]
                    legacy_bin_path = os.path.join(cluster_dir, f"{saved_state['data_cluster_paths'][0]}.bin")
                    with open(legacy_bin_path, "rb") as bf:
                        assert bf.read() == legacy_bin_before
