# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Regression tests for deferring ZeRO-1 IPG bucket allocation in setup_buckets()."""

import pytest
import torch
import torch.nn as nn

import deepspeed
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.pipe.module import PipelineModule
from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer
from deepspeed.utils import RepeatingLoader
from unit.common import DistributedTest
from unit.simple_model import SimpleModel, random_dataloader


def _zero_config(overlap_comm=False, gas=2, pipeline=False):
    config = {
        "train_batch_size": gas if pipeline else 2 * gas,
        "train_micro_batch_size_per_gpu": 1,
        "gradient_accumulation_steps": gas,
        "steps_per_print": 1,
        "zero_optimization": {
            "stage": 1,
            "contiguous_gradients": True,
            "overlap_comm": overlap_comm,
            "reduce_bucket_size": 1024,
        },
        "zero_force_ds_cpu_optimizer": False,
        "optimizer": {
            "type": "Adam",
            "params": {
                "lr": 1e-3,
                "torch_adam": True,
            },
        },
    }
    if pipeline:
        config["pipeline"] = {"activation_checkpoint_interval": 0}
    if get_accelerator().is_fp16_supported():
        config["fp16"] = {"enabled": True, "initial_scale_power": 8, "loss_scale_window": 50}
        return config, torch.float16
    config["bf16"] = {"enabled": True}
    config["data_types"] = {"grad_accum_dtype": "bf16"}
    return config, torch.bfloat16


class TestZero1DeferredSetupBuckets(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize("overlap_comm", [False, True])
    def test_defers_buckets_until_boundary(self, overlap_comm):
        config, dtype = _zero_config(overlap_comm=overlap_comm, gas=2)
        torch.manual_seed(42)
        model = SimpleModel(hidden_dim=16, nlayers=2)
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        assert isinstance(engine.optimizer, DeepSpeedZeroOptimizer)

        epilogue_lens = []
        orig_epilogue = engine.optimizer.overlapping_partition_gradients_reduce_epilogue

        def tracked_epilogue():
            epilogue_lens.append([len(b.buffer) for b in engine.optimizer.ipg_buckets.values()])
            orig_epilogue()

        engine.optimizer.overlapping_partition_gradients_reduce_epilogue = tracked_epilogue

        batches = list(
            random_dataloader(model=engine, total_samples=2, hidden_dim=16, device=engine.device, dtype=dtype))
        (x0, y0), (x1, y1) = batches

        engine.backward(engine(x0, y0))
        engine.step()
        assert engine.optimizer.ready_for_gradients is False
        assert all(len(b.buffer) == 0 for b in engine.optimizer.ipg_buckets.values())
        assert epilogue_lens == []

        engine.backward(engine(x1, y1))
        engine.step()
        assert epilogue_lens == [[2 if overlap_comm else 1]]
        assert engine.optimizer.ready_for_gradients is False
        assert all(len(b.buffer) == 0 for b in engine.optimizer.ipg_buckets.values())


class TestPipeZero1BucketSetup(DistributedTest):
    world_size = 2

    def test_single_bucket_allocated_at_reduce(self):
        config, dtype = _zero_config(overlap_comm=False, gas=2, pipeline=True)
        if dtype == torch.float16:
            config["data_types"] = {"grad_accum_dtype": "fp32"}
            expected_buf_dtype = torch.float32
        else:
            expected_buf_dtype = dtype
        torch.manual_seed(42)
        model = PipelineModule(layers=[nn.Linear(8, 8), nn.Linear(8, 8)], num_stages=2, loss_fn=nn.MSELoss())
        engine, _, _, _ = deepspeed.initialize(config=config, model=model, model_parameters=model.parameters())
        assert isinstance(engine.optimizer, DeepSpeedZeroOptimizer)

        hook_snapshots = []
        orig_process_gradients = engine.optimizer.process_gradients

        def tracked_process_gradients(param, i):
            hook_snapshots.append(
                (engine.optimizer.ready_for_gradients, [len(b.buffer) for b in engine.optimizer.ipg_buckets.values()]))
            return orig_process_gradients(param, i)

        epilogue_snapshots = []
        orig_epilogue = engine.optimizer.overlapping_partition_gradients_reduce_epilogue

        def tracked_epilogue():
            epilogue_snapshots.append(
                (engine.optimizer.ready_for_gradients, [len(b.buffer) for b in engine.optimizer.ipg_buckets.values()],
                 [b.buffer[0].dtype for b in engine.optimizer.ipg_buckets.values()]))
            orig_epilogue()

        engine.optimizer.process_gradients = tracked_process_gradients
        engine.optimizer.overlapping_partition_gradients_reduce_epilogue = tracked_epilogue
        engine.set_dataiterator(RepeatingLoader([(torch.ones(1, 8, dtype=dtype), torch.zeros(1, 8, dtype=dtype))]))

        loss = engine.train_batch()
        assert torch.isfinite(loss)
        assert len(hook_snapshots) > 0
        assert all(ready is False and all(n == 0 for n in lens) for ready, lens in hook_snapshots), hook_snapshots
        assert len(epilogue_snapshots) == 1
        ready, buf_lens, buf_dtypes = epilogue_snapshots[0]
        assert ready is True
        assert buf_lens == [1]
        assert all(buf_dtype == expected_buf_dtype for buf_dtype in buf_dtypes)
        assert engine.optimizer.ready_for_gradients is False
        assert all(len(b.buffer) == 0 for b in engine.optimizer.ipg_buckets.values())
