# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""
The full optimizer state of a ZeRO-1/2 engine right after load_checkpoint() is the saved state.

Loading replaces the optimizer state's tensors and rebuilds the params' fragment mappings without them, while step()
links the state into the fragments only once. A load must link it again, whether or not the engine stepped before.
"""

import pytest
import torch
import deepspeed

from unit.common import DistributedTest
from unit.simple_model import SimpleModel, random_dataloader
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.bf16_optimizer import BF16_Optimizer
from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer
from deepspeed.utils import safe_get_full_optimizer_state

OPTIMIZER_STATE_KEYS = ('exp_avg', 'exp_avg_sq')


class TestZeroOptimizerStateAfterCheckpointLoad(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize(
        'zero_stage, bf16_fp32_grad_accum, optimizer_class',
        [
            pytest.param(1, False, DeepSpeedZeroOptimizer, id="stage1"),
            pytest.param(2, False, DeepSpeedZeroOptimizer, id="stage2"),
            pytest.param(1, True, BF16_Optimizer, id="stage1-bf16-fp32-grad-accum"),
        ],
    )
    @pytest.mark.parametrize('step_before_load', [False, True])
    def test_full_optimizer_state_matches_the_saved_state(self, tmpdir, zero_stage, bf16_fp32_grad_accum,
                                                          optimizer_class, step_before_load):
        bf16 = get_accelerator().is_bf16_supported()
        if bf16_fp32_grad_accum and not bf16:
            pytest.skip("requires bf16")
        hidden_dim = 8
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3,
                    "torch_adam": True
                }
            },
            "zero_optimization": {
                "stage": zero_stage,
            }
        }
        if bf16:
            config_dict["bf16"] = {"enabled": True}
        if bf16_fp32_grad_accum:
            config_dict["data_types"] = {"grad_accum_dtype": "fp32"}
        dtype = torch.bfloat16 if bf16 else torch.float32

        def make_engine():
            model = SimpleModel(hidden_dim)
            engine, _, _, _ = deepspeed.initialize(model=model,
                                                   model_parameters=model.parameters(),
                                                   config=config_dict)
            assert type(engine.optimizer) is optimizer_class
            return engine

        def train(engine):
            for x, y in random_dataloader(engine,
                                          total_samples=2,
                                          hidden_dim=hidden_dim,
                                          device=engine.device,
                                          dtype=dtype):
                engine.backward(engine(x, y))
                engine.step()

        engine = make_engine()
        train(engine)
        saved = {
            name: {
                key: safe_get_full_optimizer_state(param, key).clone()
                for key in OPTIMIZER_STATE_KEYS
            }
            for name, param in engine.module.named_parameters()
        }
        engine.save_checkpoint(str(tmpdir))

        engine = make_engine()
        if step_before_load:
            train(engine)
        engine.load_checkpoint(str(tmpdir))
        for name, param in engine.module.named_parameters():
            for key, expected in saved[name].items():
                assert torch.equal(safe_get_full_optimizer_state(param, key), expected), (name, key)
