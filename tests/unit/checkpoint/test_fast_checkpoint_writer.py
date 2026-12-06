# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import os

import pytest
import torch

import deepspeed
from deepspeed.accelerator import get_accelerator
from deepspeed.ops.op_builder import AsyncIOBuilder
from unit.common import DistributedTest, preferred_dtype
from unit.simple_model import SimpleModel, random_dataloader

pytestmark = [
    pytest.mark.skipif(get_accelerator().device_name() != "cuda", reason="FastFileWriter needs CUDA pinned memory"),
    pytest.mark.skipif(not AsyncIOBuilder().is_compatible(), reason="needs the async_io op"),
]


@pytest.mark.parametrize("zero_stage", [0, 2])
class TestFastCheckpointWriter(DistributedTest):
    world_size = 1

    def test_model_states_saved_by_the_fast_writer_load_with_torch_load(self, tmpdir, zero_stage):
        # The deepspeed launcher sets these; the writer reads them to place the rank on a machine.
        os.environ.setdefault("CROSS_SIZE", "1")
        os.environ.setdefault("CROSS_RANK", "0")
        hidden_dim = 10
        config_dict = {
            "train_batch_size": 2,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 0.00015
                }
            },
            "zero_optimization": {
                "stage": zero_stage
            },
            "checkpoint": {
                "writer": {
                    "type": "FAST",
                    "data_parallel": "replica"
                }
            },
        }
        if get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}
        else:
            config_dict["fp16"] = {"enabled": True}
        model = SimpleModel(hidden_dim=hidden_dim)
        engine, _, _, _ = deepspeed.initialize(config=config_dict, model=model, model_parameters=model.parameters())
        data = random_dataloader(model=engine,
                                 total_samples=4,
                                 hidden_dim=hidden_dim,
                                 device=engine.device,
                                 dtype=preferred_dtype())
        for batch in data:
            loss = engine(batch[0], batch[1])
            engine.backward(loss)
            engine.step()

        engine.save_checkpoint(str(tmpdir), tag="fast")

        # The writer names its file after the writer rank and count. It is an ordinary zip checkpoint: plain
        # torch.load reads back the weights the engine holds.
        path = os.path.join(tmpdir, "fast", "mp_rank_00_model_states.pt-0.1")
        saved = torch.load(path, map_location="cpu", weights_only=False)["module"]
        for name, param in engine.module.state_dict().items():
            assert torch.equal(saved[name], param.cpu()), name
