# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""
Regression test for https://github.com/deepspeedai/DeepSpeed/pull/7967

In ZeRO-2 CPU-offload mode with gradient_accumulation_steps > 1,
`async_accumulate_grad_in_cpu_via_gpu` only copied gradients to CPU
when micro_step_id == 0. For micro_step_id > 0, gradients were
accumulated on GPU but never copied back to CPU, so the accumulated
gradient missed every micro-step after the first.
"""

import pytest
import torch
import deepspeed

from unit.common import DistributedTest
from deepspeed.accelerator import get_accelerator
from deepspeed.utils import safe_get_full_grad


class Weighted(torch.nn.Module):

    def __init__(self, numel):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(numel))

    def forward(self, c):
        return (self.w * c).sum()


class TestZero2CPUOffloadGradAccum(DistributedTest):
    world_size = 1

    @pytest.mark.parametrize("accumulation_dtype", [None, "fp32"])
    def test(self, accumulation_dtype):
        gradient_accumulation_steps = 4
        numel = 16

        config_dict = {
            "train_batch_size": gradient_accumulation_steps,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "train_micro_batch_size_per_gpu": 1,
            "steps_per_print": 1,
            "zero_optimization": {
                "stage": 2,
                "offload_optimizer": {
                    "device": "cpu",
                },
            },
            "zero_force_ds_cpu_optimizer": False,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3,
                },
            },
        }

        if accumulation_dtype is not None:
            config_dict["data_types"] = {"grad_accum_dtype": accumulation_dtype}

        if get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}
            dtype = torch.bfloat16
        elif get_accelerator().is_fp16_supported():
            # A unit static loss scale keeps the gradient read before step() unscaled.
            config_dict["fp16"] = {"enabled": True, "loss_scale": 1.0}
            dtype = torch.float16
        else:
            pytest.skip("BF16 and FP16 are not supported")

        model = Weighted(numel)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        model, _, _, _ = deepspeed.initialize(
            model=model,
            optimizer=optimizer,
            config=config_dict,
        )

        # The gradient of (w * c).sum() is c, scaled by 1/gradient_accumulation_steps. With c = (16 + k) / 16,
        # every scaled gradient and every partial sum is exact in bf16 and fp16, so the window sum is known
        # exactly in any accumulation dtype.
        generator = torch.Generator().manual_seed(1234)
        try:
            # The second window checks that the previous update's gradients are not carried over.
            for window in range(2):
                expected = torch.zeros(numel, dtype=torch.float64)
                for micro_step in range(gradient_accumulation_steps):
                    c = (16 + torch.randint(0, 16, (numel, ), generator=generator)).double() / 16
                    expected += c / gradient_accumulation_steps
                    loss = model(c.to(device=model.device, dtype=dtype))
                    model.backward(loss)
                    if micro_step < gradient_accumulation_steps - 1:
                        model.step()
                # Read the window sum at the boundary, before step() consumes it.
                grad = safe_get_full_grad(model.module.w).detach().double().cpu()
                torch.testing.assert_close(grad, expected, rtol=0, atol=0, msg=f"window {window}")
                model.step()
        finally:
            model.destroy()
