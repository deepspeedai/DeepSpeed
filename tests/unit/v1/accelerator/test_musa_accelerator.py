# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import pytest
import torch

try:
    import torch_musa  # noqa: F401 # type: ignore
except ImportError:
    pytest.skip("MUSA accelerator requires torch_musa", allow_module_level=True)

from deepspeed.accelerator.musa_accelerator import MUSA_Accelerator
from deepspeed.ops.adam import FusedAdam


def test_identity_and_device_names():
    accelerator = MUSA_Accelerator()
    assert accelerator.device_name() == "musa"
    assert accelerator.device_name(0) == "musa:0"
    assert accelerator.communication_backend_name() == "mccl"
    assert accelerator.visible_devices_envs() == ["MUSA_VISIBLE_DEVICES"]
    assert accelerator.is_fp16_supported() is True
    assert accelerator.is_fp64_supported() is False


def test_op_builder_resolves_fused_adam_builder():
    accelerator = MUSA_Accelerator()
    fused_adam_builder = accelerator.get_op_builder("FusedAdamBuilder")
    fallback_builder = accelerator.get_op_builder("MissingBuilder")
    assert fused_adam_builder is not None
    assert fused_adam_builder is not fallback_builder


def test_fused_adam_on_device_training_step():
    if not torch.musa.is_available():
        pytest.skip("MUSA device not available")
    fused_adam_builder = MUSA_Accelerator().get_op_builder("FusedAdamBuilder")()
    if not fused_adam_builder.is_compatible():
        pytest.skip("MUSA fused Adam is not available on this build")
    torch.manual_seed(0)
    model = torch.nn.Linear(4, 2).to("musa")
    optimizer = FusedAdam(model.parameters(), lr=1e-2, adam_w_mode=True, bias_correction=True)
    before = [p.detach().clone() for p in model.parameters()]
    x = torch.randn(8, 4, device="musa")
    target = torch.randn(8, 2, device="musa")
    loss = torch.nn.functional.mse_loss(model(x), target)
    loss.backward()
    optimizer.step()
    torch.musa.synchronize()
    after = [p.detach().clone() for p in model.parameters()]
    assert all(torch.isfinite(p).all() for p in after)
    assert any(not torch.equal(a, b) for a, b in zip(before, after))
