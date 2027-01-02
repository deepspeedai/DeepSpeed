# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import deepspeed
import torch
import pytest

from deepspeed.ops.adam import FusedAdam
from deepspeed.ops.adam import DeepSpeedCPUAdam
from deepspeed.ops.op_builder import FusedAdamBuilder
from unit.common import DistributedTest
from unit.simple_model import SimpleModel
from deepspeed.accelerator import get_accelerator

# yapf: disable
#'optimizer, zero_offload, torch_adam, adam_w_mode, resulting_optimizer
adam_configs = [["AdamW", False, False, False, (FusedAdam, True)],
                ["AdamW", False, True,  False, (torch.optim.AdamW, None)],
                ["AdamW", True,  False, False, (DeepSpeedCPUAdam, True)],
                ["AdamW", True,  True,  False, (torch.optim.AdamW, None)],
                ["AdamW", False, False, True,  (FusedAdam, True)],
                ["AdamW", False, True,  True,  (torch.optim.AdamW, None)],
                ["AdamW", True,  False, True,  (DeepSpeedCPUAdam, True)],
                ["AdamW", True,  True,  True,  (torch.optim.AdamW, None)],
                ["Adam",  False, False, False, (FusedAdam, False)],
                ["Adam",  False, True,  False, (torch.optim.Adam, None)],
                ["Adam",  True,  False, False, (DeepSpeedCPUAdam, False)],
                ["Adam",  True,  True,  False, (torch.optim.Adam, None)],
                ["Adam",  False, False, True,  (FusedAdam, True)],
                ["Adam",  False, True,  True,  (torch.optim.AdamW, None)],
                ["Adam",  True,  False, True,  (DeepSpeedCPUAdam, True)],
                ["Adam",  True,  True,  True,  (torch.optim.AdamW, None)]]

@pytest.mark.parametrize(
    'optimizer, zero_offload, torch_adam, adam_w_mode, resulting_optimizer',
    adam_configs)
# Skipping at module level would also hide the dtype-parametrized reference test below, which is
# what let the CPU adam_w_mode bug go unnoticed on runners without fp16 support.
@pytest.mark.skipif(torch.half not in get_accelerator().supported_dtypes(),
                    reason=f"fp16 not supported, valid dtype: {get_accelerator().supported_dtypes()}")
class TestAdamConfigs(DistributedTest):
    world_size = 1
    reuse_dist_env = True

    def test(self,
             optimizer,
             zero_offload,
             torch_adam,
             adam_w_mode,
             resulting_optimizer):
        config_dict = {
            "train_batch_size": 2,
            "steps_per_print": 1,
            "optimizer": {
                "type": optimizer,
                "params": {
                    "lr": 0.00015,
                    "torch_adam": torch_adam,
                    "adam_w_mode": adam_w_mode
                }
            },
            "gradient_clipping": 1.0,
            "fp16": {
                "enabled": True
            },
            "zero_optimization": {
                "stage": 2,
                "cpu_offload": zero_offload
            }
        }
        model = SimpleModel(10)
        model, _, _, _ = deepspeed.initialize(config=config_dict,
                                              model=model,
                                              model_parameters=model.parameters())
        # get base optimizer under zero
        ds_optimizer = model.optimizer.optimizer
        opt_class, adam_w_mode = resulting_optimizer
        assert isinstance(ds_optimizer, opt_class)
        if adam_w_mode in [True, False]:
            assert ds_optimizer.adam_w_mode == adam_w_mode


def reference_adam_step(param, grad, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, weight_decay, adam_w_mode):
    """Adam/AdamW step with fp32 math and storage-dtype rounding, matching csrc/adam/multi_tensor_adam.cu."""
    dtype = param.dtype
    p, g, m, v = param.float(), grad.float(), exp_avg.float(), exp_avg_sq.float()
    if not adam_w_mode:
        g = g + weight_decay * p
    m = beta1 * m + (1 - beta1) * g
    v = beta2 * v + (1 - beta2) * g * g
    denom = (v / (1 - beta2**step)).sqrt() + eps
    update = (m / (1 - beta1**step)) / denom
    if adam_w_mode:
        update = update + weight_decay * p
    p = p - lr * update
    param.copy_(p.to(dtype))
    exp_avg.copy_(m.to(dtype))
    exp_avg_sq.copy_(v.to(dtype))


@pytest.mark.parametrize('adam_w_mode', [True, False], ids=["adamw", "adam"])
@pytest.mark.parametrize('dtype', [torch.float, torch.bfloat16, torch.half], ids=["fp32", "bf16", "fp16"])
def test_fused_adam_matches_reference(adam_w_mode, dtype):
    if dtype not in get_accelerator().supported_dtypes():
        pytest.skip(f"{dtype} not supported on {get_accelerator().device_name()}")
    if not deepspeed.ops.__compatible_ops__[FusedAdamBuilder.NAME]:
        pytest.skip("FusedAdam is not compatible")

    device = get_accelerator().device_name()
    torch.manual_seed(0)
    lr, betas, eps, weight_decay = 1e-2, (0.9, 0.999), 1e-8, 0.1
    ds_params = [torch.nn.Parameter(torch.randn(1024, device=device, dtype=dtype)) for _ in range(3)]
    ref_params = [p.detach().clone() for p in ds_params]
    ref_exp_avgs = [torch.zeros_like(p) for p in ref_params]
    ref_exp_avg_sqs = [torch.zeros_like(p) for p in ref_params]
    ds_optimizer = FusedAdam(ds_params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, adam_w_mode=adam_w_mode)

    for step in range(1, 6):
        for ds_param, ref_param, exp_avg, exp_avg_sq in zip(ds_params, ref_params, ref_exp_avgs, ref_exp_avg_sqs):
            ds_param.grad = torch.randn_like(ds_param)
            reference_adam_step(ref_param, ds_param.grad, exp_avg, exp_avg_sq, step, lr, betas[0], betas[1], eps,
                                weight_decay, adam_w_mode)
        ds_optimizer.step()

    # fp32 operation order differs between implementations and accumulates over steps, so allow a
    # few ulps of the storage dtype at the scale of the tensor (per-element rtol is too strict near
    # zero). For this data (|param| ~ 3) that is ~3e-6 for fp32 (tighter than the 1e-5 it replaces)
    # and ~0.2 for bf16, against a measured implementation agreement of ~1e-6 and ~3e-5 respectively.
    for ds_param, ref_param in zip(ds_params, ref_params):
        atol = 8 * torch.finfo(dtype).eps * ref_param.abs().max().item()
        torch.testing.assert_close(ds_param.float(), ref_param.float(), rtol=0, atol=atol)


@pytest.mark.parametrize('moment_dtype', [torch.bfloat16, torch.half], ids=["bf16", "fp16"])
def test_fused_adam_low_precision_moments_with_fp32_params(moment_dtype):
    # fp32 master weights with low-precision moments: the moments must be stored in moment_dtype, and each update must
    # be the fp32 update computed from the stored, rounded moments. A kernel that read the moments with the parameters'
    # type would read garbage; one that kept fp32 moments would save no memory.
    if not getattr(FusedAdamBuilder(), "SUPPORTS_EXP_AVG_DTYPE", False):
        pytest.skip("FusedAdam exp_avg_dtype needs the CUDA/ROCm FusedAdam kernel")
    if moment_dtype not in get_accelerator().supported_dtypes():
        pytest.skip(f"{moment_dtype} not supported on {get_accelerator().device_name()}")
    if not deepspeed.ops.__compatible_ops__[FusedAdamBuilder.NAME]:
        pytest.skip("FusedAdam is not compatible")

    device = get_accelerator().device_name()
    torch.manual_seed(0)
    lr, betas, eps, weight_decay, steps = 1e-2, (0.9, 0.999), 1e-8, 0.1, 5
    ds_params = [torch.nn.Parameter(torch.randn(1024, device=device)) for _ in range(3)]
    ref_params = [p.detach().clone() for p in ds_params]
    ref_exp_avgs = [torch.zeros_like(p, dtype=moment_dtype) for p in ref_params]
    ref_exp_avg_sqs = [torch.zeros_like(p, dtype=moment_dtype) for p in ref_params]
    ds_optimizer = FusedAdam(ds_params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, exp_avg_dtype=moment_dtype)

    for step in range(1, steps + 1):
        for ds_param, ref_param, exp_avg, exp_avg_sq in zip(ds_params, ref_params, ref_exp_avgs, ref_exp_avg_sqs):
            ds_param.grad = torch.randn_like(ds_param)
            reference_adam_step(ref_param, ds_param.grad, exp_avg, exp_avg_sq, step, lr, betas[0], betas[1], eps,
                                weight_decay, True)
        ds_optimizer.step()

    # The kernel's fused multiply-adds can round a moment that lies on a rounding midpoint the other way than PyTorch,
    # by one spacing of the moment dtype. That changes a later update by about that fraction, so the parameters are
    # compared against the size of the whole update (lr x steps) and the moments against their largest magnitude.
    for ds_param, ref_param, exp_avg, exp_avg_sq in zip(ds_params, ref_params, ref_exp_avgs, ref_exp_avg_sqs):
        state = ds_optimizer.state[ds_param]
        assert ds_param.dtype == torch.float32
        assert state['exp_avg'].dtype == moment_dtype and state['exp_avg_sq'].dtype == moment_dtype
        torch.testing.assert_close(ds_param, ref_param, rtol=0, atol=0.02 * lr * steps)
        for moment, ref_moment in ((state['exp_avg'], exp_avg), (state['exp_avg_sq'], exp_avg_sq)):
            spacing = torch.finfo(moment_dtype).eps * ref_moment.float().abs().max().item()
            torch.testing.assert_close(moment.float(), ref_moment.float(), rtol=0, atol=spacing)


def test_fused_adam_exp_avg_dtype_follows_the_loaded_builder(monkeypatch):
    # An accelerator can present itself as CUDA, reporting "cuda" (KLXPU), and still load its own FusedAdam, whose
    # kernel assumes one dtype for all four tensor lists. exp_avg_dtype must be refused by what the loaded builder
    # supports, before anything is built.
    from types import SimpleNamespace
    import deepspeed.ops.adam.fused_adam as fused_adam_module
    from deepspeed.ops.op_builder.fused_adam import FusedAdamBuilder as CUDAFusedAdamBuilder
    from deepspeed.ops.op_builder.klxpu.fused_adam import FusedAdamBuilder as KLXPUFusedAdamBuilder

    assert CUDAFusedAdamBuilder.SUPPORTS_EXP_AVG_DTYPE
    assert not getattr(KLXPUFusedAdamBuilder, "SUPPORTS_EXP_AVG_DTYPE", False)

    class OwnFusedAdamBuilder:  # an accelerator's own builder, like KLXPU's

        def load(self):
            raise AssertionError("exp_avg_dtype must be refused before FusedAdam is built")

    class KernelFusedAdamBuilder(OwnFusedAdamBuilder):
        SUPPORTS_EXP_AVG_DTYPE = True

        def load(self):
            return SimpleNamespace(multi_tensor_adam=None)

    monkeypatch.setattr(get_accelerator(), "device_name", lambda device_index=None: "cuda")
    params = [torch.nn.Parameter(torch.zeros(4))]
    monkeypatch.setattr(fused_adam_module, "FusedAdamBuilder", OwnFusedAdamBuilder)
    with pytest.raises(ValueError, match="needs the CUDA/ROCm FusedAdam kernel"):
        FusedAdam(params, exp_avg_dtype=torch.bfloat16)
    monkeypatch.setattr(fused_adam_module, "FusedAdamBuilder", KernelFusedAdamBuilder)
    assert FusedAdam(params, exp_avg_dtype=torch.bfloat16).exp_avg_dtype == torch.bfloat16
