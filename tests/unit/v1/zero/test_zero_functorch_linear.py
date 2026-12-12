# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Regression: ZeRO-3 linear autograd.Function must work with torch.func transforms.

ZeRO Stage 3 uses ``LinearFunctionForZeroStage3`` (via ``zero3_linear_wrap``) as
the memory-efficient linear path. After ``deepspeed.initialize``, global
``torch.nn.functional.linear`` is often the built-in again, so tests call
``zero3_linear_wrap`` directly-the same ``autograd.Function`` as when the patch
is active. Legacy ``forward(ctx, ...)`` + ``ctx.save_for_backward`` in forward
raises on strict functorch builds::

    RuntimeError: In order to use an autograd.Function with functorch
    transforms ... it must override the setup_context staticmethod.
"""

import gc
import weakref

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import deepspeed
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.zero.linear import zero3_linear_wrap
from deepspeed.utils import safe_get_full_grad

from unit.common import DistributedTest


def _zero3_functorch_config():
    config = {
        "train_micro_batch_size_per_gpu": 1,
        "gradient_accumulation_steps": 1,
        "steps_per_print": 2147483647,
        "zero_optimization": {
            "stage": 3,
            "stage3_param_persistence_threshold": 0,
        },
        "optimizer": {
            "type": "Adam",
            "params": {
                "lr": 1e-3
            },
        },
    }
    acc = get_accelerator()
    if acc.is_bf16_supported():
        config["bf16"] = {"enabled": True}
    elif acc.is_fp16_supported():
        config["fp16"] = {"enabled": True, "initial_scale_power": 8}
    return config


class TestZeroFunctorchLinearRegression(DistributedTest):
    """``torch.func.grad_and_value`` over ``zero3_linear_wrap`` / LinearFunctionForZeroStage3."""

    world_size = 1

    def test_grad_and_value_over_patched_functional_linear(self):
        if not hasattr(torch, "func"):
            pytest.skip("torch.func not available")

        model = nn.Linear(8, 8, bias=True)
        engine, _, _, _ = deepspeed.initialize(
            model=model,
            config=_zero3_functorch_config(),
            model_parameters=model.parameters(),
        )

        device = engine.device
        dtype = engine.module.weight.dtype
        weight = torch.randn(8, 8, device=device, dtype=dtype, requires_grad=True)
        inp = torch.randn(2, 8, device=device, dtype=dtype, requires_grad=True)

        with torch.enable_grad():
            probe = zero3_linear_wrap(inp, weight, None)
        assert "LinearFunctionForZeroStage3" in type(probe.grad_fn).__name__

        def loss_fn(w, x):
            return zero3_linear_wrap(x, w, None).sum()

        grads, value = torch.func.grad_and_value(loss_fn, argnums=(0, 1))(weight, inp)
        assert torch.isfinite(value)
        assert grads[0] is not None and torch.isfinite(grads[0]).all()
        assert grads[1] is not None and torch.isfinite(grads[1]).all()


class TestZeroLinearAutocast(DistributedTest):
    """Verify autocast state is correctly propagated through forward and backward."""

    world_size = 1

    def test_unbatched_backward_matches_reference(self):
        device = get_accelerator().device_name()
        weight = torch.randn(4, 8, device=device, requires_grad=True)
        inp = torch.randn(8, device=device, requires_grad=True)
        bias = torch.randn(4, device=device, requires_grad=True)
        reference_weight = weight.detach().clone().requires_grad_()
        reference_input = inp.detach().clone().requires_grad_()
        reference_bias = bias.detach().clone().requires_grad_()

        zero3_linear_wrap(inp, weight, bias).sum().backward()
        (reference_input.matmul(reference_weight.t()) + reference_bias).sum().backward()

        torch.testing.assert_close(weight.grad, reference_weight.grad)
        torch.testing.assert_close(inp.grad, reference_input.grad)
        torch.testing.assert_close(bias.grad, reference_bias.grad)

    def _run_forward_backward(self, device, use_autocast, dtype=None):
        """Run zero3_linear_wrap forward+backward, optionally inside autocast."""
        weight = torch.randn(4, 4, device=device, dtype=torch.float32, requires_grad=True)
        inp = torch.randn(2, 4, device=device, dtype=torch.float32, requires_grad=True)
        bias = torch.randn(4, device=device, dtype=torch.float32, requires_grad=True)

        if use_autocast:
            with torch.amp.autocast(device_type=device.type, dtype=dtype):
                out = zero3_linear_wrap(inp, weight, bias)
        else:
            out = zero3_linear_wrap(inp, weight, bias)

        loss = out.sum()
        loss.backward()
        return out, weight.grad, inp.grad, bias.grad

    def test_backward_without_autocast(self):
        """Backward without autocast should produce float32 gradients."""
        model = nn.Linear(4, 4)
        engine, _, _, _ = deepspeed.initialize(
            model=model,
            config=_zero3_functorch_config(),
            model_parameters=model.parameters(),
        )
        device = engine.device

        out, w_grad, i_grad, b_grad = self._run_forward_backward(device, use_autocast=False)
        assert out.dtype == torch.float32
        assert w_grad.dtype == torch.float32
        assert i_grad.dtype == torch.float32
        assert b_grad.dtype == torch.float32

    def test_backward_with_autocast(self):
        """Backward with autocast should produce float32 gradients (autocast only affects forward)."""
        acc = get_accelerator()
        if acc.is_bf16_supported():
            amp_dtype = torch.bfloat16
        elif acc.is_fp16_supported():
            amp_dtype = torch.float16
        else:
            pytest.skip("No half-precision support")

        model = nn.Linear(4, 4)
        engine, _, _, _ = deepspeed.initialize(
            model=model,
            config=_zero3_functorch_config(),
            model_parameters=model.parameters(),
        )
        device = engine.device

        out, w_grad, i_grad, b_grad = self._run_forward_backward(device, use_autocast=True, dtype=amp_dtype)
        # Forward output should be in reduced precision
        assert out.dtype == amp_dtype
        # Gradients accumulate in float32 (master weights)
        assert w_grad.dtype == torch.float32
        assert i_grad.dtype == torch.float32
        assert b_grad.dtype == torch.float32

    def test_no_autocast_leak_into_backward(self):
        """When forward runs without autocast, an outer autocast during backward must not affect gradient dtype."""
        model = nn.Linear(4, 4)
        engine, _, _, _ = deepspeed.initialize(
            model=model,
            config=_zero3_functorch_config(),
            model_parameters=model.parameters(),
        )
        device = engine.device

        acc = get_accelerator()
        if acc.is_bf16_supported():
            amp_dtype = torch.bfloat16
        elif acc.is_fp16_supported():
            amp_dtype = torch.float16
        else:
            pytest.skip("No half-precision support")

        weight = torch.randn(4, 4, device=device, dtype=torch.float32, requires_grad=True)
        inp = torch.randn(2, 4, device=device, dtype=torch.float32, requires_grad=True)

        # Forward WITHOUT autocast
        out = zero3_linear_wrap(inp, weight, None)
        assert out.dtype == torch.float32

        # Backward WITH an outer autocast region -- should NOT affect gradient computation
        # because setup_context captured _fwd_used_autocast=False
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype):
            out.sum().backward()

        assert weight.grad.dtype == torch.float32
        assert inp.grad.dtype == torch.float32

    def test_cpu_autocast_backward_matches_functional_linear(self):
        """Backward must re-enter the autocast of the operands' device, which is not always the accelerator."""
        inp = torch.randn(2, 8, dtype=torch.bfloat16, requires_grad=True)
        weight = torch.randn(4, 8, requires_grad=True)
        bias = torch.randn(4, requires_grad=True)
        reference = [tensor.detach().clone().requires_grad_() for tensor in (inp, weight, bias)]

        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = zero3_linear_wrap(inp, weight, bias)
            expected = torch.nn.functional.linear(*reference)
        out.float().sum().backward()
        expected.float().sum().backward()

        assert out.dtype == expected.dtype
        torch.testing.assert_close(out, expected)
        for got, want in zip((inp, weight, bias), reference):
            assert got.grad.dtype == want.dtype
            torch.testing.assert_close(got.grad, want.grad)

    def test_setup_context_stores_autocast_attrs(self):
        """setup_context must store _fwd_used_autocast and _dtype on ctx."""
        model = nn.Linear(4, 4)
        engine, _, _, _ = deepspeed.initialize(
            model=model,
            config=_zero3_functorch_config(),
            model_parameters=model.parameters(),
        )
        device = engine.device

        weight = torch.randn(4, 4, device=device, dtype=torch.float32, requires_grad=True)
        inp = torch.randn(2, 4, device=device, dtype=torch.float32, requires_grad=True)

        # Without autocast: setup_context must record that forward did not use autocast
        out = zero3_linear_wrap(inp, weight, None)
        grad_fn = out.grad_fn
        assert hasattr(grad_fn, "_fwd_used_autocast")
        assert grad_fn._fwd_used_autocast is False
        assert hasattr(grad_fn, "_dtype")
        out.sum().backward()
        assert torch.isfinite(weight.grad).all()


class TestLinearFunctionVmap(DistributedTest):
    """``LinearFunctionForZeroStage3`` must accept ``torch.func.vmap`` directly."""

    world_size = 1

    def test_vmap_over_linear_function(self):
        from deepspeed.runtime.zero.linear import LinearFunctionForZeroStage3
        device = get_accelerator().device_name()
        weight = torch.randn(4, 8, device=device, requires_grad=True)
        bias = torch.randn(4, device=device, requires_grad=True)
        xs = torch.randn(3, 8, device=device)
        y = torch.func.vmap(lambda xi: LinearFunctionForZeroStage3.apply(xi, weight, bias).sum())(xs)
        ref = torch.func.vmap(lambda xi: (xi @ weight.t() + bias).sum())(xs)
        assert torch.allclose(y, ref, atol=1e-5)


class TestZeroLinearFrozenInputRelease(DistributedTest):
    """Frozen ZeRO-3 linear layers must not retain input activations for backward."""

    world_size = 1

    def test_frozen_weight_does_not_retain_input_activation(self):
        device = get_accelerator().device_name()
        torch.manual_seed(0)

        for shape in ((4, 16), (2, 3, 16)):
            for bias_mode in ("none", "frozen", "trainable"):
                x = torch.randn(*shape, device=device, requires_grad=True)
                weight = torch.randn(8, 16, device=device, requires_grad=False)
                bias = (None if bias_mode == "none" else torch.randn(
                    8, device=device, requires_grad=(bias_mode == "trainable")))

                x_ref = x.detach().clone().requires_grad_(True)
                weight_ref = weight.detach().clone()
                bias_ref = None if bias is None else bias.detach().clone().requires_grad_(bias.requires_grad)

                act = F.gelu(x)
                act_ref = weakref.ref(act)
                out = zero3_linear_wrap(act, weight, bias)
                del act
                gc.collect()
                assert act_ref() is None, f"Frozen linear retained input for shape={shape}, bias_mode={bias_mode}"

                ref_out = F.linear(F.gelu(x_ref), weight_ref, bias_ref)
                grad_out = torch.randn_like(out)
                out.backward(grad_out)
                ref_out.backward(grad_out)

                torch.testing.assert_close(out, ref_out)
                torch.testing.assert_close(x.grad, x_ref.grad)
                assert weight.grad is None
                if bias_mode == "trainable":
                    torch.testing.assert_close(bias.grad, bias_ref.grad)
                elif bias_mode == "frozen":
                    assert bias.grad is None

        # Verify trainable weights still retain input and produce exact weight gradients.
        x = torch.randn(4, 16, device=device, requires_grad=True)
        weight = torch.randn(8, 16, device=device, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        weight_ref = weight.detach().clone().requires_grad_(True)

        act = F.gelu(x)
        act_ref = weakref.ref(act)
        out = zero3_linear_wrap(act, weight, None)
        del act
        gc.collect()
        assert act_ref() is not None

        ref_out = F.linear(F.gelu(x_ref), weight_ref, None)
        grad_out = torch.randn_like(out)
        out.backward(grad_out)
        ref_out.backward(grad_out)

        torch.testing.assert_close(x.grad, x_ref.grad)
        torch.testing.assert_close(weight.grad, weight_ref.grad)

    def test_frozen_and_trainable_weight_functorch_transforms(self):
        if not hasattr(torch, "func"):
            pytest.skip("torch.func not available")

        device = get_accelerator().device_name()
        torch.manual_seed(1)
        x = torch.randn(3, 8, device=device)
        weight = torch.randn(5, 8, device=device)
        bias = torch.randn(5, device=device)
        xs = torch.randn(4, 3, 8, device=device)

        for argnums in (0, 1, (0, 1), (0, 1, 2)):
            got = torch.func.grad(lambda x_, w_, b_: zero3_linear_wrap(x_, w_, b_).sum(), argnums=argnums)(x, weight,
                                                                                                           bias)
            want = torch.func.grad(lambda x_, w_, b_: F.linear(x_, w_, b_).sum(), argnums=argnums)(x, weight, bias)
            if isinstance(got, tuple):
                for g, w in zip(got, want):
                    torch.testing.assert_close(g, w)
            else:
                torch.testing.assert_close(got, want)

        for argnums in (0, 1):
            got = torch.func.vmap(torch.func.grad(lambda xi, w_: zero3_linear_wrap(xi, w_, bias).sum(),
                                                  argnums=argnums),
                                  in_dims=(0, None))(xs, weight)
            want = torch.func.vmap(torch.func.grad(lambda xi, w_: F.linear(xi, w_, bias).sum(), argnums=argnums),
                                   in_dims=(0, None))(xs, weight)
            torch.testing.assert_close(got, want)

    def test_zero3_frozen_linear_releases_intermediate_activation(self):
        torch.manual_seed(2)
        original_linear = F.linear

        class TrainableThenFrozenMLP(nn.Module):

            def __init__(self):
                super().__init__()
                self.fc1 = nn.Linear(8, 16)
                self.fc2 = nn.Linear(16, 4)
                for p in self.fc2.parameters():
                    p.requires_grad = False

            def forward(self, x):
                act = F.gelu(self.fc1(x))
                out = self.fc2(act)
                del act
                return out

        ref_model = TrainableThenFrozenMLP()
        ds_model = TrainableThenFrozenMLP()
        ds_model.load_state_dict(ref_model.state_dict())

        config = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": 1,
            "steps_per_print": 2147483647,
            "zero_optimization": {
                "stage": 3,
                "memory_efficient_linear": True,
                "stage3_param_persistence_threshold": 0,
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3,
                },
            },
        }
        trainable_params = [p for p in ds_model.parameters() if p.requires_grad]
        engine, _, _, _ = deepspeed.initialize(
            model=ds_model,
            config=config,
            model_parameters=trainable_params,
        )
        assert F.linear is zero3_linear_wrap

        # Register after deepspeed.initialize() so this pre-hook runs after
        # ZeRO-3's own pre-hook and tracks the actual tensor passed into fc2.
        fc2_input_refs = []

        def _track_fc2_input(_module, inputs):
            fc2_input_refs.append(weakref.ref(inputs[0]))

        hook_handle = engine.module.fc2.register_forward_pre_hook(_track_fc2_input)
        try:
            device = engine.device
            ref_model = ref_model.to(device)
            x = torch.randn(2, 8, device=device)

            # Reference forward + backward using standard PyTorch F.linear.
            ref_act = F.gelu(original_linear(x, ref_model.fc1.weight, ref_model.fc1.bias))
            ref_out = original_linear(ref_act, ref_model.fc2.weight, ref_model.fc2.bias)
            ref_out.sum().backward()

            out = engine(x)
            gc.collect()
            assert len(fc2_input_refs) == 1
            assert fc2_input_refs[0]() is None, (
                "ZeRO-3 frozen linear layer retained the intermediate activation after forward")

            engine.backward(out.sum())
            torch.testing.assert_close(out, ref_out)
            torch.testing.assert_close(safe_get_full_grad(engine.module.fc1.weight), ref_model.fc1.weight.grad)
            torch.testing.assert_close(safe_get_full_grad(engine.module.fc1.bias), ref_model.fc1.bias.grad)
            engine.step()
        finally:
            hook_handle.remove()
