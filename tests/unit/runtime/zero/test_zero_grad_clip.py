# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import torch
import pytest
import deepspeed
from unittest.mock import patch
from deepspeed.runtime.zero.stage3 import DeepSpeedZeroOptimizer_Stage3
from deepspeed.utils import safe_get_local_grad, safe_set_local_grad
from deepspeed.accelerator import get_accelerator
from unit.simple_model import SimpleModel
from unit.common import DistributedTest, get_master_port
from unit.util import torch_assert_close
from deepspeed.runtime.zero.utils import get_norm_dtype
import os


def get_config(precision, clip_value, offload_device="cpu"):
    config = {
        "train_batch_size": 8,
        "steps_per_print": 1,
        "optimizer": {
            "type": "Adam",
            "params": {
                "lr": 1e-4
            }
        },
        "zero_optimization": {
            "stage": 3,
            "offload_optimizer": {
                "device": offload_device
            },
            "contiguous_gradients": True,
            "overlap_comm": False,
        },
        "gradient_clipping": 1.0,
    }

    if precision == "fp16":
        config["fp16"] = {
            "enabled": True,
            "loss_scale": 1024,
            "initial_scale_power": 10,
        }
    elif precision == "bf16":
        config["bf16"] = {
            "enabled": True,
        }

    return config


_NORM_INIT_CONFIG = {
    "train_batch_size": 1,
    "optimizer": {
        "type": "Adam",
        "params": {
            "lr": 1e-4
        }
    },
    "zero_optimization": {
        "stage": 3
    },
}


def _init_zero(zero_stage, nlayers=2):
    """Build a ZeRO engine whose optimizer exposes ``get_grad_norm_direct``.

    ``nlayers`` controls how many model parameters exist so a test can pass a
    gradient list longer than two tensors; the gradients themselves are supplied
    by the test, not by the model.
    """
    config = dict(_NORM_INIT_CONFIG)
    config["zero_optimization"] = {"stage": zero_stage}
    model = SimpleModel(hidden_dim=4, nlayers=nlayers)
    _, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
    return model, optimizer


def _flat_p_norm(gradients, norm_type):
    """The norm of the gradients viewed as a single vector, in fp64."""
    return torch.cat([g.reshape(-1) for g in gradients]).double().norm(float(norm_type))


def _to_device(tensors, device):
    """Leave the tensors on the CPU, or move them to the accelerator."""
    return [t.to(device) for t in tensors] if device != "cpu" else tensors


def _assert_norm_matches(gradients, params, optimizer, norm_type, zero_stage, grad_device="cpu"):
    # The fp64 reference is taken before the transfer: MPS has no float64, so the reference
    # must not depend on the gradient's device.
    expected = _flat_p_norm(gradients, norm_type)
    gradients = _to_device(gradients, grad_device)
    raw = torch.as_tensor(optimizer.get_grad_norm_direct(gradients, params, norm_type=norm_type))
    if zero_stage == 3:
        # Pin the precision contract of the stage-3 path: it must accumulate in
        # get_norm_dtype(). Dropping dtype= would also show up as a value mismatch at the
        # fp64 tolerance, but this assertion reports the actual dtype directly.
        norm_dtype = get_norm_dtype()
        assert raw.dtype == norm_dtype, f"norm accumulated in {raw.dtype}, expected {norm_dtype}"
    else:
        # Stage 1/2 build the total in fp32 by construction (`...sum().float()`).
        norm_dtype = raw.dtype
    rtol = 1e-12 if norm_dtype == torch.double else 1e-6
    torch_assert_close(raw.cpu().double(), expected.cpu(), rtol=rtol, atol=0)


# Stage 3 only batches the norms of gradients that are already on the compute device; CPU
# gradients take the streaming path. Both are checked against the same fp64 reference, so the
# on-device reduction needs the accelerator as well.
_GRAD_DEVICES = ["cpu"]
if get_accelerator().device_name() != "cpu":
    _GRAD_DEVICES.append(get_accelerator().device_name())


@pytest.mark.parametrize("grad_device", _GRAD_DEVICES)
@pytest.mark.parametrize("zero_stage", [1, 2, 3])
@pytest.mark.parametrize("norm_type", [1, 2, 3])
class TestZeroGradNormPNorm(DistributedTest):
    world_size = 1

    def test_matches_flat_norm(self, zero_stage, norm_type, grad_device):
        # get_grad_norm_direct returns the norm of the gradients viewed as a single vector,
        # so on one rank with no model parallelism it must equal the p-norm of the
        # concatenation. norm_type 2 is the control: it is right on both sides.
        model, optimizer = _init_zero(zero_stage)

        gradients = [torch.Tensor([3.0, -4.0]), torch.Tensor([2.0])]
        params = list(model.parameters())[:len(gradients)]
        _assert_norm_matches(gradients, params, optimizer, norm_type, zero_stage, grad_device)

    def test_matches_flat_norm_many_tensors(self, zero_stage, norm_type, grad_device):
        # More than two tensors: the norm of every tensor is computed in one batched
        # reduction when the order is supported, and the total must stay the norm of
        # the concatenation. This is the case the batching changes.
        model, optimizer = _init_zero(zero_stage, nlayers=32)

        params = list(model.parameters())[:64]
        assert len(params) == 64, "SimpleModel(nlayers=32) must expose 64 parameters"

        torch.manual_seed(1234)
        # Shaped like their parameters: stage 3 norms only the first ds_numel elements of a
        # gradient partition, so a larger gradient would be cut off and change the norm.
        gradients = [torch.randn(p.ds_numel if hasattr(p, "ds_numel") else p.numel()) for p in params]
        _assert_norm_matches(gradients, params, optimizer, norm_type, zero_stage, grad_device)

    def test_matches_flat_norm_zero_numel_tensor(self, zero_stage, norm_type, grad_device):
        # A zero-element gradient contributes nothing to the norm, and the values of the
        # other tensors must not change. Whether such lists are routed to the loop is
        # pinned separately in TestPerTensorNormFallback.
        model, optimizer = _init_zero(zero_stage)

        gradients = [torch.Tensor([3.0, -4.0]), torch.empty(0), torch.Tensor([2.0])]
        params = list(model.parameters())[:len(gradients)]
        _assert_norm_matches(gradients, params, optimizer, norm_type, zero_stage, grad_device)


class TestPerTensorNormFallback:
    """Pin per_tensor_norm's fallback: batch only when safe and available, and never
    hide a real failure behind the slow path."""

    @staticmethod
    def _per_tensor_norm():
        # Imported lazily so this file also imports on a tree without the helper, e.g.
        # when the same test file is used to compare before/after on two checkouts.
        from deepspeed.runtime.zero.utils import per_tensor_norm

        return per_tensor_norm

    @staticmethod
    def _loop(tensors):
        norm_dtype = get_norm_dtype()
        return [t.to(norm_dtype).norm(2.0) for t in tensors]

    def _assert_same_as_loop(self, tensors):
        actual = self._per_tensor_norm()(tensors, 2.0)
        expected = self._loop(tensors)
        assert len(actual) == len(expected)
        for got, want in zip(actual, expected):
            torch_assert_close(got.double().cpu(), want.double().cpu(), rtol=1e-12, atol=0)

    def test_falls_back_without_dtype_argument(self, monkeypatch):
        # torch < 2.4: the batched kernel has no dtype= keyword.
        def raise_type_error(*args, **kwargs):
            raise TypeError("_foreach_norm() got an unexpected keyword argument 'dtype'")

        monkeypatch.setattr(torch, "_foreach_norm", raise_type_error)
        self._assert_same_as_loop([torch.randn(4), torch.randn(7)])

    def test_falls_back_on_dispatch_error(self, monkeypatch):

        def raise_dispatch_error(*args, **kwargs):
            raise RuntimeError("Could not run 'aten::_foreach_norm' with arguments from the 'XPU' backend")

        monkeypatch.setattr(torch, "_foreach_norm", raise_dispatch_error)
        self._assert_same_as_loop([torch.randn(4), torch.randn(7)])

    def test_does_not_swallow_real_runtime_error(self, monkeypatch):

        def raise_oom(*args, **kwargs):
            raise RuntimeError("CUDA out of memory")

        monkeypatch.setattr(torch, "_foreach_norm", raise_oom)
        with pytest.raises(RuntimeError, match="out of memory"):
            self._per_tensor_norm()([torch.randn(4), torch.randn(7)], 2.0)

    def test_falls_back_on_not_implemented_error(self, monkeypatch):

        def raise_not_implemented(*args, **kwargs):
            raise NotImplementedError("_foreach_norm is not implemented for this backend")

        monkeypatch.setattr(torch, "_foreach_norm", raise_not_implemented)
        self._assert_same_as_loop([torch.randn(4), torch.randn(7)])

    def test_falls_back_on_not_implemented_runtime_error(self, monkeypatch):

        def raise_not_implemented(*args, **kwargs):
            raise RuntimeError("aten::_foreach_norm is not implemented for 'XPU'")

        monkeypatch.setattr(torch, "_foreach_norm", raise_not_implemented)
        self._assert_same_as_loop([torch.randn(4), torch.randn(7)])

    @pytest.mark.skipif(get_accelerator()._name not in ("cuda", "cpu"),
                        reason="batched norm is only used on CUDA and CPU")
    @pytest.mark.parametrize("grad_device", _GRAD_DEVICES)
    def test_batched_path_is_used_for_many_tensors(self, monkeypatch, grad_device):
        # Positive counterpart of the fallback tests: batching must actually happen for
        # p = 2 with more than one non-empty tensor, and not for the fallback cases.
        calls = []
        real_foreach_norm = torch._foreach_norm

        def spy(tensors, *args, **kwargs):
            calls.append(len(tensors))
            return real_foreach_norm(tensors, *args, **kwargs)

        monkeypatch.setattr(torch, "_foreach_norm", spy)
        tensors = [torch.randn(3), torch.randn(4), torch.randn(5)]
        tensors = _to_device(tensors, grad_device)
        actual = self._per_tensor_norm()(tensors, 2.0)
        assert calls == [3], f"expected one batched call over 3 tensors, got {calls}"
        expected = self._loop(tensors)
        for got, want in zip(actual, expected):
            torch_assert_close(got.double().cpu(), want.double().cpu(), rtol=1e-12, atol=0)

        calls.clear()
        self._per_tensor_norm()(tensors, 1.0)
        self._per_tensor_norm()(tensors[:1], 2.0)
        self._per_tensor_norm()([tensors[0], torch.empty(0, device=tensors[0].device)], 2.0)
        assert calls == [], f"batched path used for a fallback case: {calls}"

    def test_falls_back_on_unvalidated_backend(self, monkeypatch):
        # Some XPU builds return wrong norms without raising (intel/torch-xpu-ops#6035),
        # so only CUDA and CPU take the batched path.
        from types import SimpleNamespace

        from deepspeed.runtime.zero import utils as zero_utils

        def fail_if_called(*args, **kwargs):
            raise AssertionError("the batched path must not run on an unvalidated backend")

        fake_accelerator = SimpleNamespace(_name="xpu", is_fp64_supported=lambda: False)
        monkeypatch.setattr(zero_utils, "get_accelerator", lambda: fake_accelerator)
        monkeypatch.setattr(torch, "_foreach_norm", fail_if_called)
        self._assert_same_as_loop([torch.randn(4), torch.randn(7)])

    def test_zero_numel_tensor_is_not_batched(self, monkeypatch):

        def fail_if_called(*args, **kwargs):
            raise AssertionError("the batched path must not run with a zero-element tensor")

        monkeypatch.setattr(torch, "_foreach_norm", fail_if_called)
        self._assert_same_as_loop([torch.Tensor([3.0, -4.0]), torch.empty(0), torch.Tensor([2.0])])

    def test_single_tensor_is_not_batched(self, monkeypatch):

        def fail_if_called(*args, **kwargs):
            raise AssertionError("the batched path must not run for a single tensor")

        monkeypatch.setattr(torch, "_foreach_norm", fail_if_called)
        self._assert_same_as_loop([torch.Tensor([3.0, -4.0])])


@pytest.mark.parametrize("zero_stage", [1, 2, 3])
class TestZeroGradNormInfNorm(DistributedTest):
    world_size = 1

    def test_matches_max_abs(self, zero_stage):
        # norm_type == inf is a separate branch upstream: the max of the absolute
        # gradients, not a per-tensor norm. The batching change must not touch it.
        model, optimizer = _init_zero(zero_stage)

        # The inf branch reduces the tensors where they are, so put them on the
        # accelerator (on CPU that is a no-op).
        device = get_accelerator().device_name()
        gradients = [torch.Tensor([3.0, -4.0]).to(device), torch.Tensor([2.0, 0.5]).to(device)]
        params = list(model.parameters())[:len(gradients)]
        expected = torch.cat([g.reshape(-1) for g in gradients]).abs().max()

        actual = optimizer.get_grad_norm_direct(gradients, params, norm_type=float("inf"))
        torch_assert_close(torch.as_tensor(actual).float().cpu(), expected.float().cpu(), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("precision,clip_value,offload_device", [
    ("fp16", 0.5, "cpu"),
    ("bf16", 0.05, "cpu"),
    ("fp16", 0.5, "none"),
    ("bf16", 0.05, "none"),
])
class TestZeroGradClip():
    world_size = 1

    def test_grad_clip_and_norm_update(self, precision, clip_value, offload_device):
        """Test custom gradient clipping with configurations and to check if the norm_groups are updated correctly"""
        config_dict = get_config(precision, clip_value, offload_device)

        model = SimpleModel(hidden_dim=10)

        # Set up distributed environment variables
        os.environ['LOCAL_RANK'] = '0'
        os.environ['RANK'] = '0'
        os.environ['WORLD_SIZE'] = '1'
        os.environ['MASTER_ADDR'] = '127.0.0.1'
        os.environ['MASTER_PORT'] = get_master_port()

        try:
            model_engine, optimizer, _, _ = deepspeed.initialize(args=None,
                                                                 model=model,
                                                                 config=config_dict,
                                                                 model_parameters=model.parameters(),
                                                                 dist_init_required=True)
        except Exception as e:
            pytest.skip("Could not initialize deepspeed")

        assert isinstance(optimizer, DeepSpeedZeroOptimizer_Stage3)

        torch.manual_seed(1670)
        inputs = torch.randn(8, 10, device=model_engine.device)
        targets = torch.randn(8, 10, device=model_engine.device)

        if model_engine.fp16_enabled() and get_accelerator().is_fp16_supported():
            inputs = inputs.half()
            targets = targets.half()
        elif model_engine.bfloat16_enabled() and get_accelerator().is_bf16_supported():
            inputs = inputs.bfloat16()
            targets = targets.bfloat16()
        else:
            pytest.skip("Unsupported precision")

        loss = model_engine(inputs, targets)
        model_engine.backward(loss)

        pre_clip_norm_groups = optimizer._get_norm_groups()
        pre_clip_global_norm = torch.linalg.vector_norm(torch.stack(pre_clip_norm_groups))

        modified_count = 0

        for param in model_engine.parameters():
            if not hasattr(param, 'ds_id'):
                continue

            grad = safe_get_local_grad(param)
            if grad is not None:
                pre_clip_norm = grad.norm().item()
                clamped_grad = torch.clamp(grad, -clip_value, clip_value)
                post_clip_norm = clamped_grad.norm().item()

                if pre_clip_norm > clip_value:
                    # Checks if the post-clip norm is less than the pre-clip norm
                    assert post_clip_norm < pre_clip_norm, f"Post-clip norm should be < pre-clip norm for param {param.ds_id}"

                safe_set_local_grad(param, clamped_grad)
                modified_count += 1

        # Get post-clip state
        post_clip_norm_groups = optimizer._get_norm_groups()
        post_clip_global_norm = torch.linalg.vector_norm(torch.stack(post_clip_norm_groups))

        assert modified_count > 0, "No parameters were modified during clipping"
        assert post_clip_global_norm.item() < pre_clip_global_norm.item(
        ), f"Post-clip norm {post_clip_global_norm.item():.6f} should be < pre-clip norm {pre_clip_global_norm.item():.6f}"

        model_engine.step()
        final_norm = optimizer._global_grad_norm
        if pre_clip_global_norm.item() > clip_value:
            assert post_clip_global_norm.item() < pre_clip_global_norm.item(
            ), "Global norm should be reduced after clipping when pre-clip norm > clip_value"


class TestZeroGradNormForeachFallback(DistributedTest):
    world_size = 1

    def test_batched_norm_failure_falls_back(self):
        # A batched-norm kernel that rejects the call (e.g. an unsupported dtype on an older torch) must fall
        # back to the per-tensor loop instead of failing the optimizer step.
        config = {
            "train_batch_size": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-4
                }
            },
            "zero_optimization": {
                "stage": 2
            },
        }
        model = SimpleModel(hidden_dim=4, nlayers=2)
        _, optimizer, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)

        device = get_accelerator().device_name()
        gradients = [
            torch.Tensor([3.0, -4.0]).to(device),
            torch.empty(0, device=device),
            torch.Tensor([2.0]).to(device)
        ]
        params = list(model.parameters())[:len(gradients)]
        expected = torch.cat([g.reshape(-1) for g in gradients]).norm()

        for error in (TypeError, NotImplementedError, RuntimeError):
            with patch.object(torch, "_foreach_norm", side_effect=error("_foreach_norm does not support this call")):
                actual = optimizer.get_grad_norm_direct(gradients, params)
            assert torch.allclose(torch.as_tensor(actual).float().cpu(), expected.float().cpu()), error.__name__
