# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import socket
import sys
import types

import pytest
import torch

try:
    import torch_musa
except ImportError:
    torch_musa = None

from deepspeed.accelerator import get_accelerator
from deepspeed.accelerator.musa_accelerator import MUSA_Accelerator


def test_explicit_musa_requires_torch_musa(monkeypatch):
    from deepspeed.accelerator import real_accelerator
    monkeypatch.setattr(real_accelerator, "ds_accelerator", None)
    monkeypatch.setenv("DS_ACCELERATOR", "musa")
    monkeypatch.setitem(sys.modules, "torch_musa", None)
    with pytest.raises(ValueError, match="MUSA_Accelerator requires torch_musa"):
        real_accelerator.get_accelerator()


def test_auto_detect_selects_musa(monkeypatch):
    from deepspeed.accelerator import real_accelerator
    monkeypatch.setattr(real_accelerator, "ds_accelerator", None)
    monkeypatch.delenv("DS_ACCELERATOR", raising=False)
    # Isolate the MUSA detector from earlier accelerator probes on a fleet host.
    monkeypatch.setattr(torch, "xpu", types.SimpleNamespace(is_available=lambda: False), raising=False)
    monkeypatch.setattr(torch,
                        "mps",
                        types.SimpleNamespace(current_allocated_memory=lambda: (_ for _ in ()).throw(RuntimeError())),
                        raising=False)
    for module_name in ("torch_npu", "torch_sdaa", "torch_mlu", "torch_supa", "torch_xmlir", "habana_frameworks",
                        "habana_frameworks.torch", "habana_frameworks.torch.hpu"):
        monkeypatch.setitem(sys.modules, module_name, None)
    monkeypatch.setitem(sys.modules, "torch_musa", types.ModuleType("torch_musa"))
    monkeypatch.setattr(torch, "musa", types.SimpleNamespace(is_available=lambda: True), raising=False)
    accelerator = real_accelerator.get_accelerator()
    assert accelerator.device_name() == "musa"


def _require_musa_device():
    if torch_musa is None:
        pytest.skip("MUSA accelerator requires torch_musa")
    if get_accelerator().device_name() != "musa":
        pytest.skip("active accelerator is not MUSA")
    if not torch.musa.is_available():
        pytest.skip("MUSA device not available")


def _musa_fused_adam():
    accelerator = MUSA_Accelerator()
    builder = accelerator.get_op_builder("FusedAdamBuilder")()
    if not builder.is_compatible():
        pytest.skip("MUSA fused Adam is not available on this build")
    return builder.load()


def test_identity_and_device_names():
    accelerator = MUSA_Accelerator()
    assert accelerator.device_name() == "musa"
    assert accelerator.device_name(0) == "musa:0"
    assert accelerator.communication_backend_name() == "mccl"
    assert accelerator.visible_devices_envs() == ["MUSA_VISIBLE_DEVICES"]
    assert accelerator.is_fp16_supported() is True


def test_op_builder_resolves_fused_adam_builder():
    accelerator = MUSA_Accelerator()
    fused_adam_builder = accelerator.get_op_builder("FusedAdamBuilder")
    fallback_builder = accelerator.get_op_builder("MissingBuilder")
    assert fused_adam_builder is not fallback_builder


def test_not_implemented_builder_is_incompatible():
    from op_builder.musa.no_impl import NotImplementedBuilder
    assert NotImplementedBuilder().is_compatible() is False


def test_memory_stats_fallback_without_api(monkeypatch):
    monkeypatch.setattr(torch, "musa", types.SimpleNamespace(), raising=False)
    assert MUSA_Accelerator().memory_stats() == {}


def test_available_memory_uses_runtime_free_memory(monkeypatch):
    monkeypatch.setattr(torch,
                        "musa",
                        types.SimpleNamespace(mem_get_info=lambda device_index=None: (123, 456)),
                        raising=False)
    assert MUSA_Accelerator().available_memory() == 123


def _cpu_reference(adam_w_mode, weight_decay, steps=4, lr=0.01):
    param = torch.nn.Parameter(torch.tensor([1.0, 2.0, -0.5, 0.25], dtype=torch.float32))
    optimizer_cls = torch.optim.AdamW if adam_w_mode else torch.optim.Adam
    optimizer = optimizer_cls([param], lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=weight_decay)
    outputs = []
    for step in range(1, steps + 1):
        param.grad = torch.tensor([0.2 + 0.05 * step, -0.4, 0.1 - 0.02 * step, 0.3], dtype=torch.float32)
        optimizer.step()
        outputs.append(param.detach().clone())
    return outputs


def test_fused_adam_matches_torch_reference():
    _require_musa_device()
    loader = _musa_fused_adam()
    for adam_w_mode in (True, False):
        for weight_decay in (0.0, 0.1):
            param = torch.tensor([1.0, 2.0, -0.5, 0.25], dtype=torch.float32, device="musa")
            exp_avg = torch.zeros_like(param)
            exp_avg_sq = torch.zeros_like(param)
            references = _cpu_reference(adam_w_mode, weight_decay)
            for step in range(1, 5):
                grad = torch.tensor([0.2 + 0.05 * step, -0.4, 0.1 - 0.02 * step, 0.3],
                                    dtype=torch.float32,
                                    device="musa")
                loader.multi_tensor_adam(1024, torch.zeros(1, dtype=torch.int32,
                                                           device="musa"), [[grad], [param], [exp_avg], [exp_avg_sq]],
                                         0.01, 0.9, 0.999, 1e-8, step, adam_w_mode, True, weight_decay)
                torch.musa.synchronize()
                torch.testing.assert_close(param.detach().cpu(), references[step - 1], atol=1e-5, rtol=1e-4)


def test_fused_adam_rejects_bias_correction_false():
    _require_musa_device()
    loader = _musa_fused_adam()
    param = torch.ones(1, dtype=torch.float32, device="musa")
    with pytest.raises(RuntimeError, match="bias_correction"):
        loader.multi_tensor_adam(1024, torch.zeros(
            1, dtype=torch.int32,
            device="musa"), [[torch.ones_like(param)], [param], [torch.zeros_like(param)], [torch.zeros_like(param)]],
                                 0.01, 0.9, 0.999, 1e-8, 1, True, False, 0.0)


def test_fused_adam_on_device_training_step():
    _require_musa_device()
    _musa_fused_adam()
    from deepspeed.ops.adam import FusedAdam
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


def test_native_fused_adam_probe_handles_throwing_stub():
    from op_builder.musa import fused_adam

    def _raising_native_op(*args, **kwargs):
        raise RuntimeError("torch.optim.Adam(fused=True) is not supported")

    def _working_native_op(*args, **kwargs):
        return None

    assert fused_adam._native_fused_adam_is_usable(_raising_native_op, _raising_native_op, device="cpu") is False
    assert fused_adam._native_fused_adam_is_usable(_working_native_op, _working_native_op, device="cpu") is True


def test_native_musa_dispatch_accepts_privateuse1(monkeypatch):
    from op_builder.musa import fused_adam

    keys = []

    def _dispatch(op_name, key):
        keys.append(key)
        return key == "PrivateUse1"

    monkeypatch.setattr(torch._C, "_dispatch_has_kernel_for_dispatch_key", _dispatch, raising=False)
    assert fused_adam._has_musa_aten_kernel("aten::_fused_adam_") is True
    assert "PrivateUse1" in keys


def test_fused_adam_load_rejects_unusable_native(monkeypatch):
    from op_builder.musa import fused_adam
    monkeypatch.setattr(fused_adam, "_backend_ops", lambda: ("native", (object(), object())))
    monkeypatch.setattr(fused_adam, "_native_fused_adam_works", lambda: False)
    with pytest.raises(RuntimeError, match="native fused Adam"):
        fused_adam.FusedAdamBuilder().load()


def test_fused_adam_unavailable_reports_fallback(monkeypatch):
    from deepspeed.ops.op_builder.musa import fused_adam
    fused_adam._backend_ops.cache_clear()
    monkeypatch.setitem(sys.modules, "torch_musa", None)
    try:
        builder = fused_adam.FusedAdamBuilder()
        assert builder.is_compatible() is False
        with pytest.raises(RuntimeError, match="torch_adam"):
            builder.load()
    finally:
        fused_adam._backend_ops.cache_clear()


def _gather_parameters(engine, zero_stage):
    params = list(engine.parameters())
    if zero_stage == 3:
        from deepspeed.runtime.zero import GatheredParameters
        with GatheredParameters(params, modifier_rank=0):
            return [p.detach().clone().cpu() for p in params]
    return [p.detach().clone().cpu() for p in params]


def _run_deepspeed_engine_training_step(monkeypatch, zero_stage):
    _require_musa_device()
    _musa_fused_adam()
    from tests.unit.simple_model import SimpleModel
    import deepspeed
    from deepspeed import comm as dist
    from deepspeed.ops.adam import FusedAdam
    port_socket = socket.socket()
    port_socket.bind(("127.0.0.1", 0))
    port = port_socket.getsockname()[1]
    port_socket.close()
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", str(port))
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    model = SimpleModel(8).to("musa")
    optimizer = FusedAdam(model.parameters(), lr=1e-2)
    config = {"train_batch_size": 4, "zero_optimization": {"stage": zero_stage}}
    engine = None
    try:
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config)
        x = torch.randn(4, 8, device="musa")
        y = torch.randint(0, 8, (4, ), device="musa")
        before = _gather_parameters(engine, zero_stage)
        loss = engine(x, y)
        engine.backward(loss)
        engine.step()
        torch.musa.synchronize()
        after = _gather_parameters(engine, zero_stage)
        assert torch.isfinite(loss.detach()).all()
        assert all(torch.isfinite(p).all() for p in after)
        assert any(not torch.equal(a, b) for a, b in zip(before, after))
    finally:
        try:
            if engine is not None:
                engine.destroy()
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


def test_deepspeed_engine_zero2_training_step(monkeypatch):
    _run_deepspeed_engine_training_step(monkeypatch, 2)


def test_deepspeed_engine_zero3_training_step(monkeypatch):
    _run_deepspeed_engine_training_step(monkeypatch, 3)
