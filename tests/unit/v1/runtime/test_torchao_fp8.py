# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

from types import SimpleNamespace

import pytest
import torch
from torch import nn

import deepspeed
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.config import DeepSpeedConfigError
from deepspeed.runtime.quantization.config import get_quantization_config
from deepspeed.runtime.quantization.quantizer import create_training_quantizer
from deepspeed.runtime.utils import flatten_dense_tensors, set_tensor_data
from unit.common import DistributedTest


def _fp8_options(**options):
    return {"quantization": {"torchao": {"fp8": {"enabled": True, "module_name_patterns": ["proj"], **options}}}}


def test_fp8_config_preserves_module_recipes_and_does_not_enable_hifloat8():
    # Catches accepting FP8 while discarding its per-module numerical choices.
    recipes = {"proj": {"float8_linear_recipe": "tensorwise"}, "_default": None}
    config = get_quantization_config(_fp8_options(module_configs=recipes))
    assert config.torchao.enabled and not config.torchao.hifloat8["enabled"]
    assert config.torchao.fp8["module_configs"] == recipes
    assert not config.subchannel.enabled


@pytest.mark.parametrize("options,enabled", [
    ({}, set()),
    (_fp8_options(), {"fp8"}),
    ({
        "quantization": {
            "torchao": {
                "hifloat8": {
                    "enabled": True,
                    "module_name_patterns": ["proj"]
                }
            }
        }
    }, {"hifloat8"}),
    ({
        "quantization": {
            "subchannel": {
                "enabled": True,
                "forward": {
                    "format": "int8"
                },
                "dx": {
                    "format": "none"
                }
            }
        }
    }, {"int8", "fp8"}),
])
def test_enabled_format_query_matches_active_backend_gemms(options, enabled):
    config = get_quantization_config(options)
    for name in ("hifloat8", "fp8", "int8", "none", "unknown"):
        assert config.is_format_enabled(name) == (name in enabled)


@pytest.mark.parametrize("other", ["hifloat8", "subchannel"])
def test_fp8_rejects_overlapping_conversion_backends(other):
    options = _fp8_options()
    enabled = {"enabled": True, "module_name_patterns": ["proj"]}
    if other == "hifloat8":
        options["quantization"]["torchao"][other] = enabled
    else:
        options["quantization"][other] = {"enabled": True}
    with pytest.raises(DeepSpeedConfigError, match="Enable only one"):
        get_quantization_config(options)


@pytest.mark.parametrize("options", [{
    "module_name_patterns": []
}, {
    "min_numel": -1
}, {
    "module_configs": {
        "re:(": {}
    }
}])
def test_fp8_rejects_invalid_module_selection(options):
    with pytest.raises(DeepSpeedConfigError):
        get_quantization_config(_fp8_options(**options))


def test_ao_weight_rebinding_preserves_recipes_and_tracks_flat_updates():
    # Pins the stale forward-weight bug without inspecting AO's private inner tensor.
    pytest.importorskip("torchao.prototype.moe_training.config")
    from torchao.prototype.moe_training.config import Float8TrainingOpConfig
    from torchao.quantization import FqnToConfig, quantize_

    model = nn.Sequential(*(nn.Linear(16, 16, bias=False, dtype=torch.bfloat16) for _ in range(3)))
    quantize_(model,
              FqnToConfig({
                  "0": Float8TrainingOpConfig(float8_linear_recipe="rowwise"),
                  "2": Float8TrainingOpConfig(float8_linear_recipe="tensorwise"),
              }),
              filter_fn=None)
    parameters = list(model.parameters())
    before = [torch.add(parameter, 0).detach().clone() for parameter in parameters]
    flat = flatten_dense_tensors(parameters).detach()
    offset = 0
    for parameter in parameters:
        view = flat.narrow(0, offset, parameter.numel()).view(parameter.shape)
        set_tensor_data(parameter, view)
        offset += parameter.numel()
    flat.add_(1)
    for parameter, initial in zip(parameters, before):
        torch.testing.assert_close(torch.add(parameter, 0), initial + 1, rtol=0, atol=0)
    # Releasing and restoring storage must preserve the wrapper and new shape too.
    for parameter, initial in zip(parameters, before):
        set_tensor_data(parameter, torch.empty(0, dtype=parameter.dtype))
        assert parameter.numel() == 0
        restored = initial.clone()
        set_tensor_data(parameter, restored)
        restored.add_(2)
        torch.testing.assert_close(torch.add(parameter, 0), initial + 2, rtol=0, atol=0)


@pytest.mark.parametrize("quantize_first", [False, True])
def test_ao_checkpoint_loader_restores_wrapped_and_plain_parameters(tmp_path, quantize_first):
    # Catches callable map_location rejecting serialized wrapper metadata.
    pytest.importorskip("torchao.prototype.moe_training.config")
    from torchao.prototype.moe_training.config import Float8TrainingOpConfig
    from torchao.quantization import FqnToConfig, quantize_
    from deepspeed.runtime.state_dict_factory import SDLoaderFactory

    model = nn.Sequential(*(nn.Linear(64, 64, bias=False, dtype=torch.bfloat16) for _ in range(50)))
    recipe = Float8TrainingOpConfig(float8_linear_recipe="tensorwise")
    recipes = {str(index): recipe for index in range(0 if quantize_first else 1, len(model))}
    quantize_(model, FqnToConfig(recipes), filter_fn=None)
    parameters = list(model.parameters())
    flat = flatten_dense_tensors(parameters).detach()
    offset = 0
    for parameter in parameters:
        view = flat.narrow(0, offset, parameter.numel()).view(parameter.shape)
        set_tensor_data(parameter, view)
        offset += parameter.numel()
    path = str(tmp_path / "mp_rank_00_model_states.pt")
    torch.save({"module": model.state_dict(), "mp_world_size": 1}, path)
    payload_bytes = flat.numel() * flat.element_size()
    # A plain view can serialize the shared flat buffer once; wrappers must save only their own spans.
    max_payload = payload_bytes if quantize_first else 2 * payload_bytes
    assert (tmp_path / "mp_rank_00_model_states.pt").stat().st_size < 1.25 * max_payload
    loader = SDLoaderFactory.get_sd_loader([path], checkpoint_engine=None)
    loaded_path, state, _ = loader.load(mp_world_size=1, mp_rank=0)
    assert loaded_path == path
    for name, expected in model.state_dict().items():
        actual = state["module"][name]
        assert actual.device.type == "cpu"
        assert type(actual) is type(expected)
        torch.testing.assert_close(torch.add(actual, 0), torch.add(expected, 0), rtol=0, atol=0)


class _Regressor(nn.Module):

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(512, 512, bias=False)
        self.head = nn.Linear(512, 16, bias=False)

    def forward(self, inputs):
        return self.head(torch.nn.functional.gelu(self.proj(inputs)))


def test_fp8_fails_before_mutation_without_an_accelerator_backend():
    if get_accelerator().device_name() == "cuda":
        pytest.skip("checks an accelerator without an FP8 provider")

    model = _Regressor()
    before = dict(model.named_parameters())
    quantizer = create_training_quantizer(get_quantization_config(_fp8_options()))
    with pytest.raises(RuntimeError, match="No fp8 training backend"):
        quantizer.convert(SimpleNamespace(device="cpu"), model)
    assert all(parameter is before[name] for name, parameter in model.named_parameters())


@pytest.fixture
def fp8_conversion(monkeypatch):
    # The public AO transform wraps CPU parameters too. No FP8 GEMM runs in these conversion checks.
    ao = pytest.importorskip("torchao.prototype.moe_training.config")
    monkeypatch.setattr(get_accelerator(), "get_training_quantization_config", lambda name: ao.Float8TrainingOpConfig)

    def convert(model, options, config):
        quantizer = create_training_quantizer(get_quantization_config(_fp8_options(**options)))
        quantizer.convert(SimpleNamespace(device="cuda", _config=config), model)

    return convert


def test_fp8_conversion_keeps_per_head_muon_flags(fp8_conversion):
    model = nn.ModuleDict({"q_proj": nn.Linear(64, 64), "lm_head": nn.Linear(64, 16, bias=False)}).bfloat16()
    model.config = SimpleNamespace(hidden_size=64, num_attention_heads=8, head_dim=8)
    config = SimpleNamespace(optimizer_name="muon", optimizer_params={"per_head_muon": True})
    deepspeed.set_optimizer_flags(config, model)
    original = model.q_proj.weight
    fp8_conversion(model, {"module_name_patterns": ["q_proj"]}, config)
    assert model.q_proj.weight is not original
    assert model.q_proj.weight.use_muon
    assert model.q_proj.weight.muon_num_heads == 8
    assert model.q_proj.weight.muon_head_dim == 8
    assert not model.q_proj.bias.use_muon
    assert not model.lm_head.weight.use_muon


@pytest.mark.parametrize("other", ["embedding", "linear"])
def test_fp8_rejects_selected_ties_before_converting_any_module(fp8_conversion, other):
    shared = nn.Embedding(32, 16) if other == "embedding" else nn.Linear(16, 32, bias=False)
    model = nn.ModuleDict({"proj": nn.Linear(16, 16), "shared": shared, "lm_head": nn.Linear(16, 32, bias=False)})
    model.bfloat16()
    model.lm_head.weight = shared.weight
    before = dict(model.named_parameters(remove_duplicate=False))
    config = SimpleNamespace(optimizer_name="AdamW")
    with pytest.raises(RuntimeError, match="shared"):
        fp8_conversion(model, {"module_name_patterns": ["*"]}, config)
    assert all(p is before[name] for name, p in model.named_parameters(remove_duplicate=False))

    # Excluding the tied projections must leave the tie intact while the independent layer converts.
    fp8_conversion(model, {"module_name_patterns": ["*"], "module_configs": {"proj": {}, "_default": None}}, config)
    assert model.proj.weight is not before["proj.weight"]
    assert model.lm_head.weight is shared.weight is before["shared.weight"]


def _initialize(quantized, zero_stage, mixed_recipes=False):
    torch.manual_seed(42)
    config = {
        "train_micro_batch_size_per_gpu": 64,
        "gradient_accumulation_steps": 1,
        "gradient_clipping": 1.0,
        "steps_per_print": 100,
        "bf16": {
            "enabled": True
        },
        "zero_optimization": {
            "stage": zero_stage,
            "round_robin_gradients": True
        },
        "optimizer": {
            "type": "AdamW",
            "params": {
                "lr": 1e-3,
                "torch_adam": True,
                "foreach": False
            }
        },
    }
    if quantized:
        config.update(_fp8_options(config={"float8_linear_recipe": "rowwise"}))
        if mixed_recipes:
            config["quantization"]["torchao"]["fp8"].update({
                "module_name_patterns": ["proj", "head"],
                "module_configs": {
                    "head": {
                        "float8_linear_recipe": "tensorwise"
                    }
                },
            })
    model = _Regressor()
    kwargs = {}
    if zero_stage == 0:
        config.pop("optimizer")
        kwargs["optimizer"] = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
    elif zero_stage == 1:
        kwargs["model_parameters"] = list(model.parameters())
    return deepspeed.initialize(model=model, config=config, **kwargs)[0]


def _train(engine, inputs, target, steps):
    losses, norms = [], []
    for _ in range(steps):
        value = inputs.detach().requires_grad_()
        loss = (engine(value).float() - target).square().mean()
        engine.backward(loss)
        engine.step()
        assert value.grad is not None and torch.isfinite(value.grad).all()
        losses.append(loss.item())
        norms.append((value.grad.float().norm().item(), float(engine.get_global_grad_norm())))
    return torch.tensor(losses), torch.tensor(norms)


@pytest.mark.skipif(get_accelerator().device_name() != "cuda", reason="CUDA FP8 integration test")
class TestTorchAOFP8Training(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize("zero_stage,mixed_recipes", [(0, False), (1, False), (2, False), (2, True)])
    def test_native_config_training_and_checkpoint(self, zero_stage, mixed_recipes, tmpdir):
        pytest.importorskip("torchao.prototype.moe_training.config")
        from torchao.prototype.moe_training.tensor import Float8TrainingWeightWrapperTensor
        from torchao.utils import is_sm_at_least_90

        if not is_sm_at_least_90() or torch.version.hip is not None:
            pytest.skip("requires NVIDIA compute capability 9.0 or newer")
        device = get_accelerator().current_device_name()
        generator = torch.Generator().manual_seed(20261205 + deepspeed.comm.get_rank())
        inputs = torch.randn(64, 512, generator=generator).to(device, torch.bfloat16)
        teacher = torch.randn(512, 16, generator=generator) / 512**0.5
        target = (inputs.float().cpu() @ teacher).to(device)
        baseline = _initialize(False, zero_stage)
        baseline_loss, baseline_norm = _train(baseline, inputs, target, 20)
        baseline.destroy()

        engine = _initialize(True, zero_stage, mixed_recipes)
        assert engine.quantized_format_enabled("fp8")
        assert not engine.quantized_format_enabled("hifloat8")
        assert isinstance(engine.module.proj.weight, Float8TrainingWeightWrapperTensor)
        if mixed_recipes:
            assert isinstance(engine.module.head.weight, Float8TrainingWeightWrapperTensor)
        else:
            assert type(engine.module.head.weight) is nn.Parameter
        initial = torch.add(engine.module.proj.weight, 0).detach().clone()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            first_loss, first_norm = _train(engine, inputs, target, 10)
        scaled_mm = sum(event.count for event in profile.key_averages() if event.key.startswith("aten::_scaled_mm"))
        assert scaled_mm >= 30
        engine.save_checkpoint(str(tmpdir), tag="fp8")
        second_loss, second_norm = _train(engine, inputs, target, 10)
        final_weight = torch.add(engine.module.proj.weight, 0).detach().clone()
        assert not torch.equal(initial, final_weight)
        # Compare independent values; AO wrappers can retain non-leaf inner views.
        expected_state = {
            name: torch.add(weight, 0).detach().clone()
            for name, weight in engine.module.state_dict().items()
        }
        engine.destroy()

        resumed = _initialize(True, zero_stage, mixed_recipes)
        path, _ = resumed.load_checkpoint(str(tmpdir), tag="fp8")
        assert path is not None
        resumed_loss, resumed_norm = _train(resumed, inputs, target, 10)
        torch.testing.assert_close(resumed_loss, second_loss, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(resumed_norm, second_norm, rtol=1e-4, atol=1e-6)
        for name, weight in resumed.module.state_dict().items():
            torch.testing.assert_close(torch.add(weight, 0), torch.add(expected_state[name], 0), rtol=0, atol=0)
        losses = torch.cat((first_loss, second_loss))
        norms = torch.cat((first_norm, second_norm))
        torch.testing.assert_close(losses, baseline_loss, rtol=0.05, atol=1e-6)
        torch.testing.assert_close(norms, baseline_norm, rtol=0.1, atol=1e-6)
        resumed.destroy()
