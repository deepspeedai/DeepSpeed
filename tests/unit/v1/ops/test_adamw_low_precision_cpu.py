# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

import copy

import pytest
import torch

import deepspeed
from deepspeed.accelerator import get_accelerator
from deepspeed.ops.adam import ZipSRA2OAdamW
from deepspeed.utils import safe_get_full_grad
from unit.common import DistributedTest


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("gradient_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("backend", ["cpu_native", "reference"])
@pytest.mark.parametrize("cautious,stochastic", [(False, False), (True, True)])
@pytest.mark.parametrize("flavor", ["zipsr_a2o", "zero_exclusive_v4"])
def test_cpu_scaled_gradient_matches_separate_update(dtype, gradient_dtype, backend, cautious, stochastic, flavor):
    from deepspeed.ops.adam import CPUZipSRA2OAdamW, CPUZeroExclusiveAdamW

    generator = torch.Generator().manual_seed(851)
    originals = [
        torch.nn.Parameter(torch.randn(shape, generator=generator)) for shape in ((64, 128), (65, 129), (257, ))
    ]
    offsets = [0, originals[0].numel(), originals[0].numel() + originals[1].numel()]
    values = torch.cat([param.detach().flatten() for param in originals])[333:].to(dtype)
    values = torch.cat((values, torch.full((19, ), 7, dtype=dtype)))
    actual = torch.nn.Parameter(values.clone())
    expected = torch.nn.Parameter(values.clone())
    options = dict(seed=51, backend=backend, use_cautious=cautious, m_stochastic=stochastic)
    optimizer_type = CPUZeroExclusiveAdamW if flavor == "zero_exclusive_v4" else CPUZipSRA2OAdamW
    fused = optimizer_type(originals, **options)
    split = optimizer_type(originals, **options)
    for optimizer, param in ((fused, actual), (split, expected)):
        optimizer.bind_partition(param, originals, offsets, 333, rank=1, world_size=2)
        optimizer.param_groups[0]["params"] = [param]
    for step, scale in enumerate((0.0031729317, 0.0, 0.9375, 1.0, 1 / 65536, 0.125)):
        backing = torch.randn(values.numel() + 6, generator=generator, dtype=gradient_dtype)
        neighbors = backing.clone()
        gradient = backing[3:-3]
        scaled = gradient.clone().mul_(scale)
        fused.set_gradient(actual, gradient, scale=scale)
        split.set_gradient(expected, scaled)
        fused.step()
        split.step()
        torch.testing.assert_close(gradient, scaled, rtol=0, atol=0)
        torch.testing.assert_close(backing[:3], neighbors[:3], rtol=0, atol=0)
        torch.testing.assert_close(backing[-3:], neighbors[-3:], rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(fused.state_dict()["state"], split.state_dict()["state"], rtol=0, atol=0)
        assert torch.equal(actual[-19:], values[-19:])
        if step == 2:
            # Loading must discard a pending scale along with its gradient.
            checkpoint = copy.deepcopy(fused.state_dict())
            fused.set_gradient(actual, torch.ones_like(gradient), scale=0.25)
            fused.load_state_dict(checkpoint)
            actual.grad = torch.ones_like(actual)
            expected.grad = torch.ones_like(expected)
            fused.step()
            split.step()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(fused.state_dict()["state"], split.state_dict()["state"], rtol=0, atol=0)
            actual.grad = expected.grad = None
        elif step == 3:
            fused.set_gradient(actual, torch.ones_like(gradient), scale=0.25)
            fused.zero_grad()
            fused.step()
            split.step()
            torch.testing.assert_close(fused.state_dict()["state"], split.state_dict()["state"], rtol=0, atol=0)


@pytest.mark.parametrize("loss_scale,clip,norm", [(1, 0, 7), (65536, 0, 7), (8, 1.25, 32), (8, 1.25, 1)])
def test_cpu_deferred_clipping_matches_native_scaling(loss_scale, clip, norm):
    from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer

    optimizer = object.__new__(DeepSpeedZeroOptimizer)
    optimizer.clip_grad = clip
    optimizer.custom_loss_scaler = False
    optimizer.loss_scaler = type("LossScaler", (), {"cur_scale": loss_scale})()
    optimizer.device = "cpu"
    gradient = torch.linspace(-8, 8, 129)
    expected = gradient.clone()
    total_norm = torch.tensor(float(norm))
    optimizer.unscale_and_clip_grads([expected], total_norm)
    scale = optimizer.unscale_and_clip_grads([gradient], total_norm, apply_scale=False)
    torch.testing.assert_close(gradient, torch.linspace(-8, 8, 129), rtol=0, atol=0)
    gradient.mul_(scale)
    torch.testing.assert_close(gradient, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("stochastic", [False, True])
@pytest.mark.parametrize("cautious", [False, True])
@pytest.mark.parametrize("flavor", ["zipsr_a2o", "zero_exclusive_v4"])
def test_cpu_gradient_scales_follow_parameters_in_mixed_buckets(dtype, stochastic, cautious, flavor):
    from deepspeed.ops.adam import CPUZipSRA2OAdamW, CPUZeroExclusiveAdamW

    generator = torch.Generator().manual_seed(937)
    actual = [
        torch.nn.Parameter(torch.randn(shape, generator=generator).to(dtype))
        for shape in ((256, 128), (65, 129), (257, ))
    ]
    expected = [torch.nn.Parameter(param.detach().clone()) for param in actual]
    options = dict(seed=81, m_stochastic=stochastic, use_cautious=cautious)
    optimizer_type = CPUZeroExclusiveAdamW if flavor == "zero_exclusive_v4" else CPUZipSRA2OAdamW
    fused = optimizer_type(actual, **options)
    split = optimizer_type(expected, **options)
    for step in range(3):
        for index, (param, oracle, scale) in enumerate(zip(actual, expected, (0.125, 0.9375, 1 / 65536))):
            if step == 1 and index == 1:
                continue
            gradient = torch.randn(param.shape, generator=generator)
            if step == 2:
                # A replacement handoff must discard the old multiplier even
                # when it changes to BF16's eager-scaling fallback.
                fused.set_gradient(param, gradient, scale=0.25)
                gradient = gradient.to(torch.bfloat16)
            scaled = gradient.clone().mul_(scale)
            fused.set_gradient(param, gradient, scale=scale)
            split.set_gradient(oracle, scaled)
        fused.step()
        split.step()
        for param, oracle in zip(actual, expected):
            torch.testing.assert_close(param, oracle, rtol=0, atol=0)
        torch.testing.assert_close(fused.state_dict()["state"], split.state_dict()["state"], rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("cautious,stochastic", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("flavor", ["zipsr_a2o", "zero_exclusive_v4"])
@pytest.mark.parametrize("seed", [42, 43])
def test_cpu_native_matches_recipe_and_resumes(dtype, cautious, stochastic, flavor, seed):
    from deepspeed.ops.adam import CPUAdamWLowPrecision, CPUZipSRA2OAdamW, CPUZeroExclusiveAdamW, ZeroExclusiveAdamW

    torch.manual_seed(seed)
    params = [
        torch.nn.Parameter(torch.randn(shape, dtype=dtype)) for shape in ((257, 129), (513, 257), (257, ), (64, 128))
    ]
    expected = [torch.nn.Parameter(p.detach().clone()) for p in params]
    options = dict(seed=123, use_cautious=cautious, m_stochastic=stochastic, eps=0.02, betas=(0.8, 0.95))

    def groups(values):
        return [{"params": values[:3]}, {"params": values[3:], "fp32_state": True, "lr": 0.003}]

    cpu_type = CPUZeroExclusiveAdamW if flavor == "zero_exclusive_v4" else CPUZipSRA2OAdamW
    reference_type = ZeroExclusiveAdamW if flavor == "zero_exclusive_v4" else ZipSRA2OAdamW
    actual = cpu_type(groups(params), **options)
    reference = reference_type(groups(expected), backend="reference", **options)
    assert isinstance(actual, CPUAdamWLowPrecision)
    previous_rng = torch.random.get_rng_state()
    for step in range(5):
        for index, (param, oracle) in enumerate(zip(params, expected)):
            if step:
                # FP32 arithmetic can change a stochastic code at a threshold.
                # Compare updates from common moments, not diverging trajectories.
                with torch.no_grad():
                    oracle.copy_(param)
                reference.state[oracle] = copy.deepcopy(actual.state[param])
            if step == 2 and index == 1:
                continue
            gradient = torch.randn(param.shape)
            actual.set_gradient(param, gradient)
            reference.set_gradient(oracle, gradient.clone())
        actual.step()
        reference.step()
        for param, oracle in zip(params, expected):
            torch.testing.assert_close(param, oracle, rtol=0.008 if dtype == torch.bfloat16 else 2e-5, atol=1e-6)
            for result, wanted in zip(actual.state[param]["segments"], reference.state[oracle]["segments"]):
                for name in ("m_scale", "v_scale", "exp_avg", "exp_avg_sq"):
                    if name in result:
                        torch.testing.assert_close(result[name], wanted[name], rtol=2e-5, atol=1e-7)
        if step == 2:
            saved = copy.deepcopy(actual.state_dict())
            clone = [torch.nn.Parameter(p.detach().clone()) for p in params]
            resumed = cpu_type(groups(clone), **options)
            resumed.load_state_dict(saved)
            # Loading into a used optimizer must replace any cached moment addresses.
            actual.load_state_dict(saved)
        elif step > 2:
            # Restore the RNG state to feed precisely the same next gradients.
            rng = torch.random.get_rng_state()
            torch.random.set_rng_state(previous_rng)
            for index, param in enumerate(clone):
                gradient = torch.randn(param.shape)
                resumed.set_gradient(param, gradient)
            resumed.step()
            torch.random.set_rng_state(rng)
            for param, other in zip(params, clone):
                assert torch.equal(param, other)
            torch.testing.assert_close(actual.state_dict()["state"], resumed.state_dict()["state"], rtol=0, atol=0)
        previous_rng = torch.random.get_rng_state()
    for state in actual.state.values():
        for segment in state["segments"]:
            if "m_q" in segment:
                assert segment["m_q"].dtype == segment["v_q"].dtype == torch.uint8
                assert segment["m_scale"].dtype == segment["v_scale"].dtype == torch.float32
                assert segment["m_q"].device.type == "cpu"


def test_cpu_fallback_matches_ordinary_adamw():
    from deepspeed.ops.adam import CPUZipSRA2OAdamW

    torch.manual_seed(91)
    param = torch.nn.Parameter(torch.randn(257))
    oracle = torch.nn.Parameter(param.detach().clone())
    options = dict(lr=0.002, betas=(0.8, 0.95), eps=0.01, weight_decay=0.1)
    actual = CPUZipSRA2OAdamW([param], **options)
    reference = torch.optim.AdamW([oracle], **options, foreach=False)
    for _ in range(7):
        param.grad = torch.randn_like(param)
        oracle.grad = param.grad.clone()
        actual.step()
        reference.step()
        torch.testing.assert_close(param, oracle, rtol=1e-6, atol=2e-7)


def test_cpu_stochastic_write_uses_reference_logical_stream():
    from deepspeed.ops.adam import CPUZipSRA2OAdamW

    actual = torch.nn.Parameter(torch.ones(129, 129, dtype=torch.bfloat16))
    with torch.no_grad():
        actual[0, :3] = torch.tensor([torch.inf, -torch.inf, torch.nan], dtype=actual.dtype)
    expected = torch.nn.Parameter(actual.detach().clone())
    options = dict(seed=19, lr=1 / 512, weight_decay=1)
    native = CPUZipSRA2OAdamW([{"params": [actual], "fp32_state": True}], **options)
    reference = ZipSRA2OAdamW([{"params": [expected], "fp32_state": True}], backend="reference", **options)
    # Decay places 1.0 exactly between adjacent BF16 values. Equality therefore
    # checks random word ordering, not just closeness within one BF16 ULP.
    for _ in range(5):
        for optimizer, param in ((native, actual), (reference, expected)):
            optimizer.set_gradient(param, torch.zeros_like(param, dtype=torch.float32))
            optimizer.step()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("stochastic", [False, True])
def test_cpu_quantization_boundaries_match_reference(stochastic):
    from deepspeed.ops.adam import CPUZipSRA2OAdamW
    from deepspeed.ops.adam.zipsr import DYN4, NF4

    levels = torch.tensor(NF4)
    boundaries = torch.cat(
        (levels, (levels[:-1] + levels[1:]) / 2, torch.tensor(DYN4).sqrt(), torch.arange(-16, 17).float() / 16))
    gradients = torch.cat((torch.nextafter(boundaries, torch.full_like(boundaries, -torch.inf)), boundaries,
                           torch.nextafter(boundaries, torch.full_like(boundaries, torch.inf)))).clamp(-1, 1)
    gradients = gradients[:, None].expand(-1, 128).clone()
    # A unit value fixes each block's normalization scale. Adjacent FP32 values
    # on either side of a boundary must retain the recipe's tie convention.
    gradients[:, -1] = 1
    actual = torch.nn.Parameter(torch.ones_like(gradients))
    expected = torch.nn.Parameter(actual.detach().clone())
    options = dict(seed=19, betas=(0, 0), m_stochastic=stochastic, eps=0.1)
    native = CPUZipSRA2OAdamW([actual], **options)
    reference = ZipSRA2OAdamW([expected], backend="reference", **options)
    for optimizer, param in ((native, actual), (reference, expected)):
        optimizer.set_gradient(param, gradients.clone())
        optimizer.step()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    actual_state = native.state_dict()["state"][0]["segments"][0]
    expected_state = reference.state_dict()["state"][0]["segments"][0]
    assert torch.equal(actual_state["m_q"], expected_state["m_q"])
    assert torch.equal(actual_state["v_q"], expected_state["v_q"])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cpu_finite_gradients_with_overflowed_variance_match_reference(dtype):
    from deepspeed.ops.adam import CPUZipSRA2OAdamW

    actual = torch.nn.Parameter(torch.ones(64, 64, dtype=dtype))
    expected = torch.nn.Parameter(actual.detach().clone())
    options = dict(seed=19, betas=(0.9, 0.0), weight_decay=0)
    native = CPUZipSRA2OAdamW([actual], **options)
    reference = ZipSRA2OAdamW([expected], backend="reference", **options)
    # A finite gradient can overflow its square. Stored scales must remain
    # finite so the next update does not multiply an infinite old moment by zero.
    for magnitude in (1e30, 1.0):
        gradient = torch.full(actual.shape, magnitude, dtype=torch.float32)
        for optimizer, param in ((native, actual), (reference, expected)):
            optimizer.set_gradient(param, gradient.clone())
            optimizer.step()
        actual_state = native.state_dict()["state"][0]["segments"][0]
        expected_state = reference.state_dict()["state"][0]["segments"][0]
        for name in ("m_scale", "v_scale", "m_q", "v_q"):
            torch.testing.assert_close(actual_state[name], expected_state[name], rtol=1e-6, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0.008 if dtype == torch.bfloat16 else 2e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cpu_partition_offsets_preserve_recipe_and_padding(dtype):
    from deepspeed.ops.adam import CPUZipSRA2OAdamW

    torch.manual_seed(5)
    originals = [torch.nn.Parameter(torch.randn(65, 129)), torch.nn.Parameter(torch.randn(257))]
    flat = torch.cat([p.detach().flatten() for p in originals]).to(dtype)
    owned = torch.nn.Parameter(torch.cat((flat[333:], torch.full((19, ), 7, dtype=dtype))))
    oracle = torch.nn.Parameter(owned.detach().clone())
    actual = CPUZipSRA2OAdamW(originals, seed=51, m_stochastic=True, eps=1e-8)
    reference = ZipSRA2OAdamW(originals, seed=51, m_stochastic=True, eps=1e-8, backend="reference")
    for optimizer, param in ((actual, owned), (reference, oracle)):
        optimizer.bind_partition(param, originals, [0, originals[0].numel()], 333, rank=1, world_size=2)
        optimizer.param_groups[0]["params"] = [param]
    for _ in range(5):
        gradient = torch.randn_like(owned, dtype=torch.float32)
        actual.set_gradient(owned, gradient)
        reference.set_gradient(oracle, gradient.clone())
        actual.step()
        reference.step()
        torch.testing.assert_close(owned, oracle, rtol=0.008 if dtype == torch.bfloat16 else 2e-5, atol=1e-6)
        assert torch.equal(owned[-19:], torch.full((19, ), 7, dtype=dtype))


@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize("masters", [False, True])
def test_cpu_offload_configuration(stage, masters):
    from deepspeed.runtime.config import DeepSpeedConfig

    config = {
        "train_micro_batch_size_per_gpu": 1,
        "bf16": {
            "enabled": True
        },
        "data_types": {
            "grad_accum_dtype": "fp32"
        },
        "optimizer": {
            "type": "AdamWLowPrecision",
            "master_weights": masters,
            "params": {
                "flavor": "zipsr_a2o"
            },
        },
        "zero_optimization": {
            "stage": stage,
            "offload_optimizer": {
                "device": "cpu"
            }
        },
    }
    resolved = DeepSpeedConfig(config)
    assert resolved.optimizer_master_weights is masters


class Weighted(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(16))

    def forward(self, coefficients):
        return (self.weight * coefficients).sum()


class TestCPUOffloadAccumulationAndClipping(DistributedTest):
    world_size = [1, 2]

    @pytest.mark.parametrize("stage", [1, 2])
    @pytest.mark.parametrize("bf16,masters", [(True, False), (True, True), (False, True)])
    @pytest.mark.parametrize("pin_memory", [False, True])
    def test_known_gradient_update(self, stage, bf16, masters, pin_memory):
        from test_adamw_low_precision import _engine_config

        config = _engine_config(stage, masters, bf16=bf16)
        config["gradient_accumulation_steps"] = 16
        config["gradient_clipping"] = 1.25
        config["communication_data_type"] = "fp32"
        config.pop("scheduler")
        config["optimizer"]["params"].update(lr=0.1, eps=0.1, weight_decay=0.0)
        config["zero_optimization"]["offload_optimizer"] = {"device": "cpu", "pin_memory": pin_memory}
        model = Weighted()
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        try:
            rank = deepspeed.comm.get_rank()
            world = deepspeed.comm.get_world_size()
            exact = torch.zeros(16)
            for microstep in range(16):
                coefficients = 1 + (torch.arange(16).float() + microstep) / 128
                exact += coefficients * ((world + 1) / 2) / 16
                local = coefficients.to(device=engine.device, dtype=engine.module.weight.dtype) * (rank + 1)
                engine.backward(engine(local))
                if microstep < 15:
                    engine.step()
            actual = safe_get_full_grad(engine.module.weight).float().cpu()
            torch.testing.assert_close(actual, exact, rtol=0, atol=0)
            # The optimizer's FP32 host gradient already owns the running sum.
            assert all(buffer is None for buffer in engine.optimizer.accumulated_grads_in_cpu)
            clipped = exact / max(1, (exact.norm().item() + 1e-6) / config["gradient_clipping"])
            oracle = torch.nn.Parameter(torch.zeros(16))
            reference = torch.optim.AdamW([oracle], lr=0.1, eps=0.1, weight_decay=0.0)
            oracle.grad = clipped
            reference.step()
            engine.step()
            # BF16 writes may stochastically select either adjacent BF16 value.
            torch.testing.assert_close(engine.module.weight.float().cpu(), oracle, rtol=0.008, atol=1e-6)
        finally:
            engine.destroy()


class GroupedWeights(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.compressed = torch.nn.Parameter(torch.zeros(65, 129))
        self.precise = torch.nn.Parameter(torch.zeros(64, 128))
        self.bias = torch.nn.Parameter(torch.zeros(33))

    def forward(self, microstep, invalid=False):
        loss = 0
        for index, parameter in enumerate(self.parameters()):
            coefficients = torch.arange(parameter.numel(), device=parameter.device).reshape(parameter.shape)
            coefficients = 1 + ((coefficients + microstep + index) % 16).to(parameter.dtype) / 16
            coefficients = coefficients * (deepspeed.comm.get_rank() + 1)
            if invalid:
                coefficients = coefficients * float("inf")
            loss = loss + (parameter * coefficients).sum()
        return loss


class TestCPUOffloadGroupRecovery(DistributedTest):
    world_size = [1, 2]

    @pytest.mark.parametrize("stage", [1, 2])
    @pytest.mark.parametrize("bf16,masters", [(False, True), (True, True), (True, False)])
    def test_compressed_group_scaling_and_overflow_recovery(self, tmpdir, stage, bf16, masters):
        config = {
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": 2,
            "gradient_clipping": 1.25,
            "bf16": {
                "enabled": bf16
            },
            "data_types": {
                "grad_accum_dtype": "fp32"
            },
            "communication_data_type": "fp32",
            "zero_optimization": {
                "stage": stage,
                "reduce_bucket_size": 10000,
                "offload_optimizer": {
                    "device": "cpu",
                    "pin_memory": get_accelerator().device_name() == "cuda"
                }
            },
            "optimizer": {
                "type": "AdamWLowPrecision",
                "master_weights": masters,
                "params": {
                    "flavor": "zipsr_a2o",
                    "lr": 0.03,
                    "eps": 0.1,
                    "weight_decay": 0.01,
                    "seed": 29
                }
            },
        }

        def initialize():
            model = GroupedWeights()
            groups = [
                {
                    "params": [model.compressed, model.bias]
                },
                {
                    "params": [model.precise],
                    "lr": 0.01,
                    "weight_decay": 0,
                    "fp32_state": True
                },
            ]
            engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=groups, config=copy.deepcopy(config))
            return engine

        engines = []
        try:
            engines.append(initialize())
            engines.append(initialize())
            fused, split = engines
            original_handoff = split.basic_optimizer.set_gradient

            def eager_handoff(parameter, gradient, *, scale=1.0):
                gradient.mul_(scale)
                original_handoff(parameter, gradient)

            split.basic_optimizer.set_gradient = eager_handoff
            oracle_parameter = torch.nn.Parameter(torch.zeros_like(fused.module.precise, device="cpu").float())
            oracle = torch.optim.AdamW([oracle_parameter], lr=0.01, eps=0.1, weight_decay=0)
            saved_state = None
            for update in range(4):
                invalid = update == 1
                if not invalid:
                    # Derive the averaged gradient from the linear objective,
                    # independently of ZeRO's buffers and clipping helper.
                    gradients = []
                    for index, parameter in enumerate(fused.module.parameters()):
                        positions = torch.arange(parameter.numel()).reshape(parameter.shape)
                        gradient = sum(1 + ((positions + microstep + update + index) % 16).float() / 16
                                       for microstep in range(2)) / 2
                        gradient *= (deepspeed.comm.get_world_size() + 1) / 2
                        gradients.append(gradient)
                    norm = torch.cat([gradient.flatten().double() for gradient in gradients]).norm().item()
                    if not masters:
                        with torch.no_grad():
                            oracle_parameter.copy_(fused.module.precise.float().cpu())
                    oracle_parameter.grad = gradients[1] / max(1, (norm + 1e-6) / config["gradient_clipping"])
                    oracle.step()
                for microstep in range(config["gradient_accumulation_steps"]):
                    for engine in engines:
                        engine.backward(engine(microstep + update, invalid and deepspeed.comm.get_rank() == 0))
                        engine.step()
                for actual in fused.module.parameters():
                    assert torch.isfinite(actual).all()
                for engine in engines[1:]:
                    for actual, expected in zip(engine.module.parameters(), fused.module.parameters()):
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(fused.module.precise.float().cpu(),
                                           oracle_parameter,
                                           rtol=0.008 if bf16 else 1e-5,
                                           atol=1e-7)
                actual_state = fused.basic_optimizer.state_dict()["state"]
                for engine in engines[1:]:
                    torch.testing.assert_close(actual_state,
                                               engine.basic_optimizer.state_dict()["state"],
                                               rtol=0,
                                               atol=0)
                if invalid:
                    torch.testing.assert_close(actual_state, saved_state, rtol=0, atol=0)
                    path = str(
                        tmpdir.join(f"group-recovery-{stage}-{bf16}-{masters}-{deepspeed.comm.get_world_size()}"))
                    fused.save_checkpoint(path, tag="after-overflow", client_state={"next_update": update + 1})
                    resumed = initialize()
                    engines.append(resumed)
                    resumed.basic_optimizer.seed = 999
                    loaded, client_state = resumed.load_checkpoint(path, tag="after-overflow", load_module_strict=True)
                    assert loaded is not None
                    assert client_state["next_update"] == update + 1
                    assert resumed.basic_optimizer.seed == 29
                    torch.testing.assert_close(actual_state,
                                               resumed.basic_optimizer.state_dict()["state"],
                                               rtol=0,
                                               atol=0)
                    for actual, expected in zip(resumed.module.parameters(), fused.module.parameters()):
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                else:
                    saved_state = copy.deepcopy(actual_state)
            assert any(torch.count_nonzero(parameter) for parameter in fused.module.parameters())
            segments = [segment for state in actual_state.values() for segment in state["segments"]]
            assert any("m_q" in segment for segment in segments)
            assert any("exp_avg" in segment for segment in segments)
        finally:
            for engine in reversed(engines):
                engine.destroy()
