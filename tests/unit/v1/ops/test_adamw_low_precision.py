# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

import copy
import io
from contextlib import ExitStack

import pytest
import torch

import deepspeed
from deepspeed.ops.adam import AdamWLowPrecision, ZipSRA2OAdamW
from deepspeed.ops.adam.zipsr import dyn4_quantize, stochastic_bf16, uniform_random
from deepspeed.accelerator import get_accelerator
from unit.common import DistributedTest


def test_recipe_requires_concrete_flavor():
    with pytest.raises(TypeError):
        AdamWLowPrecision([torch.nn.Parameter(torch.ones(8))])


@pytest.mark.parametrize("count", [1, 2])
def test_explicit_triton_rejects_cpu_parameters_without_changing_state(count):
    params = [torch.nn.Parameter(torch.ones(64, 128)) for _ in range(count)]
    optimizer = ZipSRA2OAdamW(params, backend="triton")
    for param in params:
        param.grad = torch.ones_like(param)
    with pytest.raises(ValueError, match="requires CUDA"):
        optimizer.step()
    assert not optimizer.state
    assert all(torch.equal(param, torch.ones_like(param)) for param in params)


@pytest.mark.parametrize("offset", [0, 1, 3, 127, 2**34 + 3])
def test_rounding_streams_follow_logical_offsets_across_splits(offset):
    options = dict(seed=123, identity=7, rank=2, step=2**33 + 5, device="cpu", stream=1)
    whole = uniform_random(offset=offset, count=137, **options)
    split = torch.cat([
        uniform_random(offset=offset + start, count=finish - start, **options)
        for start, finish in ((0, 1), (1, 34), (34, 137))
    ])
    torch.testing.assert_close(whole, split, rtol=0, atol=0)
    assert torch.all((whole >= 0) & (whole < 1))
    for field, value in (("identity", 8), ("rank", 3), ("step", options["step"] + 1), ("stream", 2)):
        other = uniform_random(offset=offset, count=137, **{**options, field: value})
        assert not torch.equal(whole, other)


def test_fp32_fallback_matches_adamw_with_groups_and_missing_gradients():
    torch.manual_seed(123)
    params = [torch.nn.Parameter(torch.randn(17)), torch.nn.Parameter(torch.randn(23))]
    reference = [torch.nn.Parameter(p.detach().clone()) for p in params]
    groups = [{"params": [params[0]], "lr": 0.003}, {"params": [params[1]], "weight_decay": 0.0}]
    ref_groups = [{"params": [reference[0]], "lr": 0.003}, {"params": [reference[1]], "weight_decay": 0.0}]
    optimizer = ZipSRA2OAdamW(groups, lr=0.01, betas=(0.8, 0.95), weight_decay=0.1, backend="reference")
    baseline = torch.optim.AdamW(ref_groups, lr=0.01, betas=(0.8, 0.95), weight_decay=0.1, foreach=False)
    for step in range(8):
        optimizer.zero_grad()
        baseline.zero_grad()
        for i, (param, ref) in enumerate(zip(params, reference)):
            if step != i:
                param.grad = torch.randn_like(param)
                ref.grad = param.grad.clone()
        optimizer.step()
        baseline.step()
        for param, ref in zip(params, reference):
            torch.testing.assert_close(param, ref, rtol=1e-6, atol=1e-7)


def test_quantized_first_update_uses_unquantized_moments():
    param = torch.nn.Parameter(torch.ones(64, 128))
    optimizer = ZipSRA2OAdamW([param], lr=0.01, weight_decay=0, backend="reference")
    param.grad = torch.linspace(-1, 1, param.numel()).view_as(param)
    expected = param.detach() - 0.01 * param.grad / (param.grad.abs() + 1e-8)
    optimizer.step()
    torch.testing.assert_close(param, expected, rtol=1e-6, atol=1e-7)
    segment = optimizer.state[param]["segments"][0]
    assert segment["m_q"].dtype == torch.uint8
    assert segment["m_q"].numel() == param.numel() // 2
    assert segment["v_q"].numel() == param.numel() // 2
    assert segment["m_scale"].dtype == torch.float32
    assert segment["m_scale"].numel() == param.numel() // 128
    assert segment["v_scale"].dtype == torch.float32


@pytest.mark.parametrize("backend", ["reference", "cpu_native", "triton"])
@pytest.mark.parametrize("count", [1, 3])
def test_zero_exclusive_variance_updates_and_resume(backend, count):
    from deepspeed.ops.adam import CPUZeroExclusiveAdamW, ZeroExclusiveAdamW
    from deepspeed.ops.adam.zipsr import DYN4, NF4

    device = "cuda" if backend == "triton" else "cpu"
    accelerator = get_accelerator()
    if device == "cuda" and (accelerator.device_name() != "cuda" or not accelerator.is_available()):
        pytest.skip("CUDA is required")
    optimizer_type = CPUZeroExclusiveAdamW if backend == "cpu_native" else ZeroExclusiveAdamW
    generator = torch.Generator().manual_seed(193)
    params = [torch.nn.Parameter(torch.randn(64, 128, generator=generator).to(device)) for _ in range(count)]
    options = dict(lr=0.003, betas=(0.8, 0.95), eps=0.02, weight_decay=0.1, seed=37, backend=backend)
    optimizer = optimizer_type(params, **options)
    weights = [p.detach().clone() for p in params]
    moments = [(torch.zeros_like(p), torch.zeros_like(p)) for p in params]
    tables = [torch.tensor(values, device=device) for values in (NF4, DYN4)]
    resumed, clones = None, []
    for step in range(1, 6):
        for index, param in enumerate(params):
            gradient = torch.randn(param.shape, generator=generator).to(device)
            gradient[0].zero_()
            gradient[1].mul_(1e-8)
            param.grad = gradient
            m, v = moments[index]
            m = 0.8 * m + 0.2 * gradient
            v = 0.95 * v + 0.05 * gradient.square()
            weights[index] = weights[index] * (1 - 0.003 * 0.1) - 0.003 * (m / (1 - 0.8**step)) / (
                (v / (1 - 0.95**step)).sqrt() + 0.02)
            decoded = []
            for value, table, positive in ((m, tables[0], False), (v, tables[1], True)):
                blocks = value.view(-1, 128)
                scale = blocks.abs().amax(-1, keepdim=True)
                if not positive:
                    scale = scale.clamp_min(1e-12)
                normalized = blocks / torch.where(scale > 0, scale, 1)
                # Exhaustive nearest search, with upper-code ties, is independent
                # of the runtime's binary-search quantizer.
                allowed = table[1:] if positive else table
                distances = (normalized[..., None] - allowed.flip(0)).abs()
                codes = allowed.numel() - 1 - distances.argmin(-1)
                decoded.append((allowed[codes] * scale).view_as(value))
            moments[index] = tuple(decoded)
            if resumed is not None:
                clones[index].grad = gradient.clone()
        optimizer.step()
        for param, expected in zip(params, weights):
            torch.testing.assert_close(param, expected, rtol=2e-5, atol=2e-6)
            segment = optimizer.state[param]["segments"][0]
            assert segment["v_scale"][0].item() == 0
            assert 0 < segment["v_scale"][1].item() < 1e-12
            assert torch.all((segment["v_q"] & 15) >= 1)
            assert torch.all((segment["v_q"] >> 4) >= 1)
        if resumed is not None:
            resumed.step()
            for param, clone in zip(params, clones):
                torch.testing.assert_close(param, clone, rtol=0, atol=0)
            saved, restored = optimizer.state_dict(), resumed.state_dict()
            torch.testing.assert_close(saved["state"], restored["state"], rtol=0, atol=0)
            assert saved["low_precision"] == restored["low_precision"]
            assert saved["param_groups"] == restored["param_groups"]
        if step == 2:
            clones = [torch.nn.Parameter(p.detach().clone()) for p in params]
            resumed = optimizer_type(clones, **options)
            resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    incompatible = ZipSRA2OAdamW(params, backend="reference")
    with pytest.raises(ValueError, match="flavor"):
        incompatible.load_state_dict(optimizer.state_dict())


def test_dyn4_rounding_preserves_preconditioner_not_variance():
    # A large block scale and a nonzero epsilon distinguish reciprocal-denominator
    # rounding from ordinary unbiased variance rounding.
    count = 100000
    value, scale, bias_correction, eps = 0.10, 1.0, 0.25, 0.02
    v = torch.full((count, ), value)
    uniform = (torch.arange(count, dtype=torch.float32) + 0.5) / count
    codes = dyn4_quantize(v, torch.tensor(scale), bias_correction, eps, uniform)
    levels = torch.tensor([
        0.0, 0.00325, 0.00775, 0.02125, 0.04375, 0.06625, 0.08875, 0.15625, 0.26875, 0.38125, 0.49375, 0.60625,
        0.71875, 0.83125, 0.94375, 1.0
    ])
    reconstructed = levels[codes.long()] * scale
    actual = (1 / ((reconstructed / bias_correction).sqrt() + eps)).mean()
    expected = 1 / ((value / bias_correction)**0.5 + eps)
    assert actual.item() == pytest.approx(expected, rel=3e-5)
    assert abs(reconstructed.mean().item() - value) > 1e-3


@pytest.mark.parametrize("sign", [-1, 1])
def test_bf16_stochastic_writeback_expectation_and_endpoints(sign):
    uniform = (torch.arange(65536, dtype=torch.int64) + 0.5) / 65536
    exact = torch.full((65536, ), float(sign))
    assert torch.equal(stochastic_bf16(exact, uniform).float(), exact)
    halfway = torch.full_like(exact, sign * (1 + 1 / 256))
    rounded = stochastic_bf16(halfway, uniform).float()
    assert set(rounded.unique().tolist()) == {float(sign), sign * (1 + 1 / 128)}
    assert rounded.mean().item() == halfway[0].item()


def test_checkpoint_state_dict_hooks_observe_complete_recipe_checkpoint():
    param = torch.nn.Parameter(torch.ones(64, 128))
    optimizer = ZipSRA2OAdamW([param], seed=19, backend="reference")
    observed = []

    def before_save(optimizer):
        optimizer.seed = 27
        observed.append("before")

    def after_save(optimizer, checkpoint):
        assert checkpoint["low_precision"]["seed"] == 27
        observed.append("after")
        return {**checkpoint, "application_metadata": "included"}

    optimizer.register_state_dict_pre_hook(before_save)
    optimizer.register_state_dict_post_hook(after_save)
    checkpoint = optimizer.state_dict()
    assert observed == ["before", "after"]
    assert checkpoint["application_metadata"] == "included"


def test_checkpoint_load_hooks_can_transform_and_observe_restored_state():
    param = torch.nn.Parameter(torch.ones(64, 128, dtype=torch.bfloat16))
    optimizer = ZipSRA2OAdamW([param], seed=19, backend="reference")
    param.grad = torch.ones_like(param)
    optimizer.step()
    checkpoint = copy.deepcopy(optimizer.state_dict())
    resumed_param = torch.nn.Parameter(param.detach().clone())
    resumed = ZipSRA2OAdamW([resumed_param], seed=999, backend="reference")
    observed = []

    def before_load(optimizer, saved):
        observed.append("before")
        saved = copy.deepcopy(saved)
        saved["low_precision"]["seed"] = 27
        saved["param_groups"][0]["lr"] = 0.005
        for state in saved["state"].values():
            state["segments"][0]["m_scale"].fill_(0.25)
        return saved

    def after_load(optimizer):
        observed.append("after")
        assert optimizer.seed == 27
        assert optimizer.param_groups[0]["lr"] == 0.005
        segment = optimizer.state[resumed_param]["segments"][0]
        assert segment["m_q"].dtype == torch.uint8
        assert segment["m_scale"].dtype == torch.float32
        assert torch.equal(segment["m_scale"], torch.full((64, ), 0.25))

    resumed.register_load_state_dict_pre_hook(before_load)
    resumed.register_load_state_dict_post_hook(after_load)
    resumed.load_state_dict(checkpoint)
    assert observed == ["before", "after"]
    assert checkpoint["low_precision"]["seed"] == 19


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_direct_checkpoint_resume_preserves_state_dtypes_and_rng(dtype):
    torch.manual_seed(12)
    param = torch.nn.Parameter(torch.randn(64, 128, dtype=dtype))
    optimizer = ZipSRA2OAdamW([param], seed=19, backend="reference")
    for _ in range(3):
        param.grad = torch.randn_like(param)
        optimizer.step()
    saved = copy.deepcopy(optimizer.state_dict())
    serialized = io.BytesIO()
    torch.save(saved, serialized)
    serialized.seek(0)
    saved = torch.load(serialized, weights_only=True)
    clone = torch.nn.Parameter(param.detach().clone())
    resumed = ZipSRA2OAdamW([clone], seed=999, backend="reference")
    resumed.load_state_dict(saved)
    for _ in range(3):
        param.grad = torch.randn_like(param)
        clone.grad = param.grad.clone()
        optimizer.step()
        resumed.step()
        assert torch.equal(param, clone)
    for segment in resumed.state[clone]["segments"]:
        assert segment["m_q"].dtype == torch.uint8
        assert segment["m_scale"].dtype == torch.float32


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("use_cautious", [False, True])
@pytest.mark.parametrize("shape", [(64, 128), (256, )])
def test_quantized_updates_match_pinned_upstream(device, use_cautious, shape):
    upstream = pytest.importorskip("zipsr_adamw")
    accelerator = get_accelerator()
    if device == "cuda" and (accelerator.device_name() != "cuda" or not accelerator.is_available()):
        pytest.skip("CUDA is required for the fused optimizer")
    # Constant-magnitude blocks have exactly representable moment endpoints.
    # This compares multiple quantized updates without coupling independent RNGs.
    torch.manual_seed(45)
    param = torch.nn.Parameter(torch.randn(shape, device=device))
    reference = torch.nn.Parameter(param.detach().clone())
    options = dict(lr=0.003, betas=(0.8, 0.95), eps=0.02, weight_decay=0.1, use_cautious=use_cautious)
    optimizer = ZipSRA2OAdamW([param], **options)
    baseline = upstream.ZipSRAdamW([reference], **options, use_triton=False, warn_untagged_params=False)
    for step in range(1, 6):
        blocks = param.numel() // 128
        gradient = torch.sin(torch.arange(blocks, device=device).float() + step)[:, None].expand(blocks, 128)
        gradient = gradient.contiguous().view_as(param)
        param.grad = gradient
        reference.grad = gradient.clone()
        optimizer.step()
        baseline.step()
        torch.testing.assert_close(param, reference, rtol=1e-5, atol=1e-6)
        actual, expected = optimizer.state[param]["segments"][0], baseline.state[reference]
        for name in ("m_q", "v_q", "m_scale", "v_scale", "exp_avg", "exp_avg_sq"):
            if name in actual:
                torch.testing.assert_close(actual[name], expected[name].flatten(), rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("flavor", ["zipsr_a2o", "zero_exclusive_v4"])
def test_logical_layout_retains_matrix_compression_bias_exemption_and_padding(device, flavor):
    from deepspeed.ops.adam import ZeroExclusiveAdamW

    accelerator = get_accelerator()
    if device == "cuda" and (accelerator.device_name() != "cuda" or not accelerator.is_available()):
        pytest.skip("CUDA is required")
    matrix = torch.nn.Parameter(torch.ones(65, 128, device=device))
    bias = torch.nn.Parameter(torch.ones(129, device=device))
    optimizer_type = ZeroExclusiveAdamW if flavor == "zero_exclusive_v4" else ZipSRA2OAdamW
    optimizer = optimizer_type([matrix, bias])
    # Simulate a ZeRO partition cutting a logical block at both ends.
    flat = torch.nn.Parameter(torch.ones(4400, device=device))
    optimizer.bind_partition(flat, [matrix, bias], [0, matrix.numel()], 4100, rank=1, world_size=2)
    optimizer.param_groups[0]["params"] = [flat]
    flat.grad = torch.zeros_like(flat)
    optimizer.step()
    segments = optimizer.state[flat]["segments"]
    compressed = sum(s["numel"] for s in segments if "m_q" in s)
    fallback = sum(s["numel"] for s in segments if "exp_avg" in s)
    assert compressed == 4096
    assert fallback == matrix.numel() + bias.numel() - 4100 - compressed
    # Padding must not receive even decoupled weight decay.
    assert torch.equal(flat[-(8500 - matrix.numel() - bias.numel()):], torch.ones(51, device=device))


def test_external_fp32_gradient_is_not_rounded_to_bf16_before_update():
    param = torch.nn.Parameter(torch.ones(64, 128, dtype=torch.bfloat16))
    optimizer = ZipSRA2OAdamW([param], backend="reference")
    gradient = torch.full(param.shape, 0.1234567)
    optimizer.set_gradient(param, gradient)
    optimizer.step()
    state = optimizer.state[param]["segments"][0]
    torch.testing.assert_close(state["m_scale"], torch.full((64, ), 0.1 * 0.1234567))
    assert param.grad is None


@pytest.mark.parametrize("field,value", [("flavor", "other"), ("schema", 1), ("schema", 999),
                                         ("master_weights", False)])
def test_incompatible_checkpoint_rejected(field, value):
    param = torch.nn.Parameter(torch.ones(64, 128))
    optimizer = ZipSRA2OAdamW([param], backend="reference")
    optimizer.master_weights = True
    saved = optimizer.state_dict()
    saved["low_precision"][field] = value
    with pytest.raises(ValueError):
        optimizer.load_state_dict(saved)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(33, ), (64, 128)])
@pytest.mark.parametrize("m_stochastic", [False, True])
@pytest.mark.parametrize("use_cautious", [False, True])
@pytest.mark.parametrize("flavor", ["zipsr_a2o", "zero_exclusive_v4"])
def test_fused_updates_match_reference(dtype, shape, m_stochastic, use_cautious, flavor):
    from deepspeed.accelerator import get_accelerator
    from deepspeed.ops.adam import ZeroExclusiveAdamW

    accelerator = get_accelerator()
    if accelerator.device_name() != "cuda" or not accelerator.is_available():
        pytest.skip("CUDA is required for the fused optimizer")
    torch.manual_seed(123)
    param = torch.nn.Parameter(torch.randn(shape, dtype=dtype, device=accelerator.current_device_name()))
    reference = torch.nn.Parameter(param.detach().clone())
    options = dict(seed=321, m_stochastic=m_stochastic, use_cautious=use_cautious)
    optimizer_type = ZeroExclusiveAdamW if flavor == "zero_exclusive_v4" else ZipSRA2OAdamW
    optimizer = optimizer_type([param], backend="triton", **options)
    baseline = optimizer_type([reference], backend="reference", **options)
    # FP32 arithmetic differences can cross a stochastic BF16 rounding boundary.
    weight_rtol = torch.finfo(dtype).eps if dtype == torch.bfloat16 else 1e-5
    for _ in range(5):
        param.grad = torch.randn_like(param)
        reference.grad = param.grad.clone()
        optimizer.step()
        baseline.step()
        torch.testing.assert_close(param, reference, rtol=weight_rtol, atol=1e-6)
    for actual, expected in zip(optimizer.state[param]["segments"], baseline.state[reference]["segments"]):
        for name in ("m_q", "v_q", "m_scale", "v_scale", "exp_avg", "exp_avg_sq"):
            if name in actual:
                torch.testing.assert_close(actual[name], expected[name], rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("m_stochastic", [False, True])
@pytest.mark.parametrize("use_cautious", [False, True])
@pytest.mark.parametrize("flavor", ["zipsr_a2o", "zero_exclusive_v4"])
def test_batched_updates_follow_reference_after_gradient_and_state_changes(dtype, m_stochastic, use_cautious, flavor):
    from deepspeed.ops.adam import ZeroExclusiveAdamW

    if get_accelerator().device_name() != "cuda" or not get_accelerator().is_available():
        pytest.skip("CUDA is required for the fused optimizer")
    torch.manual_seed(87)
    shapes = [(33, 129), (65, 128), (257, ), (32, 256), (131, 129)]
    params = [torch.nn.Parameter(torch.randn(shape, device="cuda", dtype=dtype)) for shape in shapes]
    reference = [torch.nn.Parameter(p.detach().clone()) for p in params]

    def build(values, backend):
        groups = [{"params": values[:3] + values[4:]}, {"params": values[3:4], "fp32_state": True, "lr": 0.003}]
        optimizer_type = ZeroExclusiveAdamW if flavor == "zero_exclusive_v4" else ZipSRA2OAdamW
        return optimizer_type(groups, backend=backend, seed=654, m_stochastic=m_stochastic, use_cautious=use_cautious)

    optimizer, baseline = build(params, "triton"), build(reference, "reference")
    saved = None
    for step in range(7):
        if step == 4:
            # Restore into the already-used optimizer: cached state pointers must
            # not continue updating the discarded moment allocations.
            for opt, checkpoint in zip((optimizer, baseline), saved[:2]):
                opt.load_state_dict(checkpoint)
            with torch.no_grad():
                for p, ref, weight in zip(params, reference, saved[2]):
                    p.copy_(weight)
                    ref.copy_(weight)
        if step == 5:
            extra = torch.nn.Parameter(torch.randn(35, 257, device="cuda", dtype=dtype))
            params.append(extra)
            reference.append(torch.nn.Parameter(extra.detach().clone()))
            optimizer.add_param_group({"params": [params[-1]], "lr": 0.002})
            baseline.add_param_group({"params": [reference[-1]], "lr": 0.002})
        optimizer.zero_grad()
        baseline.zero_grad()
        for index, (param, ref) in enumerate(zip(params, reference)):
            if step == 2 and index == 1:
                continue
            # Fresh FP32 handoffs exercise changing pointers and BF16 weights
            # without reducing gradients to the parameter dtype.
            gradient = torch.randn(param.shape, device="cuda", dtype=torch.float32)
            optimizer.set_gradient(param, gradient)
            baseline.set_gradient(ref, gradient.clone())
        optimizer.param_groups[0]["lr"] = baseline.param_groups[0]["lr"] = 0.001 / (step + 1)
        optimizer.step()
        baseline.step()
        for param, ref in zip(params, reference):
            torch.testing.assert_close(param,
                                       ref,
                                       rtol=torch.finfo(dtype).eps if dtype == torch.bfloat16 else 1e-5,
                                       atol=1e-6)
            actual, expected = optimizer.state[param], baseline.state[ref]
            assert actual["step"] == expected["step"]
            for segment, oracle in zip(actual["segments"], expected["segments"]):
                for name, value in oracle.items():
                    if torch.is_tensor(value):
                        torch.testing.assert_close(segment[name], value, rtol=1e-5, atol=1e-7)
        if step == 1:
            saved = (copy.deepcopy(optimizer.state_dict()), copy.deepcopy(baseline.state_dict()),
                     [p.detach().clone() for p in params])


def _engine_config(stage, master_weights, *, bf16=True):
    return {
        "train_micro_batch_size_per_gpu": 2,
        "gradient_accumulation_steps": 2,
        "gradient_clipping": 1.0,
        "bf16": {
            "enabled": bf16
        },
        "data_types": {
            "grad_accum_dtype": "fp32"
        },
        "zero_optimization": {
            "stage": stage,
            "reduce_bucket_size": 10000
        },
        "optimizer": {
            "type": "AdamWLowPrecision",
            "master_weights": master_weights,
            "params": {
                "flavor": "zipsr_a2o",
                "lr": 0.001,
                "seed": 123
            },
        },
        "scheduler": {
            "type": "WarmupLR",
            "params": {
                "warmup_min_lr": 0.0001,
                "warmup_max_lr": 0.001,
                "warmup_num_steps": 3
            },
        },
    }


class TestLowPrecisionEngine(DistributedTest):
    world_size = [1, 2]

    @pytest.mark.parametrize("stage", [0, 2])
    @pytest.mark.parametrize("custom_subclass", [False, True])
    @pytest.mark.parametrize("world_size", [1, 2])
    def test_client_optimizer_uses_configured_optimizer_type(self, stage, custom_subclass, world_size):

        class CustomZipSRA2OAdamW(ZipSRA2OAdamW):
            pass

        model = torch.nn.Linear(16, 16)
        optimizer_type = CustomZipSRA2OAdamW if custom_subclass else ZipSRA2OAdamW
        optimizer = optimizer_type(model.parameters(), backend="reference")
        config = _engine_config(stage, True, bf16=False)
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config)
        try:
            assert engine.basic_optimizer is optimizer
            assert optimizer.master_weights is True
            inputs = torch.ones(2, 16, device=engine.device)
            before = engine.module.weight.detach().clone()
            for _ in range(config["gradient_accumulation_steps"]):
                engine.backward(engine(inputs).square().mean())
                engine.step()
            assert not torch.equal(engine.module.weight, before)
        finally:
            engine.destroy()

    @pytest.mark.parametrize("stage,cpu_offload", [(0, False), (1, False), (2, False), (1, True), (2, True)])
    @pytest.mark.parametrize("bf16,master_weights", [(True, True), (True, False), (False, True)])
    @pytest.mark.parametrize("flavor", ["zipsr_a2o", "zero_exclusive_v4"])
    def test_training_and_checkpoint_resume(self, tmpdir, stage, bf16, master_weights, cpu_offload, flavor):
        from deepspeed.accelerator import get_accelerator

        if get_accelerator().device_name() != "cuda":
            pytest.skip("The initial fused integration is validated on CUDA")
        config = _engine_config(stage, master_weights, bf16=bf16)
        config["optimizer"]["params"]["flavor"] = flavor
        if cpu_offload:
            config["zero_optimization"]["offload_optimizer"] = {"device": "cpu", "pin_memory": True}

        def initialize():
            torch.manual_seed(99)
            model = torch.nn.Sequential(torch.nn.Linear(128, 65), torch.nn.SiLU(), torch.nn.Linear(65, 128))
            groups = [
                {
                    "params": [p for p in model.parameters() if p.ndim >= 2]
                },
                {
                    "params": [p for p in model.parameters() if p.ndim < 2],
                    "weight_decay": 0.0
                },
            ]
            engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=groups, config=copy.deepcopy(config))
            cleanup.callback(engine.destroy)
            return engine

        def train(engine, steps):
            for _ in range(steps * config["gradient_accumulation_steps"]):
                loss = engine(inputs).float().square().mean()
                assert torch.isfinite(loss)
                engine.backward(loss)
                engine.step()

        with ExitStack() as cleanup:
            engine = initialize()
            inputs = torch.ones(2, 128, device=engine.device, dtype=torch.bfloat16 if bf16 else torch.float32)
            before = [p.detach().clone() for p in engine.module.parameters()]
            train(engine, 2)
            assert any(not torch.equal(p, old) for p, old in zip(engine.module.parameters(), before))
            base = engine.basic_optimizer
            assert isinstance(base, ZipSRA2OAdamW)
            assert base.flavor == flavor
            assert base.master_weights is master_weights
            expected_dtype = torch.float32 if master_weights else torch.bfloat16
            assert all(p.dtype == expected_dtype for group in base.param_groups for p in group["params"])
            assert engine.get_data_types()[1] == torch.float32
            if bf16 and not master_weights:
                from deepspeed.runtime.bf16_optimizer import BF16_Optimizer

                # Masterless updates must not retain another full owned BF16 partition.
                zero = engine.optimizer
                if isinstance(zero, BF16_Optimizer):
                    for index, owned in enumerate(zero.fp32_groups_flat_partition):
                        rank = deepspeed.comm.get_rank(group=zero.real_dp_process_group[index])
                        assert owned.data_ptr() == zero.bf16_partitioned_groups[index][rank].data_ptr()
                else:
                    for index, owned in enumerate(zero.single_partition_of_fp32_groups):
                        if cpu_offload:
                            staging = zero.param_buffer_of_bit16_for_cpu_offload_groups[index]
                            assert staging.data_ptr() == owned.data_ptr()
                        else:
                            rank = deepspeed.comm.get_rank(group=zero.real_dp_process_group[index])
                            model_partition = zero.parallel_partitioned_bit16_groups[index][rank]
                            assert owned.data_ptr() == model_partition.data_ptr()
            if cpu_offload:
                from deepspeed.ops.adam import CPUAdamWLowPrecision
                assert isinstance(base, CPUAdamWLowPrecision)
                assert all(p.device.type == "cpu" for group in base.param_groups for p in group["params"])
                assert all(g.dtype == torch.float32 for g in engine.optimizer._low_precision_offload_gradients)
            segments = [s for state in base.state.values() for s in state["segments"]]
            assert sum(s["numel"] for s in segments if "m_q" in s) > 4096
            assert any("exp_avg" in s for s in segments)
            path = str(tmpdir.join(f"low-precision-{stage}-{bf16}-{master_weights}"))
            engine.save_checkpoint(path, tag="resume")
            train(engine, 2)
            expected = [p.detach().clone() for p in engine.module.parameters()]
            resumed = initialize()
            loaded, _ = resumed.load_checkpoint(path, tag="resume", load_module_strict=True)
            assert loaded is not None
            assert resumed.lr_scheduler.state_dict() != engine.lr_scheduler.state_dict()
            train(resumed, 2)
            assert resumed.lr_scheduler.state_dict() == engine.lr_scheduler.state_dict()
            for actual, wanted in zip(resumed.module.parameters(), expected):
                torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
                gathered = [torch.empty_like(actual) for _ in range(deepspeed.comm.get_world_size())]
                deepspeed.comm.all_gather(gathered, actual.detach())
                for replica in gathered:
                    assert torch.equal(actual, replica)


@pytest.mark.parametrize("stage", [0, 1, 2])
@pytest.mark.parametrize("flavor", ["zipsr_a2o", "zero_exclusive_v4"])
def test_engine_configuration_accepts_supported_stages(stage, flavor):
    from deepspeed.runtime.config import DeepSpeedConfig

    config = _engine_config(stage, False)
    config["optimizer"]["params"]["flavor"] = flavor
    resolved = DeepSpeedConfig(config)
    assert resolved.optimizer_master_weights is False


@pytest.mark.parametrize("master_weights", [False, True])
def test_engine_configuration_rejects_master_weights_in_optimizer_params(master_weights):
    from deepspeed.runtime.config import DeepSpeedConfig

    config = _engine_config(1, True)
    config["optimizer"]["params"]["master_weights"] = master_weights
    with pytest.raises(ValueError, match="optimizer.master_weights"):
        DeepSpeedConfig(config)


@pytest.mark.parametrize("change", [
    "flavor", "precision", "accumulation", "fp32_accumulation", "stage3", "nvme_offload", "legacy", "other", "autotp",
    "autosp", "autoep"
])
def test_engine_configuration_rejects_unsupported_combinations(change):
    from deepspeed.runtime.config import DeepSpeedConfig

    config = _engine_config(1, False)
    if change == "flavor":
        config["optimizer"]["params"]["flavor"] = "unknown"
    elif change == "precision":
        config["bf16"]["enabled"] = False
    elif change == "accumulation":
        config["data_types"]["grad_accum_dtype"] = "bf16"
    elif change == "fp32_accumulation":
        config["bf16"]["enabled"] = False
        config["optimizer"]["master_weights"] = True
        config["data_types"]["grad_accum_dtype"] = "bf16"
    elif change == "stage3":
        config["zero_optimization"]["stage"] = 3
    elif change == "nvme_offload":
        config["zero_optimization"]["offload_optimizer"] = {"device": "nvme"}
    elif change == "legacy":
        config["bf16"]["bf16_master_weights_and_grads"] = True
    elif change == "other":
        config["optimizer"]["type"] = "AdamW"
    elif change == "autotp":
        config["tensor_parallel"] = {"autotp_size": 2}
    elif change == "autosp":
        config["sequence_parallel_size"] = 2
    elif change == "autoep":
        config["expert_parallel"] = {"autoep_size": 2}
    with pytest.raises(ValueError, match="AdamWLowPrecision"):
        DeepSpeedConfig(config)
