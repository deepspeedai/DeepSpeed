# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""AutoEP expert activation registry: the built-in forms, registration, and the detection-time check.

Everything here runs on CPU in one process, like test_autoep_unit.py.
"""

import copy
import io
import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from deepspeed.accelerator import get_accelerator, set_accelerator
from deepspeed.module_inject.auto_ep import AutoEP
from deepspeed.module_inject.auto_ep_config import (
    AutoEPConfig,
    PRESET_MODELS,
    parse_autoep_config,
    validate_autoep_config,
)
from deepspeed.module_inject.auto_ep_layer import AutoEPMoELayer
from deepspeed.module_inject.auto_ep_presets.registry import resolve_preset_candidates
from deepspeed.moe.ep_experts import (
    EXPERT_ACTIVATIONS,
    ExpertWeightGradSlot,
    GroupedExperts,
    MoeDeferredDwStaging,
    _zero_empty_expert_grad,
    apply_expert_activation,
    apply_packed_expert_activation,
    register_expert_activation,
)
from deepspeed.ops.triton_ops import is_triton_available
from unit.v1.moe.autoep_test_utils import MockMoETransformer

MOE_PATTERN = r"model\.layers\.\d+\.mlp"


def _runtime_config(**kwargs):
    kwargs.setdefault("enabled", True)
    kwargs.setdefault("autoep_size", 1)
    kwargs.setdefault("use_grouped_mm", False)
    return AutoEPConfig(**kwargs)


def _custom_pattern_model(**expert_attrs):
    """A mock MoE model whose model_type has no preset, so AutoEP takes the custom-pattern path."""
    model = MockMoETransformer(num_layers=1, num_experts=4, moe_every_n=1)
    model.config.model_type = "no_preset_for_this_type"
    for name, value in expert_attrs.items():
        setattr(model.model.layers[0].mlp.experts, name, value)
    return model


def _written_out(gate, up, activation, alpha, limit):
    """Each built-in form as the model code writes it, independent of the registry."""
    if activation == "swiglu":
        return F.silu(gate) * up
    if activation == "geglu_tanh":
        return F.gelu(gate, approximate="tanh") * up
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    if activation == "swiglu_clamped":
        return F.silu(gate) * up
    if activation == "swiglu_oai":
        return (up + 1.0) * gate * torch.sigmoid(alpha * gate)
    raise AssertionError(f"{activation}: add it here when adding a built-in form")


def _assert_bf16_gemm_close(actual, expected):
    # Rounding error through several GEMMs/activation operations scales with the tensor magnitude,
    # not each near-zero element. Reuse the grouped-GEMM suite's existing 2% magnitude-scaled bound.
    torch.testing.assert_close(actual.double(), expected.double(), rtol=2e-2, atol=2e-2 * expected.abs().max().item())


class TestApplyExpertActivation:

    def test_swiglu_oai_known_values(self):
        # gate=10 is clamped to 7, up=-9 is clamped to -7:  (-7 + 1) * 7 * sigmoid(7 * 1.702)
        out = apply_expert_activation(torch.tensor([10.0]), torch.tensor([-9.0]), "swiglu_oai")
        assert out.item() == pytest.approx(-42.0 / (1.0 + math.exp(-7.0 * 1.702)), rel=1e-6)

        # gate is clamped from above only: gate=-10 stays -10, up=0.5 is inside the limit
        out = apply_expert_activation(torch.tensor([-10.0]), torch.tensor([0.5]), "swiglu_oai")
        assert out.item() == pytest.approx(1.5 * -10.0 / (1.0 + math.exp(10.0 * 1.702)), rel=1e-6)

        # alpha and limit are honoured
        out = apply_expert_activation(torch.tensor([3.0]), torch.tensor([3.0]), "swiglu_oai", alpha=1.0, limit=2.0)
        assert out.item() == pytest.approx(3.0 * 2.0 / (1.0 + math.exp(-2.0)), rel=1e-6)

    def test_swiglu_clamped_known_values(self):
        # gate=12 is clamped to 10, up=-11 is clamped to -10:  silu(10) * -10
        out = apply_expert_activation(torch.tensor([12.0]), torch.tensor([-11.0]), "swiglu_clamped", limit=10.0)
        assert out.item() == pytest.approx(-100.0 / (1.0 + math.exp(-10.0)), rel=1e-6)

        # inside the limit it is plain SwiGLU
        gate, up = torch.randn(256), torch.randn(256)
        torch.testing.assert_close(apply_expert_activation(gate, up, "swiglu_clamped", limit=10.0), F.silu(gate) * up)

    def test_geglu_tanh_known_values(self):
        # tanh-approximated GELU: 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3))), times up
        x = 1.5
        gelu = 0.5 * x * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))
        out = apply_expert_activation(torch.tensor([x]), torch.tensor([2.0]), "geglu_tanh")
        assert out.item() == pytest.approx(2.0 * gelu, rel=1e-6)

    def test_the_forms_are_different_functions(self):
        gate, up = 4 * torch.randn(4096), 4 * torch.randn(4096)
        outputs = {name: apply_expert_activation(gate, up, name, fused=False) for name in EXPERT_ACTIVATIONS}
        torch.testing.assert_close(outputs["swiglu"], F.silu(gate) * up)
        names = sorted(outputs)
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                assert (outputs[first] - outputs[second]).abs().mean() > 0.1, (first, second)

    def test_matches_the_transformers_experts(self):
        # Against the model code itself, where the installed Transformers has it.
        gate_up = 6 * torch.randn(64, 2 * 32)
        gate, up = gate_up.chunk(2, dim=-1)
        checked = 0
        for module_name, class_name, activation in (
            ("transformers.models.minimax_m3_vl.modeling_minimax_m3_vl", "MiniMaxM3VLExperts", "swiglu_oai"),
            ("transformers.models.deepseek_v4.modeling_deepseek_v4", "DeepseekV4Experts", "swiglu_clamped"),
        ):
            try:
                experts_class = getattr(__import__(module_name, fromlist=[class_name]), class_name)
            except (ImportError, AttributeError):
                continue
            stub = SimpleNamespace(swiglu_alpha=1.702, swiglu_limit=5.0, limit=5.0, act_fn=F.silu)
            want = experts_class._apply_gate(stub, gate_up)
            got = apply_expert_activation(gate, up, activation, alpha=1.702, limit=5.0, fused=False)
            torch.testing.assert_close(got, want)
            checked += 1

        # The plain gated families go through transformers' default gate with the config's act_fn.
        try:
            from transformers.activations import ACT2FN
            from transformers.integrations.moe import _default_apply_gate
        except ImportError:
            _default_apply_gate = None
        if _default_apply_gate is not None:
            for hidden_act, activation in (("silu", "swiglu"), ("gelu_pytorch_tanh", "geglu_tanh")):
                want = _default_apply_gate(SimpleNamespace(act_fn=ACT2FN[hidden_act]), gate_up)
                torch.testing.assert_close(apply_expert_activation(gate, up, activation, fused=False), want)
                checked += 1
        if not checked:
            pytest.skip("installed Transformers has none of the expert classes this test checks against")

    def test_unknown_activation_rejected(self):
        with pytest.raises(ValueError, match="unknown expert activation"):
            apply_expert_activation(torch.zeros(1), torch.zeros(1), "gelu")
        with pytest.raises(ValueError, match="unknown expert activation"):
            GroupedExperts(dim=8, hidden_dim=16, num_experts=2, use_grouped_mm=False, activation="gelu")
        with pytest.raises(ValueError, match="expert_activation must be one of"):
            validate_autoep_config(AutoEPConfig(enabled=True, autoep_size=1, expert_activation="gelu"), 1, 1, 1, 1)

    def test_registered_form_is_selectable_everywhere(self):
        # A form registered by a user (or a future preset module) must work wherever a built-in does:
        # the activation call, the expert layer, config validation, and a custom preset.
        name = "test_reglu"
        register_expert_activation(name, lambda gate, up, alpha, limit: F.relu(gate) * up, gate_fn=F.relu)
        try:
            gate, up = torch.randn(32), torch.randn(32)
            torch.testing.assert_close(apply_expert_activation(gate, up, name), F.relu(gate) * up)
            experts = GroupedExperts(dim=8, hidden_dim=16, num_experts=2, use_grouped_mm=False, activation=name)
            assert experts.activation == name
            validate_autoep_config(AutoEPConfig(enabled=True, autoep_size=1, expert_activation=name), 1, 1, 1, 1)
            config = parse_autoep_config({
                "enabled": True,
                "autoep_size": 1,
                "moe_layer_pattern": MOE_PATTERN,
                "expert_activation": name
            })
            [(_, preset)] = resolve_preset_candidates(config, None)
            assert preset.expert_activation == name
            with pytest.raises(ValueError, match="already registered"):
                register_expert_activation(name, lambda gate, up, alpha, limit: gate * up)
        finally:
            EXPERT_ACTIVATIONS.pop(name)


class TestGroupedExpertsActivation:

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("packed", [False, True], ids=["separate", "packed"])
    @pytest.mark.parametrize("standalone_backward", [False, True], ids=["autograd", "standalone-backward"])
    def test_weighted_cpu_tensors_use_eager_even_on_a_triton_host(self, dtype, packed, standalone_backward):
        from deepspeed.accelerator.cpu_accelerator import CPU_Accelerator
        from deepspeed.ops.triton_ops import swiglu_triton

        original_accelerator = get_accelerator()
        generator = torch.Generator().manual_seed(8748)
        gate_up = torch.randn(7, 26, dtype=dtype, generator=generator)
        weights = torch.rand(7, generator=generator)
        grad_output = torch.randn(7, 13, dtype=dtype, generator=generator)
        inputs = [gate_up] if packed else list(gate_up.chunk(2, dim=-1))
        actual_inputs = [tensor.clone().requires_grad_(True) for tensor in inputs + [weights]]
        reference_inputs = [tensor.clone().requires_grad_(True) for tensor in inputs + [weights]]
        ref_gate, ref_up = reference_inputs[0].chunk(2, dim=-1) if packed else reference_inputs[:2]
        expected = (F.silu(ref_gate.float()) * ref_up.float() * reference_inputs[-1][:, None]).to(dtype)
        expected.backward(grad_output)
        try:
            # The real CPU accelerator accepts CPU tensors; that must not authorize a CUDA-only kernel.
            set_accelerator(CPU_Accelerator())
            if standalone_backward:
                backward = (swiglu_triton.swiglu_packed_weighted_backward
                            if packed else swiglu_triton.swiglu_weighted_backward)
                actual_grads = backward(grad_output, *actual_inputs)
            else:
                forward = swiglu_triton.swiglu_packed_weighted if packed else swiglu_triton.swiglu_weighted
                actual = forward(*actual_inputs)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                actual.backward(grad_output)
                actual_grads = [tensor.grad for tensor in actual_inputs]
        finally:
            set_accelerator(original_accelerator)
        for actual_grad, reference_input in zip(actual_grads, reference_inputs):
            torch.testing.assert_close(actual_grad, reference_input.grad, rtol=0, atol=0)

    def test_activation_weighting_rejects_unvalidated_cross_backward_staging(self):
        config = AutoEPConfig(enabled=True,
                              autoep_size=2,
                              comm_backend="deepep",
                              comm_max_tokens_per_rank=64,
                              row_weighting_impl="activation",
                              deferred_dw_flush_period=4)
        with pytest.raises(ValueError, match="activation.*deferred_dw_flush_period"):
            validate_autoep_config(config, world_size=2, pp_size=1, tp_size=1, sp_size=1)
        # The rejection precedes any GEMM, so sequential experts check it on builds without torch._grouped_mm.
        experts = GroupedExperts(dim=8, hidden_dim=16, num_experts=2, use_grouped_mm=False)
        with pytest.raises(ValueError, match="row_weights.*staging"):
            experts(torch.ones(4, 8),
                    torch.tensor([2, 2]),
                    dw_staging=MoeDeferredDwStaging(2, 4),
                    row_weights=torch.ones(4))

    def test_empty_expert_grad_rows_are_cleared_without_copying_a_full_grad(self):
        # grouped GEMM can leave a zero-token expert's weight gradient undefined. The guard must
        # clear those rows in the grad it was given, and must return that same buffer when every
        # expert received tokens instead of allocating a masked copy.
        weight = torch.arange(24, dtype=torch.float32).reshape(4, 2, 3).requires_grad_(True)
        guarded = _zero_empty_expert_grad(weight, torch.tensor([2, 0, 1, 3]))
        upstream = torch.ones_like(guarded)
        (grad, ) = torch.autograd.grad(guarded, weight, upstream)
        assert grad.data_ptr() == upstream.data_ptr()
        assert grad[1].eq(0).all()
        assert grad[0].eq(1).all() and grad[2].eq(1).all() and grad[3].eq(1).all()

        live = torch.arange(24, dtype=torch.float32).reshape(4, 2, 3).requires_grad_(True)
        live_out = _zero_empty_expert_grad(live, torch.tensor([1, 1, 1, 1]))
        live_upstream = torch.randn_like(live_out)
        (live_grad, ) = torch.autograd.grad(live_out, live, live_upstream)
        assert live_grad.data_ptr() == live_upstream.data_ptr()

    @pytest.mark.skipif(get_accelerator().device_name() != "cuda",
                        reason="host synchronization checks use CUDA's sync debug mode")
    @pytest.mark.parametrize("expanded", [False, True])
    def test_empty_expert_grad_guard_does_not_wait_for_the_device(self, expanded):
        # The guard runs for every expert weight in every backward pass. A host-side check of the expert counts would
        # block the host until the GPU caught up each time, leaving the GPU idle while the next kernels are queued.
        device = get_accelerator().current_device_name()
        weight = torch.ones(4, 17, 257, device=device, requires_grad=True)
        counts = torch.tensor([[2, 9], [0, 9], [1, 9], [3, 9]], device=device)[:, 0]
        guarded = _zero_empty_expert_grad(weight, counts)
        upstream = torch.ones((), device=device).expand_as(weight) if expanded else torch.ones_like(weight)
        version = upstream._version
        previous_mode = torch.cuda.get_sync_debug_mode()  #ignore-cuda
        torch.cuda.set_sync_debug_mode("error")  #ignore-cuda
        try:
            (grad, ) = torch.autograd.grad(guarded, weight, upstream)
        finally:
            torch.cuda.set_sync_debug_mode(previous_mode)  #ignore-cuda
        assert upstream._version == version + (0 if expanded else 1)
        assert grad[1].eq(0).all()
        assert grad[0].eq(1).all() and grad[2].eq(1).all() and grad[3].eq(1).all()

    @pytest.mark.parametrize("activation", tuple(EXPERT_ACTIVATIONS))
    def test_for_loop_matches_dense_reference(self, activation):
        torch.manual_seed(0)
        experts = GroupedExperts(dim=16,
                                 hidden_dim=32,
                                 num_experts=4,
                                 use_grouped_mm=False,
                                 activation=activation,
                                 activation_alpha=1.5,
                                 activation_limit=1.0)
        for weight in (experts.w1, experts.w2, experts.w3):
            nn.init.normal_(weight, std=0.5)
        x = torch.randn(10, 16, requires_grad=True)
        counts = torch.tensor([1, 4, 0, 5])
        out = experts(x, counts)

        x_ref = x.detach().clone().requires_grad_(True)
        chunks = []
        for expert_idx, tokens in enumerate(torch.split(x_ref, counts.tolist())):
            gate, up = tokens @ experts.w1[expert_idx].T, tokens @ experts.w3[expert_idx].T
            chunks.append(_written_out(gate, up, activation, 1.5, 1.0) @ experts.w2[expert_idx].T)
        ref = torch.cat(chunks)

        torch.testing.assert_close(out, ref)
        out.sum().backward()
        ref.sum().backward()
        torch.testing.assert_close(x.grad, x_ref.grad)

    @pytest.mark.parametrize("path", ["grouped_mm", "triton_grouped_mm", "fused_gate_up"])
    @pytest.mark.parametrize("activation", tuple(EXPERT_ACTIVATIONS))
    def test_grouped_gemm_paths_match_the_for_loop(self, activation, path):
        # The grouped-GEMM paths hand the activation the packed [rows, ffn] tensors and, for swiglu,
        # the fused Triton kernel; the for-loop path hands it per-expert slices in plain PyTorch. The
        # three paths must compute the same function, forward and backward. Runs on the accelerator.
        if get_accelerator().device_name() == "cpu":
            pytest.skip("needs an accelerator")
        if path in ("grouped_mm", "fused_gate_up") and not hasattr(torch, "_grouped_mm"):
            pytest.skip("this PyTorch build has no torch._grouped_mm")
        if path == "triton_grouped_mm" and not (is_triton_available() and get_accelerator().is_triton_supported()):
            pytest.skip("the Triton grouped GEMM needs Triton and an accelerator that supports it")
        device = get_accelerator().current_device_name()
        torch.manual_seed(0)
        shape = dict(dim=64, hidden_dim=128, num_experts=4)
        act = dict(activation=activation, activation_alpha=1.5, activation_limit=1.0)
        loop = GroupedExperts(use_grouped_mm=False, **shape, **act)
        for weight in (loop.w1, loop.w2, loop.w3):
            nn.init.normal_(weight, std=0.1)  # pre-activations of order one: the clamps engage on ~1/5 of them
        grouped = GroupedExperts(use_grouped_mm=True,
                                 disable_triton_grouped_mm=True,
                                 gate_up_impl="fused" if path == "fused_gate_up" else "separate",
                                 **shape,
                                 **act)
        grouped.load_state_dict(loop.state_dict())
        grouped.use_triton_grouped_mm = path == "triton_grouped_mm"
        loop.to(device=device, dtype=torch.bfloat16)
        grouped.to(device=device, dtype=torch.bfloat16)

        counts = torch.tensor([16, 32, 16, 64], device=device)  # aligned rows, no empty expert
        x = torch.randn(int(counts.sum()), 64, device=device, dtype=torch.bfloat16)
        x_loop = x.clone().requires_grad_(True)
        x_grouped = x.clone().requires_grad_(True)
        out_loop = loop(x_loop, counts)
        out_grouped = grouped(x_grouped, counts)
        grad_out = torch.randn_like(out_loop)  # a dense upstream gradient, as training produces
        out_loop.backward(grad_out)
        out_grouped.backward(grad_out)

        _assert_bf16_gemm_close(out_grouped, out_loop)
        _assert_bf16_gemm_close(x_grouped.grad, x_loop.grad)
        for name in ("w1", "w2", "w3"):
            _assert_bf16_gemm_close(getattr(grouped, name).grad, getattr(loop, name).grad)

    @pytest.mark.parametrize("activation", [name for name, entry in EXPERT_ACTIVATIONS.items() if entry.fused_fn])
    def test_fused_kernel_matches_plain_pytorch(self, activation):
        # What the grouped-GEMM expert paths get on the accelerator (fused=True) must be the same
        # function as the plain-PyTorch form, to within one rounding of the low-precision dtype: the
        # reference is the plain form evaluated in float32 on the same inputs and rounded once.
        if get_accelerator().device_name() == "cpu":
            pytest.skip("needs an accelerator")
        device = get_accelerator().current_device_name()
        torch.manual_seed(0)
        # scale 4 with limit 7 puts about 8 % of the values past a clamp
        gate = (4 * torch.randn(256, 3072, device=device)).to(torch.bfloat16).requires_grad_(True)
        up = (4 * torch.randn(256, 3072, device=device)).to(torch.bfloat16).requires_grad_(True)
        grad_out = torch.randn_like(gate)
        out = apply_expert_activation(gate, up, activation, 1.702, 7.0, fused=True)
        out.backward(grad_out)

        gate32 = gate.detach().float().requires_grad_(True)
        up32 = up.detach().float().requires_grad_(True)
        out32 = apply_expert_activation(gate32, up32, activation, 1.702, 7.0, fused=False)
        out32.backward(grad_out.float())

        close = dict(rtol=1.2e-2, atol=1e-3)  # about one bf16 ulp at the output magnitude
        torch.testing.assert_close(out, out32.to(out.dtype), **close)
        torch.testing.assert_close(gate.grad, gate32.grad.to(out.dtype), **close)
        torch.testing.assert_close(up.grad, up32.grad.to(out.dtype), **close)

    @pytest.mark.parametrize("activation", tuple(EXPERT_ACTIVATIONS))
    def test_row_weights_are_the_fp32_product_rounded_once(self, activation):
        torch.manual_seed(0)
        gate = torch.randn(6, 8).bfloat16()
        up = torch.randn(6, 8).bfloat16()
        weights = torch.rand(6)

        got = apply_expert_activation(gate, up, activation, 1.5, 1.0, fused=False, row_weights=weights)

        fp32 = EXPERT_ACTIVATIONS[activation].fn(gate.float(), up.float(), 1.5, 1.0) * weights[:, None]
        assert torch.equal(got, fp32.bfloat16())
        written = _written_out(gate.float(), up.float(), activation, 1.5, 1.0) * weights[:, None]
        torch.testing.assert_close(got.float(), written, rtol=1e-2, atol=1e-2)

    @pytest.mark.parametrize("activation", tuple(EXPERT_ACTIVATIONS))
    def test_expert_row_weights_reject_incompatible_metadata(self, activation):
        experts = GroupedExperts(dim=16, hidden_dim=32, num_experts=4, use_grouped_mm=False, activation=activation)
        inputs = torch.ones((4, 16))
        counts = torch.ones(4, dtype=torch.int64)
        bad_weights = (torch.ones(4, dtype=torch.bfloat16), torch.ones(3), torch.ones(4,
                                                                                      1), torch.ones(4, device="meta"))
        for weights in bad_weights:
            with pytest.raises(ValueError, match="row_weights"):
                experts(inputs, counts, row_weights=weights)

    @pytest.mark.parametrize("activation", tuple(EXPERT_ACTIVATIONS))
    @pytest.mark.parametrize("fused", [False, True])
    def test_row_weights_need_2d_projections_and_an_even_packed_width(self, activation, fused):
        # A batched [2, 1, 8] projection with one weight per batch entry used to broadcast to [2, 2, 4].
        weights = torch.tensor([1.0, 2.0])
        with pytest.raises(ValueError, match="2-D"):
            apply_packed_expert_activation(torch.ones(2, 1, 8), activation, fused=fused, row_weights=weights)
        with pytest.raises(ValueError, match="2-D"):
            apply_expert_activation(torch.ones(2, 1, 4),
                                    torch.ones(2, 1, 4),
                                    activation,
                                    fused=fused,
                                    row_weights=weights)
        with pytest.raises(ValueError, match="odd width"):
            apply_packed_expert_activation(torch.ones(2, 7), activation, fused=fused, row_weights=weights)
        # An up that broadcasts against a 2-D gate would also add rows: [2, 4] with [2, 1, 4] gave [2, 2, 4].
        for up in (torch.ones(2, 1, 4), torch.ones(1, 4)):
            with pytest.raises(ValueError, match="gate and up of one shape"):
                apply_expert_activation(torch.ones(2, 4), up, activation, fused=fused, row_weights=weights)

    @pytest.mark.parametrize("module_override", [False, True])
    def test_row_weights_reject_a_replaced_grouped_mm(self, module_override):
        # Both replacement interfaces must reject row weighting before executing an unvalidated GEMM.
        experts = GroupedExperts(dim=8, hidden_dim=16, num_experts=2, use_grouped_mm=False)
        if module_override:

            class ReplacedGemm(torch.nn.Module):

                def forward(self, *args, **kwargs):
                    pytest.fail("the replaced GEMM must not run")

            experts.grouped_mm = ReplacedGemm()
        else:
            experts.grouped_mm_fn = lambda *args: pytest.fail("the replaced GEMM must not run")
        with pytest.raises(ValueError, match="row_weights"):
            experts(torch.ones(4, 8), torch.tensor([2, 2]), row_weights=torch.ones(4))

    @pytest.mark.parametrize("activation", tuple(EXPERT_ACTIVATIONS))
    def test_row_weights_scale_each_expert_output_row(self, activation):
        # The down projection is linear and has no bias, so weighting its input row weights its output row.
        torch.manual_seed(0)
        experts = GroupedExperts(dim=16,
                                 hidden_dim=32,
                                 num_experts=4,
                                 use_grouped_mm=False,
                                 activation=activation,
                                 activation_alpha=1.5,
                                 activation_limit=1.0)
        for weight in (experts.w1, experts.w2, experts.w3):
            nn.init.normal_(weight, std=0.5)
        counts = torch.tensor([1, 4, 0, 5])  # an empty expert, and two padding rows after the routed ones
        x = torch.randn(12, 16, requires_grad=True)
        weights = torch.rand(12, requires_grad=True)
        x_post = x.detach().clone().requires_grad_(True)
        weights_post = weights.detach().clone().requires_grad_(True)

        out = experts(x, counts, row_weights=weights)
        post = experts(x_post, counts) * weights_post[:, None]
        grad_out = torch.randn_like(out)
        out.backward(grad_out)
        post.backward(grad_out)

        torch.testing.assert_close(out, post, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(x.grad, x_post.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(weights.grad[:10], weights_post.grad[:10], rtol=1e-4, atol=1e-5)
        # Padding rows produce zeros whatever their weight.
        assert not out[10:].any()

    @pytest.mark.parametrize("path", ["grouped_mm", "triton_grouped_mm", "fused_gate_up"])
    @pytest.mark.parametrize("activation", tuple(EXPERT_ACTIVATIONS))
    def test_grouped_gemm_paths_take_row_weights_like_the_for_loop(self, activation, path):
        # For swiglu the grouped paths run the fused weighted kernel; the for-loop path, plain PyTorch.
        from deepspeed.ops.triton_ops import is_triton_available

        if get_accelerator().device_name() == "cpu":
            pytest.skip("needs an accelerator")
        if path in ("grouped_mm", "fused_gate_up") and not hasattr(torch, "_grouped_mm"):
            pytest.skip("this PyTorch build has no torch._grouped_mm")
        if path == "triton_grouped_mm" and not is_triton_available():
            pytest.skip("the Triton grouped GEMM needs Triton")
        device = get_accelerator().current_device_name()
        torch.manual_seed(0)
        shape = dict(dim=64, hidden_dim=128, num_experts=4)
        act = dict(activation=activation, activation_alpha=1.5, activation_limit=1.0)
        loop = GroupedExperts(use_grouped_mm=False, **shape, **act)
        for weight in (loop.w1, loop.w2, loop.w3):
            nn.init.normal_(weight, std=0.1)
        grouped = GroupedExperts(use_grouped_mm=True,
                                 disable_triton_grouped_mm=True,
                                 gate_up_impl="fused" if path == "fused_gate_up" else "separate",
                                 **shape,
                                 **act)
        grouped.load_state_dict(loop.state_dict())
        grouped.use_triton_grouped_mm = path == "triton_grouped_mm"
        loop.to(device=device, dtype=torch.bfloat16)
        grouped.to(device=device, dtype=torch.bfloat16)

        counts = torch.tensor([16, 32, 16, 64], device=device)
        x = torch.randn(int(counts.sum()), 64, device=device, dtype=torch.bfloat16)
        weights = torch.rand(int(counts.sum()), device=device)
        inputs = {name: (x.clone().requires_grad_(True), weights.clone().requires_grad_(True)) for name in "lg"}
        out_loop = loop(inputs["l"][0], counts, row_weights=inputs["l"][1])
        out_grouped = grouped(inputs["g"][0], counts, row_weights=inputs["g"][1])
        grad_out = torch.randn_like(out_loop)
        out_loop.backward(grad_out)
        out_grouped.backward(grad_out)

        def assert_same(got, want):
            torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-2 * want.abs().max().item())

        assert_same(out_grouped, out_loop)
        for index in range(2):
            assert_same(inputs["g"][index].grad, inputs["l"][index].grad)
        for name in ("w1", "w2", "w3"):
            assert_same(getattr(grouped, name).grad, getattr(loop, name).grad)

    def test_for_loop_path_does_not_need_the_triton_kernel(self, monkeypatch):
        # The for-loop path is the reference path and runs on CPU tensors. It must not reach the
        # Triton kernel, which exists whenever Triton is installed.
        import deepspeed.ops.triton_ops.swiglu_triton as swiglu_triton

        def _fail(*args, **kwargs):
            raise AssertionError("for-loop path called the Triton swiglu kernel")

        monkeypatch.setattr(swiglu_triton, "swiglu", _fail)
        experts = GroupedExperts(dim=8, hidden_dim=16, num_experts=2, use_grouped_mm=False)
        for weight in (experts.w1, experts.w2, experts.w3):
            nn.init.normal_(weight, std=0.02)
        assert experts(torch.randn(4, 8), torch.tensor([2, 2])).shape == (4, 8)


class TestFusedGateUp:
    """gate_up_impl="fused": one grouped GEMM over the concatenated gate and up weights."""

    def test_gemm_error_bound_accepts_rounding_but_rejects_incorrect_values(self):
        expected = torch.tensor([1.0, -0.25, 0.0, 2.0], dtype=torch.float64)
        rounded = expected.to(torch.bfloat16)
        rounded[0] = torch.nextafter(rounded[0], torch.full_like(rounded[0], float("inf")))
        _assert_bf16_gemm_close(rounded, expected)
        incorrect = rounded.clone()
        incorrect[0] += 0.25
        with pytest.raises(AssertionError):
            _assert_bf16_gemm_close(incorrect, expected)

    @pytest.mark.parametrize("activation", tuple(EXPERT_ACTIVATIONS))
    def test_packed_activation_matches_the_separate_halves(self, activation):
        # Same elementwise math on views of the two halves. On CPU, a strided view can take a different
        # vectorization path than a contiguous tensor, so agreement is to rounding rather than bitwise.
        torch.manual_seed(0)
        gate = torch.randn(6, 5, requires_grad=True)
        up = torch.randn(6, 5, requires_grad=True)
        gate_up = torch.cat([gate, up], dim=-1).detach().requires_grad_(True)
        expected = apply_expert_activation(gate, up, activation, 1.5, 1.0, fused=False)
        packed = apply_packed_expert_activation(gate_up, activation, 1.5, 1.0, fused=False)

        torch.testing.assert_close(packed, expected)
        grad = torch.randn_like(expected)
        expected.backward(grad)
        packed.backward(grad)
        torch.testing.assert_close(gate_up.grad, torch.cat([gate.grad, up.grad], dim=-1))

    def test_packed_kernels_are_registered(self):
        # geglu_tanh runs its plain expression on views of the two halves; the SwiGLU forms read them in place.
        assert [name for name, entry in EXPERT_ACTIVATIONS.items()
                if entry.packed_fused_fn] == ["swiglu", "swiglu_clamped", "swiglu_oai"]

    def test_default_keeps_the_separate_projections(self):
        assert parse_autoep_config({"enabled": True}).gate_up_impl == "separate"
        assert GroupedExperts(dim=8, hidden_dim=16, num_experts=2, use_grouped_mm=False).gate_up_impl == "separate"
        fused = parse_autoep_config({"enabled": True, "gate_up_impl": "fused"})
        assert fused.gate_up_impl == "fused"

    def test_unsupported_settings_are_rejected(self, monkeypatch):

        def validate(**settings):
            validate_autoep_config(parse_autoep_config({"enabled": True, **settings}), 1, 1, 1, 1)

        validate(gate_up_impl="fused")
        with pytest.raises(ValueError, match="gate_up_impl must be one of"):
            validate(gate_up_impl="concat")
        with pytest.raises(ValueError, match="sequential expert loop"):
            validate(gate_up_impl="fused", use_grouped_mm=False)
        with pytest.raises(ValueError, match="gate_up_impl must be"):
            GroupedExperts(dim=8, hidden_dim=16, num_experts=2, use_grouped_mm=False, gate_up_impl="concat")
        with pytest.raises(ValueError, match="sequential expert loop"):
            GroupedExperts(dim=8, hidden_dim=16, num_experts=2, use_grouped_mm=False, gate_up_impl="fused")
        # Devices below sm90 auto-select the Triton grouped GEMM, which has no fused form.
        monkeypatch.setattr(type(get_accelerator()), "prefer_triton_grouped_mm", lambda self: True)
        with pytest.raises(ValueError, match="disable_triton_grouped_mm"):
            GroupedExperts(dim=8, hidden_dim=16, num_experts=2, use_grouped_mm=True, gate_up_impl="fused")
        assert GroupedExperts(dim=8,
                              hidden_dim=16,
                              num_experts=2,
                              use_grouped_mm=True,
                              disable_triton_grouped_mm=True,
                              gate_up_impl="fused").gate_up_impl == "fused"

    def test_fused_gate_up_keeps_torch_grouped_mm_with_native_override(self, monkeypatch):
        if not _grouped_mm_runs_on("cpu"):
            pytest.skip("this PyTorch build has no CPU torch._grouped_mm")

        def separate_only(*args, **kwargs):
            pytest.fail("the separate-projection GEMM cannot serve a fused request")

        accelerator = get_accelerator()
        monkeypatch.setattr(accelerator, "get_grouped_mm", lambda: separate_only)
        monkeypatch.setattr(accelerator, "on_accelerator", lambda tensor: tensor.device.type == "cpu")
        torch.manual_seed(42)
        fused = GroupedExperts(16, 32, 2, gate_up_impl="fused", disable_triton_grouped_mm=True)
        reference = GroupedExperts(16, 32, 2, use_grouped_mm=False)
        for weight in fused.parameters():
            nn.init.normal_(weight, std=0.1)
        reference.load_state_dict(fused.state_dict())
        counts = torch.tensor([5, 3])
        x = torch.randn(8, 16, requires_grad=True)
        ref_x = x.detach().clone().requires_grad_()
        actual = fused(x, counts)
        expected = reference(ref_x, counts)
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(actual)
        actual.backward(grad)
        expected.backward(grad)
        torch.testing.assert_close(x.grad, ref_x.grad)
        for param, ref_param in zip(fused.parameters(), reference.parameters()):
            torch.testing.assert_close(param.grad, ref_param.grad)

    def test_fused_gate_up_needs_torch_grouped_mm_even_with_native_override(self, monkeypatch):
        monkeypatch.delattr(torch, "_grouped_mm", raising=False)
        monkeypatch.setattr(get_accelerator(), "get_grouped_mm", lambda: torch.matmul)
        with pytest.raises(RuntimeError, match="torch._grouped_mm"):
            GroupedExperts(16, 32, 2, gate_up_impl="fused", disable_triton_grouped_mm=True)

    def test_overlap_weight_grad_settings_are_validated(self, monkeypatch):

        def validate(zero_stage=1, tp_size=1, **settings):
            base = {"enabled": True, "autoep_size": 2, "comm_backend": "deepep", "comm_max_tokens_per_rank": 64}
            config = parse_autoep_config({**base, **settings})
            validate_autoep_config(config, 2 * tp_size, 1, tp_size, 1, zero_stage=zero_stage)

        assert parse_autoep_config({"enabled": True}).overlap_weight_grad is False
        validate(overlap_weight_grad=True, zero_stage=1)
        validate(overlap_weight_grad=True, zero_stage=2)
        validate(overlap_weight_grad=False, zero_stage=0)
        with pytest.raises(ValueError, match="must be true or false"):
            validate(overlap_weight_grad="yes")
        with pytest.raises(ValueError, match='Set comm_backend="deepep"'):
            validate(overlap_weight_grad=True, comm_backend="comm")
        with pytest.raises(ValueError, match="sequential expert loop"):
            validate(overlap_weight_grad=True, use_grouped_mm=False)
        for stage in (0, 3):
            with pytest.raises(ValueError, match=f"ZeRO stage {stage}"):
                validate(overlap_weight_grad=True, zero_stage=stage)
        with pytest.raises(ValueError, match="AutoTP folding"):
            validate(overlap_weight_grad=True, tp_size=2)
        for name in ("_get_sm_carveout_experimental", "_set_sm_carveout_experimental"):
            with monkeypatch.context() as missing_api:
                missing_api.delattr(torch._C, name, raising=False)
                with pytest.raises(ValueError, match="lacks"):
                    validate(overlap_weight_grad=True)

    def test_overlap_weight_grad_rejects_the_triton_grouped_gemm(self, monkeypatch):
        monkeypatch.setattr(type(get_accelerator()), "prefer_triton_grouped_mm", lambda self: True)
        model = _custom_pattern_model()
        auto_ep = AutoEP(model,
                         _runtime_config(moe_layer_pattern=MOE_PATTERN, use_grouped_mm=True, overlap_weight_grad=True))
        [spec] = auto_ep.ep_parser()
        with pytest.raises(ValueError, match="disable_triton_grouped_mm=true"):
            auto_ep.replace_moe_layer(spec, ep_size=1, ep_rank=0)

    @pytest.mark.parametrize("zero_stage", [0, 1, 2, 3])
    def test_engine_passes_the_actual_zero_stage_to_overlap_validation(self, monkeypatch, zero_stage):
        from deepspeed.runtime import engine as engine_module
        from deepspeed.module_inject import auto_ep_config

        class ValidationReached(Exception):
            pass

        config = parse_autoep_config({
            "enabled": True,
            "autoep_size": 2,
            "comm_backend": "deepep",
            "comm_max_tokens_per_rank": 64,
            "overlap_weight_grad": True
        })
        shell = SimpleNamespace(_config=SimpleNamespace(expert_parallel_config=config),
                                mpu=None,
                                autotp_size=lambda: 1,
                                _autoep_sequence_parallel_world_size=lambda: 1,
                                zero_optimization_stage=lambda: zero_stage)
        validate = auto_ep_config.validate_autoep_config

        def validate_then_stop(*args, **kwargs):
            validate(*args, **kwargs)
            raise ValidationReached

        # Exercise the engine wiring before building collectives: its previous omitted keyword treated every
        # actual optimizer stage as stage 0, even when the direct configuration validation was correct.
        monkeypatch.setattr(auto_ep_config, "validate_autoep_config", validate_then_stop)
        monkeypatch.setattr(engine_module.dist, "get_world_size", lambda: 2)
        if zero_stage in (1, 2):
            with pytest.raises(ValidationReached):
                engine_module.DeepSpeedEngine._configure_expert_parallel(shell, nn.Identity())
        else:
            with pytest.raises(ValueError, match=f"ZeRO stage {zero_stage}"):
                engine_module.DeepSpeedEngine._configure_expert_parallel(shell, nn.Identity())

    def test_config_reaches_the_replaced_experts(self):
        if not hasattr(torch, "_grouped_mm"):
            pytest.skip("this PyTorch build has no torch._grouped_mm")
        model = _custom_pattern_model()
        config = _runtime_config(moe_layer_pattern=MOE_PATTERN,
                                 use_grouped_mm=True,
                                 disable_triton_grouped_mm=True,
                                 gate_up_impl="fused")
        auto_ep = AutoEP(model, config)
        [spec] = auto_ep.ep_parser()
        auto_ep.replace_moe_layer(spec, ep_size=1, ep_rank=0)
        experts = model.model.layers[0].mlp.experts
        assert experts.gate_up_impl == "fused"
        # Parameters, and so checkpoints and optimizer state, keep the separate layout.
        assert [name for name, _ in experts.named_parameters()] == ["w1", "w2", "w3"]

    @pytest.mark.parametrize("activation", tuple(EXPERT_ACTIVATIONS))
    def test_matches_separate_with_skewed_and_empty_experts(self, activation):
        # Different valid GEMM algorithms need not round identically. Check both paths against FP64 with
        # the same represented weights, retaining the existing magnitude-scaled and input-gradient L2 bounds.
        if get_accelerator().device_name() != "cuda" or not hasattr(torch, "_grouped_mm"):
            pytest.skip("needs CUDA with torch._grouped_mm and FP64")
        device = get_accelerator().current_device_name()
        torch.manual_seed(0)
        shape = dict(dim=256, hidden_dim=384, num_experts=4)
        act = dict(activation=activation, activation_alpha=1.5, activation_limit=1.0)
        separate = GroupedExperts(use_grouped_mm=True, disable_triton_grouped_mm=True, **shape, **act)
        for weight in (separate.w1, separate.w2, separate.w3):
            nn.init.normal_(weight, std=0.06)
        fused = GroupedExperts(use_grouped_mm=True,
                               disable_triton_grouped_mm=True,
                               gate_up_impl="fused",
                               **shape,
                               **act)
        fused.load_state_dict(separate.state_dict())
        separate.to(device=device, dtype=torch.bfloat16)
        fused.to(device=device, dtype=torch.bfloat16)
        reference = copy.deepcopy(separate).to(dtype=torch.float64)
        reference.use_grouped_mm = False

        counts = torch.tensor([37, 0, 291, 72], device=device)
        x = torch.randn(int(counts.sum()), 256, device=device, dtype=torch.bfloat16)
        grad_out = torch.randn(x.shape, device=device, dtype=torch.bfloat16)
        inputs = {name: x.clone().requires_grad_(True) for name in ("separate", "fused")}
        out_separate = separate(inputs["separate"], counts)
        out_fused = fused(inputs["fused"], counts)
        out_separate.backward(grad_out)
        out_fused.backward(grad_out)
        x_reference = x.double().requires_grad_(True)
        out_reference = reference(x_reference, counts)
        out_reference.backward(grad_out.double())

        for output in (out_fused, out_separate):
            _assert_bf16_gemm_close(output, out_reference)
        weight_reference = reference
        if EXPERT_ACTIVATIONS[activation].uses_limit:
            # BF16 projection rounding can cross a clamp's derivative discontinuity. Use independent
            # dense BF16 matmuls for the parameter-gradient reference instead of changing the bound.
            weight_reference = copy.deepcopy(separate)
            weight_reference.use_grouped_mm = False
            weight_reference.zero_grad()
            weight_reference(x.clone().requires_grad_(True), counts).backward(grad_out)
        for experts in (fused, separate):
            for name in ("w1", "w2", "w3"):
                _assert_bf16_gemm_close(getattr(experts, name).grad, getattr(weight_reference, name).grad)
                assert not getattr(experts, name).grad[1].any()

        def relative_error(got):
            return ((got.double() - x_reference.grad).norm() / x_reference.grad.norm()).item()

        assert relative_error(inputs["fused"].grad) <= relative_error(inputs["separate"].grad) * 1.05

    @pytest.mark.parametrize("activation", tuple(EXPERT_ACTIVATIONS))
    @pytest.mark.parametrize("recompute", [False, True])
    def test_accumulated_updates_and_checkpoint_keep_the_separate_parameters(self, activation, recompute):
        if get_accelerator().device_name() != "cuda" or not hasattr(torch, "_grouped_mm"):
            pytest.skip("needs CUDA with torch._grouped_mm")
        device = get_accelerator().current_device_name()
        generator = torch.Generator(device=device).manual_seed(8733)
        shape = dict(dim=256, hidden_dim=384, num_experts=4)
        settings = dict(use_grouped_mm=True,
                        disable_triton_grouped_mm=True,
                        activation=activation,
                        activation_alpha=1.5,
                        activation_limit=1.0)
        separate = GroupedExperts(**shape, **settings).to(device=device, dtype=torch.bfloat16)
        for weight in separate.parameters():
            nn.init.normal_(weight, std=0.06, generator=generator)
        fused = GroupedExperts(**shape, **settings, gate_up_impl="fused").to(device=device, dtype=torch.bfloat16)
        fused.load_state_dict(separate.state_dict())
        separate_optimizer = torch.optim.SGD(separate.parameters(), lr=0.01, momentum=0.9)
        fused_optimizer = torch.optim.SGD(fused.parameters(), lr=0.01, momentum=0.9)
        counts = torch.tensor([16, 0, 32, 16], device=device)

        for step in range(2):
            for _ in range(2):
                hidden = torch.randn((64, 256), device=device, dtype=torch.bfloat16, generator=generator)
                upstream = torch.randn(hidden.shape, device=device, dtype=hidden.dtype, generator=generator)
                expected = separate(hidden.clone().requires_grad_(True), counts)
                fused_hidden = hidden.clone().requires_grad_(True)
                actual = checkpoint(fused, fused_hidden, counts, use_reentrant=True) if recompute else fused(
                    fused_hidden, counts)
                _assert_bf16_gemm_close(actual, expected)
                actual.backward(upstream)
                expected.backward(upstream)
                for name in ("w1", "w2", "w3"):
                    _assert_bf16_gemm_close(getattr(fused, name).grad, getattr(separate, name).grad)
                    assert not getattr(fused, name).grad[1].any()
            separate_optimizer.step()
            fused_optimizer.step()
            for name in ("w1", "w2", "w3"):
                fused_weight, reference_weight = getattr(fused, name), getattr(separate, name)
                _assert_bf16_gemm_close(fused_weight, reference_weight)
                _assert_bf16_gemm_close(fused_optimizer.state[fused_weight]["momentum_buffer"],
                                        separate_optimizer.state[reference_weight]["momentum_buffer"])
            assert tuple(fused.state_dict()) == ("w1", "w2", "w3")
            separate_optimizer.zero_grad()
            fused_optimizer.zero_grad()

            if step == 0:
                # The next update must use reloaded separate parameters, not a cached concatenation or optimizer layout.
                serialized = io.BytesIO()
                torch.save({"experts": fused.state_dict(), "optimizer": fused_optimizer.state_dict()}, serialized)
                serialized.seek(0)
                state = torch.load(serialized, weights_only=True)
                fused = GroupedExperts(**shape, **settings, gate_up_impl="fused").to(device=device,
                                                                                     dtype=torch.bfloat16)
                fused.load_state_dict(state["experts"])
                for name in ("w1", "w2", "w3"):
                    torch.testing.assert_close(getattr(fused, name), state["experts"][name], rtol=0, atol=0)
                fused_optimizer = torch.optim.SGD(fused.parameters(), lr=0.01, momentum=0.9)
                fused_optimizer.load_state_dict(state["optimizer"])
                assert fused_optimizer.state_dict()["param_groups"] == state["optimizer"]["param_groups"]
                saved_parameter_ids = state["optimizer"]["param_groups"][0]["params"]
                for parameter, saved_id in zip(fused.parameters(), saved_parameter_ids):
                    torch.testing.assert_close(fused_optimizer.state[parameter]["momentum_buffer"],
                                               state["optimizer"]["state"][saved_id]["momentum_buffer"],
                                               rtol=0,
                                               atol=0)


def _grouped_mm_runs_on(device):
    try:
        torch._grouped_mm(torch.zeros(4, 16, device=device),
                          torch.zeros(1, 16, 8, device=device),
                          offs=torch.tensor([4], dtype=torch.int32, device=device))
    except (AttributeError, RuntimeError, NotImplementedError):
        return False
    return True


class TestDeferredExpertWeightGrad:
    """Deferred gradients obey the plain path's contract; only their computation schedule changes."""

    def _compare(self, device, dtype, activation, gate_up_impl, deferred, weighted=False):
        torch.manual_seed(0)
        kwargs = dict(dim=16,
                      hidden_dim=8,
                      num_experts=4,
                      use_grouped_mm=True,
                      disable_triton_grouped_mm=True,
                      activation=activation,
                      activation_alpha=1.5,
                      activation_limit=1.0,
                      gate_up_impl=gate_up_impl)
        plain = GroupedExperts(**kwargs)
        for weight in plain.parameters():
            nn.init.normal_(weight, std=0.4)
        overlapped = GroupedExperts(**kwargs)
        overlapped.load_state_dict(plain.state_dict())
        plain.to(device=device, dtype=dtype)
        overlapped.to(device=device, dtype=dtype)
        counts = torch.tensor([5, 0, 7, 12], device=device)
        x = torch.randn(24, 16, device=device, dtype=dtype)
        grad_out = torch.randn(24, 16, device=device, dtype=dtype)
        weights = torch.rand(24, device=device, dtype=torch.float32) if weighted else None
        weights_plain = None if weights is None else weights.clone().requires_grad_(True)
        weights_overlap = None if weights is None else weights.clone().requires_grad_(True)
        x_plain, x_overlapped = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
        out_plain = plain(x_plain, counts, row_weights=weights_plain)
        out_plain.backward(grad_out)
        slot = ExpertWeightGradSlot() if deferred else None
        out_overlapped = overlapped(x_overlapped, counts, slot, row_weights=weights_overlap)
        out_overlapped.backward(grad_out)
        if deferred:
            assert all(weight.grad is None for weight in overlapped.parameters())
            for weight, grad in zip((overlapped.w1, overlapped.w2, overlapped.w3), slot.run()):
                weight.grad = grad

        torch.testing.assert_close(out_overlapped, out_plain, rtol=0, atol=0)
        torch.testing.assert_close(x_overlapped.grad, x_plain.grad, rtol=0, atol=0)
        for name in ("w1", "w2", "w3"):
            torch.testing.assert_close(getattr(overlapped, name).grad, getattr(plain, name).grad, rtol=0, atol=0)
        if weighted:
            torch.testing.assert_close(weights_overlap.grad, weights_plain.grad, rtol=1e-4, atol=1e-5)
            assert weights_overlap.grad.dtype == torch.float32

    @pytest.mark.parametrize("activation", tuple(EXPERT_ACTIVATIONS))
    @pytest.mark.parametrize("gate_up_impl", ["separate", "fused"])
    def test_weighted_gradients_compose_with_deferral_on_cpu(self, activation, gate_up_impl):
        if not _grouped_mm_runs_on("cpu"):
            pytest.skip("this PyTorch build has no CPU torch._grouped_mm")
        for dtype in (torch.float32, torch.bfloat16):
            self._compare("cpu", dtype, activation, gate_up_impl, True, weighted=True)

    @pytest.mark.parametrize("activation", tuple(EXPERT_ACTIVATIONS))
    @pytest.mark.parametrize("gate_up_impl", ["separate", "fused"])
    def test_weighted_gradients_compose_with_deferral_on_cuda(self, activation, gate_up_impl):
        if get_accelerator().device_name() != "cuda" or not hasattr(torch, "_grouped_mm"):
            pytest.skip("needs CUDA with torch._grouped_mm")
        self._compare(get_accelerator().current_device_name(),
                      torch.bfloat16,
                      activation,
                      gate_up_impl,
                      True,
                      weighted=True)

    @pytest.mark.parametrize("deferred", [False, True])
    @pytest.mark.parametrize("gate_up_impl", ["separate", "fused"])
    @pytest.mark.parametrize("activation", tuple(EXPERT_ACTIVATIONS))
    def test_matches_the_plain_path_exactly_on_cpu(self, activation, gate_up_impl, deferred):
        if not _grouped_mm_runs_on("cpu"):
            pytest.skip("this PyTorch build has no CPU torch._grouped_mm")
        if EXPERT_ACTIVATIONS[activation].fused_fn is not None and is_triton_available():
            pytest.skip("with Triton installed, this form's grouped path needs CUDA tensors")
        for dtype in (torch.float32, torch.bfloat16):
            self._compare("cpu", dtype, activation, gate_up_impl, deferred)

    @pytest.mark.parametrize("gate_up_impl", ["separate", "fused"])
    @pytest.mark.parametrize("activation", tuple(EXPERT_ACTIVATIONS))
    def test_matches_the_plain_path_exactly_with_the_fused_kernels(self, activation, gate_up_impl):
        if get_accelerator().device_name() != "cuda" or not hasattr(torch, "_grouped_mm"):
            pytest.skip("needs CUDA with torch._grouped_mm")
        self._compare(get_accelerator().current_device_name(), torch.bfloat16, activation, gate_up_impl, True)

    @pytest.mark.parametrize("gate_up_impl", ["separate", "fused"])
    @pytest.mark.parametrize("trainable", [(False, False, False), (False, True, False), (True, False, False),
                                           (False, False, True)])
    def test_frozen_weight_gradients_are_not_computed(self, gate_up_impl, trainable, record_property):
        if get_accelerator().device_name() == "cuda":
            device, dtype = get_accelerator().current_device_name(), torch.bfloat16
        else:
            if not _grouped_mm_runs_on("cpu"):
                pytest.skip("this PyTorch build has no CPU torch._grouped_mm")
            device, dtype = "cpu", torch.float32
        torch.manual_seed(0)
        kwargs = dict(dim=16,
                      hidden_dim=8,
                      num_experts=3,
                      disable_triton_grouped_mm=True,
                      activation="geglu_tanh",
                      gate_up_impl=gate_up_impl)
        plain, overlapped = GroupedExperts(**kwargs), GroupedExperts(**kwargs)
        for weight in plain.parameters():
            nn.init.normal_(weight, std=0.4)
        overlapped.load_state_dict(plain.state_dict())
        for experts in (plain, overlapped):
            experts.to(device=device, dtype=dtype)
            for name, requires_grad in zip(("w1", "w2", "w3"), trainable):
                getattr(experts, name).requires_grad_(requires_grad)
        counts = torch.tensor([3, 0, 5], device=device)
        hidden = torch.randn(8, 16, device=device, dtype=dtype)
        grad_output = torch.randn_like(hidden)
        results, gemm_counts = [], []
        for experts in (plain, overlapped):
            inputs = hidden.clone().requires_grad_(True)
            slot = ExpertWeightGradSlot() if experts is overlapped else None
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
                output = experts(inputs, counts, weight_grad_slot=slot)
                output.backward(grad_output)
                if slot is not None:
                    for name, grad in zip(("w1", "w2", "w3"), slot.run()):
                        weight = getattr(experts, name)
                        assert (grad is None) == (not weight.requires_grad)
                        weight.grad = grad
            # Frozen gradients already match numerically; the regression is redundant GEMM work.
            gemm_counts.append(sum(event.count for event in profile.key_averages()
                                   if event.key == "aten::_grouped_mm"))
            results.append((output, inputs.grad))
        for actual, expected in zip(results[1], results[0]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for name in ("w1", "w2", "w3"):
            torch.testing.assert_close(getattr(overlapped, name).grad, getattr(plain, name).grad, rtol=0, atol=0)
        assert gemm_counts[0] > 0
        assert gemm_counts[1] == gemm_counts[0]
        record_property("serial_grouped_mm_count", gemm_counts[0])
        record_property("overlapped_grouped_mm_count", gemm_counts[1])

    @pytest.mark.parametrize("gate_up_impl", ["separate", "fused"])
    def test_create_graph_is_rejected(self, gate_up_impl):
        if not _grouped_mm_runs_on("cpu"):
            pytest.skip("this PyTorch build has no CPU torch._grouped_mm")
        experts = GroupedExperts(dim=16,
                                 hidden_dim=8,
                                 num_experts=1,
                                 disable_triton_grouped_mm=True,
                                 activation="geglu_tanh",
                                 gate_up_impl=gate_up_impl)
        for weight in experts.parameters():
            nn.init.normal_(weight, std=0.1)
        hidden = torch.ones((4, 16), requires_grad=True)
        output = experts(hidden, torch.tensor([4]), weight_grad_slot=ExpertWeightGradSlot())
        with pytest.raises(RuntimeError, match="second derivative"):
            torch.autograd.grad(output.sum(), hidden, create_graph=True)

    def test_slot_runs_once_after_the_expert_backward(self):
        slot = ExpertWeightGradSlot()
        with pytest.raises(RuntimeError, match="did not run before"):
            slot.run()
        slot.defer(lambda: (1, 2, 3))
        with pytest.raises(RuntimeError, match="deferred twice"):
            slot.defer(lambda: (1, 2, 3))
        assert slot.run() == (1, 2, 3)
        with pytest.raises(RuntimeError, match="did not run before"):
            slot.run()

    def test_deferring_needs_the_grouped_mm_path(self):
        experts = GroupedExperts(dim=8, hidden_dim=16, num_experts=2, use_grouped_mm=False)
        with pytest.raises(RuntimeError, match="torch._grouped_mm path"):
            experts(torch.randn(4, 8), torch.tensor([2, 2]), ExpertWeightGradSlot())


class TestDeferredDwStaging:
    """Staging moves the weight-gradient GEMMs to a later backward; what a window accumulates stays the plain path's."""

    # Rows each of four experts receives in successive backward passes. Expert 1 never receives any.
    VALID_COUNTS = [[5, 0, 7, 3], [2, 0, 1, 9], [4, 0, 6, 2], [1, 0, 3, 5], [6, 0, 2, 4]]

    def _device_and_dtype(self):
        if get_accelerator().device_name() == "cuda":
            if not hasattr(torch, "_grouped_mm") or get_accelerator().prefer_triton_grouped_mm():
                pytest.skip("this device does not run the experts as torch._grouped_mm")
            return get_accelerator().current_device_name(), torch.bfloat16
        if not _grouped_mm_runs_on("cpu"):
            pytest.skip("this PyTorch build has no CPU torch._grouped_mm")
        return "cpu", torch.float32

    def _experts_pair(self, device, dtype, gate_up_impl, trainable=(True, True, True)):
        torch.manual_seed(0)
        kwargs = dict(dim=16,
                      hidden_dim=8,
                      num_experts=4,
                      disable_triton_grouped_mm=True,
                      activation="geglu_tanh",
                      gate_up_impl=gate_up_impl)
        plain, staged = GroupedExperts(**kwargs), GroupedExperts(**kwargs)
        for weight in plain.parameters():
            nn.init.normal_(weight, std=0.4)
        staged.load_state_dict(plain.state_dict())
        for experts in (plain, staged):
            experts.to(device=device, dtype=dtype)
            for name, requires_grad in zip(("w1", "w2", "w3"), trainable):
                getattr(experts, name).requires_grad_(requires_grad)
        return plain, staged

    def _backward_inputs(self, device, dtype, padded, min_rows=0):
        """Per backward: rows, their output gradient, rows per group, and valid rows per group when padded.

        Padded groups are laid out as the AutoEP layer lays them out: at least one alignment unit per expert,
        with zero rows and zero output gradient behind each expert's valid rows.
        """
        generator = torch.Generator().manual_seed(1)
        inputs = []
        for valid in self.VALID_COUNTS:
            valid = [max(count, min_rows) for count in valid]
            group = [max(8, -(-count // 8) * 8) for count in valid] if padded else valid
            is_valid = torch.cat(
                [torch.arange(group_rows) < valid_rows for group_rows, valid_rows in zip(group, valid)]).unsqueeze(1)
            x = torch.randn(sum(group), 16, generator=generator) * is_valid
            grad_out = torch.randn(sum(group), 16, generator=generator) * is_valid
            valid_counts = torch.tensor(valid, device=device) if padded else None
            inputs.append((x.to(device, dtype), grad_out.to(device, dtype), torch.tensor(group,
                                                                                         device=device), valid_counts))
        return inputs

    def _assert_weight_grads_match(self, staged, plain):
        for name in ("w1", "w2", "w3"):
            actual, expected = getattr(staged, name).grad, getattr(plain, name).grad
            if expected is None:
                assert actual is None, name
            elif expected.dtype == torch.bfloat16:
                _assert_bf16_gemm_close(actual, expected)
            else:
                # One GEMM over the staged rows adds the same products in another order.
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5, msg=name)

    # (flush_period, rows_per_expert): periodic flushes; only the closing flush; an automatically sized buffer;
    # a buffer one expert overflows in the third backward; one too small for the first two backward passes.
    @pytest.mark.parametrize("flush_period,rows_per_expert", [(2, 64), (100, 64), (100, 0), (100, 12), (100, 6)])
    @pytest.mark.parametrize("padded", [False, True])
    @pytest.mark.parametrize("gate_up_impl", ["separate", "fused"])
    def test_a_window_accumulates_the_plain_weight_gradients(self, gate_up_impl, padded, flush_period,
                                                             rows_per_expert):
        device, dtype = self._device_and_dtype()
        # The CUDA grouped GEMM cannot run a group without rows, so there the plain path can only leave an expert
        # empty in the padded layout.
        has_empty_expert = padded or device == "cpu"
        plain, staged = self._experts_pair(device, dtype, gate_up_impl)
        staging = MoeDeferredDwStaging(4, flush_period, rows_per_expert)
        backward_inputs = self._backward_inputs(device, dtype, padded, min_rows=0 if has_empty_expert else 1)
        for index, (x, grad_out, counts, valid_counts) in enumerate(backward_inputs):
            x_plain, x_staged = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
            plain(x_plain, counts).backward(grad_out)
            # The caller sets this for the backward that closes the window.
            staging.flush_on_stage = index == len(backward_inputs) - 1
            output = staged(x_staged, counts, dw_staging=staging, num_valid_tokens_per_expert=valid_counts)
            output.backward(grad_out)
            torch.testing.assert_close(x_staged.grad, x_plain.grad, rtol=0, atol=0)

        assert not staging.has_staged_rows
        self._assert_weight_grads_match(staged, plain)
        if has_empty_expert:
            # An expert no backward routed a row to gets a gradient of exactly zero, not an undefined one.
            for weight in staged.parameters():
                assert torch.count_nonzero(weight.grad[1]) == 0

    def test_only_a_backward_that_closes_a_period_returns_weight_gradients(self):
        device, dtype = self._device_and_dtype()
        plain, staged = self._experts_pair(device, dtype, "separate")
        staging = MoeDeferredDwStaging(4, flush_period=3, rows_per_expert=10)
        backward_inputs = self._backward_inputs(device, dtype, padded=True)

        def backward(experts, index, **staging_kwargs):
            x, grad_out, counts, valid_counts = backward_inputs[index]
            if staging_kwargs:
                staging_kwargs["num_valid_tokens_per_expert"] = valid_counts
            experts(x.clone().requires_grad_(True), counts, **staging_kwargs).backward(grad_out)

        backward(staged, 0, dw_staging=staging)
        assert all(weight.grad is None for weight in staged.parameters())
        assert staging.has_staged_rows

        # Expert 2 holds 7 rows and receives 6 more, which empties the buffer early. Ranks that hold replicas of
        # these experts route other rows and reduce a gradient in the backward that returns it, so a full buffer
        # must not make this backward return one.
        backward(staged, 2, dw_staging=staging)
        assert staging.num_overflow_flushes == 1
        assert all(weight.grad is None for weight in staged.parameters())
        assert staging.has_staged_rows

        # The early flush does not move the period: the third backward closes it, for all three.
        backward(staged, 3, dw_staging=staging)
        for index in (0, 2, 3):
            backward(plain, index)
        self._assert_weight_grads_match(staged, plain)
        assert not staging.has_staged_rows

    def test_a_period_without_rows_still_returns_a_gradient(self):
        device, dtype = self._device_and_dtype()
        _, staged = self._experts_pair(device, dtype, "separate")
        staging = MoeDeferredDwStaging(4, flush_period=2)
        x, grad_out, counts, _ = self._backward_inputs(device, dtype, padded=True)[0]
        # Every row is alignment padding: none of this rank's experts was routed a token.
        staging_kwargs = dict(dw_staging=staging, num_valid_tokens_per_expert=torch.zeros_like(counts))
        for _ in range(2):
            staged(torch.zeros_like(x), counts, **staging_kwargs).backward(torch.zeros_like(grad_out))
        # A replica of these experts that did receive rows returns a gradient now, and reduces it against this one.
        for weight in staged.parameters():
            assert weight.grad is not None
            assert torch.count_nonzero(weight.grad) == 0

    def test_released_weights_are_not_kept_allocated_for_the_backward(self):
        from torch.multiprocessing.reductions import StorageWeakRef

        device, dtype = self._device_and_dtype()
        plain, staged = self._experts_pair(device, dtype, "separate")
        weights = (staged.w1, staged.w2, staged.w3)
        values = [weight.data.clone() for weight in weights]
        gathered = [StorageWeakRef(weight.data.untyped_storage()) for weight in weights]
        x, grad_out, counts, valid_counts = self._backward_inputs(device, dtype, padded=True)[0]
        staging = MoeDeferredDwStaging(4, flush_period=2)
        staging.flush_on_stage = True

        output = staged(x, counts, dw_staging=staging, num_valid_tokens_per_expert=valid_counts)
        # ZeRO-3 releases a module's gathered weights when its forward returns. A weight the graph still held
        # would stay allocated in every layer until its backward runs.
        for weight in weights:
            weight.data = torch.empty(0, device=device, dtype=dtype)
        assert all(storage.expired() for storage in gathered)

        # ZeRO-3 gathers them again for the backward, into another allocation.
        for weight, value in zip(weights, values):
            weight.data = value
        output.backward(grad_out)
        plain(x, counts).backward(grad_out)
        self._assert_weight_grads_match(staged, plain)

    @pytest.mark.parametrize("gate_up_impl", ["separate", "fused"])
    @pytest.mark.parametrize("trainable", [(False, True, True), (True, False, True), (True, True, False),
                                           (False, False, False)])
    def test_frozen_weights_get_no_gradient(self, gate_up_impl, trainable):
        device, dtype = self._device_and_dtype()
        plain, staged = self._experts_pair(device, dtype, gate_up_impl, trainable)
        staging = MoeDeferredDwStaging(4, flush_period=2)
        for x, grad_out, counts, valid_counts in self._backward_inputs(device, dtype, padded=True)[:2]:
            x_plain, x_staged = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
            plain(x_plain, counts).backward(grad_out)
            staged(x_staged, counts, dw_staging=staging, num_valid_tokens_per_expert=valid_counts).backward(grad_out)
            torch.testing.assert_close(x_staged.grad, x_plain.grad, rtol=0, atol=0)
        assert not staging.has_staged_rows
        self._assert_weight_grads_match(staged, plain)

    def test_unfreezing_a_weight_with_rows_staged_is_rejected(self):
        device, dtype = self._device_and_dtype()
        _, staged = self._experts_pair(device, dtype, "separate", trainable=(True, False, True))
        staging = MoeDeferredDwStaging(4, flush_period=3)
        x, grad_out, counts, valid_counts = self._backward_inputs(device, dtype, padded=True)[0]
        staging_kwargs = dict(dw_staging=staging, num_valid_tokens_per_expert=valid_counts)
        staged(x, counts, **staging_kwargs).backward(grad_out)
        # The rows already staged would get a w2 gradient that their own backward did not ask for.
        staged.w2.requires_grad_(True)
        with pytest.raises(RuntimeError, match="were staged"):
            staged(x, counts, **staging_kwargs).backward(grad_out)

    def test_staging_needs_the_grouped_mm_path_and_no_slot(self):
        staging = MoeDeferredDwStaging(2, flush_period=2)
        experts = GroupedExperts(dim=8, hidden_dim=16, num_experts=2, use_grouped_mm=False)
        with pytest.raises(RuntimeError, match="torch._grouped_mm path"):
            experts(torch.randn(4, 8), torch.tensor([2, 2]), dw_staging=staging)
        if not hasattr(torch, "_grouped_mm"):
            pytest.skip("this PyTorch build has no torch._grouped_mm")
        experts = GroupedExperts(dim=8, hidden_dim=16, num_experts=2, disable_triton_grouped_mm=True)
        with pytest.raises(RuntimeError, match="not both"):
            experts(torch.randn(4, 8), torch.tensor([2, 2]), ExpertWeightGradSlot(), dw_staging=staging)

    @pytest.mark.parametrize("staged", [False, True])
    @pytest.mark.parametrize("gate_up_impl", ["separate", "fused"])
    def test_weights_inside_a_flat_buffer_run(self, gate_up_impl, staged):
        device, dtype = self._device_and_dtype()
        plain, in_buffer = self._experts_pair(device, dtype, gate_up_impl)
        # ZeRO-3 hands the module its weights as slices of one gathered buffer, which need not start at the
        # 16-byte boundary the CUDA grouped GEMM requires of its operands.
        weights = (in_buffer.w1, in_buffer.w2, in_buffer.w3)
        flat = torch.empty(sum(weight.numel() + 1 for weight in weights), device=device, dtype=dtype)
        offset = 0
        for weight in weights:
            offset += 1
            gathered = flat.narrow(0, offset, weight.numel()).view(weight.shape)
            gathered.copy_(weight.data)
            weight.data = gathered
            offset += weight.numel()
        x, grad_out, counts, valid_counts = self._backward_inputs(device, dtype, padded=True)[0]
        staging_kwargs = {}
        if staged:
            staging = MoeDeferredDwStaging(4, flush_period=2)
            staging.flush_on_stage = True
            staging_kwargs = dict(dw_staging=staging, num_valid_tokens_per_expert=valid_counts)
        x_plain, x_in_buffer = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
        plain(x_plain, counts).backward(grad_out)
        in_buffer(x_in_buffer, counts, **staging_kwargs).backward(grad_out)
        torch.testing.assert_close(x_in_buffer.grad, x_plain.grad, rtol=0, atol=0)
        self._assert_weight_grads_match(in_buffer, plain)

    def test_settings_are_validated(self, monkeypatch):

        def validate(zero_stage=1, tp_size=1, **settings):
            config = parse_autoep_config({"enabled": True, "autoep_size": 2, **settings})
            validate_autoep_config(config, 2 * tp_size, 1, tp_size, 1, zero_stage=zero_stage)

        assert parse_autoep_config({"enabled": True}).deferred_dw_flush_period == 1
        for stage in (0, 1, 2, 3):
            validate(deferred_dw_flush_period=4, deferred_dw_rows_per_expert=256, zero_stage=stage)
        for period in (0, 1.5, True, "4"):
            with pytest.raises(ValueError, match="deferred_dw_flush_period must be a positive integer"):
                validate(deferred_dw_flush_period=period)
        for rows in (-1, 2.0, True):
            with pytest.raises(ValueError, match="deferred_dw_rows_per_expert must be a non-negative integer"):
                validate(deferred_dw_flush_period=4, deferred_dw_rows_per_expert=rows)
        with pytest.raises(ValueError, match="Set deferred_dw_flush_period"):
            validate(deferred_dw_rows_per_expert=256)
        with pytest.raises(ValueError, match="sequential expert loop"):
            validate(deferred_dw_flush_period=4, use_grouped_mm=False)
        with pytest.raises(ValueError, match="Enable one of them"):
            validate(deferred_dw_flush_period=4,
                     overlap_weight_grad=True,
                     comm_backend="deepep",
                     comm_max_tokens_per_rank=64)

        monkeypatch.setattr(type(get_accelerator()), "prefer_triton_grouped_mm", lambda self: True)
        model = _custom_pattern_model()
        auto_ep = AutoEP(
            model, _runtime_config(moe_layer_pattern=MOE_PATTERN, use_grouped_mm=True, deferred_dw_flush_period=4))
        [spec] = auto_ep.ep_parser()
        with pytest.raises(ValueError, match="disable_triton_grouped_mm=true"):
            auto_ep.replace_moe_layer(spec, ep_size=1, ep_rank=0)

    @pytest.mark.parametrize("unsupported,message", [("unmanaged_accumulation", "managed_gradient_accumulation=true"),
                                                     ("zenflow", "ZenFlow"), ("deepcompile", "DeepCompile")])
    def test_engine_rejects_modes_that_read_gradients_before_the_flush(self, monkeypatch, unsupported, message):
        from deepspeed.runtime import engine as engine_module

        config = parse_autoep_config({"enabled": True, "autoep_size": 2, "deferred_dw_flush_period": 4})
        shell = SimpleNamespace(_config=SimpleNamespace(expert_parallel_config=config),
                                mpu=None,
                                autotp_size=lambda: 1,
                                _autoep_sequence_parallel_world_size=lambda: 1,
                                zero_optimization_stage=lambda: 1,
                                managed_gradient_accumulation=lambda: unsupported != "unmanaged_accumulation",
                                zenflow_config=lambda: object() if unsupported == "zenflow" else None,
                                is_deepcompile_enabled=lambda: unsupported == "deepcompile")
        monkeypatch.setattr(engine_module.dist, "get_world_size", lambda: 2)
        with pytest.raises(ValueError, match=message):
            engine_module.DeepSpeedEngine._configure_expert_parallel(shell, nn.Identity())


class TestPresetAndConfig:

    def test_builtin_presets_name_their_form(self):
        # MiniMax-M3 experts use the clamped GPT-OSS form; every other family with a preset gates
        # with silu (transformers hidden_act="silu").
        for name, preset in PRESET_MODELS.items():
            assert preset.expert_activation == ("swiglu_oai" if name == "minimax_m3" else "swiglu"), name

    def test_config_key_reaches_custom_preset_and_overrides_builtin(self):
        config = parse_autoep_config({
            "enabled": True,
            "autoep_size": 1,
            "moe_layer_pattern": MOE_PATTERN,
            "expert_activation": "swiglu_oai"
        })
        [(name, preset)] = resolve_preset_candidates(config, None)
        assert name == "custom"
        assert preset.expert_activation == "swiglu_oai"

        default = parse_autoep_config({"enabled": True, "autoep_size": 1, "moe_layer_pattern": MOE_PATTERN})
        assert resolve_preset_candidates(default, None)[0][1].expert_activation == "swiglu"

        override = parse_autoep_config({
            "enabled": True,
            "autoep_size": 1,
            "preset_model": "mixtral",
            "expert_activation": "swiglu_oai"
        })
        assert resolve_preset_candidates(override, None)[0][1].expert_activation == "swiglu_oai"
        assert PRESET_MODELS["mixtral"].expert_activation == "swiglu"  # the registered preset is untouched


class TestExpertActivationDetection:

    def test_plain_model_is_unchanged(self):
        model = _custom_pattern_model()
        auto_ep = AutoEP(model, _runtime_config(moe_layer_pattern=MOE_PATTERN))
        [spec] = auto_ep.ep_parser()
        assert spec.expert_activation == "swiglu"
        auto_ep.replace_moe_layer(spec, ep_size=1, ep_rank=0)
        assert model.model.layers[0].mlp.experts.activation == "swiglu"

    @pytest.mark.parametrize("attrs", [{"swiglu_limit": 7.0, "swiglu_alpha": 1.702}, {"limit": 7.0, "alpha": 1.702}])
    def test_clamped_model_with_plain_preset_is_rejected(self, attrs):
        auto_ep = AutoEP(_custom_pattern_model(**attrs), _runtime_config(moe_layer_pattern=MOE_PATTERN))
        with pytest.raises(ValueError, match="clamp their SwiGLU"):
            auto_ep.ep_parser()

    def test_limit_on_the_model_config_is_detected(self):
        model = _custom_pattern_model()
        model.config.swiglu_limit = 7.0
        with pytest.raises(ValueError, match="clamp their SwiGLU"):
            AutoEP(model, _runtime_config(moe_layer_pattern=MOE_PATTERN)).ep_parser()

    def test_explicit_choice_is_kept(self):
        model = _custom_pattern_model(swiglu_limit=7.0)
        auto_ep = AutoEP(model, _runtime_config(moe_layer_pattern=MOE_PATTERN, expert_activation="swiglu"))
        [spec] = auto_ep.ep_parser()
        assert spec.expert_activation == "swiglu"

    def test_alpha_and_limit_come_from_the_model(self):
        model = _custom_pattern_model(swiglu_limit=5.0, swiglu_alpha=1.25)
        auto_ep = AutoEP(model, _runtime_config(moe_layer_pattern=MOE_PATTERN, expert_activation="swiglu_oai"))
        [spec] = auto_ep.ep_parser()
        assert (spec.expert_activation, spec.expert_activation_alpha, spec.expert_activation_limit) == ("swiglu_oai",
                                                                                                        1.25, 5.0)
        auto_ep.replace_moe_layer(spec, ep_size=1, ep_rank=0)
        experts = model.model.layers[0].mlp.experts
        assert (experts.activation, experts.activation_alpha, experts.activation_limit) == ("swiglu_oai", 1.25, 5.0)

    def test_limit_without_alpha_as_in_deepseek_v4(self):
        # DeepSeek-V4: `limit` on the experts module, `swiglu_limit` on the config, no alpha anywhere.
        def build():
            model = _custom_pattern_model(limit=10.0)
            model.config.swiglu_limit = 10.0
            return model

        with pytest.raises(ValueError, match="swiglu_clamped"):
            AutoEP(build(), _runtime_config(moe_layer_pattern=MOE_PATTERN)).ep_parser()

        auto_ep = AutoEP(build(), _runtime_config(moe_layer_pattern=MOE_PATTERN, expert_activation="swiglu_clamped"))
        [spec] = auto_ep.ep_parser()
        assert (spec.expert_activation, spec.expert_activation_limit) == ("swiglu_clamped", 10.0)

    def test_gelu_gated_experts_with_plain_preset_are_rejected(self):
        # Gemma-4 experts carry act_fn = gelu_pytorch_tanh, and no clamp. With the plain preset the
        # replacement would compute silu(gate) * up.
        model = _custom_pattern_model(act_fn=nn.GELU(approximate="tanh"))
        with pytest.raises(ValueError, match="matches geglu_tanh"):
            AutoEP(model, _runtime_config(moe_layer_pattern=MOE_PATTERN)).ep_parser()

        auto_ep = AutoEP(model, _runtime_config(moe_layer_pattern=MOE_PATTERN, expert_activation="geglu_tanh"))
        [spec] = auto_ep.ep_parser()
        assert spec.expert_activation == "geglu_tanh"
        auto_ep.replace_moe_layer(spec, ep_size=1, ep_rank=0)
        assert model.model.layers[0].mlp.experts.activation == "geglu_tanh"

    def test_silu_gated_experts_pass_the_check(self):
        model = _custom_pattern_model(act_fn=nn.SiLU())
        [spec] = AutoEP(model, _runtime_config(moe_layer_pattern=MOE_PATTERN)).ep_parser()
        assert spec.expert_activation == "swiglu"

    def test_unregistered_act_fn_is_rejected_unless_chosen(self):
        model = _custom_pattern_model(act_fn=nn.Tanh())
        with pytest.raises(ValueError, match="none of the registered forms"):
            AutoEP(model, _runtime_config(moe_layer_pattern=MOE_PATTERN)).ep_parser()

        auto_ep = AutoEP(model, _runtime_config(moe_layer_pattern=MOE_PATTERN, expert_activation="swiglu"))
        [spec] = auto_ep.ep_parser()
        assert spec.expert_activation == "swiglu"


class TestMiniMaxM3Block:
    """A real MiniMaxM3VLSparseMoeBlock through the preset (found from the model type, no config keys)
    and through the custom pattern, which is how a clamped-form model runs before it has a preset."""

    def _tiny_model(self, std):
        modeling = pytest.importorskip("transformers.models.minimax_m3_vl.modeling_minimax_m3_vl",
                                       reason="MiniMax-M3 needs Transformers >= 5.15")
        from transformers.models.minimax_m3_vl.configuration_minimax_m3_vl import MiniMaxM3VLTextConfig

        torch.manual_seed(0)
        config = MiniMaxM3VLTextConfig(hidden_size=64,
                                       intermediate_size=128,
                                       shared_intermediate_size=128,
                                       dense_intermediate_size=128,
                                       num_hidden_layers=1,
                                       num_attention_heads=4,
                                       num_key_value_heads=2,
                                       head_dim=16,
                                       num_local_experts=8,
                                       num_experts_per_tok=2,
                                       vocab_size=128,
                                       bos_token_id=1,
                                       eos_token_id=2)

        class Layer(nn.Module):

            def __init__(self):
                super().__init__()
                self.mlp = modeling.MiniMaxM3VLSparseMoeBlock(config)

        class Tiny(nn.Module):

            def __init__(self):
                super().__init__()
                self.config = config
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([Layer()])

        model = Tiny()
        for param in model.parameters():  # the experts are created with torch.empty
            nn.init.normal_(param, std=std)
        return model

    def _model_for(self, route, std):
        model = self._tiny_model(std)
        if route == "custom_pattern":
            # A model type with a preset is matched to it before the custom pattern is considered, so
            # the custom route is only reachable for a model type AutoEP does not know yet.
            model.config.model_type = "no_preset_for_this_type"
        return model

    def _config(self, route, **kwargs):
        if route == "preset":
            return _runtime_config(**kwargs)
        return _runtime_config(moe_layer_pattern=MOE_PATTERN,
                               score_func="sigmoid",
                               score_apply="post",
                               route_norm=True,
                               has_shared_experts=True,
                               shared_experts_pattern="shared_experts",
                               **kwargs)

    def test_custom_pattern_without_the_key_is_refused(self):
        auto_ep = AutoEP(self._model_for("custom_pattern", 0.02), self._config("custom_pattern"))
        with pytest.raises(ValueError, match="clamp their SwiGLU"):
            auto_ep.ep_parser()

    @pytest.mark.parametrize("std", [0.02, 0.5])  # 0.5 pushes pre-activations past the clamp limit
    @pytest.mark.parametrize("route", ["preset", "custom_pattern"])
    def test_replaced_block_matches_hf_block(self, route, std):
        model = self._model_for(route, std)
        reference = copy.deepcopy(model.model.layers[0].mlp)

        keys = {} if route == "preset" else {"expert_activation": "swiglu_oai"}
        auto_ep = AutoEP(model, self._config(route, **keys))
        [spec] = auto_ep.ep_parser()
        assert spec.model_family == ("minimax_m3" if route == "preset" else "custom")
        assert (spec.expert_activation, spec.expert_activation_alpha, spec.expert_activation_limit) == ("swiglu_oai",
                                                                                                        1.702, 7.0)
        auto_ep.replace_moe_layer(spec, ep_size=1, ep_rank=0)
        replaced = model.model.layers[0].mlp
        assert isinstance(replaced, AutoEPMoELayer)

        x = torch.randn(2, 16, model.config.hidden_size, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        out, out_ref = replaced(x), reference(x_ref)
        out = out[0] if isinstance(out, tuple) else out
        out_ref = out_ref[0] if isinstance(out_ref, tuple) else out_ref

        torch.testing.assert_close(out, out_ref, rtol=1e-4, atol=1e-5 * out_ref.abs().mean().item())
        out.sum().backward()
        out_ref.sum().backward()
        torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-4, atol=1e-5 * x_ref.grad.abs().mean().item())
