# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Numerical parity between the DeepEP transport and the collective one.

Both backends move the same tokens to the same experts and reduce the same
weighted sum, so a step run through either must produce the same activations
and the same gradients. Only the route differs.

This is the test that catches a transport which silently drops something. The
routing weights were once handed to DeepEP's combine, which transports and
reduces them but does not multiply the rows by them, so expert outputs came
back summed but unweighted. Nothing raised, the loss still fell, and every
mock-level test still passed; only comparing the two paths' numbers exposes it.

Requires GPUs and a DeepEP build, so it is opt-in.
"""

import contextlib
import functools
from unittest import mock

import pytest
import torch
from torch.utils.checkpoint import checkpoint

import deepspeed
import deepspeed.comm as dist
from deepspeed.module_inject import auto_ep_layer
from deepspeed.module_inject.auto_ep_comm import DeepEPExchange, destroy_exchanges
from deepspeed.module_inject.auto_ep_layer import AutoEPMoELayer
from deepspeed.ops.triton_ops import autoep_fused_token_ops as fused_ops
from deepspeed.utils import safe_get_full_fp32_param, safe_get_full_grad

from unit.common import DistributedTest
from unit.v1.moe.autoep_test_utils import (
    MockMoETransformer,
    engine_input_dtype,
    make_autoep_config,
    seed_everything,
    skip_unless_h100_tests_enabled,
)

# DeepEP combine vectorizes one 16-byte element per warp lane.
HIDDEN_SIZE = 256
INTERMEDIATE_SIZE = 128
SEQ_LEN = 8


def _deepep_available() -> bool:
    try:
        import deep_ep  # noqa: F401
    except Exception:
        return False
    return True


def _skip_unless_fused_row_weighting_enabled(reason):
    skip_unless_h100_tests_enabled(reason)
    if not fused_ops.is_available():
        pytest.skip("fused row weighting needs CUDA and Triton")


@contextlib.contextmanager
def _eager_weight_gradient_summation_order():
    """Sum the fused weight gradient in eager's order, leaving the rest of the fused path as it is.

    Fused and eager form the same FP32 products for the weight gradient and differ only in the order they sum
    them, and neither order is more accurate (test_fused_row_weighting_weight_gradient_is_as_accurate_as_eager
    checks the fused one against FP64). These comparisons repeat bit-for-bit, while Adam can amplify a
    near-zero gradient sign change into a learning-rate-scale update difference. Matching only that order
    keeps the fused forward, row gradient, routing and optimizer plumbing under the full comparison.
    """
    fused_backward = fused_ops._FusedRowWeighting.backward

    def backward(ctx, grad_output):
        grad_rows, _ = fused_backward(ctx, grad_output)
        rows, weights = ctx.saved_tensors
        grad_weights = (grad_output.float() * rows.float()).sum_to_size(weights.shape)
        return grad_rows, grad_weights

    with mock.patch.object(fused_ops._FusedRowWeighting, "backward", staticmethod(backward)):
        yield


def _install_legacy_deepep_prep(engine):
    """Reproduce the pre-cleanup work without changing DeepEP mathematics."""
    for module in engine.module.modules():
        if not isinstance(module, AutoEPMoELayer):
            continue
        deepep_route = module._deepep_route

        @functools.wraps(deepep_route)
        def legacy_deepep_route(tokens, ro, *, _module=module, _deepep_route=deepep_route):
            token_indices_sorted = torch.argsort(ro.selected_experts.view(-1), stable=True)
            top_scores_sorted = ro.top_scores.view(-1)[token_indices_sorted]
            ro.selected_experts.reshape(-1).index_select(0, token_indices_sorted)
            routed_input = tokens[token_indices_sorted // _module.top_k]
            auto_ep_layer.apply_scores_before_experts_if_enabled(routed_input,
                                                                 top_scores_sorted,
                                                                 score_apply=_module.score_apply)
            auto_ep_layer.compute_split_plan(
                selected_experts=ro.selected_experts,
                num_experts=_module.num_experts,
                ep_size=_module.ep_size,
                num_local_experts=_module.num_local_experts,
                ep_group=_module.ep_group,
                num_tokens_per_expert=ro.num_tokens_per_expert,
            )
            return _deepep_route(tokens, ro)

        module._deepep_route = legacy_deepep_route


def _install_skewed_routing(engine):
    for module in engine.module.modules():
        if not isinstance(module, AutoEPMoELayer):
            continue
        router = module.router

        def skewed_forward(hidden_states, _expert_bias, *, _router=router):
            logits = _router.gate(hidden_states)
            scores = torch.softmax(logits.float(), dim=-1).to(hidden_states.dtype)
            pattern = torch.tensor([[1, 0], [1, 0], [2, 0], [1, 2]], dtype=torch.long, device=hidden_states.device)
            selected_experts = pattern.repeat((hidden_states.shape[0] + pattern.shape[0] - 1) // pattern.shape[0],
                                              1)[:hidden_states.shape[0]]
            top_scores = scores.gather(1, selected_experts)
            top_scores = top_scores / top_scores.sum(dim=-1, keepdim=True)
            counts = torch.bincount(selected_experts.flatten(), minlength=_router.num_experts).to(torch.int32)
            return top_scores, selected_experts, counts

        router.forward = skewed_forward


def _checkpoint_autoep_layers(engine, *, use_reentrant=False, nested=False):
    for module in engine.module.modules():
        if isinstance(module, AutoEPMoELayer):
            if nested:
                inner = functools.partial(checkpoint, module.forward, use_reentrant=False)
                module.forward = functools.partial(checkpoint, inner, use_reentrant=True)
            else:
                module.forward = functools.partial(checkpoint, module.forward, use_reentrant=use_reentrant)


@contextlib.contextmanager
def _count_deepep_combines():
    """Counts forward combines; the backward of a dispatch combines through combine_with_weight_grad."""
    counts = {"combine": 0}
    original = DeepEPExchange.combine

    def counted(exchange, rows, handle):
        counts["combine"] += 1
        return original(exchange, rows, handle)

    with mock.patch.object(DeepEPExchange, "combine", counted):
        yield counts


def _checkpoint_decoder_layers(engine):
    """Hugging Face per-layer gradient checkpointing: each decoder layer checkpoints its own block, reentrantly."""
    model = engine.module
    for layer in model.model.layers:
        layer.gradient_checkpointing = True
        layer._gradient_checkpointing_func = functools.partial(checkpoint, use_reentrant=True)

    def block(layer, x):
        residual = x
        x = layer.input_layernorm(x)
        x, _ = layer.self_attn(x, x, x)
        x = residual + x
        residual = x
        x = layer.post_attention_layernorm(x)
        return residual + layer.mlp(x)

    def forward(x):
        for layer in model.model.layers:
            x = layer._gradient_checkpointing_func(block, layer, x)
        return model.lm_head(x)

    model.forward = forward


def _count_autoep_layer_forwards(engine):
    forward_counts = {}
    for name, module in engine.module.named_modules():
        if not isinstance(module, AutoEPMoELayer):
            continue
        forward_counts[name] = 0
        original_forward = module.forward

        @functools.wraps(original_forward)
        def counted_forward(*args, _name=name, _forward=original_forward, **kwargs):
            forward_counts[_name] += 1
            return _forward(*args, **kwargs)

        module.forward = counted_forward
    return forward_counts


def _snapshot_fp32_parameters(engine):
    optimizer = engine.optimizer
    master_parameters = {}
    # Stage-0 low-precision wrappers do not expose the safe_get parameter mapping.
    if hasattr(optimizer, "fp16_groups"):
        state = optimizer.state_dict()
        for index, parameters in enumerate(optimizer.fp16_groups):
            if "fp32_groups_flat" in state:
                master_group = engine.unflatten(state["fp32_groups_flat"][index], parameters)
            else:
                assert "fp32_groups" in state, "Expected FP32 master parameters in optimizer state_dict"
                master_group = state["fp32_groups"][index]
            assert len(master_group) == len(parameters), "FP32 master parameter group does not match model parameters"
            master_parameters.update(zip(parameters, master_group))

    snapshot = {}
    for name, parameter in engine.module.named_parameters():
        full_parameter = master_parameters.get(parameter)
        if full_parameter is None:
            full_parameter = safe_get_full_fp32_param(parameter)
        assert full_parameter is not None, f"Expected FP32 master parameter for {name}"
        assert full_parameter.dtype == torch.float32, f"Expected FP32 master parameter dtype for {name}"
        snapshot[name] = full_parameter.detach().cpu().clone()
    return snapshot


def _build_test_engine(backend,
                       ep_size,
                       seed,
                       *,
                       row_weighting_impl="auto",
                       score_apply=None,
                       skip_recompute_combine=False,
                       zero_stage=1,
                       **expert_parallel):
    seed_everything(seed)

    config = make_autoep_config(ep_size=ep_size)
    # Pinned, because make_autoep_config prefers fp16 wherever it is available
    # and DeepEP dispatches bfloat16 only. Both backends have to run the same
    # dtype anyway for the comparison to mean anything.
    config.pop("fp16", None)
    config["bf16"] = {"enabled": True}
    config["zero_optimization"]["stage"] = zero_stage
    config["expert_parallel"]["comm_backend"] = backend
    if row_weighting_impl != "auto":
        # The original cleanup/legacy comparisons keep the fixture's lr=1e-4. Only the new eager/fused
        # comparisons need a first-step update above the existing parameter-delta atol=5e-4.
        config["optimizer"]["params"]["lr"] = 1e-2
        config["expert_parallel"]["row_weighting_impl"] = row_weighting_impl
    if score_apply is not None:
        config["expert_parallel"]["score_apply"] = score_apply
    config["expert_parallel"].update(expert_parallel)
    if skip_recompute_combine:
        config["expert_parallel"]["skip_recompute_combine"] = True
    if backend == "deepep":
        # Sized explicitly rather than from the first batch, so both backends
        # see identical shapes whatever that batch turns out to be.
        config["expert_parallel"]["comm_max_tokens_per_rank"] = 512

    model = MockMoETransformer(hidden_size=HIDDEN_SIZE, intermediate_size=INTERMEDIATE_SIZE)
    # Mock experts start from unscaled N(0, 1) tensors, unlike the linear
    # layers around them. Scale each projection by its fan-in so two MoE layers
    # do not amplify BF16 reduction-order differences into outputs in the
    # thousands.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("experts.gate_up_proj"):
                parameter.mul_(HIDDEN_SIZE**-0.5)
            elif name.endswith("experts.down_proj"):
                parameter.mul_(INTERMEDIATE_SIZE**-0.5)
    engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
    return engine


def _run_one_step(backend,
                  ep_size,
                  seed,
                  *,
                  cleanup=True,
                  activation_checkpointing=False,
                  reentrant_checkpointing=False,
                  nested_checkpointing=False,
                  skewed_routing=False,
                  row_weighting_impl="auto",
                  score_apply=None,
                  decoder_layer_checkpointing=False,
                  skip_recompute_combine=False,
                  steps=1,
                  seq_len=SEQ_LEN,
                  zero_stage=1,
                  **expert_parallel):
    """Build a model on ``backend``, run one step, return its output and grads."""
    engine = _build_test_engine(backend,
                                ep_size,
                                seed,
                                row_weighting_impl=row_weighting_impl,
                                score_apply=score_apply,
                                skip_recompute_combine=skip_recompute_combine,
                                zero_stage=zero_stage,
                                **expert_parallel)
    if backend == "deepep" and not cleanup:
        _install_legacy_deepep_prep(engine)
    if skewed_routing:
        _install_skewed_routing(engine)
    forward_counts = _count_autoep_layer_forwards(engine)
    if activation_checkpointing:
        _checkpoint_autoep_layers(engine, use_reentrant=reentrant_checkpointing, nested=nested_checkpointing)
    if decoder_layer_checkpointing:
        _checkpoint_decoder_layers(engine)

    # Reseeded so the input is identical on every rank and across backends: the
    # comparison is of the transport, so nothing else may differ.
    seed_everything(seed)
    hidden = torch.randn(1, seq_len, HIDDEN_SIZE, device=engine.device,
                         dtype=engine_input_dtype(engine)).requires_grad_(True)
    parameters_before = _snapshot_fp32_parameters(engine)
    routes = []
    score_tensors = []
    hooks = []
    for name, module in engine.module.named_modules():
        if not isinstance(module, AutoEPMoELayer):
            continue

        def capture_route(_module, _inputs, output, *, _name=name):
            scores, selected_experts = output[:2]
            if scores.requires_grad:
                scores.retain_grad()
                score_tensors.append((_name, scores))
            routes.append((_name, selected_experts.detach().cpu().clone()))

        hooks.append(module.router.register_forward_hook(capture_route))

    for step in range(steps):
        if step:
            hidden = torch.randn(1, seq_len, HIDDEN_SIZE, device=engine.device,
                                 dtype=engine_input_dtype(engine)).requires_grad_(True)
        score_tensors.clear()
        output = engine(hidden)
        loss = output.float().pow(2).mean()
        engine.backward(loss)

        gradients = {}
        for name, parameter in engine.module.named_parameters():
            if not parameter.requires_grad:
                continue
            gradient = safe_get_full_grad(parameter)
            assert gradient is not None, f"Expected accumulated gradient for {name} before clipping"
            gradients[name] = gradient.detach().float().clone()
        score_gradient_parts = {}
        for name, scores in score_tensors:
            if scores.grad is not None:
                score_gradient_parts.setdefault(name, []).append(scores.grad.detach().float())
        score_gradients = {name: torch.stack(parts).sum(dim=0) for name, parts in score_gradient_parts.items()}
        input_gradient = hidden.grad.detach().float().clone()
        engine.step()
    parameters_after = _snapshot_fp32_parameters(engine)
    parameter_deltas = {name: parameters_after[name] - parameters_before[name] for name in parameters_before}
    for hook in hooks:
        hook.remove()
    result = {
        "output": output.detach().float().clone(),
        "loss": loss.detach().float().clone(),
        "routes": routes,
        "input_gradient": input_gradient,
        "score_gradients": score_gradients,
        "gradients": gradients,
        "parameter_deltas": parameter_deltas,
        "forward_counts": forward_counts,
    }
    if backend == "deepep":
        exchanges = [
            submodule._deepep_exchange for submodule in engine.module.modules()
            if getattr(submodule, "_deepep_exchange", None) is not None
        ]
        result["exchanges"] = exchanges
        destroy_exchanges(engine.module)
    return result


@pytest.mark.parametrize("row_weighting_impl, expected_lr", [("auto", 1e-4), ("eager", 1e-2), ("fused", 1e-2)])
def test_one_step_helper_keeps_original_learning_rate_for_default(row_weighting_impl, expected_lr):

    class ConfigCaptured(Exception):
        pass

    def check_config(*, config, **_kwargs):
        assert config["optimizer"]["params"]["lr"] == expected_lr
        assert config["expert_parallel"].get("row_weighting_impl", "auto") == row_weighting_impl
        raise ConfigCaptured

    with mock.patch.object(deepspeed, "initialize", side_effect=check_config):
        with pytest.raises(ConfigCaptured):
            _run_one_step("deepep", ep_size=4, seed=2468, row_weighting_impl=row_weighting_impl)


def _assert_cleanup_results_close(actual, expected, *, compare_score_gradients, extra_route_recomputes=0):
    for name, rtol, atol in (
        ("output", 2e-3, 2e-3),
        ("loss", 2e-3, 2e-3),
        ("input_gradient", 1e-2, 1e-2),
    ):
        difference = (actual[name] - expected[name]).abs()
        torch.testing.assert_close(actual[name],
                                   expected[name],
                                   rtol=rtol,
                                   atol=atol,
                                   msg=(f"{name} mismatch; max_diff={difference.max().item()}, "
                                        f"actual_norm={actual[name].norm().item()}, "
                                        f"expected_norm={expected[name].norm().item()}"))
    # DeepEP atomics can change small gradient elements between equivalent runs.
    # The checks below retain exact routes and compare the stable training invariants.
    if extra_route_recomputes:
        # Nested checkpointing evaluates the router once more per layer. Every observed route must still match
        # that layer's reference route, including the extra inner recompute.
        actual_routes, expected_routes = {}, {}
        for name, route in actual["routes"]:
            actual_routes.setdefault(name, []).append(route)
        for name, route in expected["routes"]:
            expected_routes.setdefault(name, []).append(route)
        assert actual_routes.keys() == expected_routes.keys()
        for name, routes in actual_routes.items():
            reference_routes = expected_routes[name]
            assert len(routes) == len(reference_routes) + extra_route_recomputes
            for route in routes + reference_routes:
                assert torch.equal(route, reference_routes[0]), f"checkpoint routing changed for {name}"
    else:
        assert len(actual["routes"]) == len(expected["routes"])
        for (actual_name, actual_route), (expected_name, expected_route) in zip(actual["routes"], expected["routes"]):
            assert actual_name == expected_name
            assert torch.equal(actual_route, expected_route)
    assert actual["score_gradients"].keys() == expected["score_gradients"].keys()
    for name, actual_grad in actual["score_gradients"].items():
        expected_grad = expected["score_gradients"][name]
        actual_norm = actual_grad.norm()
        expected_norm = expected_grad.norm()
        assert torch.isfinite(actual_grad).all() and torch.isfinite(expected_grad).all(), (
            f"routing-score gradient is non-finite for {name}")
        assert actual_norm > 0 and expected_norm > 0, f"routing-score gradient is zero for {name}"
        if not compare_score_gradients:
            continue
        # DeepEP's cross-rank reduction order can change retained score-gradient
        # elements between equivalent runs. The norm is stable, while the
        # downstream router parameter gradient is compared elementwise below.
        torch.testing.assert_close(actual_norm,
                                   expected_norm,
                                   rtol=2e-1,
                                   atol=2e-2,
                                   msg=f"routing-score gradient norm for {name}")
    assert actual["gradients"].keys() == expected["gradients"].keys()
    assert actual["parameter_deltas"].keys() == expected["parameter_deltas"].keys()
    # Every gradient is checked before any update, because the updates are the
    # sensitive half: interleaving them stops at the first failing update and
    # leaves the remaining gradients unexamined.
    for name in actual["gradients"]:
        torch.testing.assert_close(
            actual["gradients"][name],
            expected["gradients"][name],
            rtol=5e-2,
            atol=5e-2,
            msg=(f"gradient for {name}; max_diff="
                 f"{(actual['gradients'][name] - expected['gradients'][name]).abs().max().item()}"))
    for name in actual["parameter_deltas"]:
        torch.testing.assert_close(actual["parameter_deltas"][name],
                                   expected["parameter_deltas"][name],
                                   rtol=5e-3,
                                   atol=5e-4,
                                   msg=_delta_failure_message(name, actual, expected))


def _assert_gradients_match_relatively(actual, expected, *, tolerance):
    """Relative L2 error of the input and every parameter gradient.

    The absolute tolerances above are larger than these small gradients, so they cannot tell a reordered
    reduction from gradients scattered onto the wrong rows; the relative error separates the two by orders of
    magnitude.
    """
    pairs = [("input_gradient", actual["input_gradient"], expected["input_gradient"])]
    pairs += [(name, actual["gradients"][name], expected["gradients"][name]) for name in expected["gradients"]]
    for name, actual_grad, expected_grad in pairs:
        reference = expected_grad.norm()
        if reference == 0:
            continue
        error = ((actual_grad - expected_grad).norm() / reference).item()
        assert error < tolerance, f"{name} relative L2 error {error:.3e} exceeds {tolerance:.0e}"


def _assert_native_fused_gradient_close(actual, expected, *, name):
    assert actual.shape == expected.shape, f"{name} gradient shape differs: {actual.shape} vs {expected.shape}"
    actual = actual.double()
    expected = expected.double()
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), f"{name} gradient is non-finite"
    expected_norm = expected.norm().item()
    assert expected_norm > 0, f"{name} eager gradient is zero"
    error_norm = (actual - expected).norm().item()
    relative_l2 = error_norm / expected_norm
    # Same-seed eager/eager is bit-exact on H100. Across native fused/eager controls,
    # the largest measured model-gradient relative L2 was 5.6e-3 (reentrant);
    # 2e-2 leaves room for FP32 summation order without accepting a dropped path.
    assert relative_l2 <= 2e-2, (f"{name} gradient relative L2={relative_l2:.3e}, "
                                 f"error_norm={error_norm:.3e}, eager_norm={expected_norm:.3e}")


def _delta_failure_message(name, actual, expected):
    """Describe a delta mismatch together with the gradient that produced it.

    Adam's first update can be learning-rate-scale even for small gradients,
    so a near-zero sign flip can show up as a large update difference.
    Reporting the gradients and updates at the worst coordinate distinguishes
    that from a genuinely different gradient.
    """

    difference = (actual["parameter_deltas"][name] - expected["parameter_deltas"][name]).abs()
    worst = int(difference.flatten().argmax().item())
    reference_gradient = expected["gradients"][name].flatten()[worst]
    actual_gradient = actual["gradients"][name].flatten()[worst]
    reference_delta = expected["parameter_deltas"][name].flatten()[worst]
    actual_delta = actual["parameter_deltas"][name].flatten()[worst]
    return (f"optimizer delta for {name}; max_diff={difference.flatten()[worst].item()}; "
            f"at that coordinate the gradients are reference={reference_gradient.item()} "
            f"actual={actual_gradient.item()} "
            f"(signs {'differ' if reference_gradient.sign() != actual_gradient.sign() else 'agree'}), "
            f"against a reference gradient maximum of {expected['gradients'][name].abs().max().item()}; "
            f"the updates there are reference={reference_delta.item()} actual={actual_delta.item()}, "
            f"with update magnitude maxima reference="
            f"{expected['parameter_deltas'][name].abs().max().item()} actual="
            f"{actual['parameter_deltas'][name].abs().max().item()}. "
            "Gradient clipping rescales every gradient by one positive factor, so it cannot flip a sign; "
            "a sign difference here therefore came from the gradient itself, while Adam's first step "
            "can amplify the update difference to the scale of the learning rate")


@pytest.mark.skipif(not _deepep_available(), reason="deep_ep is not installed")
class TestDeepEPMatchesCollective(DistributedTest):
    """One step through each transport must agree, forwards and backwards."""

    world_size = 4
    reuse_dist_env = False

    def test_forward_and_backward_match_the_collective_path(self):
        skip_unless_h100_tests_enabled("DeepEP parity needs H100s and a DeepEP build")

        collective = _run_one_step("comm", self.world_size, seed=1234)
        deepep = _run_one_step("deepep", self.world_size, seed=1234)

        # bfloat16 with a different reduction order, so exact equality is not
        # the bar. A dropped weight or a missing expert is orders of magnitude
        # larger than a reordered sum.
        torch.testing.assert_close(deepep["output"], collective["output"], rtol=2e-2, atol=2e-2)

        assert set(deepep["gradients"]) == set(
            collective["gradients"]), "the two paths produced gradients for different parameters"
        for name, expected in collective["gradients"].items():
            torch.testing.assert_close(deepep["gradients"][name],
                                       expected,
                                       rtol=5e-2,
                                       atol=5e-2,
                                       msg=f"gradient for {name}")

    def test_every_moe_layer_shares_one_buffer(self):
        """Buffers are a fabric resource, and one per layer runs the fabric out.

        On 32 H100s across four nodes the twenty-eighth construction fails
        inside ncclDevCommCreate, which puts a 27-layer ceiling on any model.
        The parity tests above already run through the shared buffer; this
        asserts that it is in fact shared, and released once nothing holds it.
        """
        skip_unless_h100_tests_enabled("DeepEP parity needs H100s and a DeepEP build")

        result = _run_one_step("deepep", self.world_size, seed=4321)

        exchanges = result["exchanges"]
        assert len(exchanges) > 1, "the model under test has to have more than one MoE layer to prove sharing"
        assert len({id(exchange) for exchange in exchanges}) == 1
        assert all(exchange.destroyed for exchange in exchanges), "the last release did not free the buffer"

    def test_the_router_gate_receives_gradients(self):
        """The gate silently never learning is what a dropped weight costs.

        A transport that returns the routing weights outside its autograd graph
        trains without complaint and never updates the gate, so this asserts the
        gradient exists and is not uniformly zero rather than only comparing it.
        """
        skip_unless_h100_tests_enabled("DeepEP parity needs H100s and a DeepEP build")

        result = _run_one_step("deepep", self.world_size, seed=99)

        gate_grads = [value for name, value in result["gradients"].items() if "gate" in name]
        assert gate_grads, "the router gate received no gradient at all"
        assert any(value.abs().sum() > 0 for value in gate_grads), "the router gate's gradient was entirely zero"

    @pytest.mark.parametrize("score_apply", ["pre", "post"])
    def test_native_fused_row_weighting_backward_reaches_router(self, score_apply):
        """A wrong weight gradient must not disappear between DeepEP and the router."""
        _skip_unless_fused_row_weighting_enabled("fused DeepEP row weighting needs H100s and a DeepEP build")
        seed = 2468

        eager = _run_one_step("deepep", self.world_size, seed, row_weighting_impl="eager", score_apply=score_apply)
        fused = _run_one_step("deepep", self.world_size, seed, row_weighting_impl="fused", score_apply=score_apply)

        torch.testing.assert_close(fused["output"], eager["output"], rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(fused["loss"], eager["loss"], rtol=2e-3, atol=2e-3)
        assert len(fused["routes"]) == len(eager["routes"])
        for (fused_name, fused_route), (eager_name, eager_route) in zip(fused["routes"], eager["routes"]):
            assert fused_name == eager_name
            assert torch.equal(fused_route, eager_route)

        assert fused["score_gradients"].keys() == eager["score_gradients"].keys()
        assert fused["score_gradients"], "no routing-score gradient was retained"
        for name, eager_gradient in eager["score_gradients"].items():
            _assert_native_fused_gradient_close(fused["score_gradients"][name],
                                                eager_gradient,
                                                name=f"routing scores for {name}")

        assert fused["gradients"].keys() == eager["gradients"].keys()
        gate_names = [name for name in eager["gradients"] if ".router.gate." in name]
        assert gate_names and len(gate_names) == len(eager["score_gradients"]), "router gate gradients are missing"
        for name in gate_names:
            _assert_native_fused_gradient_close(fused["gradients"][name],
                                                eager["gradients"][name],
                                                name=f"router gate {name}")

        names = sorted(eager["gradients"])
        fused_gradients = torch.cat([fused["gradients"][name].flatten() for name in names])
        eager_gradients = torch.cat([eager["gradients"][name].flatten() for name in names])
        _assert_native_fused_gradient_close(fused_gradients, eager_gradients, name="all model parameters")
        _assert_native_fused_gradient_close(fused["input_gradient"], eager["input_gradient"], name="model input")

    @pytest.mark.parametrize("score_apply", ["pre", "post"])
    def test_fused_row_weighting_matches_eager_for_each_score_boundary(self, score_apply):
        _skip_unless_fused_row_weighting_enabled("fused DeepEP row weighting needs H100s and a DeepEP build")
        seed = 2468

        eager = _run_one_step("deepep", self.world_size, seed, row_weighting_impl="eager", score_apply=score_apply)
        with _eager_weight_gradient_summation_order():
            fused = _run_one_step("deepep", self.world_size, seed, row_weighting_impl="fused", score_apply=score_apply)

        _assert_cleanup_results_close(fused, eager, compare_score_gradients=True)

    def test_fused_row_weighting_supports_reentrant_activation_checkpointing(self):
        _skip_unless_fused_row_weighting_enabled("fused DeepEP row weighting needs H100s and a DeepEP build")
        seed = 1357

        eager = _run_one_step("deepep",
                              self.world_size,
                              seed,
                              activation_checkpointing=True,
                              reentrant_checkpointing=True,
                              row_weighting_impl="eager")
        with _eager_weight_gradient_summation_order():
            fused = _run_one_step("deepep",
                                  self.world_size,
                                  seed,
                                  activation_checkpointing=True,
                                  reentrant_checkpointing=True,
                                  row_weighting_impl="fused")

        _assert_cleanup_results_close(fused, eager, compare_score_gradients=False)
        assert fused["forward_counts"], "the test did not exercise any AutoEP layers"
        assert all(count == 2 for count in fused["forward_counts"].values())

    @pytest.mark.parametrize("score_apply", ["pre", "post"])
    def test_fused_row_weighting_handles_empty_experts_and_skewed_routing(self, score_apply):
        _skip_unless_fused_row_weighting_enabled("fused DeepEP row weighting needs H100s and a DeepEP build")
        seed = 9753

        eager = _run_one_step("deepep",
                              self.world_size,
                              seed,
                              skewed_routing=True,
                              row_weighting_impl="eager",
                              score_apply=score_apply)
        with _eager_weight_gradient_summation_order():
            fused = _run_one_step("deepep",
                                  self.world_size,
                                  seed,
                                  skewed_routing=True,
                                  row_weighting_impl="fused",
                                  score_apply=score_apply)

        _assert_cleanup_results_close(fused, eager, compare_score_gradients=True)
        all_routes = torch.cat([route.flatten() for _, route in fused["routes"]])
        assert torch.count_nonzero(all_routes == 3) == 0
        assert torch.count_nonzero(all_routes == 1) > torch.count_nonzero(all_routes == 2)

    @pytest.mark.parametrize("use_grouped_mm", [False, True])
    @pytest.mark.parametrize("activation_checkpointing, skewed_routing", [(False, False), (False, True),
                                                                          (True, False)])
    def test_row_weighting_in_activation_matches_eager(self, activation_checkpointing, skewed_routing, use_grouped_mm):
        # The grouped GEMM path runs the fused weighted SwiGLU kernel; the for-loop path, plain PyTorch.
        skip_unless_h100_tests_enabled("row weighting in the activation needs H100s and a DeepEP build")
        seed = 8642
        runs = {}
        for impl in ("eager", "activation"):
            runs[impl] = _run_one_step("deepep",
                                       self.world_size,
                                       seed,
                                       activation_checkpointing=activation_checkpointing,
                                       reentrant_checkpointing=True,
                                       skewed_routing=skewed_routing,
                                       row_weighting_impl=impl,
                                       use_grouped_mm=use_grouped_mm)
        eager, activation = runs["eager"], runs["activation"]
        # The same function with the BF16 rounding moved into the activation: compared by relative error, not
        # bitwise. Adam's first update can turn a near-zero gradient's rounding into a learning-rate-scale step,
        # so the parameter deltas are not compared.
        for (name, route), (_, expected_route) in zip(activation["routes"], eager["routes"]):
            assert torch.equal(route, expected_route), name
        for name in ("output", "input_gradient"):
            _assert_native_fused_gradient_close(activation[name], eager[name], name=name)
        assert activation["gradients"].keys() == eager["gradients"].keys()
        for name, gradient in eager["gradients"].items():
            if gradient.norm() == 0:
                # Skewed routing leaves an expert without tokens on the rank that owns it.
                assert activation["gradients"][name].norm() == 0, f"{name} gradient should be zero"
                continue
            _assert_native_fused_gradient_close(activation["gradients"][name], gradient, name=name)

    @pytest.mark.parametrize("gate_up_impl", ["separate", "fused"])
    @pytest.mark.parametrize("skewed_routing", [False, True])
    @pytest.mark.parametrize("zero_stage", [1, 2])
    def test_activation_weighting_composes_with_backward_overlap(self, gate_up_impl, skewed_routing, zero_stage):
        skip_unless_h100_tests_enabled("weighted activation/overlap composition needs H100s and DeepEP")
        seed = 8748
        common = dict(gate_up_impl=gate_up_impl,
                      skewed_routing=skewed_routing,
                      zero_stage=zero_stage,
                      use_grouped_mm=True,
                      disable_triton_grouped_mm=True,
                      activation_checkpointing=True,
                      reentrant_checkpointing=True)
        eager = _run_one_step("deepep", self.world_size, seed, row_weighting_impl="eager", **common)
        serial = _run_one_step("deepep", self.world_size, seed, row_weighting_impl="activation", **common)
        overlap = _run_one_step("deepep",
                                self.world_size,
                                seed,
                                row_weighting_impl="activation",
                                overlap_weight_grad=True,
                                **common)
        for result in (serial, overlap):
            assert result["gradients"].keys() == eager["gradients"].keys()
            for (_, route), (_, expected_route) in zip(result["routes"], eager["routes"]):
                assert torch.equal(route, expected_route)
            for name in ("output", "input_gradient"):
                _assert_native_fused_gradient_close(result[name], eager[name], name=name)
            for name, expected in eager["gradients"].items():
                if expected.norm() == 0:
                    assert result["gradients"][name].norm() == 0, f"{name} must remain zero"
                else:
                    _assert_native_fused_gradient_close(result["gradients"][name], expected, name=name)
        assert torch._C._get_sm_carveout_experimental() is None, "SM carveout leaked from weighted overlap"

    @pytest.mark.parametrize("gate_up_impl", ["separate", "fused"])
    @pytest.mark.parametrize("skewed_routing", [False, True])
    @pytest.mark.parametrize("zero_stage", [1, 2])
    def test_overlapped_weight_gradients_match_the_serial_backward(self, gate_up_impl, skewed_routing, zero_stage):
        """overlap_weight_grad changes when the experts' weight gradients are computed, not their values.

        The two runs dispatch separately, so DeepEP's arrival order can differ between them and change summation
        order; gradients a backward mismatched by the overlap would be off by order one rather than by rounding.
        """
        skip_unless_h100_tests_enabled("DeepEP backward overlap needs H100s and a DeepEP build")
        seed = 4321
        common = dict(skewed_routing=skewed_routing,
                      zero_stage=zero_stage,
                      activation_checkpointing=True,
                      reentrant_checkpointing=True,
                      gate_up_impl=gate_up_impl,
                      use_grouped_mm=True,
                      disable_triton_grouped_mm=True)

        serial = _run_one_step("deepep", self.world_size, seed, **common)
        overlapped = _run_one_step("deepep", self.world_size, seed, overlap_weight_grad=True, **common)

        for result in (serial, overlapped):
            assert result["exchanges"], "the test did not exercise DeepEP"
            for exchange in result["exchanges"]:
                assert isinstance(exchange.buffer, exchange.deep_ep.ElasticBuffer)

        _assert_cleanup_results_close(overlapped, serial, compare_score_gradients=False)
        pairs = [("input_gradient", overlapped["input_gradient"], serial["input_gradient"])]
        pairs += [(name, overlapped["gradients"][name], grad) for name, grad in serial["gradients"].items()]
        for name, actual, expected in pairs:
            if expected.norm() > 0:
                error = ((actual - expected).norm() / expected.norm()).item()
                assert error < 1e-2, f"{name} relative L2 error {error:.3e}"
        assert torch._C._get_sm_carveout_experimental() is None, "the SM carveout leaked out of the backward"

    @pytest.mark.parametrize("skewed_routing", [False, True])
    @pytest.mark.parametrize("nested", [False, True], ids=["non-reentrant", "nested-in-reentrant"])
    def test_non_reentrant_checkpointing_replays_the_forward_dispatch_layout(self, skewed_routing, nested):
        """A non-reentrant recompute keeps the forward's nodes and handle, so it must reuse that layout.

        DeepEP's received order depends on arrival timing. A fresh recompute
        dispatch feeds the experts rows in another order than combine's
        backward scatters gradients into. Reentrant recompute rebuilds its own
        graph and is the reference.
        """
        skip_unless_h100_tests_enabled("DeepEP checkpoint parity needs H100s and a DeepEP build")
        seed = 2468
        # Enough rows per rank for arrival order to vary between a forward and its recompute.
        seq_len = 256

        with _count_deepep_combines() as reentrant_combines:
            reentrant = _run_one_step("deepep",
                                      self.world_size,
                                      seed,
                                      activation_checkpointing=True,
                                      reentrant_checkpointing=True,
                                      skewed_routing=skewed_routing,
                                      seq_len=seq_len)
        with _count_deepep_combines() as non_reentrant_combines:
            non_reentrant = _run_one_step("deepep",
                                          self.world_size,
                                          seed,
                                          activation_checkpointing=True,
                                          reentrant_checkpointing=False,
                                          nested_checkpointing=nested,
                                          skewed_routing=skewed_routing,
                                          seq_len=seq_len)

        _assert_cleanup_results_close(non_reentrant,
                                      reentrant,
                                      compare_score_gradients=False,
                                      extra_route_recomputes=int(nested))
        # A consistent layout differs from the reference only by reduction order, below 1e-4 relative; gradients
        # scattered onto another arrival order are off by order one.
        _assert_gradients_match_relatively(non_reentrant, reentrant, tolerance=1e-2)
        layers = len(non_reentrant["forward_counts"])
        assert layers, "the test did not exercise any AutoEP layers"
        expected_forwards = 3 if nested else 2
        assert all(count == expected_forwards for count in non_reentrant["forward_counts"].values())
        # Reentrant recompute repeats every forward combine; non-reentrant early stop skips them, since combine's
        # backward needs no saved activation.
        assert reentrant_combines["combine"] == 2 * layers
        expected_combines = 2 * layers if nested else layers
        assert non_reentrant_combines["combine"] == expected_combines

    @pytest.mark.parametrize("skewed_routing", [False, True])
    def test_retained_checkpoint_graph_interleaved_with_new_forward_is_rejected(self, skewed_routing):
        skip_unless_h100_tests_enabled("DeepEP retained-graph replay needs H100s and a DeepEP build")
        seed = 2468
        engine = _build_test_engine("deepep", self.world_size, seed)
        if skewed_routing:
            _install_skewed_routing(engine)
        _checkpoint_autoep_layers(engine, use_reentrant=False)
        seed_everything(seed)
        hidden = torch.randn(1, 256, HIDDEN_SIZE, device=engine.device,
                             dtype=engine_input_dtype(engine)).requires_grad_(True)
        try:
            output = engine(hidden)
            loss = output.float().pow(2).mean()
            engine.backward(loss, retain_graph=True)
            newer = engine(hidden)
            with pytest.raises(RuntimeError, match="autograd graphs are still alive"):
                engine.backward(loss)
            assert newer.requires_grad
        finally:
            destroy_exchanges(engine.module)
        dist.barrier()

    @pytest.mark.parametrize("skewed_routing", [False, True])
    @pytest.mark.parametrize("row_weighting_impl", ["eager", "fused", "activation"])
    def test_skipping_the_recomputed_combine_matches_the_normal_recompute(self, row_weighting_impl, skewed_routing):
        if row_weighting_impl == "fused":
            _skip_unless_fused_row_weighting_enabled("fused DeepEP row weighting needs H100s and a DeepEP build")
        else:
            skip_unless_h100_tests_enabled("skip_recompute_combine parity needs H100s and a DeepEP build")
        seed = 2468
        steps = 2
        results = {}
        for skip in (False, True):
            with _count_deepep_combines() as counts:
                results[skip] = _run_one_step("deepep",
                                              self.world_size,
                                              seed,
                                              decoder_layer_checkpointing=True,
                                              skip_recompute_combine=skip,
                                              row_weighting_impl=row_weighting_impl,
                                              skewed_routing=skewed_routing,
                                              steps=steps)
            results[skip]["combines"] = counts["combine"]

        normal, skipped = results[False], results[True]
        layers = len(skipped["forward_counts"])
        assert layers > 0 and all(count == 2 * steps for count in skipped["forward_counts"].values())
        # The recompute no longer combines: one forward combine per layer instead of two.
        assert normal["combines"] == 2 * layers * steps
        assert skipped["combines"] == layers * steps
        _assert_cleanup_results_close(skipped, normal, compare_score_gradients=False)
        # DeepEP's arrival order can differ between the recomputes, so this is not bitwise; a dropped or
        # misrouted gradient would be far outside 2e-2.
        _assert_native_fused_gradient_close(skipped["input_gradient"], normal["input_gradient"], name="input")
        for name, gradient in normal["gradients"].items():
            if gradient.norm() == 0:
                # Skewed routing leaves an expert without tokens on the rank that owns it.
                assert skipped["gradients"][name].norm() == 0, f"{name} gradient should be zero"
                continue
            _assert_native_fused_gradient_close(skipped["gradients"][name], gradient, name=name)

    @pytest.mark.parametrize(
        "activation_checkpointing, skewed_routing",
        [
            (True, False),
            (False, True),
        ],
    )
    def test_cleanup_matches_legacy_preparation(self, activation_checkpointing, skewed_routing):
        skip_unless_h100_tests_enabled("DeepEP cleanup parity needs H100s and a DeepEP build")
        seed = 5678

        legacy = _run_one_step(
            "deepep",
            self.world_size,
            seed,
            cleanup=False,
            activation_checkpointing=activation_checkpointing,
            skewed_routing=skewed_routing,
        )
        cleanup = _run_one_step(
            "deepep",
            self.world_size,
            seed,
            cleanup=True,
            activation_checkpointing=activation_checkpointing,
            skewed_routing=skewed_routing,
        )

        _assert_cleanup_results_close(cleanup, legacy, compare_score_gradients=not activation_checkpointing)
        if skewed_routing:
            all_routes = torch.cat([route.flatten() for _, route in cleanup["routes"]])
            assert torch.count_nonzero(all_routes == 3) == 0
            assert torch.count_nonzero(all_routes == 1) > torch.count_nonzero(all_routes == 2)


@pytest.mark.skipif(not _deepep_available(), reason="deep_ep is not installed")
class TestDeepEPColdStart(DistributedTest):
    world_size = 4
    init_distributed = False
    reuse_dist_env = False

    def test_cleanup_initializes_a_lazy_ep_communicator(self):
        skip_unless_h100_tests_enabled("DeepEP cold start needs H100s and a DeepEP build")

        # Exercise an unbound process group, as when a caller initializes
        # distributed without device_id before handing the model to DeepSpeed.
        with mock.patch("deepspeed.comm.torch.known_world_size", return_value=1):
            deepspeed.init_distributed(dist_backend="nccl")
        assert dist.get_world_group().bound_device_id is None

        cleanup = _run_one_step("deepep", self.world_size, seed=1234)
        collective = _run_one_step("comm", self.world_size, seed=1234)

        torch.testing.assert_close(cleanup["output"], collective["output"], rtol=2e-2, atol=2e-2)
        assert cleanup["gradients"].keys() == collective["gradients"].keys()
        for name, expected in collective["gradients"].items():
            torch.testing.assert_close(cleanup["gradients"][name],
                                       expected,
                                       rtol=5e-2,
                                       atol=5e-2,
                                       msg=f"cold-start gradient for {name}")


def _run_tiny_qwen3_moe_accumulation(ep_size, seed, *, micro_batch_overlap, skewed_routing, num_micro_batches=3):
    """One optimizer step of ``num_micro_batches`` micro-batches through a two-layer Qwen3-MoE on DeepEP.

    Returns each micro-batch's loss, ZeRO's backward hook state at the start of each backward, and every parameter's
    accumulated gradient at the boundary, before the update.
    """
    transformers = pytest.importorskip("transformers")
    from deepspeed.module_inject import auto_ep_microbatch_overlap

    seed_everything(seed)
    model_config = transformers.Qwen3MoeConfig(vocab_size=128,
                                               hidden_size=HIDDEN_SIZE,
                                               intermediate_size=INTERMEDIATE_SIZE,
                                               moe_intermediate_size=INTERMEDIATE_SIZE,
                                               num_hidden_layers=2,
                                               num_attention_heads=4,
                                               num_key_value_heads=2,
                                               head_dim=64,
                                               num_experts=2 * ep_size,
                                               num_experts_per_tok=2,
                                               max_position_embeddings=128,
                                               tie_word_embeddings=False,
                                               use_cache=False,
                                               router_aux_loss_coef=0.0)
    model = transformers.AutoModelForCausalLM.from_config(model_config, attn_implementation="sdpa")
    model.gradient_checkpointing_enable()
    batch, seq_len = 4, 32
    config = {
        "train_micro_batch_size_per_gpu": batch,
        "gradient_accumulation_steps": num_micro_batches,
        "bf16": {
            "enabled": True
        },
        "optimizer": {
            "type": "Adam",
            "params": {
                "lr": 1e-3
            }
        },
        "zero_optimization": {
            "stage": 2
        },
        "expert_parallel": {
            "enabled": True,
            "autoep_size": ep_size,
            "preset_model": "qwen3_moe",
            "comm_backend": "deepep",
            "comm_max_tokens_per_rank": batch * seq_len,
            "gate_up_impl": "fused",
            "use_grouped_mm": True,
            "disable_triton_grouped_mm": True,
        },
    }
    engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
    if skewed_routing:
        _install_skewed_routing(engine)

    # Different tokens on every rank, so each rank's experts receive rows from all the others.
    seed_everything(seed + 1000 * dist.get_rank())
    micro_batches = []
    for _ in range(num_micro_batches):
        input_ids = torch.randint(0, model_config.vocab_size, (batch, seq_len), device=engine.device)
        micro_batches.append({"input_ids": input_ids, "labels": input_ids})

    paired = {"steps": 0}
    original_step = auto_ep_microbatch_overlap.MicroBatchOverlap._paired_layer_step

    def counted_step(self, *args, **kwargs):
        paired["steps"] += 1
        return original_step(self, *args, **kwargs)

    hook_states = []
    original_backward = engine.backward

    def recorded_backward(loss, *args, **kwargs):
        state = engine.optimizer._backward_hook_state
        hook_states.append(
            (state.backward_seen_this_step, state.hooks_fired_this_backward, state.post_backward_callback_queued))
        return original_backward(loss, *args, **kwargs)

    with mock.patch.object(engine, "backward", recorded_backward):
        if micro_batch_overlap:
            with mock.patch.object(auto_ep_microbatch_overlap.MicroBatchOverlap, "_paired_layer_step", counted_step):
                losses = auto_ep_microbatch_overlap.MicroBatchOverlap(engine).forward_backward(micro_batches)
        else:
            losses = []
            for position, micro_batch in enumerate(micro_batches):
                loss = engine(input_ids=micro_batch["input_ids"], labels=micro_batch["labels"]).loss
                engine.set_gradient_accumulation_boundary(position == num_micro_batches - 1)
                engine.backward(loss)
                losses.append(loss.detach())
    gradients = {}
    for name, parameter in engine.module.named_parameters():
        gradient = safe_get_full_grad(parameter)
        assert gradient is not None, f"no gradient for {name}"
        gradients[name] = gradient.detach().float().clone()
    destroy_exchanges(engine.module)
    return {
        "losses": [loss.float().item() for loss in losses],
        "hook_states": hook_states,
        "gradients": gradients,
        "paired_steps": paired["steps"]
    }


def _one_layer_qwen3_moe_engine(ep_size, **expert_parallel_options):
    """A one-layer Qwen3-MoE on DeepEP with ``expert_parallel_options`` added to its expert_parallel config."""
    transformers = pytest.importorskip("transformers")
    model_config = transformers.Qwen3MoeConfig(vocab_size=128,
                                               hidden_size=HIDDEN_SIZE,
                                               intermediate_size=INTERMEDIATE_SIZE,
                                               moe_intermediate_size=INTERMEDIATE_SIZE,
                                               num_hidden_layers=1,
                                               num_attention_heads=4,
                                               num_key_value_heads=2,
                                               head_dim=64,
                                               num_experts=2 * ep_size,
                                               num_experts_per_tok=2,
                                               tie_word_embeddings=False,
                                               use_cache=False)
    model = transformers.AutoModelForCausalLM.from_config(model_config)
    config = {
        "train_micro_batch_size_per_gpu": 1,
        "bf16": {
            "enabled": True
        },
        "optimizer": {
            "type": "Adam",
            "params": {
                "lr": 1e-3
            }
        },
        "zero_optimization": {
            "stage": 2
        },
        "expert_parallel": {
            "enabled": True,
            "autoep_size": ep_size,
            "preset_model": "qwen3_moe",
            "comm_backend": "deepep",
            "comm_max_tokens_per_rank": 64,
            "gate_up_impl": "fused",
            "use_grouped_mm": True,
            "disable_triton_grouped_mm": True,
            **expert_parallel_options,
        },
    }
    engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
    return engine


def _received_pairs(rows, weights, num_rows):
    """The received (row, weight) pairs as sorted unique pairs and their counts: DeepEP need not order the rows of
    one expert the same way in two dispatches."""
    pairs = torch.cat([rows[:num_rows].float(), weights[:num_rows].float().reshape(num_rows, 1)], dim=1)
    return torch.unique(pairs, dim=0, return_counts=True)


class TestMicroBatchOverlap(DistributedTest):
    """MicroBatchOverlap (each micro-batch's forward beside the previous one's backward) computes the same step."""
    world_size = 4

    @pytest.mark.parametrize("skewed_routing", [False, True])
    def test_overlapped_micro_batches_match_the_plain_accumulation_loop(self, skewed_routing):
        """Catches a forward that reads another micro-batch's rows or DeepEP handle, a backward that pairs the wrong
        layer's saved input, a lost gradient piece (embedding, attention, router score, expert weight, output layer),
        and a parameter gradient accumulated twice or not at all in one micro-batch."""
        skip_unless_h100_tests_enabled("micro-batch overlap parity needs H100s and a DeepEP build")
        plain = _run_tiny_qwen3_moe_accumulation(self.world_size,
                                                 2718,
                                                 micro_batch_overlap=False,
                                                 skewed_routing=skewed_routing)
        overlapped = _run_tiny_qwen3_moe_accumulation(self.world_size,
                                                      2718,
                                                      micro_batch_overlap=True,
                                                      skewed_routing=skewed_routing)

        # Three micro-batches over two layers: the second and third forwards each pair with a backward, layer by layer.
        assert overlapped["paired_steps"] == 4
        # Private state, pinning a fixed bug: the schedule never calls engine.forward, which resets ZeRO's hook state
        # before each micro-batch, so the hook count and the queued post-backward callback carried into the next one.
        assert overlapped["hook_states"] == plain["hook_states"]
        for position, (actual, expected) in enumerate(zip(overlapped["losses"], plain["losses"])):
            assert abs(actual - expected) <= 1e-2 * abs(expected), f"micro-batch {position}: {actual} vs {expected}"
        for name, expected in plain["gradients"].items():
            actual = overlapped["gradients"][name]
            if expected.norm() > 0:
                error = ((actual - expected).norm() / expected.norm()).item()
                assert error < 2e-2, f"{name} relative L2 error {error:.3e}"
            else:
                assert actual.norm() == 0, f"{name} has a gradient only with the micro-batch overlap"

    @pytest.mark.parametrize("option, value", [("overlap_weight_grad", True), ("deferred_dw_flush_period", 2),
                                               ("row_weighting_impl", "activation")])
    def test_rejects_options_it_would_bypass(self, option, value):
        """overlap_weight_grad and skip_recompute_combine act inside the layer's own forward, which the schedule does
        not call, and deferred_dw_flush_period and row_weighting_impl="activation" change how that forward runs the
        experts; accepting them would silently drop what they promise."""
        skip_unless_h100_tests_enabled("needs H100s and a DeepEP build")
        from deepspeed.module_inject.auto_ep_microbatch_overlap import MicroBatchOverlap

        engine = _one_layer_qwen3_moe_engine(self.world_size, **{option: value})
        # try/except rather than pytest.raises: a failing pytest.raises inside a DistributedTest worker hangs the run.
        error = None
        try:
            MicroBatchOverlap(engine)
        except ValueError as raised:
            error = str(raised)
        finally:
            destroy_exchanges(engine.module)
        assert error is not None and option in error, error

    def test_dispatch_from_an_event_reads_routing_cast_before_the_event(self):
        """Catches a dispatch started from an event that reads a routing cast queued after the event: DeepEP's stream
        waits only for the event, so with bf16 router scores (the qwen3_5_moe preset keeps them in the gate's dtype)
        it read the float32 copy before the compute stream had written it."""
        skip_unless_h100_tests_enabled("needs H100s and a DeepEP build")
        engine = _one_layer_qwen3_moe_engine(self.world_size)
        moe = engine.module.model.layers[0].mlp
        seed_everything(1000 + dist.get_rank())
        tokens = torch.randn(64, HIDDEN_SIZE, dtype=torch.bfloat16, device=engine.device)
        with torch.no_grad():
            scores, selected, _ = moe.router(tokens, moe.expert_bias)
        scores = scores.to(torch.bfloat16)
        moe._ensure_deepep_exchange(tokens)
        exchange = moe._deepep_exchange
        try:
            # Kept alive, so that a float32 copy of the scores made later cannot reuse this memory and find the
            # expected values in it.
            reference_scores = scores.float()
            expected_rows, expected_weights, expected_handle = exchange.dispatch(tokens, selected, reference_scores)
            expected = _received_pairs(expected_rows, expected_weights, expected_handle.num_expanded_tokens)

            # A freed block of NaNs where a float32 copy queued after the event would be allocated.
            torch.full(scores.shape, float("nan"), dtype=torch.float32, device=scores.device)
            ready_selected, ready_scores, ready = exchange.capture_event(selected, scores)
            # Stands in for the expert backward that the schedule queues between the event and the dispatch.
            torch.cuda._sleep(200_000_000)  #ignore-cuda
            rows, weights, handle, dispatched = exchange.dispatch_async(tokens,
                                                                        ready_selected,
                                                                        ready_scores,
                                                                        previous_event=ready)
            dispatched.current_stream_wait()
            received = _received_pairs(rows, weights, handle.num_expanded_tokens)
        finally:
            destroy_exchanges(engine.module)
        for actual, wanted in zip(received, expected):
            torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
