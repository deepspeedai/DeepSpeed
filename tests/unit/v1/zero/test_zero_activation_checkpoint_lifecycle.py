# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import copy

import pytest
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

import deepspeed
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.zero.linear import zero3_linear_wrap
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
from deepspeed.utils import safe_get_full_grad, set_z3_leaf_module

from unit.common import DistributedTest
from unit.v1.zero.test_zero_user_backward import get_config_dict, initialize_distributed


class _StatusProbe:
    """Holder for an autograd boundary probe."""

    def __init__(self, parameter, observations):
        self.parameter = parameter
        self.observations = observations


class _RecordStatusAfterConsumer(torch.autograd.Function):
    """Record the probed param's ZeRO status when this boundary's backward runs.

    Inserted before a module, so its backward fires after that module's backward and its
    DeepSpeed input wrapper -- separating release at the real consumer from outer cleanup.
    """

    @staticmethod
    def forward(ctx, value, probe):
        ctx.probe = probe
        return value

    @staticmethod
    def backward(ctx, grad_output):
        parameter = ctx.probe.parameter
        ctx.probe.observations.append({
            "status": parameter.ds_status,
            "active_sub_modules": set(parameter.ds_active_sub_modules),
        })
        return grad_output, None


class _RaiseOnceInBackward(torch.autograd.Function):
    """Abort one backward after checkpoint recompute has built real ZeRO state."""

    @staticmethod
    def forward(ctx, value, control):
        ctx.control = control
        return value

    @staticmethod
    def backward(ctx, grad_output):
        if ctx.control["raise"]:
            ctx.control["raise"] = False
            raise RuntimeError("injected incomplete checkpoint backward")
        return grad_output, None


def _zero3_config(*, gradient_accumulation_steps=1, dtype=torch.float32, module_granularity_threshold=0):
    config = get_config_dict(3, gradient_accumulation_steps=gradient_accumulation_steps, force_fp32=True)
    # Zero reuse window + no prefetch so residency reflects the current consumer, not a future reuse.
    config["zero_optimization"]["stage3_prefetch_bucket_size"] = 0
    config["zero_optimization"]["stage3_max_reuse_distance"] = 0
    config["zero_optimization"]["stage3_module_granularity_threshold"] = module_granularity_threshold
    if dtype == torch.float16:
        config["fp16"] = {"enabled": True, "initial_scale_power": 8}
    elif dtype == torch.bfloat16:
        config["bf16"] = {"enabled": True}
    return config


def _initialize_zero3(model, *, gradient_accumulation_steps=1, dtype=torch.float32, module_granularity_threshold=0):
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    engine, _, _, _ = deepspeed.initialize(config=_zero3_config(
        gradient_accumulation_steps=gradient_accumulation_steps,
        dtype=dtype,
        module_granularity_threshold=module_granularity_threshold),
                                           model=model,
                                           model_parameters=trainable_parameters)
    return engine


def _synchronize():
    get_accelerator().synchronize()
    dist.barrier()


def _assert_checkpoint_state_clean(engine, *, require_partitioned=True):
    """Assert no active consumers remain and params are partitioned."""
    for parameter_name, parameter in engine.module.named_parameters():
        assert not parameter.ds_active_sub_modules, (
            f"parameter {parameter_name} kept active ZeRO consumers after the lifecycle boundary: "
            f"{sorted(parameter.ds_active_sub_modules)}")
        if (require_partitioned and not parameter.ds_persist and not parameter.is_external_param):
            assert parameter.ds_status == ZeroParamStatus.NOT_AVAILABLE, (
                f"parameter {parameter_name} remained gathered after the lifecycle boundary: "
                f"status={parameter.ds_status}")


class _RecursiveFrozenBlock(torch.nn.Module):
    """Recursively invoke one module instance so its ZeRO ds_id overlaps with itself."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(hidden_dim, hidden_dim), requires_grad=False)
        self.bias = torch.nn.Parameter(torch.empty(hidden_dim), requires_grad=False)
        torch.nn.init.orthogonal_(self.weight)
        torch.nn.init.zeros_(self.bias)

    def forward(self, value, remaining_depth):
        value = torch.tanh(F.linear(value, self.weight, self.bias))
        if remaining_depth:
            # self(...) not a new module: nested invocations share one ds_id.
            value = self(value, remaining_depth - 1)
        return value


class _RecursiveCheckpointModel(torch.nn.Module):

    def __init__(self, hidden_dim):
        super().__init__()
        self.shared = _RecursiveFrozenBlock(hidden_dim)
        self.head = torch.nn.Linear(hidden_dim, hidden_dim)

    def forward(self, value):
        value = checkpoint(self.shared, value, 2, use_reentrant=False)
        return self.head(value)


class _ReleaseTimingModel(torch.nn.Module):

    def __init__(self, hidden_dim):
        super().__init__()
        self.frozen = torch.nn.Linear(hidden_dim, hidden_dim)
        self.frozen.weight.requires_grad_(False)
        self.frozen.bias.requires_grad_(False)
        self.trainable = torch.nn.Linear(hidden_dim, hidden_dim)
        self.head = torch.nn.Linear(hidden_dim, 1)
        self.observations = []
        # Reading self.frozen.weight in forward would register it as an external param of this module.
        self.probe = _StatusProbe(self.frozen.weight, self.observations)

    def _checkpointed(self, value):
        # Probe backward runs right after self.frozen's backward consumer.
        value = _RecordStatusAfterConsumer.apply(value, self.probe)
        value = torch.tanh(self.frozen(value))
        return torch.tanh(self.trainable(value))

    def forward(self, value):
        return self.head(checkpoint(self._checkpointed, value, use_reentrant=False))


class _NoGradReuseModel(torch.nn.Module):
    """Call one frozen module with and then without grad in the same checkpoint."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.frozen = torch.nn.Linear(hidden_dim, hidden_dim)
        self.frozen.weight.requires_grad_(False)
        self.frozen.bias.requires_grad_(False)
        self.trainable = torch.nn.Linear(hidden_dim, hidden_dim)

    def _checkpointed(self, value):
        output = self.frozen(value)
        with torch.no_grad():
            target = self.frozen(value)
        return self.trainable(torch.tanh(output - 0.5 * target))

    def forward(self, value):
        return checkpoint(self._checkpointed, value, use_reentrant=False)


class _NoGradInputModel(torch.nn.Module):

    def __init__(self, hidden_dim):
        super().__init__()
        self.frozen = torch.nn.Linear(hidden_dim, hidden_dim)
        self.frozen.weight.requires_grad_(False)
        self.frozen.bias.requires_grad_(False)
        self.adapter = torch.nn.Linear(hidden_dim, hidden_dim)
        self.head = torch.nn.Linear(hidden_dim, 1)

    def _checkpointed(self, value):
        return self.adapter(torch.tanh(self.frozen(value)))

    def forward(self, value):
        value = checkpoint(self._checkpointed, value, use_reentrant=False)
        return self.head(torch.tanh(value))


class _EarlyStopCheckpointModel(torch.nn.Module):

    def __init__(self, hidden_dim):
        super().__init__()
        self.frozen = torch.nn.Linear(hidden_dim, hidden_dim)
        self.frozen.weight.requires_grad_(False)
        self.frozen.bias.requires_grad_(False)
        self.trainable = torch.nn.Linear(hidden_dim, hidden_dim)
        self.head = torch.nn.Linear(hidden_dim, 1)
        self.recompute_started = 0
        self.recompute_reached_tail = 0

    def _checkpointed(self, value):
        in_recompute = torch._C._current_graph_task_id() != -1
        if in_recompute:
            self.recompute_started += 1
        value = torch.sin(self.frozen(value))
        value = self.trainable(value)
        # Discarded tail after the tensors backward needs; exercises non-reentrant early-stop.
        torch.cos(value.detach())
        if in_recompute:
            self.recompute_reached_tail += 1
        return value

    def forward(self, value):
        with set_checkpoint_early_stop(True):
            value = checkpoint(self._checkpointed, value, use_reentrant=False)
        return self.head(value)


class _RecomputeExceptionModel(torch.nn.Module):

    def __init__(self, hidden_dim):
        super().__init__()
        self.frozen = torch.nn.Linear(hidden_dim, hidden_dim)
        self.frozen.weight.requires_grad_(False)
        self.frozen.bias.requires_grad_(False)
        self.trainable = torch.nn.Linear(hidden_dim, hidden_dim)
        self.head = torch.nn.Linear(hidden_dim, 1)
        self.raise_during_recompute = True

    def _checkpointed(self, value):
        value = self.frozen(value)
        if self.raise_during_recompute and torch._C._current_graph_task_id() != -1:
            raise RuntimeError("injected checkpoint recompute forward")
        return self.trainable(torch.tanh(value))

    def forward(self, value):
        return self.head(checkpoint(self._checkpointed, value, use_reentrant=False))


class _IncompleteBackwardModel(torch.nn.Module):

    def __init__(self, hidden_dim):
        super().__init__()
        self.frozen = torch.nn.Linear(hidden_dim, hidden_dim)
        self.frozen.weight.requires_grad_(False)
        self.frozen.bias.requires_grad_(False)
        self.trainable = torch.nn.Linear(hidden_dim, hidden_dim)
        self.head = torch.nn.Linear(hidden_dim, 1)
        self.backward_control = {"raise": True}

    def _checkpointed(self, value):
        value = self.trainable(torch.tanh(self.frozen(value)))
        return _RaiseOnceInBackward.apply(value, self.backward_control)

    def forward(self, value):
        return self.head(checkpoint(self._checkpointed, value, use_reentrant=False))


class _FrozenNoConsumerModel(torch.nn.Module):

    def __init__(self, vocab_size, hidden_dim):
        super().__init__()
        self.embedding = torch.nn.Embedding(vocab_size, hidden_dim)
        self.embedding.weight.requires_grad_(False)
        self.grad_token = torch.nn.Parameter(torch.zeros(hidden_dim))
        self.projection = torch.nn.Linear(hidden_dim, hidden_dim)
        self.head = torch.nn.Linear(hidden_dim, 1)
        self.observations = []
        # Reading self.embedding.weight in forward would register it as an external param of this module.
        self.probe = _StatusProbe(self.embedding.weight, self.observations)

    def _checkpointed(self, indices):
        value = self.embedding(indices) + self.grad_token
        # grad_token makes the boundary differentiable; the frozen embedding still has no backward consumer.
        value = _RecordStatusAfterConsumer.apply(value, self.probe)
        return self.projection(value)

    def forward(self, indices):
        value = checkpoint(self._checkpointed, indices, use_reentrant=False)
        return self.head(torch.tanh(value)).sum()


class _ExternalBiasLinear(torch.nn.Linear):

    def forward(self, value):
        output = F.linear(value, self.weight, self.bias)
        return output, self.bias


class _ExternalCheckpointModel(torch.nn.Module):

    def __init__(self, hidden_dim):
        super().__init__()
        self.producer = _ExternalBiasLinear(hidden_dim, hidden_dim)
        self.producer.bias.requires_grad_(False)
        self.head = torch.nn.Linear(hidden_dim, 1)
        self.external_consumer_statuses = []

    def _checkpointed(self, value):
        value, external_bias = self.producer(value)
        parameter = external_bias if hasattr(external_bias, "ds_status") else external_bias.ds_param_alias
        self.external_consumer_statuses.append(parameter.ds_status)
        # Child returns its bias as a ZeRO external param, consumed by the enclosing checkpoint fn.
        return torch.tanh(value + external_bias)

    def forward(self, value):
        return self.head(checkpoint(self._checkpointed, value, use_reentrant=False)).sum()


class _LoraLayer(torch.nn.Module):

    def __init__(self, hidden_dim):
        super().__init__()
        self.base = torch.nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.base.weight.requires_grad_(False)
        self.lora_a = torch.nn.Linear(hidden_dim, 2, bias=False)
        self.lora_b = torch.nn.Linear(2, hidden_dim, bias=False)
        # Like the MLP of a decoder layer: its backward ends before the one of base starts.
        self.output = torch.nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.output.weight.requires_grad_(False)

    def forward(self, value):
        return self.output(torch.tanh(self.base(value) + self.lora_b(self.lora_a(value))))


class _CountGatheredAfterLayer(torch.autograd.Function):
    """Record how many frozen weights are still gathered once the backward of the next layer is done."""

    @staticmethod
    def forward(ctx, value, frozen_weights, observations):
        ctx.frozen_weights = frozen_weights
        ctx.observations = observations
        return value.view_as(value)

    @staticmethod
    def backward(ctx, grad_output):
        ctx.observations.append(sum(w.ds_status == ZeroParamStatus.AVAILABLE for w in ctx.frozen_weights))
        return grad_output, None, None


class _LoraModel(torch.nn.Module):

    def __init__(self, hidden_dim, num_layers, use_reentrant, checkpoint_forward):
        super().__init__()
        self.layers = torch.nn.ModuleList(_LoraLayer(hidden_dim) for _ in range(num_layers))
        self.use_reentrant = use_reentrant
        self.checkpoint_forward = checkpoint_forward
        self.frozen_weights = [w for layer in self.layers for w in (layer.base.weight, layer.output.weight)]
        self.gathered_after_layer = []

    def forward(self, value):
        for layer in self.layers:
            value = _CountGatheredAfterLayer.apply(value, self.frozen_weights, self.gathered_after_layer)
            # Checkpointing layer.forward skips the hooks of the layer itself, so only its children are tracked.
            function = layer.forward if self.checkpoint_forward else layer
            value = checkpoint(function, value, use_reentrant=self.use_reentrant)
        return value.square().mean()


class TestZero3CheckpointedLora(DistributedTest):
    """Frozen base weights of a checkpointed LoRA model are gathered once per recompute and freed layer by layer."""

    world_size = [1, 2]

    @pytest.mark.parametrize("leaf_layers", [False, True], ids=["submodules", "leaf_layers"])
    @pytest.mark.parametrize("checkpoint_forward", [False, True], ids=["layer", "layer_forward"])
    @pytest.mark.parametrize("use_reentrant", [False, True], ids=["nonreentrant", "reentrant"])
    def test_frozen_weights_follow_the_layer_backward(self, use_reentrant, checkpoint_forward, leaf_layers):
        if leaf_layers and checkpoint_forward:
            pytest.skip("a leaf layer is gathered by its own hooks, which checkpointing layer.forward skips")
        device, _, _ = initialize_distributed()
        hidden_dim, num_layers = 8, 4
        torch.manual_seed(0)
        model = _LoraModel(hidden_dim, num_layers, use_reentrant, checkpoint_forward)
        reference = copy.deepcopy(model.layers).to(device)
        if leaf_layers:
            for layer in model.layers:
                set_z3_leaf_module(layer, True)
        engine = _initialize_zero3(model)
        assert not any(weight.ds_persist for weight in model.frozen_weights)

        gathers = []

        def _count_gathers(all_gather_coalesced):

            def _counted(params, *args, **kwargs):
                gathers.extend(p.ds_id for p in params if not p.requires_grad)
                return all_gather_coalesced(params, *args, **kwargs)

            return _counted

        for parameter in model.parameters():
            parameter.all_gather_coalesced = _count_gathers(parameter.all_gather_coalesced)

        # No optimizer step, so that the reference stays valid. The later iterations run under a complete trace.
        for _ in range(3):
            gathers.clear()
            model.gathered_after_layer.clear()
            value = torch.randn(2, hidden_dim, device=device)
            dist.broadcast(value, 0)
            value.requires_grad_()

            expected = value
            for layer in reference:
                expected = layer(expected)
            expected_grads = torch.autograd.grad(expected.square().mean(),
                                                 [p for p in reference.parameters() if p.requires_grad])

            engine.backward(engine(value))
            _synchronize()

            grads = [safe_get_full_grad(p) for p in model.parameters() if p.requires_grad]
            for grad, expected_grad in zip(grads, expected_grads):
                torch.testing.assert_close(grad, expected_grad)
            assert model.gathered_after_layer == [0] * num_layers
            # Once for the forward and once for the recompute, which the backward then reuses.
            assert sorted(gathers) == sorted(2 * [weight.ds_id for weight in model.frozen_weights])
            _assert_checkpoint_state_clean(engine)
            engine.optimizer.zero_grad()

        engine.destroy()


class TestZero3ActivationCheckpointLifecycle(DistributedTest):
    """Black-box ZeRO-3 activation-checkpoint lifecycle checks for PR #8148."""

    world_size = 1

    @pytest.mark.parametrize("fast_sharding", [False, True])
    def test_reused_checkpointed_module_invocations_release_independently(self, fast_sharding):
        """Nested calls to one module must retire independent hook invocations despite sharing a ds_id."""
        device, _, _ = initialize_distributed()
        engine = _initialize_zero3(_RecursiveCheckpointModel(hidden_dim=8),
                                   module_granularity_threshold=1_000_000 if fast_sharding else 0)
        assert F.linear is zero3_linear_wrap
        assert bool(getattr(engine.module, "_z3_leaf", False)) is fast_sharding
        value = torch.randn(2, 8, device=device, dtype=torch.float32, requires_grad=True)

        engine.backward(engine(value).sum())
        _synchronize()

        assert value.grad is not None and torch.isfinite(value.grad).all()
        _assert_checkpoint_state_clean(engine)
        engine.destroy()

    def test_recomputed_parameter_releases_at_last_activation_consumer(self):
        """Frozen param should release at its real backward consumer, not at outer cleanup."""
        device, _, _ = initialize_distributed()
        model = _ReleaseTimingModel(hidden_dim=8)
        engine = _initialize_zero3(model)
        value = torch.randn(2, 8, device=device, dtype=torch.float32, requires_grad=True)

        engine.backward(engine(value).sum())
        _synchronize()

        assert model.observations, "the last-consumer autograd boundary did not execute"
        for observation in model.observations:
            assert observation["status"] == ZeroParamStatus.NOT_AVAILABLE, (
                "frozen parameter stayed gathered after its last activation consumer: "
                f"status={observation['status']}, active={sorted(observation['active_sub_modules'])}")
        _assert_checkpoint_state_clean(engine)
        engine.destroy()

    def test_no_grad_reuse_keeps_frozen_parameter_for_backward(self):
        """A no-grad call must not release the weights an earlier call of the same module saved for backward."""
        device, _, _ = initialize_distributed()
        model = _NoGradReuseModel(hidden_dim=8)
        reference = copy.deepcopy(model).to(device)
        engine = _initialize_zero3(model)

        # The later iterations run under a complete trace.
        for _ in range(3):
            value = torch.randn(2, 8, device=device, dtype=torch.float32, requires_grad=True)
            expected_grad, = torch.autograd.grad(reference(value).sum(), value)

            engine.backward(engine(value).sum())
            _synchronize()

            torch.testing.assert_close(value.grad, expected_grad)
            _assert_checkpoint_state_clean(engine)

        engine.destroy()

    def test_no_grad_checkpoint_input_direct_backward_releases(self):
        """Direct Tensor.backward must run the no-grad-input checkpoint cleanup after each microbatch."""
        device, _, _ = initialize_distributed()
        engine = _initialize_zero3(_NoGradInputModel(hidden_dim=8), gradient_accumulation_steps=2)

        for microbatch in range(2):
            value = torch.randn(2, 8, device=device, dtype=torch.float32, requires_grad=False)
            engine(value).sum().backward()
            _synchronize()
            _assert_checkpoint_state_clean(engine)
            engine.step()

        engine.destroy()

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
    def test_no_grad_checkpoint_input_scaled_backward_releases(self, dtype):
        """engine.scale(loss).backward() must also drain no-grad checkpoint leftovers."""
        if dtype == torch.float16 and not get_accelerator().is_fp16_supported():
            pytest.skip("fp16 is not supported on this accelerator")
        if dtype == torch.bfloat16 and not get_accelerator().is_bf16_supported():
            pytest.skip("bf16 is not supported on this accelerator")
        device, _, _ = initialize_distributed()
        engine = _initialize_zero3(_NoGradInputModel(hidden_dim=8), dtype=dtype)
        param_dtype = next(engine.module.parameters()).dtype
        value = torch.randn(2, 8, device=device, dtype=param_dtype, requires_grad=False)

        engine.scale(engine(value).sum()).backward()
        _synchronize()

        _assert_checkpoint_state_clean(engine)
        engine.step()
        engine.destroy()

    def test_nonreentrant_checkpoint_early_stop_unwinds_for_clean_retry(self):
        """Non-reentrant early-stop must balance hooks and release replay params for reuse."""
        device, _, _ = initialize_distributed()
        model = _EarlyStopCheckpointModel(hidden_dim=8)
        engine = _initialize_zero3(model)

        for _ in range(2):
            value = torch.randn(2, 8, device=device, dtype=torch.float32, requires_grad=True)
            engine.backward(engine(value).sum())
            _synchronize()
            _assert_checkpoint_state_clean(engine)
            engine.step()

        assert model.recompute_started == 2, "checkpoint replay did not execute once per backward"
        assert model.recompute_reached_tail == 0, "the test topology did not trigger non-reentrant early-stop"
        engine.destroy()

    def test_recompute_forward_exception_unwinds_for_clean_retry(self):
        """An exception during replay must unwind the GraphTask so a retry starts clean."""
        device, _, _ = initialize_distributed()
        model = _RecomputeExceptionModel(hidden_dim=8)
        engine = _initialize_zero3(model)
        value = torch.randn(2, 8, device=device, dtype=torch.float32, requires_grad=True)

        try:
            engine.backward(engine(value).sum())
        except RuntimeError as error:
            assert "injected checkpoint recompute forward" in str(error)
        else:
            raise AssertionError("the injected recompute exception did not execute")

        model.raise_during_recompute = False
        retry = torch.randn(2, 8, device=device, dtype=torch.float32, requires_grad=True)
        engine(retry).sum().backward()
        _synchronize()

        assert retry.grad is not None and torch.isfinite(retry.grad).all()
        _assert_checkpoint_state_clean(engine)
        engine.destroy()

    def test_reset_step_drains_incomplete_backward_state(self):
        """The next root forward's reset must drain state left by an aborted backward."""
        device, _, _ = initialize_distributed()
        model = _IncompleteBackwardModel(hidden_dim=8)
        engine = _initialize_zero3(model)
        value = torch.randn(2, 8, device=device, dtype=torch.float32, requires_grad=True)

        try:
            engine.backward(engine(value).sum())
        except RuntimeError as error:
            assert "injected incomplete checkpoint backward" in str(error)
        else:
            raise AssertionError("the injected incomplete backward did not execute")

        observe_reset = {"enabled": True}

        def _observe_after_deepspeed_reset(module, unused_inputs):
            if observe_reset["enabled"]:
                _assert_checkpoint_state_clean(engine)
                observe_reset["enabled"] = False

        handle = engine.module.register_forward_pre_hook(_observe_after_deepspeed_reset)
        retry = torch.randn(2, 8, device=device, dtype=torch.float32, requires_grad=True)
        engine(retry).sum().backward()
        _synchronize()
        handle.remove()

        assert not observe_reset["enabled"], "the post-reset observer did not execute"
        _assert_checkpoint_state_clean(engine)
        engine.destroy()

    def test_frozen_parameter_without_backward_consumer_releases_at_last_use(self):
        """Frozen param with no backward consumer should release at its last use, not at epilogue."""
        device, _, _ = initialize_distributed()
        model = _FrozenNoConsumerModel(vocab_size=16, hidden_dim=8)
        engine = _initialize_zero3(model)
        indices = torch.randint(0, 16, (2, 4), device=device)

        engine.backward(engine(indices))
        _synchronize()

        assert model.observations, "the frozen-parameter last-use boundary did not execute"
        for observation in model.observations:
            assert observation["status"] == ZeroParamStatus.NOT_AVAILABLE, (
                "frozen parameter with no backward consumer stayed gathered after its last use: "
                f"status={observation['status']}, active={sorted(observation['active_sub_modules'])}")
        _assert_checkpoint_state_clean(engine)
        engine.destroy()

    def test_checkpoint_external_parameter_lifecycle(self):
        """A checkpoint-replayed external param must stay AVAILABLE at each consumer and clean up after."""
        device, _, _ = initialize_distributed()
        model = _ExternalCheckpointModel(hidden_dim=8)
        engine = _initialize_zero3(model)

        for _ in range(2):
            value = torch.randn(2, 8, device=device, dtype=torch.float32, requires_grad=True)
            engine.backward(engine(value))
            _synchronize()
            assert value.grad is not None and torch.isfinite(value.grad).all()
            _assert_checkpoint_state_clean(engine, require_partitioned=False)
            engine.step()

        assert model.external_consumer_statuses
        assert all(status == ZeroParamStatus.AVAILABLE for status in model.external_consumer_statuses)
        assert model.producer.bias.is_external_param
        engine.destroy()
