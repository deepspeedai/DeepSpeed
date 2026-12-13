# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import pytest
import deepspeed.comm as dist
import torch
import math
import importlib

from unit.common import DistributedTest
from unit.simple_model import random_dataloader, SimpleModel
from unit.util import bf16_required_version_check

import deepspeed
from deepspeed.utils import safe_get_full_fp32_param, safe_get_full_grad, safe_get_full_model_grads, safe_get_full_optimizer_state
from deepspeed.utils import safe_set_full_fp32_param, safe_set_full_grad, safe_set_full_optimizer_state
from deepspeed.utils import safe_get_local_fp32_param, safe_get_local_grad, safe_get_local_optimizer_state
from deepspeed.utils import safe_set_local_fp32_param, safe_set_local_grad, safe_set_local_optimizer_state
from deepspeed.utils import safe_update_full_grad_vectorized
from deepspeed.utils.mixed_precision_linkage import link_hp_params
from deepspeed.runtime.zero.offload_config import OffloadDeviceEnum, OffloadStateTypeEnum
from deepspeed.ops.aio import AsyncIOBuilder
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.swap_tensor import MIN_SWAPPABLE_BYTES

tensor_fragment_module = importlib.import_module("deepspeed.utils.tensor_fragment")

WEIGHT_KEY = 'weight'
FIRST_ORDER_KEY = 'exp_avg'
SECOND_ORDER_KEY = 'exp_avg_sq'
GRADIENT_KEY = 'gradient'


@pytest.mark.parametrize("full_accumulation_buffer", [True, False])
@pytest.mark.parametrize("model_wide", [True, False])
def test_full_gradient_reconstruction_uses_only_the_owned_fragment(monkeypatch, full_accumulation_buffer, model_wide):
    reference = torch.tensor([5.5, 11.0, 16.5, 22.0])
    for rank in range(2):
        param = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
        local_gradient = reference if full_accumulation_buffer else reference.narrow(0, 2 * rank, 2)
        link_hp_params(lp_param_list=[param],
                       flat_hp_partition=torch.zeros(2),
                       gradient_dict={0: [local_gradient]},
                       offload_gradient_dict={},
                       use_offload=False,
                       param_group_index=0,
                       partition_start=2 * rank,
                       partition_size=2,
                       dp_group=object())
        peer_contribution = torch.zeros_like(reference)
        peer_start = 2 * (1 - rank)
        peer_contribution[peer_start:peer_start + 2] = reference[peer_start:peer_start + 2]

        def sum_peer_fragment(tensor, *, group, _peer=peer_contribution):
            tensor.add_(_peer)

        def sum_peer_fragments(tensors, *, group):
            for tensor in tensors:
                sum_peer_fragment(tensor, group=group)

        monkeypatch.setattr(dist, "all_reduce", sum_peer_fragment)
        monkeypatch.setattr(dist, "has_all_reduce_coalesced", lambda: True)
        monkeypatch.setattr(dist, "all_reduce_coalesced", sum_peer_fragments)
        # A full BF16 buffer must not be contributed twice when the parameter spans partitions.
        if model_wide:
            model = torch.nn.Module()
            model.register_parameter('weight', param)
            actual = safe_get_full_model_grads(model)['weight']
        else:
            actual = safe_get_full_grad(param)
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)


def test_safe_get_full_model_grads_prefers_fp32_accumulation(monkeypatch):
    model = torch.nn.Linear(4, 1, bias=False, dtype=torch.bfloat16)
    gradient = torch.full_like(model.weight, 1.00390625, dtype=torch.float32)
    model.weight.grad = torch.ones_like(model.weight)
    model.weight._hp_grad = gradient
    link_hp_params(lp_param_list=[model.weight],
                   flat_hp_partition=torch.zeros(4),
                   gradient_dict={0: [gradient]},
                   offload_gradient_dict={},
                   use_offload=False,
                   param_group_index=0,
                   partition_start=0,
                   partition_size=4,
                   dp_group=object())
    monkeypatch.setattr(dist, "has_all_reduce_coalesced", lambda: True)
    monkeypatch.setattr(dist, "all_reduce_coalesced", lambda tensors, group: None)

    actual = safe_get_full_model_grads(model)['weight']
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, gradient, rtol=0, atol=0)


def _link_first_half(param):
    link_hp_params(lp_param_list=[param],
                   flat_hp_partition=torch.zeros(2, device=param.device),
                   gradient_dict={},
                   offload_gradient_dict={},
                   use_offload=False,
                   param_group_index=0,
                   partition_start=0,
                   partition_size=2,
                   dp_group=object())


def test_fragment_mapping_does_not_keep_the_gradient_accumulator_alive():
    # Autograd runs a parameter's gradient hooks on the stream that was current when its AccumulateGrad node
    # was created. A mapping that kept the node alive would pin every later backward to the stream of link time.
    param = torch.nn.Parameter(torch.zeros(4))
    _link_first_half(param)
    reused = []
    for _ in range(2):
        loss = (param * 2).sum()
        node = torch.autograd.graph.get_gradient_edge(param).node
        reused.append("from_earlier_iteration" in node.metadata)
        node.metadata["from_earlier_iteration"] = True
        loss.backward()
        del loss, node
    assert reused == [False, False]


@pytest.mark.skipif(get_accelerator().resolves_data_dependency() or not get_accelerator().is_available(),
                    reason="Requires an accelerator with streams")
def test_gradient_hook_runs_on_the_backward_stream_after_linking():
    accelerator = get_accelerator()
    param = torch.nn.Parameter(torch.zeros(4, device=accelerator.device_name()))
    _link_first_half(param)
    hook_streams = []
    param.register_post_accumulate_grad_hook(lambda _: hook_streams.append(accelerator.current_stream()))
    stream = accelerator.Stream()
    with accelerator.stream(stream):
        (param * 2).sum().backward()
    assert hook_streams == [stream]


def validate_tensor(model, api_type, opt_states):
    assert api_type in ["full", "local"]
    for _, lp in model.named_parameters():
        param_list = []
        if opt_states:
            param_list.append(
                safe_get_full_optimizer_state(lp, 'exp_avg') if api_type ==
                "full" else safe_get_local_optimizer_state(lp, 'exp_avg'))
            param_list.append(
                safe_get_full_optimizer_state(lp, 'exp_avg_sq') if api_type ==
                "full" else safe_get_local_optimizer_state(lp, 'exp_avg_sq'))
        else:
            param_list.append(safe_get_full_fp32_param(lp) if api_type == "full" else safe_get_local_fp32_param(lp))
            param_list.append(safe_get_full_grad(lp) if api_type == "full" else safe_get_local_grad(lp))
        if lp.requires_grad:
            assert all([p is not None for p in param_list])
        else:
            assert all([p is None for p in param_list])


class MyModel(torch.nn.Module):

    def __init__(self, hidden_dim, frozen_weights):
        super(MyModel, self).__init__()
        self.act = torch.nn.ReLU()
        self.cel = torch.nn.CrossEntropyLoss()
        self.linears = torch.nn.ModuleList(
            [torch.nn.Linear(hidden_dim, 1),
             torch.nn.Linear(1, 1),
             torch.nn.Linear(1, hidden_dim)])
        if frozen_weights:
            self.linears[0].weight.requires_grad = False
            self.linears[0].bias.requires_grad = False

    def forward(self, x, y):
        for l in self.linears:
            x = l(x)
            x = self.act(x)
        return self.cel(x, y)


class _GradientMapping:

    def __init__(self, gradient, start=0):
        self.gradient = gradient
        self.lp_fragment_address = type("Address", (), {"start": start, "numel": gradient.numel()})()

    def get_lp_grad_fragment(self, _):
        return self.gradient


class _NamedParameterModel:

    def __init__(self, parameters):
        self.parameters = parameters

    def named_parameters(self):
        return self.parameters


def test_safe_get_full_model_grads_coalesces_zero_gradients(monkeypatch):
    first = torch.nn.Parameter(torch.zeros(2))
    first._hp_mapping = _GradientMapping(torch.tensor([1.0, 2.0]))
    first._index_in_param_group = 0
    first._dp_group = object()

    second = torch.nn.Parameter(torch.zeros(3))
    second._hp_mapping = _GradientMapping(torch.tensor([3.0]), start=1)
    second._index_in_param_group = 0
    second._dp_group = first._dp_group

    calls = []

    def all_reduce_coalesced(buffers, group=None):
        calls.append((buffers, group))

    monkeypatch.setattr(tensor_fragment_module.dist, "has_all_reduce_coalesced", lambda: True)
    monkeypatch.setattr(tensor_fragment_module.dist, "all_reduce_coalesced", all_reduce_coalesced)

    grads = tensor_fragment_module.safe_get_full_model_grads(
        _NamedParameterModel([("first", first), ("second", second)]))

    assert len(calls) == 1
    assert len(calls[0][0]) == 2
    assert torch.equal(grads["first"], torch.tensor([1.0, 2.0]))
    assert torch.equal(grads["second"], torch.tensor([0.0, 3.0, 0.0]))


@pytest.mark.parametrize('coalesced', [True, False])
def test_safe_get_full_model_grads_includes_unowned_zero_buffers(monkeypatch, coalesced):
    first = torch.nn.Parameter(torch.zeros(2))
    first._hp_mapping = _GradientMapping(torch.tensor([1.0, 2.0]))
    first._index_in_param_group = 0
    first._dp_group = object()

    unowned = torch.nn.Parameter(torch.zeros(3))
    unowned._hp_mapping = None
    unowned._dp_group = first._dp_group

    calls = []

    def all_reduce_coalesced(buffers, group=None):
        calls.append((buffers, group))
        buffers[1].add_(torch.tensor([4.0, 5.0, 6.0]))

    def all_reduce(buffer, group=None):
        calls.append(([buffer], group))
        if buffer.numel() == 3:
            buffer.add_(torch.tensor([4.0, 5.0, 6.0]))

    monkeypatch.setattr(tensor_fragment_module.dist, "has_all_reduce_coalesced", lambda: coalesced)
    monkeypatch.setattr(tensor_fragment_module.dist, "all_reduce_coalesced", all_reduce_coalesced)
    monkeypatch.setattr(tensor_fragment_module.dist, "all_reduce", all_reduce)

    grads = tensor_fragment_module.safe_get_full_model_grads(
        _NamedParameterModel([("first", first), ("unowned", unowned)]))

    assert len(calls) == (1 if coalesced else 2)
    assert all(group is first._dp_group for _, group in calls)
    assert torch.equal(grads["first"], torch.tensor([1.0, 2.0]))
    assert torch.equal(grads["unowned"], torch.tensor([4.0, 5.0, 6.0]))


def test_safe_get_full_model_grads_separates_groups(monkeypatch):
    first = torch.nn.Parameter(torch.zeros(2))
    second = torch.nn.Parameter(torch.zeros(2))
    for param in (first, second):
        param._hp_mapping = None
        param._dp_group = object()

    contributions = {first._dp_group: 2.0, second._dp_group: 3.0}

    def all_reduce_coalesced(buffers, group=None):
        for buffer in buffers:
            buffer.add_(contributions[group])

    monkeypatch.setattr(tensor_fragment_module.dist, "has_all_reduce_coalesced", lambda: True)
    monkeypatch.setattr(tensor_fragment_module.dist, "all_reduce_coalesced", all_reduce_coalesced)

    grads = safe_get_full_model_grads(_NamedParameterModel([("first", first), ("second", second)]))
    assert torch.equal(grads["first"], torch.full((2, ), 2.0))
    assert torch.equal(grads["second"], torch.full((2, ), 3.0))


def test_safe_get_full_model_grads_local_gradients():
    model = torch.nn.Linear(2, 1)
    model.weight.grad = torch.ones_like(model.weight)

    grads = safe_get_full_model_grads(model)
    assert grads["weight"] is model.weight.grad
    assert grads["bias"] is None


class TestFullModelGrads(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize('zero_stage', [1, 2])
    def test_matches_unpartitioned_gradients(self, zero_stage):
        import copy

        torch.manual_seed(123)
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 1))
        model.register_parameter('frozen', torch.nn.Parameter(torch.ones(1), requires_grad=False))
        reference = copy.deepcopy(model).to(get_accelerator().current_device_name())
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        engine, _, _, _ = deepspeed.initialize(model=model,
                                               optimizer=optimizer,
                                               config={
                                                   "train_micro_batch_size_per_gpu": 2,
                                                   "zero_optimization": {
                                                       "stage": zero_stage
                                                   }
                                               })
        inputs = torch.arange(8, device=engine.device, dtype=torch.float32).reshape(2, 4) / 8
        all_inputs = torch.cat([inputs + rank for rank in range(dist.get_world_size())])
        reference(all_inputs).square().mean().backward()
        engine.backward(engine(inputs + dist.get_rank()).square().mean())

        try:
            grads = safe_get_full_model_grads(engine.module)
            for name, param in reference.named_parameters():
                if param.grad is None:
                    assert grads[name] is None
                else:
                    torch.testing.assert_close(grads[name], param.grad)
                    torch.testing.assert_close(grads[name],
                                               safe_get_full_grad(dict(engine.module.named_parameters())[name]))
            engine.step()
        finally:
            engine.destroy()


class ScaleModel(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(4))

    def forward(self, x):
        return (self.weight * x).sum()


def run_fragmented_model(model, config_dict, hidden_dim, dtype, validate_after_bwd, validate_after_step):
    model, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)
    data_loader = random_dataloader(model=model,
                                    total_samples=10,
                                    hidden_dim=hidden_dim,
                                    device=model.device,
                                    dtype=dtype)
    dist.barrier()
    for n, batch in enumerate(data_loader):
        loss = model(batch[0], batch[1])
        model.backward(loss)
        validate_after_bwd(model)
        model.step()
        validate_after_step(model)

    # Needed in ZeRO 3. Not doing so can give memory leak
    model.destroy()


@pytest.mark.parametrize('frozen_weights', [True, False])
class TestTensorFragmentGet(DistributedTest):
    # Need multiple gpus to test possible hanging
    world_size = 2
    reuse_dist_env = True

    @pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
    @pytest.mark.parametrize('api_type', ['local', 'full'])
    @pytest.mark.parametrize('zero_stage', [1, 2, 3])
    @pytest.mark.parametrize(
        'offload_device',
        [
            OffloadDeviceEnum.none,
            OffloadDeviceEnum.cpu,
            pytest.param(OffloadDeviceEnum.nvme, marks=pytest.mark.sequential),
        ],
    )
    def test_zero_fragments(self, tmpdir, dtype, api_type, zero_stage, offload_device, frozen_weights):
        if not dtype in get_accelerator().supported_dtypes():
            pytest.skip(f"{get_accelerator()._name} does not support {dtype} data type")

        if offload_device == OffloadDeviceEnum.nvme:
            if zero_stage != 3:
                pytest.skip(f"Nvme offload not supported for zero stage {zero_stage}")
            if not deepspeed.ops.__compatible_ops__[AsyncIOBuilder.NAME]:
                pytest.skip('Skip tests since async-io is not compatible')

        if api_type == "local" and zero_stage != 3:
            pytest.skip(f"Local APIs only for zero stage 3 but current stage is {zero_stage}")

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-6
                }
            },
            "zero_optimization": {
                "stage": zero_stage,
            }
        }

        if dtype == torch.half:
            config_dict["fp16"] = {"enabled": True, "initial_scale_power": 2}
        elif dtype == torch.bfloat16:
            config_dict["bf16"] = {"enabled": True}

        if offload_device == OffloadDeviceEnum.cpu:
            config_dict["zero_optimization"]["offload_optimizer"] = {"device": offload_device}
        elif offload_device == OffloadDeviceEnum.nvme:
            config_dict["zero_optimization"]["offload_optimizer"] = {
                "device": offload_device,
                "nvme_path": str(tmpdir)
            }

        hidden_dim = MIN_SWAPPABLE_BYTES
        if zero_stage == 3:
            with deepspeed.zero.Init(config_dict_or_path=config_dict):
                model = MyModel(hidden_dim, frozen_weights)
        else:
            model = MyModel(hidden_dim, frozen_weights)

        validate_after_bwd = lambda model: validate_tensor(model, api_type, opt_states=False)
        validate_after_step = lambda model: validate_tensor(model, api_type, opt_states=True)

        run_fragmented_model(model, config_dict, hidden_dim, dtype, validate_after_bwd, validate_after_step)

    def test_bf16_optimizer_fragments(self, frozen_weights):
        if get_accelerator().device_name() == "cpu":
            pytest.skip("CPU accelerator does not support this test yet.")
        if frozen_weights:
            pytest.skip("TODO: Frozen weights not currently supported by BF16 Optimizer")

        if not bf16_required_version_check():
            pytest.skip(
                " DeepSpeed BFloat16 tests need torch >= 1.10, NCCL >= 2.10.3, CUDA > =11.0 and HW support for BFloat16 to run correctly"
            )
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-6
                }
            },
            "bf16": {
                "enabled": True
            },
            # Use fp32 gradient accumulation to ensure BF16_Optimizer is used
            # (bf16 model + bf16 grad_accum uses FP16_Optimizer which doesn't support tensor fragment APIs)
            "data_types": {
                "grad_accum_dtype": "fp32"
            },
            "zero_optimization": {
                "stage": 1,
            }
        }

        hidden_dim = 128
        model = MyModel(hidden_dim, frozen_weights)

        api_type = "full"
        validate_after_bwd = lambda model: validate_tensor(model, api_type, opt_states=False)
        validate_after_step = lambda model: validate_tensor(model, api_type, opt_states=True)

        run_fragmented_model(model, config_dict, hidden_dim, torch.bfloat16, validate_after_bwd, validate_after_step)


class TestZeroBf16Fp32GradAccum(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize(
        'zero_stage, zero_options',
        [
            pytest.param(1, {}, id="stage1"),
            pytest.param(2, {}, id="stage2"),
            pytest.param(2, {"offload_optimizer": {
                "device": "cpu"
            }}, id="stage2-cpu-offload"),
            pytest.param(2, {"contiguous_gradients": False}, id="stage2-noncontiguous"),
            pytest.param(3, {}, id="stage3"),
        ],
    )
    def test_safe_get_full_grad_preserves_fp32_accumulated_average(self, zero_stage, zero_options):
        # Catches storing or accumulating fp32 communication results in a bf16 partition.
        if not get_accelerator().is_bf16_supported():
            pytest.skip("requires bf16")

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": 4,
            "steps_per_print": 1,
            "communication_data_type": "fp32",
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-6,
                    "torch_adam": True
                }
            },
            "bf16": {
                "enabled": True
            },
            "data_types": {
                "grad_accum_dtype": "fp32"
            },
            "zero_optimization": {
                "stage": zero_stage,
                **zero_options,
            }
        }

        model = ScaleModel()
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)

        rank = dist.get_rank()
        local_grad = 1.0 if rank == 0 else 1.0078125
        x = torch.full((4, ), local_grad, dtype=torch.bfloat16, device=engine.device)
        for micro_step in range(engine.gradient_accumulation_steps()):
            engine.backward(engine(x))
            if not engine.is_gradient_accumulation_boundary():
                engine.step()

        grad = safe_get_full_grad(engine.module.weight)
        model_grad = safe_get_full_model_grads(engine.module)['weight']
        expected = torch.full((4, ), 1.00390625, dtype=torch.float32, device=engine.device)
        assert grad.dtype == torch.float32
        assert model_grad.dtype == torch.float32
        torch.testing.assert_close(grad, expected, rtol=0, atol=0)
        torch.testing.assert_close(model_grad, expected, rtol=0, atol=0)

        engine.destroy()

    def test_dynamic_gradient_offload_preserves_optimizer_input(self):
        if not get_accelerator().is_bf16_supported():
            pytest.skip("requires bf16")

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "communication_data_type": "fp32",
            "zero_allow_untested_optimizer": True,
            "optimizer": {
                "type": "SGD",
                "params": {
                    "lr": 1.0
                }
            },
            "bf16": {
                "enabled": True
            },
            "data_types": {
                "grad_accum_dtype": "fp32"
            },
            "zero_optimization": {
                "stage": 2,
            },
        }

        model = ScaleModel()
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)
        x = torch.arange(1, 5, dtype=torch.bfloat16, device=engine.device)
        engine.backward(engine(x))
        engine.offload_states(include=[OffloadStateTypeEnum.lp_grads], pin_memory=False)
        engine.reload_states()

        weight_before = engine.module.weight.detach().clone()
        replacement_grad = torch.zeros(4, dtype=torch.float32, device=engine.device)
        safe_set_full_grad(engine.module.weight, replacement_grad)
        engine.step()

        torch.testing.assert_close(engine.module.weight, weight_before, rtol=0, atol=0)
        engine.destroy()


def create_random_values(model, key_list, group, grad_dtype):
    param_values = {}
    for n, lp in model.named_parameters():
        param_shape = lp.ds_shape if hasattr(lp, 'ds_id') else lp.shape
        param_values[n] = {}
        for key in key_list:
            dtype = grad_dtype if key == GRADIENT_KEY else torch.float32
            rand_value = torch.rand(param_shape, dtype=dtype, device=model.device)
            dist.broadcast(rand_value, src=0, group=group)
            param_values[n][key] = rand_value
    return param_values


def set_param_values_with_dict(model, value_dict):
    for n, lp in model.named_parameters():
        for key, value_tensor in value_dict[n].items():
            if key == GRADIENT_KEY:
                safe_set_full_grad(lp, value_tensor)
            elif key == WEIGHT_KEY:
                safe_set_full_fp32_param(lp, value_tensor)
            else:
                safe_set_full_optimizer_state(lp, value_tensor, key)


def update_param_values_with_dict(model, value_dict):
    new_grad_values = {}
    for n, lp in model.named_parameters():
        if GRADIENT_KEY in value_dict[n]:
            new_grad_values[id(lp)] = value_dict[n][GRADIENT_KEY]

    def update_gradient_callback(old_value, param):
        return new_grad_values[id(param)]

    update_param_list = []
    for n, lp in model.named_parameters():
        for key, value_tensor in value_dict[n].items():
            if key == GRADIENT_KEY:
                update_param_list.append(lp)

    if len(update_param_list) > 0:
        safe_update_full_grad_vectorized(update_param_list, update_gradient_callback)


def validate_param_values_with_dict(model, value_dict):
    for n, lp in model.named_parameters():
        for key, expected_tensor in value_dict[n].items():
            if key == GRADIENT_KEY:
                actual_tensor = safe_get_full_grad(lp)
            elif key == WEIGHT_KEY:
                actual_tensor = safe_get_full_fp32_param(lp)
            else:
                actual_tensor = safe_get_full_optimizer_state(lp, key)

            assert torch.equal(expected_tensor, actual_tensor)


def create_random_values_for_local(model, key_list, group, grad_dtype):
    param_values = {}
    for n, lp in model.named_parameters():
        param_shape = lp.ds_tensor.shape
        param_values[n] = {}
        for key in key_list:
            dtype = grad_dtype if key == GRADIENT_KEY else torch.float32
            rand_value = torch.rand(param_shape, dtype=dtype, device=model.device)
            param_values[n][key] = rand_value
    return param_values


def set_local_param_values_with_dict(model, value_dict):
    for n, lp in model.named_parameters():

        for key, value_tensor in value_dict[n].items():
            if key == GRADIENT_KEY:
                safe_set_local_grad(lp, value_tensor)
            elif key == WEIGHT_KEY:
                safe_set_local_fp32_param(lp, value_tensor)
            else:
                safe_set_local_optimizer_state(lp, value_tensor, key)


def validate_local_param_values_with_dict(model, value_dict):
    for n, lp in model.named_parameters():
        for key, expected_tensor in value_dict[n].items():
            if key == GRADIENT_KEY:
                actual_tensor = safe_get_local_grad(lp)
            elif key == WEIGHT_KEY:
                actual_tensor = safe_get_local_fp32_param(lp)
            else:
                actual_tensor = safe_get_local_optimizer_state(lp, key)

            assert torch.equal(expected_tensor, actual_tensor)


helper_funcs_mapping = {
    "full": {
        "create_random_values": create_random_values,
        "set_param_values_with_dict": set_param_values_with_dict,
        "update_param_values_with_dict": update_param_values_with_dict,
        "validate_param_values_with_dict": validate_param_values_with_dict,
    },
    "local": {
        "create_random_values": create_random_values_for_local,
        "set_param_values_with_dict": set_local_param_values_with_dict,
        "validate_param_values_with_dict": validate_local_param_values_with_dict
    }
}


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
class TestTensorFragmentSet(DistributedTest):
    # Need multiple gpus to test possible hanging
    world_size = 2
    reuse_dist_env = True

    @pytest.mark.parametrize('api_type', ['local', 'full'])
    @pytest.mark.parametrize('zero_stage', [1, 2, 3])
    @pytest.mark.parametrize('offload_device', [OffloadDeviceEnum.none, OffloadDeviceEnum.cpu, OffloadDeviceEnum.nvme])
    def test_zero_fragments(self, tmpdir, api_type, zero_stage, offload_device, dtype):
        if not dtype in get_accelerator().supported_dtypes():
            pytest.skip(f"{get_accelerator()._name} does not support {dtype} data type")

        if dtype == torch.bfloat16 and not bf16_required_version_check(accelerator_check=False):
            pytest.skip(
                " DeepSpeed BFloat16 tests need torch >= 1.10, NCCL >= 2.10.3, CUDA > =11.0 and HW support for BFloat16 to run correctly"
            )

        if api_type == "local" and zero_stage != 3:
            pytest.skip(f"Local APIs only for zero stage 3 but current stage is {zero_stage}")

        if offload_device == OffloadDeviceEnum.nvme:
            if zero_stage != 3:
                pytest.skip(f"Nvme offload not supported for zero stage {zero_stage}")
            if not deepspeed.ops.__compatible_ops__[AsyncIOBuilder.NAME]:
                pytest.skip('Skip tests since async-io is not compatible')

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-6
                }
            },
            "zero_optimization": {
                "stage": zero_stage,
            }
        }

        if offload_device == OffloadDeviceEnum.cpu:
            config_dict["zero_optimization"]["offload_optimizer"] = {"device": offload_device}
        elif offload_device == OffloadDeviceEnum.nvme:
            config_dict["zero_optimization"]["offload_optimizer"] = {
                "device": offload_device,
                "nvme_path": str(tmpdir)
            }

        if dtype == torch.float16:
            config_dict["fp16"] = {"enabled": True, "initial_scale_power": 8}
        elif dtype == torch.bfloat16:
            config_dict["bf16"] = {"enabled": True}

        hidden_dim = int(math.sqrt(MIN_SWAPPABLE_BYTES))
        if zero_stage == 3:
            config_dict["zero_optimization"]["param_persistence_threshold"] = hidden_dim
            with deepspeed.zero.Init(config_dict_or_path=config_dict):
                model = SimpleModel(hidden_dim)
        else:
            model = SimpleModel(hidden_dim)

        world = dist.get_world_size()
        group = dist.new_group(ranks=list(range(world)))

        dist.barrier()

        def after_bwd_validate_func(model):
            state_keys = [WEIGHT_KEY, GRADIENT_KEY]
            helper_funcs = helper_funcs_mapping[api_type]
            optim_state_values = helper_funcs["create_random_values"](model, state_keys, group, grad_dtype=dtype)
            helper_funcs["set_param_values_with_dict"](model, optim_state_values)
            helper_funcs["validate_param_values_with_dict"](model, optim_state_values)

        def after_step_validate_func(model):
            state_keys = [WEIGHT_KEY, FIRST_ORDER_KEY, SECOND_ORDER_KEY]
            helper_funcs = helper_funcs_mapping[api_type]
            optim_state_values = helper_funcs["create_random_values"](model, state_keys, group, grad_dtype=dtype)
            helper_funcs["set_param_values_with_dict"](model, optim_state_values)
            helper_funcs["validate_param_values_with_dict"](model, optim_state_values)

        run_fragmented_model(model, config_dict, hidden_dim, dtype, after_bwd_validate_func, after_step_validate_func)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
class TestTensorFragmentUpdate(DistributedTest):
    # Need multiple gpus to test possible hanging
    world_size = 2
    reuse_dist_env = True

    @pytest.mark.parametrize('torch_adam', [False, True])
    @pytest.mark.parametrize('zero_stage', [1, 2, 3])
    @pytest.mark.parametrize('offload_device', [OffloadDeviceEnum.none, OffloadDeviceEnum.cpu, OffloadDeviceEnum.nvme])
    def test_zero_fragments(self, tmpdir, torch_adam, zero_stage, offload_device, dtype):
        if not dtype in get_accelerator().supported_dtypes():
            pytest.skip(f"{get_accelerator()._name} does not support {dtype} data type")

        if offload_device == OffloadDeviceEnum.nvme:
            if zero_stage != 3:
                pytest.skip(f"Nvme offload not supported for zero stage {zero_stage}")
            if not deepspeed.ops.__compatible_ops__[AsyncIOBuilder.NAME]:
                pytest.skip('Skip tests since async-io is not compatible')

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-6,
                    "torch_adam": torch_adam
                }
            },
            "zero_optimization": {
                "stage": zero_stage,
            }
        }

        if offload_device == OffloadDeviceEnum.cpu:
            config_dict["zero_optimization"]["offload_optimizer"] = {"device": offload_device}
        elif offload_device == OffloadDeviceEnum.nvme:
            config_dict["zero_optimization"]["offload_optimizer"] = {
                "device": offload_device,
                "nvme_path": str(tmpdir)
            }

        if dtype == torch.float16:
            config_dict["fp16"] = {"enabled": True, "initial_scale_power": 8}
        elif dtype == torch.bfloat16:
            config_dict["bf16"] = {"enabled": True}

        hidden_dim = int(math.sqrt(MIN_SWAPPABLE_BYTES))
        if zero_stage == 3:
            config_dict["zero_optimization"]["param_persistence_threshold"] = hidden_dim
            with deepspeed.zero.Init(config_dict_or_path=config_dict):
                model = SimpleModel(hidden_dim)
        else:
            model = SimpleModel(hidden_dim)

        world = dist.get_world_size()
        group = dist.new_group(ranks=list(range(world)))

        dist.barrier()

        api_type = "full"

        def after_bwd_validate_func(model):
            state_keys = [GRADIENT_KEY]
            helper_funcs = helper_funcs_mapping[api_type]
            optim_state_values = helper_funcs["create_random_values"](model, state_keys, group, grad_dtype=dtype)
            helper_funcs["update_param_values_with_dict"](model, optim_state_values)
            helper_funcs["validate_param_values_with_dict"](model, optim_state_values)

        def after_step_validate_func(model):
            pass

        run_fragmented_model(model, config_dict, hidden_dim, dtype, after_bwd_validate_func, after_step_validate_func)
