# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from collections import namedtuple
from dataclasses import dataclass
from types import SimpleNamespace
import torch
import pytest
import deepspeed
try:
    from torch.utils._pytree import register_pytree_node
except ImportError:
    from torch.utils._pytree import _register_pytree_node as register_pytree_node
from deepspeed.utils import safe_get_full_grad
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
from deepspeed.runtime.utils import check_internal_apis_for_count_used_parameters
from deepspeed.accelerator import get_accelerator

from utils import setup_serial_env
from unit.common import DistributedTest, preferred_dtype


class DanglingBias(torch.nn.Linear):

    def forward(self, *inputs):
        out = super().forward(*inputs)
        # return the bias to trigger a dangling external param
        return out, self.bias


class DataClass:
    """Just wraps data in an object. """

    def __init__(self, out=None, bias=None):
        self.out = out
        self.bias = bias


class DanglingBiasClass(DanglingBias):

    def forward(self, *inputs):
        out, bias = super().forward(*inputs)
        return DataClass(out=out, bias=bias)


class DanglingAttention(torch.nn.Linear):

    def __init__(self, dim=16, return_obj=False):
        super().__init__(dim, dim)
        self.dim = dim
        self.return_obj = return_obj
        if return_obj:
            self.d_linear = DanglingBiasClass(dim, dim)
        else:
            self.d_linear = DanglingBias(dim, dim)

    def forward(self, input):
        out = super().forward(input)
        if self.return_obj:
            out_obj = self.d_linear(out)
            assert out_obj.bias.ds_status == ZeroParamStatus.AVAILABLE
            # forward the external param
            return out_obj.out, out_obj.bias
        else:
            out, bias = self.d_linear(out)
            assert hasattr(bias, 'ds_status') or hasattr(bias, 'ds_param_alias')
            z3_bias = bias if hasattr(bias, 'ds_status') else bias.ds_param_alias
            assert z3_bias.ds_status == ZeroParamStatus.AVAILABLE
            return out, bias


class ModelContainer(torch.nn.Module):

    def __init__(self, dim=16, return_obj=False):
        super().__init__()
        self.dim = dim
        self.linear1 = torch.nn.Linear(dim, dim)
        self.dangler = DanglingAttention(dim, return_obj=return_obj)

    def forward(self, input):
        act1 = self.linear1(input)
        # bias is actually dangler.d_linear1.bias
        act2, bias = self.dangler(act1)
        return (act2 + bias).sum()


class DanglingExt(torch.nn.Module):

    def __init__(self, dim=16):
        super().__init__()
        self.dim = dim
        self.container = ModelContainer(dim)

    def forward(self, input):
        out = self.container(input)

        # Make sure it's at the right level of the stack
        assert len(self._external_params) == 0
        assert len(self.container._external_params) == 1
        assert len(self.container.dangler._external_params) == 0
        return out


class ModelContainerVariableOutputType(ModelContainer):

    def __init__(self, dim=16, output_type=dict):
        super().__init__()
        self.output_type = output_type
        self.dim = dim
        self.linear1 = torch.nn.Linear(dim, dim)

    def forward(self, input):
        act1 = self.linear1(input)
        if self.output_type is dict:
            return {'loss': act1.sum()}
        if self.output_type is torch.tensor:
            return act1.sum()


config = {
    "train_batch_size": 1,
    "steps_per_print": 1,
    "optimizer": {
        "type": "Adam",
        "params": {
            "lr": 0.00015
        }
    },
    "zero_optimization": {
        "stage": 3,
        "stage3_param_persistence_threshold": 1,
    }
}

if get_accelerator().is_bf16_supported():
    config["bf16"] = {"enabled": True}
elif get_accelerator().is_fp16_supported():
    config["fp16"] = {"enabled": True, "loss_scale": 138.}


class TestReturnParam(DistributedTest):
    world_size = 1

    def test_ext_param_return(self):
        setup_serial_env()

        net = DanglingExt()

        args = SimpleNamespace(local_rank=0)
        engine, _, _, _ = deepspeed.initialize(args=args, model=net, model_parameters=net.parameters(), config=config)

        for _ in range(5):
            input = torch.rand(net.dim).to(engine.device).to(preferred_dtype())
            loss = engine(input)
            engine.backward(loss)
            engine.step()

    @pytest.mark.skip('WIP')
    def test_ext_param_returnobj(self):
        setup_serial_env()
        print()

        net = ModelContainer(return_obj=True)

        args = SimpleNamespace(local_rank=0)
        engine, _, _, _ = deepspeed.initialize(args=args, model=net, model_parameters=net.parameters(), config=config)

        for _ in range(5):
            input = torch.rand(net.dim).to(engine.device).to(preferred_dtype())
            loss = engine(input)
            assert len(net._external_params) == 1
            assert len(net.dangler._external_params) == 0
            engine.backward(loss)
            engine.step()

    @pytest.mark.parametrize('output_type', [torch.tensor, dict, None])
    def test_stage_3_output_type(self, output_type):
        setup_serial_env()
        print()

        net = ModelContainerVariableOutputType(output_type=output_type)

        args = SimpleNamespace(local_rank=0)
        engine, _, _, _ = deepspeed.initialize(args=args, model=net, model_parameters=net.parameters(), config=config)

        for _ in range(1):
            input = torch.rand(net.dim).to(engine.device).to(preferred_dtype())
            loss = engine(input)
            if loss is not None:
                if isinstance(loss, dict):
                    loss = loss['loss']
                engine.backward(loss)
                engine.step()


class _SlottedBias:
    __slots__ = ('__bias', )

    def __init__(self, bias):
        self.__bias = bias

    @property
    def bias(self):
        return self.__bias


class _SlottedOutput(_SlottedBias):
    __slots__ = ('out', 'alias', 'label', 'unset')

    def __init__(self, out, bias, alias=None, label='output'):
        super().__init__(bias)
        self.out = out
        self.alias = out if alias is None else alias
        self.label = label


class _NestedSlottedOutput:
    __slots__ = ('direct', 'aux', 'label')

    def __init__(self, out, bias, label='output'):
        self.direct = out
        self.aux = {'parts': [(out, bias)]}
        self.label = label


@dataclass(frozen=True)
class _RegisteredOutput:
    out: torch.Tensor
    bias: torch.Tensor
    alias: torch.Tensor = None
    label: str = 'output'

    def __post_init__(self):
        if self.alias is None:
            object.__setattr__(self, 'alias', self.out)


register_pytree_node(_SlottedOutput, lambda v: ([v.out, v.bias, v.alias], v.label),
                     lambda values, label: _SlottedOutput(*values, label))


def _rebuild_nested_output(values, label):
    direct, aux = values
    out, bias = aux['parts'][0]
    result = _NestedSlottedOutput(out, bias, label)
    result.direct = direct
    return result


register_pytree_node(_NestedSlottedOutput, lambda v: ([v.direct, v.aux], v.label), _rebuild_nested_output)

register_pytree_node(_RegisteredOutput, lambda v: ([v.out, v.bias, v.alias], v.label),
                     lambda values, label: _RegisteredOutput(*values, label))


class _RegisteredDict(dict):

    def __init__(self, out, bias, alias=None, label='output'):
        super().__init__(label=label)
        self.out = out
        self.bias = bias
        self.alias = out if alias is None else alias
        self.label = label


class _RegisteredList(list):

    def __init__(self, out, bias, alias=None, label='output'):
        super().__init__([label])
        self.out = out
        self.bias = bias
        self.alias = out if alias is None else alias
        self.label = label


class _RegisteredTuple(tuple):

    def __new__(cls, out, bias, alias=None, label='output'):
        value = super().__new__(cls, (label, ))
        value.out = out
        value.bias = bias
        value.alias = out if alias is None else alias
        value.label = label
        return value


for output_cls in (_RegisteredDict, _RegisteredList, _RegisteredTuple):
    register_pytree_node(output_cls,
                         lambda value: ([value.out, value.bias, value.alias], value.label),
                         lambda values, label, cls=output_cls: cls(*values, label))

_REGISTERED_CONTAINER_TYPES = (_RegisteredDict, _RegisteredList, _RegisteredTuple)

_NamedOutput = namedtuple('_NamedOutput', ['out', 'bias'])


class _OpaqueAux:
    __slots__ = ('tensor', )

    def __init__(self, tensor):
        self.tensor = tensor


class _OpaqueOutput:
    __slots__ = ('out', 'aux')

    def __init__(self, out, bias):
        self.out = out
        self.aux = _OpaqueAux(bias)


class _OutputLinear(torch.nn.Linear):

    def __init__(self, output_type):
        super().__init__(4, 4)
        self.output_type = output_type

    def forward(self, inputs):
        out = super().forward(inputs)
        if self.output_type is torch.Tensor:
            return out + self.bias
        if self.output_type is tuple:
            return out, self.bias
        if self.output_type is dict:
            return {'out': out, 'bias': self.bias}
        return self.output_type(out, self.bias)


class _OutputConsumer(torch.nn.Module):

    def forward(self, value, other=None, shared=None, repeated=None):
        if other is not None:
            assert value.out is other.out
            assert value.bias is other.bias
            assert shared is repeated
            assert value.out is shared['out']
            assert value.bias is shared['bias']
        if isinstance(value, _REGISTERED_CONTAINER_TYPES):
            assert value.label == 'output'
            assert value.out is value.alias
            return value.out + value.bias
        if isinstance(value, torch.Tensor):
            return value
        if isinstance(value, tuple):
            out, bias = value
        elif isinstance(value, dict):
            out, bias = value['out'], value['bias']
        else:
            assert value.label == 'output'
            if isinstance(value, (_SlottedOutput, _RegisteredOutput)):
                assert value.out is value.alias
            if isinstance(value, _SlottedOutput):
                assert not hasattr(value, 'unset')
            if isinstance(value, _NestedSlottedOutput):
                out, bias = value.aux['parts'][0]
            else:
                out, bias = value.out, value.bias
        return out + bias


class _NestedOutputModel(torch.nn.Module):

    def __init__(self, output_type):
        super().__init__()
        self.producer = _OutputLinear(output_type)
        self.consumer = _OutputConsumer()
        self.require_external = False

    def forward(self, inputs):
        result = self.producer(inputs)
        if self.require_external and self.producer.output_type is not torch.Tensor:
            if type(result) is dict:
                bias = result['bias']
            elif isinstance(result, _NestedSlottedOutput):
                bias = result.aux['parts'][0][1]
            elif isinstance(result, (_SlottedOutput, _RegisteredOutput) + _REGISTERED_CONTAINER_TYPES):
                bias = result.bias
            else:
                bias = result[1]
            assert hasattr(bias, 'ds_status') or hasattr(bias, 'ds_param_alias')
            param = bias if hasattr(bias, 'ds_status') else bias.ds_param_alias
            assert param.ds_status == ZeroParamStatus.AVAILABLE
        # The loss uses only the nested fields. The extra direct field aliases
        # the same activation, but it cannot stand in for the nested hook.
        if isinstance(result, _NestedSlottedOutput):
            assert result.direct is result.aux['parts'][0][0]
        if isinstance(result, (_SlottedOutput, _RegisteredOutput) + _REGISTERED_CONTAINER_TYPES):
            shared = {'out': result.out, 'bias': result.bias}
            return self.consumer(result, result, shared, shared).square().mean()
        return self.consumer(result).square().mean()


class _RootOutputModel(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)

    def forward(self, inputs):
        return _RegisteredOutput(self.linear(inputs), None)


class _RootAuxModel(_RootOutputModel):

    def forward(self, inputs):
        activation = self.linear(inputs)
        return activation * 2, _RegisteredOutput(activation, None)


class _OpaqueDict(dict):
    pass


class _RootOpaqueAuxModel(_RootOutputModel):

    def forward(self, inputs):
        activation = self.linear(inputs)
        return _RegisteredOutput(activation * 2, _OpaqueDict(activation=activation))


class TestNonDictOutput(DistributedTest):
    world_size = [1, 2]

    def _make_engine(self, model, gradient_accumulation_steps=1, stage=3):
        ds_config = {
            'train_micro_batch_size_per_gpu': 1,
            'gradient_accumulation_steps': gradient_accumulation_steps,
            'zero_allow_untested_optimizer': True,
            'zero_optimization': {
                'stage': stage,
                'stage3_param_persistence_threshold': 0,
                'overlap_comm': False,
            },
        }
        engine, _, _, _ = deepspeed.initialize(model=model,
                                               model_parameters=model.parameters(),
                                               optimizer=lambda params: torch.optim.AdamW(params, lr=1e-3),
                                               config=ds_config)
        return engine

    @pytest.mark.parametrize('output_type', [
        torch.Tensor, tuple, dict, _NamedOutput, _SlottedOutput, _NestedSlottedOutput, _RegisteredOutput,
        *_REGISTERED_CONTAINER_TYPES
    ])
    def test_non_dict_output_training(self, output_type):
        torch.manual_seed(123)
        model = _NestedOutputModel(output_type)
        reference = _NestedOutputModel(output_type)
        reference.load_state_dict(model.state_dict())
        engine = self._make_engine(model)
        model.require_external = True
        reference.to(engine.device)
        reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3)
        for _ in range(2):
            inputs = torch.arange(4, device=engine.device, dtype=torch.float32).reshape(1, 4) / 4
            inputs.requires_grad_()
            reference_inputs = inputs.detach().clone().requires_grad_()
            expected = reference(reference_inputs)
            reference_optimizer.zero_grad()
            expected.backward()
            loss = engine(inputs)
            torch.testing.assert_close(loss, expected)
            engine.backward(loss)
            torch.testing.assert_close(inputs.grad, reference_inputs.grad)
            for param, ref in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(safe_get_full_grad(param), ref.grad)
            engine.step()
            reference_optimizer.step()
            for param, ref in zip(model.parameters(), reference.parameters()):
                with deepspeed.zero.GatheredParameters([param]):
                    torch.testing.assert_close(param, ref)

    @pytest.mark.parametrize('use_engine_backward', [True, False])
    def test_registered_root_output_training(self, use_engine_backward):
        if not use_engine_backward and not check_internal_apis_for_count_used_parameters():
            pytest.skip("Direct backward requires PyTorch autograd graph APIs")
        torch.manual_seed(123)
        model = _RootOutputModel()
        reference = _RootOutputModel()
        reference.load_state_dict(model.state_dict())
        engine = self._make_engine(model, gradient_accumulation_steps=2)
        reference.to(engine.device)
        reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3)
        try:
            for step in range(2):
                inputs = (torch.arange(4, device=engine.device, dtype=torch.float32).reshape(1, 4) + step) / 4
                inputs.requires_grad_()
                reference_inputs = inputs.detach().clone().requires_grad_()
                expected = reference(reference_inputs)
                expected_loss = (expected.out + expected.alias).square().mean()
                (expected_loss / 2).backward()
                output = engine(inputs)
                assert output.out is output.alias
                loss = (output.out + output.alias).square().mean()
                torch.testing.assert_close(loss, expected_loss)
                if use_engine_backward:
                    engine.backward(loss)
                else:
                    loss.backward()
                torch.testing.assert_close(inputs.grad, reference_inputs.grad)
                if step == 1:
                    for param, ref in zip(model.parameters(), reference.parameters()):
                        torch.testing.assert_close(safe_get_full_grad(param), ref.grad)
                engine.step()
            reference_optimizer.step()
            for param, ref in zip(model.parameters(), reference.parameters()):
                with deepspeed.zero.GatheredParameters([param]):
                    torch.testing.assert_close(param, ref)
        finally:
            engine.destroy()

    def test_registered_root_keeps_non_tensor_pytree_leaves_opaque(self):
        if not check_internal_apis_for_count_used_parameters():
            pytest.skip("Direct backward requires PyTorch autograd graph APIs")
        torch.manual_seed(123)
        model = _RootOpaqueAuxModel()
        reference = _RootOpaqueAuxModel()
        reference.load_state_dict(model.state_dict())
        engine = self._make_engine(model, gradient_accumulation_steps=2)
        reference.to(engine.device)
        try:
            inputs = torch.arange(4, device=engine.device, dtype=torch.float32).reshape(1, 4) / 4
            inputs.requires_grad_()
            reference_inputs = inputs.detach().clone().requires_grad_()
            expected = reference(reference_inputs)
            (expected.out.square().mean() / 2).backward()
            output = engine(inputs)
            output.out.square().mean().backward()
            torch.testing.assert_close(inputs.grad, reference_inputs.grad)
        finally:
            engine.destroy()

    def test_zero2_registered_aux_does_not_double_scale(self):
        if not check_internal_apis_for_count_used_parameters():
            pytest.skip("Direct backward requires PyTorch autograd graph APIs")
        torch.manual_seed(123)
        model = _RootAuxModel()
        reference = _RootAuxModel()
        reference.load_state_dict(model.state_dict())
        engine = self._make_engine(model, gradient_accumulation_steps=2, stage=2)
        reference.to(engine.device)
        try:
            inputs = torch.arange(4, device=engine.device, dtype=torch.float32).reshape(1, 4) / 4
            inputs.requires_grad_()
            reference_inputs = inputs.detach().clone().requires_grad_()
            expected, _ = reference(reference_inputs)
            (expected.square().mean() / 2).backward()
            output, _ = engine(inputs)
            output.square().mean().backward()
            torch.testing.assert_close(inputs.grad, reference_inputs.grad)
        finally:
            engine.destroy()

    def test_opaque_nested_output_requires_registration(self):
        model = _NestedOutputModel(_OpaqueOutput)
        engine = self._make_engine(model)
        inputs = torch.ones(1, 4, device=engine.device, dtype=torch.float32)
        with pytest.raises(TypeError, match='register the output type as a PyTorch pytree node'):
            engine(inputs)
