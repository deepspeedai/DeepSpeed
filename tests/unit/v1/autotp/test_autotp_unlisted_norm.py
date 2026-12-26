# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import pytest
import torch
from torch import nn

import deepspeed
from deepspeed.accelerator import get_accelerator

from deepspeed.module_inject.auto_tp import AutoTP
from deepspeed.module_inject.replace_module import _replace_module


class UnlistedNorm(nn.Module):

    def __init__(self, bias=False):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(4))
        self.bias = nn.Parameter(torch.zeros(4)) if bias else None

    def forward(self, x):
        return nn.functional.layer_norm(x, x.shape[-1:], self.weight, self.bias)


@pytest.fixture(params=['autotp', 'replacer'])
def load_shard(request):

    def load(model, state):
        if request.param == 'autotp':
            autotp = AutoTP(model, [], 'model', state, [nn.Linear], None)
            autotp.update_linear_policies()
            autotp._replace_module(model)
        else:
            _replace_module(model, {}, prefix='model.', state_dict=state)

    return load


@pytest.mark.parametrize('bias', [False, True])
def test_load_unlisted_norm_from_checkpoint(load_shard, bias):
    reference = UnlistedNorm(bias).to(dtype=torch.float64)
    with torch.no_grad():
        reference.weight.copy_(torch.tensor([1., 2., 3., 4.]))
        if bias:
            reference.bias.copy_(torch.tensor([-1., 1., -2., 2.]))
    with torch.device('meta'):
        model = nn.Module()
        model.norm = UnlistedNorm(bias).to(dtype=torch.float64)
    if bias:
        model.norm.bias.requires_grad_(False)
    x = torch.arange(8, dtype=torch.float64).reshape(2, 4)
    # Separate shards may contain independently stored parameters.
    load_shard(model, {'model.norm.weight': reference.weight.float()})
    assert not model.norm.weight.is_meta
    if bias:
        assert model.norm.bias.is_meta
        load_shard(model, {'model.norm.bias': reference.bias.float()})
        assert not model.norm.bias.is_meta
        assert not model.norm.bias.requires_grad
    assert model.norm.weight.requires_grad
    torch.testing.assert_close(model.norm(x), reference(x))


def test_load_unlisted_norm_preserves_existing_buffer_path(load_shard):
    reference = nn.BatchNorm1d(4).eval()
    with torch.no_grad():
        reference.running_mean.copy_(torch.tensor([1., 2., 3., 4.]))
        reference.running_var.copy_(torch.tensor([2., 3., 4., 5.]))
    with torch.device('meta'):
        model = nn.Module()
        model.norm = nn.BatchNorm1d(4).eval()
    load_shard(model, {})
    assert not model.norm.running_mean.is_meta
    assert model.norm.weight.is_meta
    load_shard(model, {f'model.norm.{name}': value for name, value in reference.state_dict().items()})
    x = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    torch.testing.assert_close(model.norm(x), reference(x))


@pytest.mark.parametrize('kind', ['additional_parameter', 'wrong_shape', 'buffer_bias', 'not_meta', 'name_suffix'])
def test_unlisted_norm_fallback_does_not_change_other_parameters(load_shard, kind):
    with torch.device('cpu' if kind == 'not_meta' else 'meta'):
        model = nn.Module()
        model.norm = UnlistedNorm()
        if kind == 'additional_parameter':
            model.norm.extra = nn.Parameter(torch.ones(1))
        if kind == 'buffer_bias':
            del model.norm.bias
            model.norm.register_buffer('bias', torch.zeros(4))
    original = model.norm.weight
    name = 'prefix.model.norm.weight' if kind == 'name_suffix' else 'model.norm.weight'
    load_shard(model, {name: torch.full((1 if kind == 'wrong_shape' else 4, ), 7.)})
    assert model.norm.weight is original


@torch.no_grad()
def test_init_inference_loads_unlisted_norms_from_shards(tmp_path):
    gemma = pytest.importorskip('transformers.models.gemma.modeling_gemma')

    class Block(nn.Module):

        def __init__(self):
            super().__init__()
            self.norm = gemma.GemmaRMSNorm(8)
            self.proj = nn.Linear(8, 8, bias=False)

        def forward(self, x):
            return self.proj(self.norm(x))

    class Model(nn.Module):

        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.block = Block()
            self.model.tail = gemma.GemmaRMSNorm(8)

        def forward(self, x):
            return self.model.block(x), self.model.tail(x)

    reference = Model().eval()
    reference.model.block.norm.weight.copy_(torch.linspace(-0.25, 0.25, 8))
    reference.model.block.proj.weight.copy_(torch.eye(8))
    reference.model.tail.weight.copy_(torch.linspace(-0.35, 0.35, 8))
    state = reference.state_dict()
    torch.save({key: value for key, value in state.items() if key.startswith('model.block.')}, tmp_path / 'block.pt')
    torch.save({'model.tail.weight': state['model.tail.weight']}, tmp_path / 'tail.pt')

    with torch.device('meta'):
        model = Model().eval()
    engine = deepspeed.init_inference(model,
                                      dtype=torch.float32,
                                      injection_policy={Block: ('proj', )},
                                      checkpoint={
                                          'type': 'BLOOM',
                                          'version': 1.0,
                                          'checkpoints': ['block.pt', 'tail.pt']
                                      },
                                      base_dir=str(tmp_path))

    x = torch.linspace(-1.5, 2.5, 16).reshape(2, 8)
    device = get_accelerator().current_device_name()
    expected = tuple(output.to(device) for output in reference(x))
    torch.testing.assert_close(engine(x.to(device)), expected)
