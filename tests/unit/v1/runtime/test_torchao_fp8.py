# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

import pytest
import torch
from torch import nn

from deepspeed.runtime.utils import flatten_dense_tensors, set_tensor_data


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


def test_ao_checkpoint_loader_restores_wrapped_and_plain_parameters(tmp_path):
    # Catches callable map_location rejecting serialized wrapper metadata.
    pytest.importorskip("torchao.prototype.moe_training.config")
    from torchao.prototype.moe_training.config import Float8TrainingOpConfig
    from torchao.quantization import FqnToConfig, quantize_
    from deepspeed.runtime.state_dict_factory import SDLoaderFactory

    model = nn.Sequential(*(nn.Linear(16, 16, bias=False, dtype=torch.bfloat16) for _ in range(2)))
    quantize_(model, FqnToConfig({"1": Float8TrainingOpConfig(float8_linear_recipe="tensorwise")}), filter_fn=None)
    parameters = list(model.parameters())
    flat = flatten_dense_tensors(parameters).detach()
    offset = 0
    for parameter in parameters:
        view = flat.narrow(0, offset, parameter.numel()).view(parameter.shape)
        set_tensor_data(parameter, view)
        offset += parameter.numel()
    path = str(tmp_path / "mp_rank_00_model_states.pt")
    torch.save({"module": model.state_dict(), "mp_world_size": 1}, path)
    loader = SDLoaderFactory.get_sd_loader([path], checkpoint_engine=None)
    loaded_path, state, _ = loader.load(mp_world_size=1, mp_rank=0)
    assert loaded_path == path
    for name, expected in model.state_dict().items():
        actual = state["module"][name]
        assert actual.device.type == "cpu"
        assert type(actual) is type(expected)
        torch.testing.assert_close(torch.add(actual, 0), torch.add(expected, 0), rtol=0, atol=0)
