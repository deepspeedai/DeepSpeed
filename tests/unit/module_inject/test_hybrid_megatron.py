# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import pytest
import torch

from deepspeed.module_inject.containers.gptneox import DS_GPTNEOXContainer
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus


class _RecordedGather:

    calls = []

    def __init__(self, params, modifier_rank=None):
        self.params = params
        self.modifier_rank = modifier_rank

    def __enter__(self):
        self.calls.append(self.modifier_rank)

    def __exit__(self, exc_type, exc_value, traceback):
        return False


def _partitioned_parameter(values):
    parameter = torch.nn.Parameter(values)
    parameter.ds_id = 0
    parameter.ds_status = ZeroParamStatus.NOT_AVAILABLE
    return parameter


def test_zero3_qkv_layout_round_trip_persists_mutation(monkeypatch):
    monkeypatch.setattr("deepspeed.runtime.zero.GatheredParameters", _RecordedGather)
    _RecordedGather.calls.clear()

    container = object.__new__(DS_GPTNEOXContainer)
    container.num_attention_heads = 2
    container.qkvw = _partitioned_parameter(torch.arange(48, dtype=torch.float32).reshape(12, 4))
    container.qkvb = _partitioned_parameter(torch.arange(12, dtype=torch.float32))

    initial_weight = container.qkvw.detach().clone()
    initial_bias = container.qkvb.detach().clone()

    container.transform_for_inference()
    assert not torch.equal(container.qkvw, initial_weight)
    assert not torch.equal(container.qkvb, initial_bias)

    container.transform_for_training()
    assert torch.equal(container.qkvw, initial_weight)
    assert torch.equal(container.qkvb, initial_bias)
    assert _RecordedGather.calls == [0, 0]


def _inference_qkv_layout(weight, num_heads):
    """Reorder head-interleaved QKV rows into all Qs, then all Ks, then all Vs."""
    return weight.view(num_heads, 3, -1, weight.shape[-1]).transpose(0, 1).reshape(weight.shape)


@pytest.mark.parametrize("inference_layout", [True, False])
def test_lora_is_fused_in_the_current_qkv_layout(inference_layout):
    container = object.__new__(DS_GPTNEOXContainer)
    container.num_attention_heads = 2
    container._qkv_inference_layout = False
    weight = torch.randn(12, 4)
    container.qkvw = torch.nn.Parameter(weight.clone())
    container.qkvb = torch.nn.Parameter(torch.zeros(12))
    container._h4h_w = container._4hh_w = container.dense_w = None
    lora_right, lora_left, lora_scaling = torch.randn(4, 2), torch.randn(2, 12), 0.5
    container.lora_params = [[], [], [lora_right, lora_left, lora_scaling], []]
    fused = weight + lora_scaling * torch.matmul(lora_left.t(), lora_right.t())
    if inference_layout:
        container.transform_for_inference()

    container.fuse_lora()

    expected = _inference_qkv_layout(fused, num_heads=2) if inference_layout else fused
    torch.testing.assert_close(container.qkvw.data, expected)
