# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""CPU checks for HybridEngine inference tensor parallelism."""

from types import SimpleNamespace
from typing import Callable, List, Tuple

import pytest
import torch

from deepspeed.module_inject import ReplaceWithTensorSlicing
from deepspeed.module_inject.containers.base import BaseTransformerContainer
from deepspeed.module_inject.containers.gptneox import DS_GPTNEOXContainer
from deepspeed.module_inject.containers.llama import DS_LLAMAContainer

HIDDEN_SIZE = 8
INFERENCE_TP_SIZE = 2

# The module part and attribute holding an inference projection, its training weight, and the
# dimension the inference group splits.
Projection = Tuple[str, str, torch.Tensor, int]
Layer = Tuple[BaseTransformerContainer, List[Projection]]


def _weight(rows: int, columns: int) -> torch.nn.Parameter:
    return torch.nn.Parameter(torch.randn(rows, columns), requires_grad=False)


def _fused_qkv_layer(training_tp_size: int) -> Layer:
    """A GPT-NeoX layer whose training weights are split over training_tp_size ranks."""
    container = object.__new__(DS_GPTNEOXContainer)
    container.is_meta = False
    container.hidden_size = HIDDEN_SIZE
    container.qkvw = _weight(3 * HIDDEN_SIZE // training_tp_size, HIDDEN_SIZE)
    container.dense_w = _weight(HIDDEN_SIZE, HIDDEN_SIZE // training_tp_size)
    container._h4h_w = _weight(4 * HIDDEN_SIZE // training_tp_size, HIDDEN_SIZE)
    container._4hh_w = _weight(HIDDEN_SIZE, 4 * HIDDEN_SIZE // training_tp_size)
    container.qkvb = container.dense_b = container._h4h_b = container._4hh_b = None
    container.module = SimpleNamespace(attention=SimpleNamespace(attn_qkvw=container.qkvw,
                                                                 attn_qkvb=None,
                                                                 attn_ow=container.dense_w,
                                                                 attn_ob=None),
                                       mlp=SimpleNamespace(inter_w=container._h4h_w,
                                                           inter_b=None,
                                                           output_w=container._4hh_w,
                                                           output_b=None))
    return container, [("attention", "attn_qkvw", container.qkvw, 0), ("attention", "attn_ow", container.dense_w, 1),
                       ("mlp", "inter_w", container._h4h_w, 0), ("mlp", "output_w", container._4hh_w, 1)]


def _split_qkv_layer(training_tp_size: int) -> Layer:
    """A Llama layer with half as many key-value heads as query heads, split over training_tp_size ranks."""
    container = object.__new__(DS_LLAMAContainer)
    container.is_meta = False
    container.hidden_size = HIDDEN_SIZE
    container.qw = _weight(HIDDEN_SIZE // training_tp_size, HIDDEN_SIZE)
    container.kw = _weight(HIDDEN_SIZE // 2 // training_tp_size, HIDDEN_SIZE)
    container.vw = _weight(HIDDEN_SIZE // 2 // training_tp_size, HIDDEN_SIZE)
    container.dense_w = _weight(HIDDEN_SIZE, HIDDEN_SIZE // training_tp_size)
    container.inter_up_w = _weight(2 * HIDDEN_SIZE // training_tp_size, HIDDEN_SIZE)
    container.inter_gate_w = _weight(2 * HIDDEN_SIZE // training_tp_size, HIDDEN_SIZE)
    container._4hh_w = _weight(HIDDEN_SIZE, 2 * HIDDEN_SIZE // training_tp_size)
    container.qb = container.kb = container.vb = container.dense_b = None
    container.inter_up_b = container.inter_gate_b = container._4hh_b = None
    container.module = SimpleNamespace(attention=SimpleNamespace(attn_qkvw=None,
                                                                 attn_qw=container.qw,
                                                                 attn_qb=None,
                                                                 attn_kw=container.kw,
                                                                 attn_kb=None,
                                                                 attn_vw=container.vw,
                                                                 attn_vb=None,
                                                                 attn_ow=container.dense_w,
                                                                 attn_ob=None),
                                       mlp=SimpleNamespace(inter_w=None,
                                                           inter_up_w=container.inter_up_w,
                                                           inter_up_b=None,
                                                           inter_gate_w=container.inter_gate_w,
                                                           inter_gate_b=None,
                                                           output_w=container._4hh_w,
                                                           output_b=None))
    return container, [("attention", "attn_qw", container.qw, 0), ("attention", "attn_kw", container.kw, 0),
                       ("attention", "attn_vw", container.vw, 0), ("attention", "attn_ow", container.dense_w, 1),
                       ("mlp", "inter_up_w", container.inter_up_w, 0),
                       ("mlp", "inter_gate_w", container.inter_gate_w, 0), ("mlp", "output_w", container._4hh_w, 1)]


def _shard(container: BaseTransformerContainer, part: str, name: str) -> torch.Tensor:
    return getattr(getattr(container.module, part), name)


@pytest.mark.parametrize("layer", [_fused_qkv_layer, _split_qkv_layer])
def test_training_shards_are_not_split_again(layer: Callable[[int], Layer]) -> None:
    """Weights that training already split over the group, as under an external mpu, keep their width."""
    container, projections = layer(INFERENCE_TP_SIZE)

    container.apply_tensor_parallelism(ReplaceWithTensorSlicing(mp_size=INFERENCE_TP_SIZE, out_dim=0, in_dim=1),
                                       reversed_dim=True)

    for part, name, training_weight, _ in projections:
        assert torch.equal(_shard(container, part, name), training_weight), name


@pytest.mark.parametrize("layer", [_fused_qkv_layer, _split_qkv_layer])
def test_full_weights_are_split(layer: Callable[[int], Layer]) -> None:
    container, projections = layer(1)

    container.apply_tensor_parallelism(ReplaceWithTensorSlicing(mp_size=INFERENCE_TP_SIZE, out_dim=0, in_dim=1),
                                       reversed_dim=True)

    for part, name, training_weight, dim in projections:
        expected_shape = list(training_weight.shape)
        expected_shape[dim] //= INFERENCE_TP_SIZE
        assert list(_shard(container, part, name).shape) == expected_shape, name
