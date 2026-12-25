# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""CPU checks for HybridEngine inference tensor parallelism."""

import contextlib
from types import SimpleNamespace
from typing import Callable, List, Optional, Tuple

import pytest
import torch

import deepspeed
from deepspeed.comm import pg_utils
from deepspeed.module_inject import ReplaceWithTensorSlicing
from deepspeed.module_inject.containers.base import BaseTransformerContainer
from deepspeed.module_inject.containers.gptneox import DS_GPTNEOXContainer
from deepspeed.module_inject.containers.llama import DS_LLAMAContainer
from deepspeed.ops.transformer.inference import ds_attention
from deepspeed.ops.transformer.inference.config import DeepSpeedInferenceConfig
from deepspeed.ops.transformer.inference.op_binding.base import BaseOp
from deepspeed.runtime import hybrid_engine
from deepspeed.runtime.hybrid_engine import DeepSpeedHybridEngine
from deepspeed.runtime.zero import GatheredParameters
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
from unit.common import DistributedTest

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


@pytest.mark.parametrize("mp_group, expected_offset", [(object(), 2), (None, 0)], ids=["tp_group", "no_tp_group"])
def test_bloom_alibi_heads_start_at_tensor_parallel_rank(monkeypatch: pytest.MonkeyPatch, mp_group: Optional[object],
                                                         expected_offset: int) -> None:
    """Global rank 3 is rank 1 of its two-rank group, so its ALiBi heads start at its group's second half."""
    monkeypatch.setattr(BaseOp, "inference_module", SimpleNamespace())
    monkeypatch.setattr(ds_attention.DeepSpeedSelfAttention, "num_layers", 0)
    monkeypatch.setattr(ds_attention.DeepSpeedSelfAttention, "_qkv_buffers", [])
    monkeypatch.setattr(
        ds_attention, "dist",
        SimpleNamespace(is_initialized=lambda: True, get_rank=lambda group=None: 3 if group is None else 1))
    monkeypatch.setattr(pg_utils, "dist", SimpleNamespace(get_world_size=lambda group=None: 2))
    mp_size = 1 if mp_group is None else 2
    config = DeepSpeedInferenceConfig(hidden_size=HIDDEN_SIZE,
                                      heads=4,
                                      mp_size=mp_size,
                                      dtype=torch.float32,
                                      set_empty_params=True)
    attention = ds_attention.BloomSelfAttention(config, mp_group=mp_group)
    head_offsets: List[int] = []

    def softmax(attn_scores: torch.Tensor, attn_mask: torch.Tensor, alibi: torch.Tensor, triangular: bool,
                recompute: bool, local_attention: bool, window_size: int, async_op: bool, layer_scale: float,
                head_offset: int, mp_size: int) -> torch.Tensor:
        head_offsets.append(head_offset)
        return attn_scores

    attention.softmax_func.softmax_func = softmax

    attention.compute_attention(qkv_out=torch.randn(1, 3, 3 * HIDDEN_SIZE // mp_size),
                                input_mask=torch.ones(1, 3, dtype=torch.long),
                                layer_past=None,
                                alibi=torch.zeros(config.heads, 1, 3),
                                is_prompt=True,
                                token_idx=None,
                                position_ids=None)

    assert head_offsets == [expected_offset]


class _LayerShards:
    """A layer that fuses LoRA into its training weight in place and copies that weight into its inference shard."""

    def __init__(self, weight: Optional[torch.Tensor] = None, update: float = 1.0, fail_copy: bool = False) -> None:
        self.weight = torch.zeros(2) if weight is None else weight
        self.update = update
        self.shard: Optional[torch.Tensor] = None
        self.fail_copy = fail_copy

    def get_lora_base_params(self) -> List[torch.Tensor]:
        return [self.weight]

    def fuse_lora(self) -> None:
        self.weight.data += self.update

    def unfuse_lora(self) -> None:
        self.weight.data -= self.update

    def apply_tensor_parallelism(self, mp_replace: object, reversed_dim: bool) -> None:
        if self.fail_copy:
            raise RuntimeError("Out of memory while copying the inference shard")
        self.shard = self.weight.data.clone()

    def release_memory(self) -> None:
        self.shard = None


def _tp_engine(monkeypatch: pytest.MonkeyPatch,
               layers: List[_LayerShards],
               generate: Callable[..., torch.Tensor],
               layer_params: Optional[List[List[torch.Tensor]]] = None) -> DeepSpeedHybridEngine:
    """A ZeRO-3 engine with pinned LoRA layers and a two-rank inference group, faked on one process."""
    monkeypatch.setattr(
        hybrid_engine, "dist",
        SimpleNamespace(get_world_size=lambda group=None: 1,
                        get_rank=lambda group=None: 0,
                        all_gather_into_tensor=lambda output, tensor, group=None: output.copy_(tensor.repeat(2, 1))))
    engine = DeepSpeedHybridEngine.__new__(DeepSpeedHybridEngine)
    hybrid_config = SimpleNamespace(inference_tp_size=2, tp_gather_partition_size=1, release_inference_cache=False)
    attributes = {
        "Z3_enabled": True,
        "gather_all_layers": True,
        "_config": SimpleNamespace(hybrid_engine=hybrid_config),
        "_inference_containers": layers,
        "layer_params": layer_params if layer_params is not None else [[] for _ in layers],
        "layer_lora_params": [[] for _ in layers],
        "all_lora_params": [torch.zeros(1)],
        "_other_layers": [],
        "_decode_graphs": None,
        "_total_batch_size": None,
        "mp_group": None,
        "mp_replace": ReplaceWithTensorSlicing(mp_size=INFERENCE_TP_SIZE, out_dim=0, in_dim=1),
        "_generate": generate,
    }
    for name, value in attributes.items():
        object.__setattr__(engine, name, value)
    return engine


def test_lora_is_fused_into_inference_shards_only(monkeypatch: pytest.MonkeyPatch) -> None:
    layers = [_LayerShards(), _LayerShards()]
    shards_during_generation: List[torch.Tensor] = []

    def generate(input_ids: torch.Tensor) -> torch.Tensor:
        shards_during_generation.extend(layer.shard.clone() for layer in layers)
        return input_ids

    _tp_engine(monkeypatch, layers, generate).generate(torch.ones(1, 3, dtype=torch.long))

    assert all(torch.equal(shard, torch.ones(2)) for shard in shards_during_generation)
    assert all(torch.equal(layer.weight, torch.zeros(2)) for layer in layers)


def test_training_weights_are_restored_when_copying_a_shard_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    layers = [_LayerShards(), _LayerShards(fail_copy=True)]

    with pytest.raises(RuntimeError, match="Out of memory"):
        _tp_engine(monkeypatch, layers, lambda input_ids: input_ids).generate(torch.ones(1, 3, dtype=torch.long))

    assert all(torch.equal(layer.weight, torch.zeros(2)) for layer in layers)


@pytest.mark.parametrize("failing_step", ["copy", "workspace"])
def test_copied_shards_are_released_when_a_step_before_generation_fails(monkeypatch: pytest.MonkeyPatch,
                                                                        failing_step: str) -> None:
    layers = [_LayerShards(), _LayerShards(fail_copy=failing_step == "copy")]
    engine = _tp_engine(monkeypatch, layers, lambda input_ids: input_ids)

    def retake_inference_cache() -> None:
        raise RuntimeError("Unable to retake inference workspace.")

    if failing_step == "workspace":
        object.__setattr__(engine, "retake_inference_cache", retake_inference_cache)

    with pytest.raises(RuntimeError):
        engine.generate(torch.ones(1, 3, dtype=torch.long))

    assert all(layer.shard is None for layer in layers)


def test_fp16_training_weights_are_restored_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unfusing in FP16 does not undo fusing: 1.0 + 0.0004 - 0.0004 is 0.99951171875."""
    layers = [_LayerShards(weight=torch.ones(1, dtype=torch.float16), update=4e-4)]

    _tp_engine(monkeypatch, layers, lambda input_ids: input_ids).generate(torch.ones(1, 3, dtype=torch.long))

    assert torch.equal(layers[0].weight, torch.ones(1, dtype=torch.float16))


class _GatheredWeight(torch.Tensor):
    """A ZeRO-3 weight gathered for the copy. Repartitioning drops its changes, so saving it would only add memory."""

    def detach(self) -> torch.Tensor:
        raise AssertionError("A weight gathered for the copy was saved")


def test_weights_gathered_for_the_copy_are_not_saved(monkeypatch: pytest.MonkeyPatch) -> None:
    weight = torch.zeros(2).as_subclass(_GatheredWeight)
    weight.ds_tensor = torch.zeros(2)
    weight.ds_id = 0
    weight.ds_status = ZeroParamStatus.NOT_AVAILABLE
    layers = [_LayerShards(weight=weight)]
    monkeypatch.setattr(hybrid_engine, "GatheredParameters", lambda params: contextlib.nullcontext())
    shards_during_generation: List[torch.Tensor] = []

    def generate(input_ids: torch.Tensor) -> torch.Tensor:
        shards_during_generation.append(layers[0].shard.clone())
        return input_ids

    _tp_engine(monkeypatch, layers, generate, layer_params=[[weight]]).generate(torch.ones(1, 3, dtype=torch.long))

    assert torch.equal(shards_during_generation[0], torch.ones(2))


class TestTPShardsWithZeRO3(DistributedTest):
    """A ZeRO-3 partition group of one rank gathers several weights as views of their partitions."""
    world_size = 1

    def test_lora_stays_out_of_partitions_gathered_as_views(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with deepspeed.zero.Init(config_dict_or_path={"train_batch_size": 1, "zero_optimization": {"stage": 3}}):
            projection = torch.nn.Linear(4, 4)
        weight, bias = projection.weight, projection.bias
        with GatheredParameters([weight, bias]):
            assert weight.data.untyped_storage().data_ptr() == weight.ds_tensor.untyped_storage().data_ptr()
        partition = weight.ds_tensor.detach().clone()
        layers = [_LayerShards(weight=weight)]
        shards_during_generation: List[torch.Tensor] = []

        def generate(input_ids: torch.Tensor) -> torch.Tensor:
            shards_during_generation.append(layers[0].shard.clone())
            return input_ids

        for _ in range(2):
            engine = _tp_engine(monkeypatch, layers, generate, layer_params=[[weight, bias]])
            engine.generate(torch.ones(1, 3, dtype=torch.long))

        assert all(torch.equal(shard, partition.view(4, 4) + 1) for shard in shards_during_generation)
        assert torch.equal(weight.ds_tensor, partition)


def _lora_adapter(weight: torch.Tensor) -> List[object]:
    rows, columns = weight.shape
    return [torch.randn(columns, 2, dtype=weight.dtype), torch.randn(2, rows, dtype=weight.dtype), 0.25]


def _lora_update(adapter: List[object]) -> torch.Tensor:
    lora_right, lora_left, lora_scaling = adapter
    return lora_scaling * torch.matmul(lora_left.t(), lora_right.t())


def _gptneox_lora_layer() -> DS_GPTNEOXContainer:
    """A GPT-NeoX layer in FP16 with nonzero LoRA adapters on all four projections, in the training QKV layout."""
    container = object.__new__(DS_GPTNEOXContainer)
    container.is_meta = False
    container.hidden_size = HIDDEN_SIZE
    container.num_attention_heads = 2
    container._qkv_inference_layout = False
    container.qkvw = _weight(3 * HIDDEN_SIZE, HIDDEN_SIZE).half()
    container.qkvb = torch.nn.Parameter(torch.zeros(3 * HIDDEN_SIZE, dtype=torch.float16), requires_grad=False)
    container.dense_w = _weight(HIDDEN_SIZE, HIDDEN_SIZE).half()
    container._h4h_w = _weight(4 * HIDDEN_SIZE, HIDDEN_SIZE).half()
    container._4hh_w = _weight(HIDDEN_SIZE, 4 * HIDDEN_SIZE).half()
    container.dense_b = container._h4h_b = container._4hh_b = None
    container.attn_nw = container.attn_nb = container.input_nw = container.input_nb = None
    container.lora_params = [
        _lora_adapter(weight) for weight in (container._h4h_w, container._4hh_w, container.qkvw, container.dense_w)
    ]
    container.module = SimpleNamespace(attention=SimpleNamespace(attn_qkvw=container.qkvw,
                                                                 attn_qkvb=container.qkvb,
                                                                 attn_ow=container.dense_w,
                                                                 attn_ob=None),
                                       mlp=SimpleNamespace(inter_w=container._h4h_w,
                                                           inter_b=None,
                                                           output_w=container._4hh_w,
                                                           output_b=None))
    return container


@pytest.mark.parametrize("generation_fails", [False, True])
def test_gptneox_lora_shards_match_an_independently_fused_layer(monkeypatch: pytest.MonkeyPatch,
                                                                generation_fails: bool) -> None:
    layer = _gptneox_lora_layer()
    fc1_lora, fc2_lora, qkv_lora, out_lora = layer.lora_params
    # Fuse in the training layout, then move QKV to Q/K/V-contiguous rows and take rank 0's shards.
    qkv = (layer.qkvw + _lora_update(qkv_lora)).view(2, 3, -1, HIDDEN_SIZE).transpose(0, 1)
    half = HIDDEN_SIZE // INFERENCE_TP_SIZE
    expected_shards = [
        qkv.reshape(3, HIDDEN_SIZE, HIDDEN_SIZE)[:, :half].reshape(-1, HIDDEN_SIZE),
        (layer.dense_w + _lora_update(out_lora))[:, :half],
        (layer._h4h_w + _lora_update(fc1_lora))[:4 * half],
        (layer._4hh_w + _lora_update(fc2_lora))[:, :4 * half],
    ]
    layer.transform_for_inference()
    training_weights = [weight.detach().clone() for weight in (layer.qkvw, layer.dense_w, layer._h4h_w, layer._4hh_w)]
    shards_during_generation: List[torch.Tensor] = []

    def generate(input_ids: torch.Tensor) -> torch.Tensor:
        attention, mlp = layer.module.attention, layer.module.mlp
        shards_during_generation.extend(shard.detach().clone() for shard in (attention.attn_qkvw, attention.attn_ow,
                                                                             mlp.inter_w, mlp.output_w))
        if generation_fails:
            raise RuntimeError("Generation failed")
        return input_ids

    with contextlib.ExitStack() as stack:
        if generation_fails:
            stack.enter_context(pytest.raises(RuntimeError, match="Generation failed"))
        _tp_engine(monkeypatch, [layer], generate).generate(torch.ones(1, 3, dtype=torch.long))

    for actual, expected in zip(shards_during_generation, expected_shards):
        assert torch.equal(actual, expected)
    for weight, before in zip((layer.qkvw, layer.dense_w, layer._h4h_w, layer._4hh_w), training_weights):
        assert torch.equal(weight, before)
    assert layer.module.attention.attn_qkvw is layer.qkvw
