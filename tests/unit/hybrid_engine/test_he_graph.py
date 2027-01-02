# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

import os
import pytest
import torch
from unittest.mock import patch
import deepspeed
from deepspeed.accelerator import get_accelerator
from deepspeed.ops.op_builder import InferenceBuilder
from deepspeed.ops.op_builder.builder import CUDAOpBuilder
from deepspeed.runtime.hybrid_engine_graph import (DecodeGraphCache, decode_steps_from_generate_kwargs,
                                                   validate_graph_capture_support)
from unit.common import DistributedTest

# ---------------------------------------------------------------------------
# Pure-logic tests: no accelerator or model needed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kwargs,expected", [
    ({
        "max_new_tokens": 32,
        "min_new_tokens": 32
    }, 31),
    ({
        "max_new_tokens": 1,
        "min_new_tokens": 1
    }, 0),
    ({
        "max_new_tokens": 32
    }, None),
    ({
        "max_new_tokens": 32,
        "min_new_tokens": 8
    }, None),
    ({
        "max_length": 64
    }, None),
    ({}, None),
])
def test_decode_steps_only_for_pinned_length(kwargs, expected):
    # An open-ended length is unusable: a sequence that outruns its captured
    # graphs cannot fall back to eager without a stale sequence counter.
    assert decode_steps_from_generate_kwargs(kwargs) == expected


class _StubConfig:

    def __init__(self, release_inference_cache=False, inference_tp_size=1):
        self.release_inference_cache = release_inference_cache
        self.inference_tp_size = inference_tp_size


def _mock_accelerator(mock_get_accelerator, graph_capture=True):
    """Dress a patched accelerator as graph-capable or not, independent of the real device."""
    mock_get_accelerator.return_value.is_available.return_value = True
    mock_get_accelerator.return_value.is_graph_capture_supported.return_value = graph_capture


@patch("deepspeed.runtime.hybrid_engine_graph.get_accelerator")
def test_validate_rejects_zero3(mock_get_accelerator):
    _mock_accelerator(mock_get_accelerator)
    assert "ZeRO stage 3" in validate_graph_capture_support(_StubConfig(), zero_stage=3)


@patch("deepspeed.runtime.hybrid_engine_graph.get_accelerator")
def test_validate_rejects_released_cache(mock_get_accelerator):
    _mock_accelerator(mock_get_accelerator)
    reason = validate_graph_capture_support(_StubConfig(release_inference_cache=True), zero_stage=2)
    assert "release_inference_cache" in reason


@patch("deepspeed.runtime.hybrid_engine_graph.get_accelerator")
def test_validate_rejects_inference_tp(mock_get_accelerator):
    _mock_accelerator(mock_get_accelerator)
    reason = validate_graph_capture_support(_StubConfig(inference_tp_size=2), zero_stage=2)
    assert "inference_tp_size" in reason


@patch("deepspeed.runtime.hybrid_engine_graph.get_accelerator")
def test_validate_accepts_graph_configuration(mock_get_accelerator):
    _mock_accelerator(mock_get_accelerator)
    assert validate_graph_capture_support(_StubConfig(), zero_stage=2) is None


@patch("deepspeed.runtime.hybrid_engine_graph.get_accelerator")
def test_validate_rejects_unsupported_accelerator(mock_get_accelerator):
    # Backends that do not opt in keep the eager fallback; the device gate
    # rejects first, before the configuration checks.
    _mock_accelerator(mock_get_accelerator, graph_capture=False)
    assert "graph capture is not supported on the current accelerator" in validate_graph_capture_support(_StubConfig(),
                                                                                                         zero_stage=2)


@patch("deepspeed.runtime.hybrid_engine_graph.get_accelerator")
def test_validate_requires_explicit_graph_capture_opt_in(mock_get_accelerator):
    # Exposing create_graph() is not enough: capture also needs a working
    # is_current_stream_capturing hook (see the static KV cache), so a backend
    # that only has a graph API must stay on the eager path.
    _mock_accelerator(mock_get_accelerator, graph_capture=False)
    mock_get_accelerator.return_value.create_graph.return_value = object()
    assert "graph capture is not supported on the current accelerator" in validate_graph_capture_support(_StubConfig(),
                                                                                                         zero_stage=2)


class _CountingForward:
    """Stands in for the wrapped module forward."""

    def __init__(self):
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        return "eager"


def _decode_kwargs():
    return {"input_ids": torch.zeros((2, 1), dtype=torch.long)}


def test_unknown_length_runs_eager():
    forward = _CountingForward()
    cache = DecodeGraphCache(forward, max_positions=8)
    cache.begin_sequence(None)

    assert cache(**_decode_kwargs()) == "eager"
    assert cache.captured_positions == 0
    assert forward.calls == 1


def test_length_beyond_max_positions_runs_eager():
    forward = _CountingForward()
    cache = DecodeGraphCache(forward, max_positions=4)
    cache.begin_sequence(16)

    assert cache(**_decode_kwargs()) == "eager"
    assert forward.calls == 1


def test_prompt_forward_never_uses_graphs():
    forward = _CountingForward()
    cache = DecodeGraphCache(forward, max_positions=8)
    cache.begin_sequence(4)

    prompt = {"input_ids": torch.zeros((2, 16), dtype=torch.long)}
    assert cache(**prompt) == "eager"
    assert cache.captured_positions == 0


def test_capture_failure_falls_back_to_eager():
    # A backend graph bug must not crash generation: the cache disables
    # graphs for good and serves the sequence eagerly.
    forward = _CountingForward()
    cache = DecodeGraphCache(forward, max_positions=8)
    cache.begin_sequence(4)

    with patch("deepspeed.runtime.hybrid_engine_graph.get_accelerator") as mock_get_accelerator:
        accelerator = mock_get_accelerator.return_value
        accelerator.create_graph.return_value = object()
        accelerator.capture_to_graph.side_effect = RuntimeError("backend graph bug")

        first = cache(**_decode_kwargs())
        second = cache(**_decode_kwargs())

    assert first == "eager"
    assert second == "eager"
    assert cache.captured_positions == 0
    assert cache._disabled is True
    assert forward.calls == 2


def test_changing_generation_length_invalidates_graphs():
    cache = DecodeGraphCache(_CountingForward(), max_positions=64)
    cache.begin_sequence(8)
    # Populate the cache the way a capture pass would, without touching the device.
    cache._graphs[0] = object()
    cache._static_kwargs[0] = {}
    cache._static_outputs[0] = object()

    cache.begin_sequence(8)
    assert cache.captured_positions == 1, "same length must reuse captured graphs"

    cache.begin_sequence(16)
    assert cache.captured_positions == 0, "new length must discard stale graphs"


class _StubSplitQKVContainer:

    def __new__(cls, qw, kw, vw, qb=None, kb=None, vb=None):
        from deepspeed.module_inject.containers.features.split_qkv import HybridSplitQKVContainer

        class _Impl(HybridSplitQKVContainer):

            def set_lora_params(self):
                pass

            def get_lora_matched_pair(self):
                return []

            def set_q_k_v(self):
                pass

        inst = _Impl.__new__(_Impl)
        inst.qw, inst.kw, inst.vw = qw, kw, vw
        inst.qb, inst.kb, inst.vb = qb, kb, vb
        inst.qkvw = torch.nn.Parameter(torch.cat([qw.data, kw.data, vw.data], dim=0).clone())
        inst.qkvb = torch.nn.Parameter(torch.cat([qb.data, kb.data, vb.data],
                                                 dim=0).clone()) if qb is not None else None
        inst.qw.data = inst.qkvw[:qw.shape[0]]
        inst.kw.data = inst.qkvw[qw.shape[0]:2 * qw.shape[0]]
        inst.vw.data = inst.qkvw[2 * qw.shape[0]:]
        if inst.qkvb is not None:
            inst.qb.data = inst.qkvb[:qw.shape[0]]
            inst.kb.data = inst.qkvb[qw.shape[0]:2 * qw.shape[0]]
            inst.vb.data = inst.qkvb[2 * qw.shape[0]:]
        return inst


class _StubGatedMLPContainer:

    def __new__(cls, up_w, gate_w, up_b=None, gate_b=None):
        from deepspeed.module_inject.containers.features.gated_mlp import HybridGatedMLPContainer

        class _Impl(HybridGatedMLPContainer):

            def set_lora_params(self):
                pass

            def get_lora_matched_pair(self):
                return []

            def set_mlp_gate(self):
                pass

        inst = _Impl.__new__(_Impl)
        inst.inter_up_w, inst.inter_gate_w = up_w, gate_w
        inst.inter_up_b, inst.inter_gate_b = up_b, gate_b
        inst._h4h_w = torch.nn.Parameter(torch.cat([up_w.data, gate_w.data], dim=0).clone())
        inst._h4h_b = torch.nn.Parameter(torch.cat([up_b.data, gate_b.data],
                                                   dim=0).clone()) if up_b is not None else None
        inst.inter_up_w.data = inst._h4h_w[:up_w.shape[0]]
        inst.inter_gate_w.data = inst._h4h_w[up_w.shape[0]:]
        if inst._h4h_b is not None:
            inst.inter_up_b.data = inst._h4h_b[:up_b.shape[0]]
            inst.inter_gate_b.data = inst._h4h_b[up_b.shape[0]:]
        return inst


class _FakeZeroOptimizer:
    """Stands in for DeepSpeedZeroOptimizer's offload/reload storage contract."""

    def __init__(self, params, on_offload=None, reload_delta=0.0):
        self.params = params
        self.offloaded_states = set()
        self._on_offload = on_offload
        self._reload_delta = reload_delta

    def offload_states(self, include=None, device=None, pin_memory=True, non_blocking=False):
        from deepspeed.runtime.zero.offload_config import OffloadStateTypeEnum
        if self._on_offload is not None:
            self._on_offload()
        targets = list(OffloadStateTypeEnum) if include is None else list(include)
        for target in targets:
            self.offloaded_states.add(target)

    def reload_states(self, non_blocking=False):
        from deepspeed.runtime.zero.offload_config import OffloadStateTypeEnum
        if OffloadStateTypeEnum.lp_params in self.offloaded_states:
            # Emulate bit16_groups_flat reallocation + _update_model_bit16_weights():
            # each parameter is rebound to fresh storage detached from fused views.
            for param in self.params:
                param.data = param.data.clone() + self._reload_delta
        self.offloaded_states.clear()


def _populate_graph_cache(cache):
    cache.begin_sequence(8)
    cache._graphs[0] = object()
    cache._static_kwargs[0] = {}
    cache._static_outputs[0] = object()


def _make_hybrid_engine_for_offload(optimizer, containers, z3_enabled=False, with_graph_cache=True):
    from types import SimpleNamespace
    from deepspeed.runtime.hybrid_engine import DeepSpeedHybridEngine

    engine = DeepSpeedHybridEngine.__new__(DeepSpeedHybridEngine)
    engine.optimizer = optimizer
    engine._inference_containers = containers
    engine.Z3_enabled = z3_enabled
    engine._config = SimpleNamespace(
        zero_config=SimpleNamespace(offload_optimizer=None, offload_param=None, stage=3 if z3_enabled else 1))
    if with_graph_cache:
        engine._decode_graphs = DecodeGraphCache(_CountingForward(), max_positions=64)
        _populate_graph_cache(engine._decode_graphs)
    else:
        engine._decode_graphs = None
    return engine


@pytest.mark.parametrize("use_default_include", [True, False])
def test_hybrid_engine_offload_reload_invalidates_graphs_and_resyncs_containers(use_default_include):
    from deepspeed.runtime.zero.offload_config import OffloadStateTypeEnum

    h = 4
    qw, kw, vw = (torch.nn.Parameter(torch.full((h, h), float(i))) for i in (1, 2, 3))
    qb, kb, vb = (torch.nn.Parameter(torch.full((h, ), float(i))) for i in (4, 5, 6))
    up_w, gate_w = (torch.nn.Parameter(torch.full((h, h), float(i))) for i in (7, 8))
    up_b, gate_b = (torch.nn.Parameter(torch.full((h, ), float(i))) for i in (9, 10))
    qkv_container = _StubSplitQKVContainer(qw, kw, vw, qb, kb, vb)
    mlp_container = _StubGatedMLPContainer(up_w, gate_w, up_b, gate_b)
    params = [qw, kw, vw, qb, kb, vb, up_w, gate_w, up_b, gate_b]

    seen_during_offload = []
    engine_ref = []
    optimizer = _FakeZeroOptimizer(
        params,
        on_offload=lambda: seen_during_offload.append(engine_ref[0]._decode_graphs.captured_positions),
        reload_delta=1.0,
    )
    engine = _make_hybrid_engine_for_offload(optimizer, [qkv_container, mlp_container])
    engine_ref.append(engine)

    include = None if use_default_include else [OffloadStateTypeEnum.lp_params]
    engine.offload_states(include=include)
    # Invalidation must happen before optimizer.offload_states() runs so the graph pool can be freed.
    assert seen_during_offload == [0]
    assert engine._decode_graphs.captured_positions == 0

    # Also catch graphs left behind when optimizer.offload_states() bypassed engine.offload_states().
    _populate_graph_cache(engine._decode_graphs)
    engine.reload_states()
    assert engine._decode_graphs.captured_positions == 0

    assert torch.equal(qkv_container.qkvw[:h], torch.full((h, h), 2.0))
    assert torch.equal(qkv_container.qkvb[:h], torch.full((h, ), 5.0))
    assert torch.equal(mlp_container._h4h_w[:h], torch.full((h, h), 8.0))
    assert torch.equal(mlp_container._h4h_b[:h], torch.full((h, ), 10.0))

    with torch.no_grad():
        qw.add_(0.25)
        qb.add_(0.25)
        up_w.add_(0.25)
        up_b.add_(0.25)
        assert torch.equal(qkv_container.qkvw[:h], qw)
        assert torch.equal(qkv_container.qkvb[:h], qb)
        assert torch.equal(mlp_container._h4h_w[:h], up_w)
        assert torch.equal(mlp_container._h4h_b[:h], up_b)


def test_hybrid_engine_sequential_partial_offload_then_reload_invalidates_and_resyncs():
    from deepspeed.runtime.zero.offload_config import OffloadStateTypeEnum

    h = 4
    qw, kw, vw = (torch.nn.Parameter(torch.full((h, h), float(i))) for i in (1, 2, 3))
    qkv_container = _StubSplitQKVContainer(qw, kw, vw)
    optimizer = _FakeZeroOptimizer([qw, kw, vw], reload_delta=0.5)
    engine = _make_hybrid_engine_for_offload(optimizer, [qkv_container])

    engine.offload_states(include=[OffloadStateTypeEnum.lp_params])
    assert engine._decode_graphs.captured_positions == 0
    engine.offload_states(include=[OffloadStateTypeEnum.optim_states])
    _populate_graph_cache(engine._decode_graphs)
    captured_before_alloc = []
    orig_reload = optimizer.reload_states

    def _recording_reload(non_blocking=False):
        captured_before_alloc.append(engine._decode_graphs.captured_positions)
        orig_reload(non_blocking=non_blocking)

    optimizer.reload_states = _recording_reload
    engine.reload_states()

    assert captured_before_alloc == [0]
    assert engine._decode_graphs.captured_positions == 0
    assert torch.equal(qkv_container.qkvw[:h], torch.full((h, h), 1.5))


def test_hybrid_engine_non_lp_offload_reload_preserves_graphs():
    from deepspeed.runtime.zero.offload_config import OffloadStateTypeEnum

    reset_calls = []

    class _CountingContainer:

        def reset_params(self):
            reset_calls.append(True)

    optimizer = _FakeZeroOptimizer([])
    engine = _make_hybrid_engine_for_offload(optimizer, [_CountingContainer()])

    engine.offload_states(include=[OffloadStateTypeEnum.optim_states])
    assert engine._decode_graphs.captured_positions == 1

    engine.reload_states()
    assert engine._decode_graphs.captured_positions == 1
    assert reset_calls == []


@pytest.mark.parametrize("bad_device_name,expects_error", [("none", False), ("nvme", True)])
def test_hybrid_engine_invalid_offload_device_preserves_graphs(bad_device_name, expects_error):
    from deepspeed.runtime.zero.offload_config import OffloadDeviceEnum, OffloadStateTypeEnum

    optimizer = _FakeZeroOptimizer([])
    engine = _make_hybrid_engine_for_offload(optimizer, [])
    device = OffloadDeviceEnum(bad_device_name)

    if expects_error:
        with pytest.raises(ValueError, match="NVMe"):
            engine.offload_states(include=[OffloadStateTypeEnum.lp_params], device=device)
    else:
        engine.offload_states(include=[OffloadStateTypeEnum.lp_params], device=device)

    assert engine._decode_graphs.captured_positions == 1


def test_hybrid_engine_reload_skips_reset_params_under_zero3():
    from deepspeed.runtime.zero.offload_config import OffloadStateTypeEnum

    reset_calls = []

    class _CountingContainer:

        def reset_params(self):
            reset_calls.append(True)

    optimizer = _FakeZeroOptimizer([])
    engine = _make_hybrid_engine_for_offload(optimizer, [_CountingContainer()],
                                             z3_enabled=True,
                                             with_graph_cache=False)

    engine.offload_states(include=[OffloadStateTypeEnum.lp_params])
    engine.reload_states()
    assert reset_calls == []


def test_hybrid_engine_reload_resyncs_containers_without_graph_capture():
    from deepspeed.runtime.zero.offload_config import OffloadStateTypeEnum

    h = 4
    qw, kw, vw = (torch.nn.Parameter(torch.full((h, h), float(i))) for i in (1, 2, 3))
    qkv_container = _StubSplitQKVContainer(qw, kw, vw)
    optimizer = _FakeZeroOptimizer([qw, kw, vw], reload_delta=2.0)
    engine = _make_hybrid_engine_for_offload(optimizer, [qkv_container], with_graph_cache=False)

    engine.offload_states(include=[OffloadStateTypeEnum.lp_params])
    engine.reload_states()
    assert torch.equal(qkv_container.qkvw[:h], torch.full((h, h), 3.0))


def test_hybrid_engine_offload_reload_rejects_zero_offload_without_invalidating():
    from deepspeed.runtime.zero.parameter_offload import DeepSpeedZeRoOffload

    optimizer = DeepSpeedZeRoOffload.__new__(DeepSpeedZeRoOffload)
    engine = _make_hybrid_engine_for_offload(optimizer, [])

    with pytest.raises(AssertionError, match="without an optimizer"):
        engine.offload_states()
    assert engine._decode_graphs.captured_positions == 1

    with pytest.raises(AssertionError, match="without an optimizer"):
        engine.reload_states()
    assert engine._decode_graphs.captured_positions == 1


# ---------------------------------------------------------------------------
# End-to-end equivalence: needs a GPU and the inference kernels
# ---------------------------------------------------------------------------


@pytest.mark.seq_inference
@pytest.mark.skipif(not deepspeed.ops.__compatible_ops__[InferenceBuilder.NAME],
                    reason="This op had not been implemented on this system.")
@pytest.mark.skipif(CUDAOpBuilder.installed_rocm_version() != (0, 0), reason="skip inference tests on rocm for now")
class TestHybridEngineGraphEquivalence(DistributedTest):
    world_size = 1

    def test_graph_generation_matches_eager(self):
        from transformers import AutoModelForCausalLM

        model_name = "facebook/opt-125m"
        prompt_len, gen_len, bsz = 32, 16, 2
        local_rank = int(os.getenv("LOCAL_RANK", "0"))
        device = f"{get_accelerator().device_name()}:{local_rank}"

        config = {
            "train_batch_size": bsz,
            "train_micro_batch_size_per_gpu": bsz,
            "steps_per_print": 10**9,
            "zero_optimization": {
                "stage": 2
            },
            "fp16": {
                "enabled": True
            },
            "hybrid_engine": {
                "enabled": True,
                "max_out_tokens": prompt_len + gen_len,
                "enable_graph_capture": True,
            },
            "optimizer": {
                "type": "AdamW",
                "params": {
                    "lr": 1e-7
                }
            },
        }

        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.half)
        model.config.use_cache = True
        engine, *_ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        assert engine._decode_graphs is not None, "graph capture should be active for this config"

        torch.manual_seed(0)
        input_ids = torch.randint(100, 1000, (bsz, prompt_len), device=device)
        gen_kwargs = dict(input_ids=input_ids,
                          attention_mask=torch.ones_like(input_ids),
                          max_new_tokens=gen_len,
                          min_new_tokens=gen_len,
                          do_sample=False,
                          pad_token_id=1,
                          synced_gpus=False)

        engine.eval()
        with torch.no_grad():
            graphed = engine.generate(**gen_kwargs).clone()
        assert engine._decode_graphs.captured_positions == gen_len - 1

        # Detach the graph dispatcher and repeat the same generation eagerly.
        engine.module.forward = engine._orig_module_forward
        engine._decode_graphs = None
        with torch.no_grad():
            eager = engine.generate(**gen_kwargs).clone()

        assert torch.equal(graphed, eager), "graph generation diverged from eager generation"

    def test_graph_generation_matches_eager_after_offload_reload(self):
        from transformers import LlamaConfig
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer

        class _TinyLlamaForHybridEngine(torch.nn.Module):

            def __init__(self, cfg):
                super().__init__()
                self.config = cfg
                self.embed = torch.nn.Embedding(cfg.vocab_size, cfg.hidden_size)
                self.layers = torch.nn.ModuleList([LlamaDecoderLayer(cfg, layer_idx=0)])
                self.lm_head = torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

            def forward(self, input_ids, past_key_values=None, use_cache=True):
                hidden = self.embed(input_ids)
                out = self.layers[0](hidden, use_cache=use_cache)
                if isinstance(out, tuple):
                    hidden = out[0]
                    present = out[1] if len(out) > 1 else None
                else:
                    hidden, present = out, None
                return self.lm_head(hidden), present

            def generate(self, input_ids, max_new_tokens, min_new_tokens=None):
                seq = input_ids
                logits, past = self(input_ids=seq, past_key_values=None, use_cache=True)
                next_tok = logits[:, -1:, :].argmax(dim=-1)
                seq = torch.cat([seq, next_tok], dim=1)
                for _ in range(max_new_tokens - 1):
                    logits, past = self(input_ids=next_tok, past_key_values=past, use_cache=True)
                    next_tok = logits[:, -1:, :].argmax(dim=-1)
                    seq = torch.cat([seq, next_tok], dim=1)
                return seq

        prompt_len, gen_len, bsz = 16, 8, 2
        local_rank = int(os.getenv("LOCAL_RANK", "0"))
        device = f"{get_accelerator().device_name()}:{local_rank}"

        config = {
            "train_batch_size": bsz,
            "train_micro_batch_size_per_gpu": bsz,
            "steps_per_print": 10**9,
            "zero_optimization": {
                "stage": 2
            },
            "fp16": {
                "enabled": True
            },
            "hybrid_engine": {
                "enabled": True,
                "max_out_tokens": prompt_len + gen_len,
                "enable_graph_capture": True,
            },
            "optimizer": {
                "type": "AdamW",
                "params": {
                    "lr": 1e-7
                }
            },
        }

        torch.manual_seed(0)
        llama_cfg = LlamaConfig(
            vocab_size=1024,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=256,
            use_cache=True,
        )
        model = _TinyLlamaForHybridEngine(llama_cfg).half()
        engine, *_ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        assert engine._decode_graphs is not None, "graph capture should be active for this config"
        assert len(engine._inference_containers) > 0, "expected HybridEngine inference containers"

        input_ids = torch.randint(10, 500, (bsz, prompt_len), device=device)
        gen_kwargs = dict(input_ids=input_ids, max_new_tokens=gen_len, min_new_tokens=gen_len)

        engine.eval()
        with torch.no_grad():
            before_offload = engine.generate(**gen_kwargs).clone()
        assert engine._decode_graphs.captured_positions == gen_len - 1

        engine.offload_states()
        assert engine._decode_graphs.captured_positions == 0
        # Occupy freed GPU memory with non-zero data so reloaded parameters land at a fresh address.
        poison = torch.full((4 * 1024 * 1024, ), 100.0, dtype=torch.half, device=device)
        engine.reload_states()
        assert engine._decode_graphs.captured_positions == 0

        with torch.no_grad():
            recaptured = engine.generate(**gen_kwargs).clone()
        assert engine._decode_graphs.captured_positions == gen_len - 1
        del poison

        # Detach the graph dispatcher and repeat the same generation eagerly.
        engine.module.forward = engine._orig_module_forward
        engine._decode_graphs = None
        with torch.no_grad():
            eager = engine.generate(**gen_kwargs).clone()

        assert torch.equal(recaptured, eager), "recaptured graph generation diverged from eager after reload"
        assert torch.equal(recaptured, before_offload), "reloaded generation diverged from pre-offload generation"


# ---------------------------------------------------------------------------
# Config key rename (#8271 follow-up): enable_graph_capture with a deprecated
# enable_cuda_graph alias that migrates the value and warns.
# ---------------------------------------------------------------------------


def _hybrid_engine_config(**kwargs):
    from deepspeed.runtime.config import HybridEngineConfig
    return HybridEngineConfig(**kwargs)


def test_enable_graph_capture_defaults_false():
    assert _hybrid_engine_config().enable_graph_capture is False


def test_enable_graph_capture_direct():
    assert _hybrid_engine_config(enable_graph_capture=True).enable_graph_capture is True


def test_enable_cuda_graph_alias_migrates_value():
    config = _hybrid_engine_config(enable_cuda_graph=True)
    assert config.enable_graph_capture is True
    assert not hasattr(config, "enable_cuda_graph")


def test_enable_cuda_graph_alias_and_new_key_conflict():
    with pytest.raises(AssertionError):
        _hybrid_engine_config(enable_cuda_graph=True, enable_graph_capture=True)
