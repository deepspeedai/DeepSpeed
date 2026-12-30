# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Unit tests for HybridEngineRollout.

Most tests are CPU-only; the native shared-prefill cache test runs only when CUDA and
the transformer inference extension are available.
"""

import gc
import math
import weakref
from types import MethodType, SimpleNamespace
from contextlib import contextmanager, nullcontext
from unittest.mock import MagicMock, patch

import pytest
import torch
from transformers import PretrainedConfig

import deepspeed
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.ops.transformer.inference.op_binding.workspace import WorkspaceOp
from deepspeed.runtime.hybrid_engine import DeepSpeedHybridEngine
from deepspeed.runtime.rollout import FinishState, RolloutInvalidatedError, RolloutRequest, SamplingConfig
from deepspeed.runtime.zero.linear import _get_autocast_dtype, _is_autocast_enabled
from deepspeed.runtime.rollout.hybrid_engine_rollout import (
    GlobalWorkRemaining,
    HybridEngineRollout,
    HybridEngineRolloutConfig,
    _GlobalEosStoppingCriteria,
    _RowBudgetStoppingCriteria,
    _TokenSelector,
    _full_vocabulary_logits,
    _disable_autocast_weight_cache,
)
from deepspeed.utils.static_cache import DeepSpeedStaticCache
from unit.common import DistributedTest
from unit.util import set_fused_glu_builder


def _make_engine():
    engine = MagicMock()
    engine.module = MagicMock()
    engine.module.parameters.return_value = iter([])
    engine.zero_optimization_partition_weights.return_value = False
    return engine


def _make_tokenizer():
    tok = MagicMock()
    tok.pad_token_id = 0
    tok.eos_token_id = 2
    return tok


def test_static_graph_signature_includes_cache_metadata(monkeypatch):
    module = torch.nn.Linear(2, 2)
    module.config = PretrainedConfig()
    rollout = HybridEngineRollout(SimpleNamespace(module=module), _make_tokenizer())

    class PagedCache:
        supports_fused_decode_step = False

        def __init__(self, metadata):
            self.metadata = metadata

        def graph_signature_extra(self):
            return ("paged", self.metadata)

    sampling = SamplingConfig(max_new_tokens=4, temperature=0.0)
    device = torch.device("cpu")
    eos_ids = torch.tensor([2], dtype=torch.long)

    signature = rollout._static_graph_signature(module,
                                                1,
                                                8,
                                                device,
                                                torch.float32,
                                                False,
                                                sampling,
                                                1.0,
                                                eos_ids,
                                                cache=PagedCache("page-map-a"))
    changed = rollout._static_graph_signature(module,
                                              1,
                                              8,
                                              device,
                                              torch.float32,
                                              False,
                                              sampling,
                                              1.0,
                                              eos_ids,
                                              cache=PagedCache("page-map-b"))

    assert signature != changed


def test_cache_signature_change_replaces_static_graph_state(monkeypatch):
    module = torch.nn.Linear(2, 2)
    module.config = PretrainedConfig()
    rollout = HybridEngineRollout(SimpleNamespace(module=module), _make_tokenizer())

    class PagedCache:
        supports_fused_decode_step = False
        metadata = "page-map-a"
        instances = []

        def __init__(self, *args, **kwargs):
            del args, kwargs
            type(self).instances.append(self)

        def set_write_position(self, write_position):
            self.write_position = write_position

        def reset(self):
            pass

        def graph_signature_extra(self):
            return ("paged", type(self).metadata)

    import deepspeed.utils.static_cache as static_cache

    monkeypatch.setattr(static_cache, "DeepSpeedStaticCache", PagedCache)

    device = torch.device("cpu")
    sampling = SamplingConfig(max_new_tokens=4, temperature=0.0)
    eos_ids = torch.tensor([2], dtype=torch.long)
    first = rollout._get_static_graph_state(module, 1, 8, device, torch.float32, False, True, sampling, 1.0, eos_ids)

    PagedCache.metadata = "page-map-b"
    second = rollout._get_static_graph_state(module, 1, 8, device, torch.float32, False, True, sampling, 1.0, eos_ids)

    assert second is not first
    assert len(PagedCache.instances) == 2


def test_fused_decode_step_is_normalized_by_cache_capability():
    rollout = HybridEngineRollout(SimpleNamespace(module=torch.nn.Linear(2, 2)), _make_tokenizer())

    class PagedCache:
        supports_fused_decode_step = False

    cache = PagedCache()
    assert rollout._normalize_use_step_kernel(True, cache) is False
    assert rollout._normalize_use_step_kernel(False, cache) is False


def test_prepare_decode_replay_calls_only_real_cache_hook():
    rollout = HybridEngineRollout(SimpleNamespace(module=torch.nn.Linear(2, 2)), _make_tokenizer())

    class DenseCache:
        supports_prepare_decode_replay = False

        def prepare_decode_replay(self, _state):
            raise AssertionError("dense no-op hook must not be called")

    dense_state = SimpleNamespace(cache=DenseCache())
    rollout._prepare_decode_replay(dense_state)

    class PagedCache:
        supports_prepare_decode_replay = True

        def __init__(self):
            self.calls = []

        def prepare_decode_replay(self, state):
            self.calls.append(state)

    paged_cache = PagedCache()
    paged_state = SimpleNamespace(cache=paged_cache)
    rollout._prepare_decode_replay(paged_state)
    rollout._prepare_decode_replay(paged_state)
    assert paged_cache.calls == [paged_state, paged_state]


@pytest.mark.parametrize("output_ids, expected_relative_eos", [
    ([[1, 2, 3, 2, 4]], 0),
    ([[1, 3, 4, 2, 4]], 2),
    ([[1, 4, 3, 4, 4]], None),
])
def test_static_finish_responses_eos_boundaries(output_ids, expected_relative_eos):
    output_ids = torch.tensor(output_ids, dtype=torch.long)
    padded, response_attn, _, _ = HybridEngineRollout._finish_responses(output_ids,
                                                                        response_start=1,
                                                                        eos_token_id=2,
                                                                        pad_token_id=0,
                                                                        max_new_tokens=4)
    eos_positions = (padded[:, 1:] == 2).nonzero(as_tuple=False)
    if expected_relative_eos is None:
        assert eos_positions.numel() == 0
        assert response_attn.sum().item() == 4
    else:
        assert eos_positions[0, 1].item() == expected_relative_eos
        assert response_attn[0, expected_relative_eos].item() == 1


def test_static_finish_responses_handles_staggered_rows():
    output_ids = torch.tensor([[1, 2, 3, 4], [1, 3, 2, 4]], dtype=torch.long)
    padded, response_attn, _, _ = HybridEngineRollout._finish_responses(output_ids,
                                                                        response_start=1,
                                                                        eos_token_id=2,
                                                                        pad_token_id=0,
                                                                        max_new_tokens=3)

    assert padded.tolist() == [[1, 2, 0, 0], [1, 3, 2, 0]]
    assert response_attn.tolist() == [[1, 0, 0], [1, 1, 0]]


def test_static_decode_graph_metadata_updates_before_model_read():
    order = []

    class PagedCache:
        supports_graph_metadata_hook = True
        supports_fused_decode_step = False

        def update_graph_metadata(self, write_position):
            order.append(("metadata", int(write_position.item())))

    class CacheModel(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(_attn_implementation="eager")

        def forward(self, input_ids, **_kwargs):
            order.append("model")
            return SimpleNamespace(logits=torch.zeros((input_ids.shape[0], 1, 8)))

    rollout = HybridEngineRollout(SimpleNamespace(module=CacheModel()), _make_tokenizer())
    cache = PagedCache()
    state = SimpleNamespace(
        cache=cache,
        static_input=torch.tensor([[1]], dtype=torch.long),
        static_attention=torch.zeros((1, 1, 1, 4), dtype=torch.bool),
        token_buffer=torch.zeros((1, 4), dtype=torch.long),
        penalized_tokens=torch.zeros((1, 4), dtype=torch.bool),
        finished=torch.zeros(1, dtype=torch.bool),
        eos_ids=None,
        log_probs=None,
        write_position=torch.tensor([1], dtype=torch.long),
    )

    def select_next_tokens(_logits):
        order.append("token")
        return torch.tensor([[7]], dtype=torch.long), None

    decode_step = rollout._static_decode_step(CacheModel(), state, torch.float32, torch.device("cpu"), False, True,
                                              select_next_tokens, 1.0, None)
    decode_step()

    assert order[:2] == [("metadata", 1), "model"]
    assert order[2] == "token"


def test_graph_signature_supports_legacy_autocast_getters(monkeypatch):

    def legacy_enabled():
        return True

    monkeypatch.setattr(torch, "is_autocast_enabled", legacy_enabled)
    monkeypatch.setattr(torch, "is_autocast_cuda_enabled", lambda: True, raising=False)
    monkeypatch.delattr(torch, "get_autocast_dtype")
    monkeypatch.setattr(torch, "get_autocast_gpu_dtype", lambda: torch.bfloat16, raising=False)

    assert _is_autocast_enabled("cuda")
    assert _get_autocast_dtype("cuda") is torch.bfloat16


def test_disable_autocast_weight_cache_restores_previous_setting(monkeypatch):
    state = [True]
    monkeypatch.setattr(torch, "is_autocast_cache_enabled", lambda: state[0], raising=False)
    monkeypatch.setattr(torch,
                        "set_autocast_cache_enabled",
                        lambda enabled: state.__setitem__(0, enabled),
                        raising=False)

    with _disable_autocast_weight_cache():
        assert state[0] is False
    assert state[0] is True


def test_graph_signature_tracks_inference_mode_attention_and_segki_backend(monkeypatch):
    from deepspeed.module_inject import segment_ki
    # segki_refresh below advances the process-wide generation; keep it from leaking into other tests.
    monkeypatch.setattr(segment_ki, "_BACKEND_GENERATION", segment_ki._BACKEND_GENERATION)
    module = torch.nn.Linear(2, 2)
    module.config = PretrainedConfig()
    module.config._attn_implementation = "sdpa"
    rollout = HybridEngineRollout(SimpleNamespace(module=module), _make_tokenizer())
    backend = SimpleNamespace(refresh_weights=lambda: None)
    segment_ki._register_refresh(module, lambda mod: (backend, ))
    device = torch.device("cpu")

    def signature():
        return rollout._graph_signature(module, 1, 8, device, torch.float32)

    base = signature()
    with torch.inference_mode():
        assert signature() != base
    module.config._attn_implementation = "eager"
    assert signature() != base
    module.config._attn_implementation = "sdpa"
    assert signature() == base

    # Refreshing another model empties the backend's process-wide GLU cache, which this model's graph may read.
    other = torch.nn.Linear(2, 2)
    segment_ki._register_refresh(other, lambda mod: (backend, ))
    segment_ki.segki_refresh(other)
    assert signature() != base


@pytest.mark.parametrize("mode", ["composite", "unsupported", "stateless"])
def test_stateless_segki_keeps_graphs_across_weight_updates(monkeypatch, mode):
    from deepspeed.module_inject import segment_ki
    from deepspeed.module_inject.kernel_reference import grouped_linear

    backend = None
    if mode == "unsupported":
        backend = SimpleNamespace(refresh_weights=lambda: None)
    elif mode == "stateless":
        backend = SimpleNamespace(grouped_linear=grouped_linear)
    set_fused_glu_builder(monkeypatch, backend)
    monkeypatch.setattr(segment_ki, "_BACKEND_GENERATION", 0)
    model = torch.nn.Module()
    model.config = PretrainedConfig()
    model.gate_proj = torch.nn.Linear(2, 2, bias=False)
    model.up_proj = torch.nn.Linear(2, 2, bias=False)
    model.down_proj = torch.nn.Linear(2, 2, bias=False)
    model.act_fn = torch.nn.SiLU()
    rollout = HybridEngineRollout(SimpleNamespace(module=model), _make_tokenizer(),
                                  HybridEngineRolloutConfig(use_segki=True))
    assert rollout._segki_report["fused_glu"]["segments_replaced"] == 1
    assert not segment_ki.segki_injected(model)

    def signature():
        return rollout._graph_signature(model, 1, 8, torch.device("cpu"), torch.float32)

    before = signature()
    rollout._static_graph_state = static = object()
    rollout._continuous_graph_state = continuous = object()
    with torch.no_grad():
        model.gate_proj.weight.add_(1)
    rollout.refresh_weights()
    assert rollout._static_graph_state is static
    assert rollout._continuous_graph_state is continuous
    assert not hasattr(model, "_ki_refresh_generation")
    # An unrelated model clearing a process-wide cache cannot invalidate these graphs.
    other = torch.nn.Module()
    segment_ki._register_refresh(other, lambda module: (SimpleNamespace(refresh_weights=lambda: None), ))
    segment_ki.segki_refresh(other)
    assert signature() == before

    saved = model.up_proj.weight.detach()
    # These views share an address and layout but read opposite values.
    values = torch.complex(torch.zeros(2, 2), torch.eye(2))
    model.up_proj.weight.data = values.imag
    positive = signature()
    model.up_proj.weight.data = values.conj().imag
    assert model.up_proj.weight.data_ptr() == values.imag.data_ptr()
    assert signature() != positive
    model.up_proj.weight.data = values.imag
    assert signature() == positive
    model.up_proj.weight.data = saved
    assert signature() == before

    # Replacing a stateless forward changes captured kernels, even though
    # no weights need refreshing. Reinstalling the same binding is a no-op.
    replacement = SimpleNamespace(grouped_linear=grouped_linear)
    set_fused_glu_builder(monkeypatch, replacement)
    segment_ki.apply_segment_ki(model)
    rebound = signature()
    assert rebound != before
    segment_ki.apply_segment_ki(model)
    assert signature() == rebound


def test_segki_readers_follow_shared_backends_and_shutdown(monkeypatch):
    from deepspeed.module_inject import segment_ki as ki

    monkeypatch.setattr(ki, "_BACKEND_GENERATION", ki.segki_backend_generation())
    accelerator = MagicMock()
    shared = SimpleNamespace(refresh_weights=MagicMock())

    def capture(op):
        model = torch.nn.Module()
        ki._bind_backend(model, "_test_op", op, {}, lambda module: (module._test_op, ), python_cache=True)
        with ki.segki_capture(model, accelerator) as graph:
            pass
        stream = MagicMock()
        accelerator.current_stream.return_value = stream
        ki.segki_replay(graph, accelerator)
        return model, graph, stream

    local, local_graph, local_stream = capture(None)
    owner, first, first_stream = capture(shared)
    peer, second, second_stream = capture(shared)
    other, other_graph, other_stream = capture(SimpleNamespace(refresh_weights=MagicMock()))
    ki.segki_refresh(local)
    local_stream.synchronize.assert_called_once()
    first_stream.synchronize.assert_not_called()
    second_stream.synchronize.assert_not_called()
    ki.segki_refresh(owner)
    shared.refresh_weights.assert_called_once()
    for graph, stream in ((first, first_stream), (second, second_stream)):
        stream.synchronize.assert_called_once()
        with pytest.raises(RolloutInvalidatedError):
            ki.segki_replay(graph, accelerator)
    other_stream.synchronize.assert_not_called()
    assert ki.segki_graph_valid(other_graph)
    del other_graph
    gc.collect()
    other_stream.synchronize.assert_called_once()
    ki.segki_refresh(other)
    other_stream.synchronize.assert_called_once()
    accelerator.synchronize.assert_not_called()


@pytest.mark.parametrize("release", ["after", "worker", "inline"])
def test_segki_refresh_can_release_a_retired_graph_on_another_thread(release):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from deepspeed.module_inject import segment_ki as ki

    module = torch.nn.Module()
    accelerator = MagicMock()
    graphs = []
    dropped = Event()
    with ThreadPoolExecutor(1) as worker:

        def drain():
            if release == "inline":
                graphs.clear()
            elif release == "worker":
                # Start finalization while the refresh is still draining this graph.
                worker.submit(graphs.clear)
                assert dropped.wait(timeout=10)

        def refresh(module):
            # The same worker must be free to service the refresh regardless of release order.
            worker.submit(graphs.clear).result(timeout=10)

        accelerator.current_stream.return_value.synchronize.side_effect = drain
        ki._register_refresh(module, refresh)
        with ki.segki_capture(module, accelerator) as graph:
            graphs.append(graph)
        ki.segki_replay(graph, accelerator)
        ref = weakref.ref(graph, lambda _: dropped.set())
        del graph
        ki.segki_refresh(module)
    assert ref() is None
    accelerator.current_stream.return_value.synchronize.assert_called_once()


def test_segki_capture_keeps_independent_callbacks_on_bound_modules(monkeypatch):
    from deepspeed.module_inject import segment_ki as ki

    monkeypatch.setattr(ki, "_BACKEND_GENERATION", ki.segki_backend_generation())
    model, peer = torch.nn.Module(), torch.nn.Module()
    shared = SimpleNamespace(refresh_weights=MagicMock())
    ki._register_refresh(model, lambda _: (shared, ))
    ki._register_refresh(peer, lambda _: (shared, ))
    ki._bind_backend(model, "_test_op", None, {}, lambda module: (module._test_op, ))
    accelerator = MagicMock()
    with ki.segki_capture(model, accelerator) as graph:
        pass
    ki.segki_replay(graph, accelerator)
    ki.segki_refresh(peer)
    accelerator.current_stream.return_value.synchronize.assert_called_once()
    with pytest.raises(RolloutInvalidatedError):
        ki.segki_replay(graph, accelerator)


def test_segki_refresh_does_not_pass_a_launch_in_progress():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from deepspeed.module_inject import segment_ki as ki

    module = torch.nn.Module()
    started, release, retiring = Event(), Event(), Event()
    order = []
    ki._register_refresh(module, lambda _: order.append("refresh"))
    accelerator = MagicMock()

    def launch(graph):
        started.set()
        assert release.wait(10)
        order.append("submit")

    # Reach the real refresh traversal while the child's launch is still open.
    parent = torch.nn.Sequential(module)
    ki._register_refresh(parent, lambda _: retiring.set())
    accelerator.replay_graph.side_effect = launch
    accelerator.current_stream.return_value.synchronize.side_effect = lambda: order.append("drain")
    with ki.segki_capture(module, accelerator) as graph:
        pass
    with ThreadPoolExecutor(2) as pool:
        submitted = pool.submit(ki.segki_replay, graph, accelerator)
        assert started.wait(10)
        refreshed = pool.submit(ki.segki_refresh, parent)
        try:
            assert retiring.wait(10)
        finally:
            release.set()
        submitted.result(timeout=10)
        refreshed.result(timeout=10)
    assert order == ["submit", "drain", "refresh"]
    with pytest.raises(RolloutInvalidatedError):
        ki.segki_replay(graph, accelerator)


@pytest.mark.parametrize("registration", ["callback", "backend"])
def test_rollout_without_segki_refreshes_kernels_another_rollout_installed(monkeypatch, registration):
    from deepspeed.module_inject import segment_ki
    monkeypatch.setattr(segment_ki, "_BACKEND_GENERATION", segment_ki._BACKEND_GENERATION)
    model = torch.nn.Sequential(torch.nn.Linear(2, 2))
    model.config = PretrainedConfig()
    rollout = HybridEngineRollout(SimpleNamespace(module=model), _make_tokenizer())
    assert not rollout.use_segki
    device = torch.device("cpu")

    def signature():
        return rollout._graph_signature(model, 1, 8, device, torch.float32)

    # Without injected kernels the graphs read only the parameters, so an in-place sync keeps them.
    rollout._static_graph_state = kept = object()
    rollout._continuous_graph_state = kept_continuous = object()
    rollout.refresh_weights()
    assert rollout._static_graph_state is kept
    assert rollout._continuous_graph_state is kept_continuous
    assert not hasattr(model, "_ki_refresh_generation")

    # Another rollout over the same model installs segment kernels, which cache tensors derived from the weights.
    linear = model[0]
    linear.cached_weight = linear.weight.detach().clone()
    if registration == "callback":
        segment_ki._register_refresh(linear, lambda module: delattr(module, "cached_weight"))
    else:
        backend = SimpleNamespace(refresh_weights=lambda: delattr(linear, "cached_weight"))
        segment_ki._register_refresh(linear, lambda module: (backend, ))
    before = signature()
    rollout.refresh_weights()
    assert rollout._static_graph_state is None
    assert rollout._continuous_graph_state is None
    assert not hasattr(linear, "cached_weight")
    # A refresh through either rollout invalidates graphs that replay the injected kernels.
    assert signature() != before


@pytest.mark.parametrize("autotp_size", [2, lambda: 2])
def test_capture_groups_accept_autotp_size_attribute_or_method(autotp_size, monkeypatch):
    from deepspeed.utils import groups
    tp_group = object()
    monkeypatch.setattr(groups, "get_tensor_model_parallel_group", lambda: tp_group)
    rollout = HybridEngineRollout.__new__(HybridEngineRollout)
    rollout.engine = SimpleNamespace(autotp_size=autotp_size)
    assert rollout._capture_groups() == [tp_group]


@pytest.mark.parametrize("wrapped", [False, True])
def test_rollout_uses_the_engines_own_tp_groups_for_rng_and_capture(monkeypatch, wrapped):
    from deepspeed.runtime.rollout import hybrid_engine_rollout
    from deepspeed.utils import groups

    own_dp, own_tp = object(), object()
    engine_groups = groups.TensorParallelGroups(own_dp, own_tp, process_wide=False)
    monkeypatch.setattr(groups, "get_tensor_model_parallel_group", lambda:
                        (_ for _ in ()).throw(AssertionError("read process-wide TP group")))
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 4 if group is own_tp else 1)
    monkeypatch.setattr(dist, "get_global_rank", lambda group, rank: 2 if (group is own_tp and rank == 0) else 0)

    broadcasts = []
    monkeypatch.setattr(dist, "broadcast", lambda tensor, src, group=None: broadcasts.append((src, group)))
    accelerator = MagicMock()
    accelerator.current_device_name.return_value = "cpu"
    accelerator.get_rng_state.return_value = torch.ByteTensor([1, 2, 3])
    monkeypatch.setattr(hybrid_engine_rollout, "get_accelerator", lambda: accelerator)

    rollout = HybridEngineRollout.__new__(HybridEngineRollout)
    rollout.engine = SimpleNamespace(mpu=engine_groups)
    assert rollout._tensor_parallel_size() == 4
    rollout._sync_rng_across_tp()
    assert broadcasts == [(2, own_tp)]
    # Capture is agreed over the group the random state is shared over, or a rank could capture alone.
    assert rollout._capture_groups() == [own_tp]

    # Wrappers exposing only .module (either the engine or its sharded nn.Module) still use the engine's TP group.
    broadcasts.clear()
    inner_engine = SimpleNamespace(autotp_size=lambda: 4, mpu=engine_groups)
    rollout.engine = SimpleNamespace(module=inner_engine)
    assert rollout._tensor_parallel_size() == 4
    assert rollout._capture_groups() == [own_tp]
    rollout._sync_rng_across_tp()
    assert broadcasts == [(2, own_tp)]

    # A wrapper around an individual TP layer has no engine or model-level handles.
    from deepspeed.module_inject.layers import LinearLayer
    monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
    broadcasts.clear()
    layer = LinearLayer(torch.nn.Linear(4, 8), own_tp, skip_partition=True)
    rollout.engine = SimpleNamespace(module=torch.nn.Sequential(layer) if wrapped else layer)
    assert rollout._capture_groups() == [own_tp]
    rollout._sync_rng_across_tp()
    assert broadcasts == [(2, own_tp)]

    broadcasts.clear()
    sharded_module = torch.nn.Linear(2, 2)
    sharded_module.ds_autotp_size = 4
    groups.set_module_handle(sharded_module, "_ds_autotp_group", own_tp)
    groups.set_module_handle(sharded_module, "_ds_autotp_dp_group", own_dp)
    rollout.engine = SimpleNamespace(module=torch.nn.Sequential(sharded_module) if wrapped else sharded_module)
    assert rollout._tensor_parallel_size() == 4
    assert rollout._capture_groups() == [own_tp]
    rollout._sync_rng_across_tp()
    assert broadcasts == [(2, own_tp)]


@pytest.mark.parametrize("wrapped", [False, True])
def test_rollout_of_a_plain_data_parallel_model_ignores_another_engines_tp_groups(monkeypatch, wrapped):
    # A plain DP engine's model carries a TP1 marker; a later TP2 engine's process-wide groups are not its own.
    from deepspeed.utils import groups
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(groups, "get_tensor_model_parallel_world_size", lambda: 2)
    plain_module = torch.nn.Linear(2, 2)
    plain_module._ds_autotp_tp_world_size = 1
    rollout = HybridEngineRollout.__new__(HybridEngineRollout)
    rollout.engine = SimpleNamespace(module=torch.nn.Sequential(plain_module) if wrapped else plain_module)
    assert rollout._tensor_parallel_size() == 1
    assert rollout._capture_groups() == []


def test_recapture_is_agreed_over_the_hybrid_engine_inference_tp_group(monkeypatch):
    engine = DeepSpeedHybridEngine.__new__(DeepSpeedHybridEngine)
    engine.mp_group = object()
    # inference_tp_size > 1 without AutoTP: only the hybrid engine's own group shards the decode forward.
    engine.autotp_size = lambda: 1
    rollout = HybridEngineRollout.__new__(HybridEngineRollout)
    rollout.engine = engine
    reduced = []

    def all_reduce(tensor, op=None, group=None):
        reduced.append(group)
        tensor.fill_(1)

    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    # A peer's signature changed, so this rank captures with it even though its own did not.
    assert rollout._group_needs_capture(False, None)
    assert reduced == [engine.mp_group]


def test_recapture_is_agreed_over_the_segki_lm_head_tp_group(monkeypatch):
    model = torch.nn.Module()
    model.lm_head = torch.nn.Linear(2, 4, bias=False)
    # segKI's lm_head all-gathers over the model's tensor-parallel group, which AutoTP did not create here.
    model.lm_head._ki_tp_group = object()
    rollout = HybridEngineRollout.__new__(HybridEngineRollout)
    rollout.engine = SimpleNamespace(autotp_size=1)
    reduced = []

    def all_reduce(tensor, op=None, group=None):
        reduced.append(group)
        tensor.fill_(1)

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    assert rollout._group_needs_capture(False, model)
    assert reduced == [model.lm_head._ki_tp_group]


@pytest.mark.parametrize("fails_here", [True, False])
def test_capture_failure_on_any_rank_fails_capture_on_every_rank(fails_here, monkeypatch):
    from deepspeed.runtime.rollout import hybrid_engine_rollout
    from deepspeed.utils import groups
    capturing = False

    @contextmanager
    def capture_to_graph(_graph):
        nonlocal capturing
        capturing = True
        yield
        capturing = False

    class DecodeModule(torch.nn.Module):

        def forward(self, input_ids, **_kwargs):
            if capturing and fails_here:
                raise ValueError("capture failed on this rank")
            return SimpleNamespace(logits=torch.zeros((input_ids.shape[0], 1, 8)))

    accelerator = MagicMock()
    accelerator.current_device_name.return_value = "cpu"
    accelerator.stream.side_effect = lambda _stream: nullcontext()
    accelerator.capture_to_graph.side_effect = capture_to_graph
    monkeypatch.setattr(hybrid_engine_rollout, "get_accelerator", lambda: accelerator)
    tp_group = object()
    monkeypatch.setattr(groups, "get_tensor_model_parallel_group", lambda: tp_group)
    reduced = []

    def all_reduce(tensor, op=None, group=None):
        reduced.append(group)
        # The peer's capture failed when this rank's did not.
        tensor.fill_(1)

    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    rollout = HybridEngineRollout.__new__(HybridEngineRollout)
    rollout.engine = SimpleNamespace(autotp_size=2)
    module = DecodeModule()

    def capture():
        return rollout._capture_continuous_graph(module, MagicMock(), torch.zeros((2, 1), dtype=torch.long),
                                                 torch.zeros((2, 6)), torch.zeros(2, dtype=torch.long),
                                                 torch.tensor([5]), torch.zeros((2, 1), dtype=torch.long))

    # Every rank meets its peers before raising, so none keeps a graph whose replay waits on the failed rank.
    expected = (ValueError, "capture failed on this rank") if fails_here else (RuntimeError, "peer rank")
    with pytest.raises(expected[0], match=expected[1]):
        rollout._capture_on_all_ranks(module, capture)
    assert reduced == [tp_group]


def _make_request():
    return RolloutRequest(
        prompt_ids=torch.tensor([[0, 1, 2], [0, 3, 4]]),
        prompt_attention_mask=torch.tensor([[0, 1, 1], [0, 1, 1]]),
    )


def _make_sampling(n_samples_per_prompt=1):
    return SamplingConfig(max_new_tokens=2, temperature=0, n_samples_per_prompt=n_samples_per_prompt)


@pytest.fixture
def graph_capture_accelerator():
    # These tests exercise graph-only validation and dispatch. On a CPU
    # accelerator the opt-in is False, so generate() would take the eager
    # fallback before reaching the code under test.
    with patch.object(type(get_accelerator()), "is_graph_capture_supported", return_value=True):
        yield


# -- config defaults ----------------------------------------------------


def test_config_defaults():
    cfg = HybridEngineRolloutConfig()
    assert cfg.use_graph_capture is False
    assert cfg.enable_profiling is False
    assert cfg.use_shared_prefill is False
    assert cfg.align_decode_fronts is False
    assert cfg.adaptive_prefill is False
    assert cfg.prefill_max_tokens == 65536
    assert cfg.enable_cache_trimming is False
    assert cfg.continuous_cache_capacity is None


# -- constructor --------------------------------------------------------


def test_constructor_stores_config():
    engine = _make_engine()
    tok = _make_tokenizer()
    cfg = HybridEngineRolloutConfig(use_graph_capture=True,
                                    enable_profiling=True,
                                    align_decode_fronts=True,
                                    enable_cache_trimming=True,
                                    continuous_cache_capacity=16)
    rollout = HybridEngineRollout(engine, tok, cfg=cfg)
    assert rollout.use_graph_capture is True
    assert rollout.enable_profiling is True
    assert rollout.use_shared_prefill is False
    assert rollout.align_decode_fronts is True
    assert rollout.enable_cache_trimming is True
    assert rollout.continuous_cache_capacity == 16
    assert rollout.engine is engine
    assert rollout.tokenizer is tok


def test_constructor_defaults_without_cfg():
    rollout = HybridEngineRollout(_make_engine(), _make_tokenizer())
    assert rollout.use_graph_capture is False
    assert rollout.enable_profiling is False
    assert rollout.use_shared_prefill is False
    assert rollout.align_decode_fronts is False
    assert rollout.enable_cache_trimming is False
    assert rollout.continuous_cache_capacity is None


@pytest.mark.parametrize("adaptive_prefill", [False, True])
def test_continuous_generation_rejects_unsupported_inputs(adaptive_prefill):
    rollout = HybridEngineRollout(_make_engine(), _make_tokenizer(),
                                  HybridEngineRolloutConfig(adaptive_prefill=adaptive_prefill))
    request = RolloutRequest(
        prompt_ids=torch.tensor([[0, 1, 2]]),
        prompt_attention_mask=torch.tensor([[0, 1, 1]]),
    )

    empty_request = RolloutRequest(torch.empty((0, 3), dtype=torch.long), torch.empty((0, 3), dtype=torch.long))
    with pytest.raises(ValueError, match="at least one request"):
        rollout.generate(empty_request, SamplingConfig(max_new_tokens=2, continuous_batch_size=1))
    with pytest.raises(ValueError, match="positive"):
        rollout.generate(request, SamplingConfig(max_new_tokens=2, continuous_batch_size=0))
    if adaptive_prefill:
        with pytest.raises(ValueError, match="adaptive prefill.*greedy"):
            rollout.generate(request, SamplingConfig(max_new_tokens=2, temperature=0.7, continuous_batch_size=1))


@pytest.mark.parametrize("continuous_batch_size", [0, True])
def test_continuous_batch_size_must_be_a_positive_integer(continuous_batch_size):
    with pytest.raises(ValueError, match="continuous_batch_size must be a positive integer"):
        SamplingConfig(max_new_tokens=1, continuous_batch_size=continuous_batch_size)


@pytest.mark.parametrize(
    ("cfg", "message"),
    [
        (HybridEngineRolloutConfig(use_graph_capture=True, align_decode_fronts=True), "aligned decode fronts"),
        (HybridEngineRolloutConfig(use_graph_capture=True, enable_cache_trimming=True), "cache trimming"),
        (HybridEngineRolloutConfig(use_graph_capture=True, continuous_cache_capacity=4), "must fit"),
    ],
)
def test_continuous_graph_rejects_incompatible_fixed_layout_options(cfg, message, graph_capture_accelerator):
    rollout = HybridEngineRollout(_make_engine(), _make_tokenizer(), cfg=cfg)
    request = RolloutRequest(
        prompt_ids=torch.tensor([[0, 1, 2]]),
        prompt_attention_mask=torch.tensor([[0, 1, 1]]),
    )

    with pytest.raises(ValueError, match=message):
        rollout.generate(request, SamplingConfig(max_new_tokens=2, temperature=0, continuous_batch_size=1))


def test_continuous_graph_rejects_zero3_partitioned_weights(graph_capture_accelerator):
    # The eager continuous loop retires rows on rank-local EOS, so it cannot stand in for
    # the graph under ZeRO-3: a rank that finished first would leave its peers in a gather.
    engine = _make_engine()
    engine.zero_optimization_partition_weights.return_value = True
    rollout = HybridEngineRollout(engine, _make_tokenizer(), cfg=HybridEngineRolloutConfig(use_graph_capture=True))
    request = RolloutRequest(torch.tensor([[1, 2]]), torch.ones((1, 2), dtype=torch.long))

    with pytest.raises(ValueError, match="ZeRO-3"):
        rollout.generate(request, SamplingConfig(max_new_tokens=2, temperature=0, continuous_batch_size=1))


def test_static_graph_rejects_flash_attention(graph_capture_accelerator):
    module = torch.nn.Linear(1, 1)
    module.config = SimpleNamespace(_attn_implementation="flash_attention_2")
    rollout = HybridEngineRollout(SimpleNamespace(module=module),
                                  _make_tokenizer(),
                                  cfg=HybridEngineRolloutConfig(use_graph_capture=True))
    request = RolloutRequest(torch.tensor([[1, 2]]), torch.ones((1, 2), dtype=torch.long))

    with pytest.raises(ValueError, match="does not support flash_attention_2"):
        rollout.generate(request, SamplingConfig(max_new_tokens=2, temperature=0))


def test_continuous_graph_rejects_flash_attention(graph_capture_accelerator):
    engine = _make_engine()
    engine.module.config = SimpleNamespace(_attn_implementation="flash_attention_2")
    rollout = HybridEngineRollout(engine, _make_tokenizer(), cfg=HybridEngineRolloutConfig(use_graph_capture=True))
    request = RolloutRequest(
        prompt_ids=torch.tensor([[0, 1, 2]]),
        prompt_attention_mask=torch.tensor([[0, 1, 1]]),
    )

    with pytest.raises(ValueError, match="does not support flash_attention_2"):
        rollout.generate(request, SamplingConfig(max_new_tokens=2, temperature=0, continuous_batch_size=1))


def test_continuous_generation_falls_back_to_eager_without_graph_capture_opt_in():
    # The eager continuous path is a full fallback, so a backend without the
    # graph capture opt-in must use it instead of raising.

    class CacheClassModel(torch.nn.Module):
        _supports_cache_class = True

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = PretrainedConfig(
                max_position_embeddings=32,
                num_hidden_layers=1,
                num_attention_heads=1,
                num_key_value_heads=1,
                hidden_size=1,
                head_dim=1,
            )

        def forward(self, input_ids, attention_mask, past_key_values=None, use_cache=True, **kwargs):
            key_states = input_ids[:, None, :, None].to(dtype=torch.float32)
            _, cache_values = past_key_values.update(key_states, key_states, layer_idx=0, cache_kwargs=kwargs)
            next_tokens = torch.where(cache_values[:, 0].sum(dim=(1, 2)) == 6, 2, 7).long()
            logits = torch.zeros((input_ids.shape[0], input_ids.shape[1], 16))
            logits.scatter_(2, next_tokens[:, None, None].expand(-1, input_ids.shape[1], 1), 1)
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    rollout = HybridEngineRollout(
        SimpleNamespace(module=CacheClassModel()),
        SimpleNamespace(pad_token_id=0, eos_token_id=2),
        cfg=HybridEngineRolloutConfig(use_graph_capture=True),
    )
    request = RolloutRequest(
        torch.tensor([[1, 2, 3], [1, 2, 4], [1, 2, 5]]),
        torch.ones((3, 3), dtype=torch.long),
    )

    with patch.object(get_accelerator(), "is_graph_capture_supported", return_value=False), \
            patch.object(rollout, "_generate_continuous_graph") as generate_graph, \
            patch("deepspeed.runtime.rollout.hybrid_engine_rollout.logger.warning_once") as warning_once:
        output = rollout.generate(request, SamplingConfig(max_new_tokens=3, temperature=0, continuous_batch_size=2))

    generate_graph.assert_not_called()
    warning_once.assert_called_once()
    assert output.input_ids.tolist() == [[1, 2, 3, 2, 0, 0], [1, 2, 4, 7, 7, 7], [1, 2, 5, 7, 7, 7]]


def test_continuous_generation_routes_graph_capture_to_fixed_capacity_path(graph_capture_accelerator):
    rollout = HybridEngineRollout(
        _make_engine(),
        _make_tokenizer(),
        cfg=HybridEngineRolloutConfig(use_graph_capture=True),
    )
    request = _make_request()
    sampling = SamplingConfig(max_new_tokens=2, temperature=0, continuous_batch_size=4)
    expected = MagicMock()

    with patch.object(rollout, "_generate_continuous_graph", return_value=expected) as generate_graph:
        assert rollout.generate(request, sampling) is expected

    generate_graph.assert_called_once()
    original_request, requests, captured_sampling, max_batch_size = generate_graph.call_args.args
    assert original_request is request
    assert len(requests) == request.prompt_ids.shape[0]
    assert captured_sampling is sampling
    assert max_batch_size == 4


@patch("deepspeed.runtime.rollout.hybrid_engine_rollout.get_accelerator")
def test_continuous_graph_capture_uses_fixed_capacity_buffers(mock_get_accelerator):

    class DecodeModule(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.calls = []

        def forward(self, input_ids, **_kwargs):
            self.calls.append(input_ids)
            return SimpleNamespace(logits=torch.zeros((input_ids.shape[0], 1, 8)))

    stream = MagicMock()
    accelerator = mock_get_accelerator.return_value
    accelerator.Stream.return_value = stream
    accelerator.current_stream.return_value = stream
    accelerator.stream.side_effect = lambda _stream: nullcontext()
    accelerator.capture_to_graph.side_effect = lambda _graph: nullcontext()

    module = DecodeModule()
    static_input = torch.zeros((4, 1), dtype=torch.long)
    static_attention = torch.zeros((4, 6), dtype=torch.long)
    static_write_positions = torch.zeros(4, dtype=torch.long)
    static_cache_position = torch.tensor([5], dtype=torch.long)
    static_position_ids = torch.zeros((4, 1), dtype=torch.long)

    graph, logits = HybridEngineRollout._capture_continuous_graph(
        module,
        MagicMock(),
        static_input,
        static_attention,
        static_write_positions,
        static_cache_position,
        static_position_ids,
    )

    assert graph is accelerator.create_graph.return_value
    assert logits.shape == (4, 1, 8)
    assert len(module.calls) == 4
    assert all(call is static_input for call in module.calls)
    accelerator.capture_to_graph.assert_called_once_with(graph)


@patch("deepspeed.runtime.rollout.hybrid_engine_rollout.get_accelerator")
def test_continuous_graph_capture_preserves_attention_implementation(mock_get_accelerator):

    class DecodeModule(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(_attn_implementation="sdpa")
            self.attention_implementations = []

        def forward(self, input_ids, **_kwargs):
            self.attention_implementations.append(self.config._attn_implementation)
            return SimpleNamespace(logits=torch.zeros((input_ids.shape[0], 1, 8)))

    stream = MagicMock()
    accelerator = mock_get_accelerator.return_value
    accelerator.Stream.return_value = stream
    accelerator.current_stream.return_value = stream
    accelerator.stream.side_effect = lambda _stream: nullcontext()
    accelerator.capture_to_graph.side_effect = lambda _graph: nullcontext()

    module = DecodeModule()
    HybridEngineRollout._capture_continuous_graph(
        module,
        MagicMock(),
        torch.zeros((4, 1), dtype=torch.long),
        torch.zeros((4, 6), dtype=torch.long),
        torch.zeros(4, dtype=torch.long),
        torch.tensor([5], dtype=torch.long),
        torch.zeros((4, 1), dtype=torch.long),
    )

    assert module.attention_implementations == ["sdpa"] * 4
    assert module.config._attn_implementation == "sdpa"


def test_continuous_graph_keeps_cache_position_alive_for_replay():
    accelerator = get_accelerator()
    if not accelerator.is_available() or not accelerator.is_graph_capture_supported():
        pytest.skip("requires graph capture")

    class DecodeModule(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(num_hidden_layers=1, num_attention_heads=1, hidden_size=1)
            self.cache_position_ref = None

        def forward(self, input_ids, cache_position, **_kwargs):
            self.cache_position_ref = weakref.ref(cache_position)
            return SimpleNamespace(logits=(input_ids + cache_position).unsqueeze(-1))

    module = DecodeModule()
    rollout = HybridEngineRollout(SimpleNamespace(module=module), _make_tokenizer())
    state = rollout._get_continuous_graph_state(module, 1, 5, torch.device(accelerator.current_device_name()),
                                                torch.float32, DeepSpeedStaticCache)
    bucket = rollout._decode_bucket(state, highest_row=1)
    rollout._capture_bucket_if_needed(module, state, bucket)
    gc.collect()

    # A captured kernel retains only the device pointer, not the Python tensor; the state
    # itself is what keeps the tensor alive between capture and replay.
    assert module.cache_position_ref() is not None
    state.static_input.fill_(7)
    accelerator.replay_graph(bucket.graph)
    assert torch.equal(bucket.logits, torch.full_like(bucket.logits, 11))


def test_continuous_graph_state_survives_in_place_weight_updates():

    class GraphCache:

        def __init__(self, *_args, **_kwargs):
            self.reset_calls = 0

        def set_write_position(self, _write_position):
            return None

        def reset(self):
            self.reset_calls += 1

    class DecodeModule(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(2, 3))
            self.register_buffer("inv_freq", torch.ones(3), persistent=False)
            self.config = SimpleNamespace()

    module = DecodeModule()
    rollout = HybridEngineRollout(SimpleNamespace(module=module), _make_tokenizer())
    graph = MagicMock()
    logits = torch.empty((1, 1, 8))
    device = torch.device("cpu")

    with patch.object(rollout, "_capture_continuous_graph", return_value=(graph, logits)) as capture:
        first = rollout._get_continuous_graph_state(module, 1, 5, device, torch.float32, GraphCache)
        # Capture is lazy: fetching the state allocates buffers, the first step that needs a
        # width captures it.
        assert capture.call_count == 0

        def bucket_for(state):
            bucket = rollout._decode_bucket(state, highest_row=1)
            return rollout._capture_bucket_if_needed(module, state, bucket)

        bucket_for(first)
        assert capture.call_count == 1
        # An optimizer step writes in place, so replay already reads the new values.
        with torch.no_grad():
            module.weight.add_(1)
        updated = rollout._get_continuous_graph_state(module, 1, 5, device, torch.float32, GraphCache)
        bucket_for(updated)
        assert capture.call_count == 1
        # Captured kernels keep the old strides even when the address is unchanged.
        with torch.no_grad():
            module.weight.transpose_(0, 1)
        relaid = rollout._get_continuous_graph_state(module, 1, 5, device, torch.float32, GraphCache)
        bucket_for(relaid)
        # A replaced parameter lives at an address the captured kernels never read.
        module.weight = torch.nn.Parameter(torch.zeros(2, 3))
        moved = rollout._get_continuous_graph_state(module, 1, 5, device, torch.float32, GraphCache)
        bucket_for(moved)
        # Re-registering a buffer, e.g. a rotary inv_freq or quant scale, moves it too.
        module.register_buffer("inv_freq", torch.full((3, ), 2.0), persistent=False)
        rebuffered = rollout._get_continuous_graph_state(module, 1, 5, device, torch.float32, GraphCache)
        bucket_for(rebuffered)
        resized = rollout._get_continuous_graph_state(module, 1, 6, device, torch.float32, GraphCache)
        bucket_for(resized)
        rollout.shutdown()
        released = rollout._get_continuous_graph_state(module, 1, 6, device, torch.float32, GraphCache)
        bucket_for(released)

    assert updated is first
    assert relaid is not first
    assert moved is not relaid
    assert rebuffered is not moved
    assert resized is not rebuffered
    assert released is not resized
    assert capture.call_count == 6


def _mock_graph_accelerator(mock_get_accelerator):
    stream = MagicMock()
    accelerator = mock_get_accelerator.return_value
    accelerator.Stream.return_value = stream
    accelerator.current_stream.return_value = stream
    accelerator.stream.side_effect = lambda _stream: nullcontext()
    accelerator.capture_to_graph.side_effect = lambda _graph: nullcontext()
    return accelerator


class _RetiringModel(torch.nn.Module):
    """Gives each row its own first token and retires the last row as soon as it decodes it."""

    _supports_cache_class = True

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.config = PretrainedConfig(
            max_position_embeddings=32,
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            hidden_size=1,
            head_dim=1,
        )

    def forward(self,
                input_ids,
                attention_mask=None,
                past_key_values=None,
                use_cache=True,
                cache_position=None,
                position_ids=None,
                **kwargs):
        states = input_ids[:, None, :, None].to(dtype=torch.float32)
        past_key_values.update(states, states, layer_idx=0, cache_position=cache_position)
        if input_ids.shape[1] > 1:
            next_tokens = 3 + torch.arange(input_ids.shape[0]).long()
        else:
            next_tokens = torch.where(input_ids[:, 0] == 5, 2, 3).long()
        logits = torch.zeros((input_ids.shape[0], input_ids.shape[1], 8))
        logits.scatter_(2, next_tokens[:, None, None].expand(-1, input_ids.shape[1], 1), 1)
        return SimpleNamespace(logits=logits, past_key_values=past_key_values)


def _retiring_request(rows):
    """One request per row for `_RetiringModel`; the third admitted row retires after its first decode."""
    prompt = torch.cat([torch.arange(1, 6).repeat(rows, 1), (6 + torch.arange(rows)).unsqueeze(1)], dim=1)
    return RolloutRequest(prompt, torch.ones_like(prompt))


@pytest.mark.parametrize("refresh", ["same_rollout", "shared_backend", "independent_backend"])
@patch("deepspeed.runtime.rollout.hybrid_engine_rollout.get_accelerator")
def test_continuous_refresh_between_bucket_widths(mock_get_accelerator, monkeypatch, refresh):
    """When row three retires, width two must not continue with stale width-three KV."""
    from deepspeed.module_inject import segment_ki as ki
    from deepspeed.runtime.rollout import hybrid_engine_rollout

    monkeypatch.setattr(ki, "_BACKEND_GENERATION", ki.segki_backend_generation())
    accelerator = _mock_graph_accelerator(mock_get_accelerator)

    def bind(op):
        model = _RetiringModel()
        ki._bind_backend(model, "_ki_test_op", op, {}, lambda m: (m._ki_test_op, ))
        return model

    backend = SimpleNamespace(refresh_weights=lambda: None)
    model = bind(backend)
    peer = bind(backend if refresh == "shared_backend" else SimpleNamespace(refresh_weights=lambda: None))
    rollout = HybridEngineRollout(SimpleNamespace(module=model),
                                  SimpleNamespace(pad_token_id=0, eos_token_id=2),
                                  cfg=HybridEngineRolloutConfig(use_graph_capture=True))
    sampling = SamplingConfig(max_new_tokens=4, temperature=0, continuous_batch_size=3)
    request = _retiring_request(3)

    def launch(graph, accelerator):
        ki.segki_replay(graph, accelerator)
        if accelerator.replay_graph.call_count == 1:
            if refresh == "same_rollout":
                rollout.refresh_weights()
            else:
                ki.segki_refresh(peer)

    with patch.object(hybrid_engine_rollout, "segki_replay", launch):
        if refresh == "independent_backend":
            rollout.generate(request, sampling)
        else:
            with pytest.raises(RolloutInvalidatedError):
                rollout.generate(request, sampling)
            assert accelerator.replay_graph.call_count == 1
    rollout.generate(request, sampling)
    stats = rollout.get_last_continuous_stats()
    assert set(stats["decode_bucket_widths"]) == {2, 3}
    assert stats["graph_captures"] == (0 if refresh == "independent_backend" else 2)


def _ladder_stats(mock_get_accelerator, rows, continuous_batch_size, max_new_tokens, configured=None):
    """Run one continuous-graph rollout on `_RetiringModel` and return its public stats."""
    _mock_graph_accelerator(mock_get_accelerator)
    rollout = HybridEngineRollout(
        SimpleNamespace(module=_RetiringModel()),
        SimpleNamespace(pad_token_id=0, eos_token_id=2),
        cfg=HybridEngineRolloutConfig(use_graph_capture=True, graph_capture_batch_sizes=configured),
    )
    rollout.generate(
        _retiring_request(rows),
        SamplingConfig(max_new_tokens=max_new_tokens, temperature=0, continuous_batch_size=continuous_batch_size))
    return rollout.get_last_continuous_stats()


@patch("deepspeed.runtime.rollout.hybrid_engine_rollout.get_accelerator")
def test_graph_capture_ladder_defaults_and_overrides(mock_get_accelerator):
    """The reported ladder is the powers-of-two default, or the configured widths plus the full batch."""
    stats = _ladder_stats(mock_get_accelerator, rows=3, continuous_batch_size=5, max_new_tokens=2)
    assert stats["graph_capture_ladder"] == [1, 2, 4, 5]

    stats = _ladder_stats(mock_get_accelerator, rows=3, continuous_batch_size=4, max_new_tokens=2, configured=(3, ))
    assert stats["graph_capture_ladder"] == [3, 4]


def test_graph_capture_ladder_must_be_positive_and_fit_the_batch(graph_capture_accelerator):
    request = _make_request()
    for configured, message in (((0, ), "positive integers"), ((True, ), "positive integers"),
                                ((5, ), "cannot exceed continuous_batch_size")):
        rollout = HybridEngineRollout(
            _make_engine(),
            _make_tokenizer(),
            cfg=HybridEngineRolloutConfig(use_graph_capture=True, graph_capture_batch_sizes=configured),
        )
        with pytest.raises(ValueError, match=message):
            rollout.generate(request, SamplingConfig(max_new_tokens=2, temperature=0, continuous_batch_size=2))


@patch("deepspeed.runtime.rollout.hybrid_engine_rollout.get_accelerator")
def test_graph_capture_bucket_width_rounds_up_and_pads(mock_get_accelerator):
    """A decode step replays the smallest captured width that holds its rows; the rest is padding."""
    stats = _ladder_stats(mock_get_accelerator,
                          rows=3,
                          continuous_batch_size=8,
                          max_new_tokens=4,
                          configured=(1, 2, 4, 8))
    # The three-row wave rounds up to the width-4 bucket (one padded row), then the two
    # surviving rows fit the width-2 bucket exactly. That padding is ladder rounding rather
    # than a vacant slot inside the replay, so no hole rows are reported.
    assert stats["decode_bucket_widths"] == {4: 1, 2: 2}
    assert stats["decode_padded_rows"] == 1
    assert stats["decode_hole_rows"] == 0
    assert stats["graph_captures"] == 2


@patch("deepspeed.runtime.rollout.hybrid_engine_rollout.get_accelerator")
def test_graph_capture_dispatches_smaller_buckets_as_rows_retire(mock_get_accelerator):
    """Decode steps pick the smallest captured width that covers the highest occupied row."""
    stats = _ladder_stats(mock_get_accelerator, rows=3, continuous_batch_size=3, max_new_tokens=4)

    # Ladder is (1, 2, 3): the three row batch retires to two rows after its first decode, so
    # only that step runs on the three wide graph, both widths are captured lazily, and no
    # step replays a graph wider than its highest occupied row.
    assert stats["decode_bucket_widths"] == {3: 1, 2: 2}
    assert stats["decode_padded_rows"] == 0
    assert stats["graph_captures"] == 2


@patch("deepspeed.runtime.rollout.hybrid_engine_rollout.get_accelerator")
def test_graph_capture_keeps_the_wider_bucket_over_a_retired_middle_slot(mock_get_accelerator):
    """A vacant slot below the highest occupied row still rides the wider replay."""
    stats = _ladder_stats(mock_get_accelerator, rows=4, continuous_batch_size=4, max_new_tokens=4)

    # The third row retires after its first decode, leaving slots 0, 1 and 3 live. Bucket
    # views start at row 0, so the two remaining steps stay on the width-4 graph and count
    # the vacant slot as a hole alongside the ladder rounding.
    assert stats["decode_bucket_widths"] == {4: 3}
    assert stats["decode_padded_rows"] == 2
    assert stats["decode_hole_rows"] == 2
    assert stats["graph_captures"] == 1


@patch("deepspeed.runtime.rollout.hybrid_engine_rollout.get_accelerator")
@pytest.mark.parametrize("missing_graph", [False, True])
def test_graph_capture_failure_without_capture_groups_falls_back_to_eager(mock_get_accelerator, missing_graph):
    """Without a model-parallel group a failed capture runs that bucket eagerly, token for token."""
    accelerator = _mock_graph_accelerator(mock_get_accelerator)
    if missing_graph:
        accelerator.create_graph.return_value = None
    else:
        accelerator.capture_to_graph.side_effect = RuntimeError("simulated capture OOM")
    graph_rollout = HybridEngineRollout(SimpleNamespace(module=_RetiringModel()),
                                        SimpleNamespace(pad_token_id=0, eos_token_id=2),
                                        cfg=HybridEngineRolloutConfig(use_graph_capture=True))
    eager_rollout = HybridEngineRollout(SimpleNamespace(module=_RetiringModel()),
                                        SimpleNamespace(pad_token_id=0, eos_token_id=2),
                                        cfg=HybridEngineRolloutConfig(use_graph_capture=False))
    request = _retiring_request(rows=3)
    sampling = SamplingConfig(max_new_tokens=3, temperature=0, continuous_batch_size=3)

    output = graph_rollout.generate(request, sampling)

    assert accelerator.create_graph.called
    assert graph_rollout.get_last_continuous_stats()["graph_captures"] == 0
    assert torch.equal(output.input_ids, eager_rollout.generate(request, sampling).input_ids)


@patch("deepspeed.runtime.rollout.hybrid_engine_rollout.get_accelerator")
def test_graph_capture_time_is_reported_outside_decode_forwards(mock_get_accelerator):
    """The profile times captures separately from decode forwards and counts them."""
    _mock_graph_accelerator(mock_get_accelerator)
    rollout = HybridEngineRollout(SimpleNamespace(module=_RetiringModel()),
                                  SimpleNamespace(pad_token_id=0, eos_token_id=2),
                                  cfg=HybridEngineRolloutConfig(use_graph_capture=True, enable_profiling=True))

    rollout.generate(_retiring_request(rows=4), SamplingConfig(max_new_tokens=3,
                                                               temperature=0,
                                                               continuous_batch_size=4))

    profile = rollout.get_last_profile()
    assert profile["num_graph_captures"] == rollout.get_last_continuous_stats()["graph_captures"] == 1
    assert profile["graph_capture_ms"] > 0.0


@patch("deepspeed.runtime.rollout.hybrid_engine_rollout.get_accelerator")
def test_capture_agreement_is_taken_once_per_width(mock_get_accelerator, monkeypatch):
    """A retained state must not rendezvous on every replay: one agreement per width."""
    _mock_graph_accelerator(mock_get_accelerator)
    engine = MagicMock()
    engine.module = _RetiringModel()
    engine.autotp_size = lambda: 2
    engine.zero_optimization_partition_weights.return_value = False
    monkeypatch.setattr("deepspeed.utils.groups.get_tensor_model_parallel_group", lambda: object())
    # The capture agreement is under test; the per-call RNG broadcast needs a live group.
    monkeypatch.setattr(HybridEngineRollout, "_sync_rng_across_tp", lambda self: None)
    agreements = []
    monkeypatch.setattr(dist, "all_reduce", lambda flag, **kwargs: agreements.append(None))
    rollout = HybridEngineRollout(engine,
                                  SimpleNamespace(pad_token_id=0, eos_token_id=2),
                                  cfg=HybridEngineRolloutConfig(use_graph_capture=True))
    request = _retiring_request(rows=3)
    sampling = SamplingConfig(max_new_tokens=4, temperature=0, continuous_batch_size=3)

    rollout.generate(request, sampling)
    first_call = len(agreements)
    captures = rollout.get_last_continuous_stats()["graph_captures"]
    rollout.generate(request, sampling)

    # Each call agrees the state (1) and re-checks it after its single prefill wave (1). The
    # first call then agrees, for each width it uses (3, then 2), the per-width decision plus
    # the capture's own all-ranks failure check (2 x 2). The second call reuses both widths,
    # so it adds no per-width agreement; a per-replay agreement would be one per decode step
    # instead.
    assert first_call == 6
    assert captures == 2
    assert len(agreements) - first_call == 2
    assert rollout.get_last_continuous_stats()["graph_captures"] == 0


@patch("deepspeed.runtime.rollout.hybrid_engine_rollout.get_accelerator")
def test_profile_counts_only_successful_captures(mock_get_accelerator):
    """A capture that fell back to eager forwards is timed but not counted as a capture."""
    _mock_graph_accelerator(mock_get_accelerator)
    rollout = HybridEngineRollout(SimpleNamespace(module=_RetiringModel()),
                                  SimpleNamespace(pad_token_id=0, eos_token_id=2),
                                  cfg=HybridEngineRolloutConfig(use_graph_capture=True, enable_profiling=True))

    with patch.object(rollout, "_capture_continuous_graph", side_effect=RuntimeError("simulated capture OOM")):
        rollout.generate(_retiring_request(rows=3),
                         SamplingConfig(max_new_tokens=3, temperature=0, continuous_batch_size=3))

    assert rollout.get_last_continuous_stats()["graph_captures"] == 0
    assert rollout.get_last_profile()["num_graph_captures"] == 0


def test_group_needs_capture_reduces_over_the_autotp_group(monkeypatch):
    """A rank must capture when any peer of the tensor-parallel groups needs to."""
    autotp_group = object()
    reduced = []

    def all_reduce(flag, op=None, group=None):
        assert op is dist.ReduceOp.MAX
        reduced.append(group)
        flag.fill_(1)

    engine = MagicMock()
    engine.autotp_size = lambda: 2
    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr("deepspeed.utils.groups.get_tensor_model_parallel_group", lambda: autotp_group)
    rollout = HybridEngineRollout(engine, _make_tokenizer())

    # This rank's own state is current, but a peer's is not, so the capture runs here too.
    assert rollout._group_needs_capture(False, device=torch.device("cpu")) is True
    assert rollout._capture_groups() == [autotp_group]
    assert reduced == [autotp_group]


def test_group_needs_capture_covers_hybrid_engine_inference_group(monkeypatch):
    """inference_tp_size > 1 shards the decode forward over the hybrid engine's own mp_group."""
    engine = DeepSpeedHybridEngine.__new__(DeepSpeedHybridEngine)
    engine.mp_group = object()
    engine.autotp_size = lambda: 1
    rollout = HybridEngineRollout.__new__(HybridEngineRollout)
    rollout.engine = engine
    reduced = []

    def all_reduce(flag, op=None, group=None):
        reduced.append(group)
        flag.fill_(1)

    monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)

    assert rollout._group_needs_capture(False, device=torch.device("cpu")) is True
    assert reduced == [engine.mp_group]


def test_group_needs_capture_is_local_without_model_parallel_groups(monkeypatch):
    """A rollout with no capture group decides locally and issues no agreement collective."""
    rollout = HybridEngineRollout(SimpleNamespace(module=_RetiringModel()), _make_tokenizer())
    all_reduce = MagicMock()
    monkeypatch.setattr(dist, "all_reduce", all_reduce)

    assert rollout._group_needs_capture(True, device=torch.device("cpu")) is True
    assert rollout._group_needs_capture(False, device=torch.device("cpu")) is False
    all_reduce.assert_not_called()


@pytest.mark.parametrize("layer_types, sliding_window, expect_deepspeed_cache", [
    (None, None, True),
    (["full_attention", "full_attention"], None, True),
    (None, 4, False),
    (["full_attention", "sliding_attention"], 4, False),
    (["full_attention", "linear_attention"], None, False),
])
def test_prefill_cache_keeps_hf_static_cache_unless_full_attention_only(layer_types, sliding_window,
                                                                        expect_deepspeed_cache):
    # DeepSpeedStaticCache models every layer as full attention. Prefilling a sliding-window model into it
    # would silently attend outside the window, and hybrid models bind their GDN slots to the HF cache.
    from transformers import LlamaConfig, StaticCache

    config = LlamaConfig(hidden_size=8, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1)
    config.layer_types = layer_types
    config.sliding_window = sliding_window
    cache = HybridEngineRollout._create_prefill_cache(StaticCache, config, 1, 4, torch.device("cpu"), torch.float32)

    assert isinstance(cache, DeepSpeedStaticCache) == expect_deepspeed_cache


def test_static_cache_constructor_supports_max_batch_keyword():

    class MaxBatchStaticCache:

        def __init__(self, config, max_batch_size, max_cache_len, device, dtype):
            self.config = config
            self.max_batch_size = max_batch_size

    config = SimpleNamespace(num_attention_heads=4)
    cache = HybridEngineRollout._create_static_cache(MaxBatchStaticCache, config, 2, 8, "cpu", torch.float32)

    assert cache.max_batch_size == 2
    assert cache.config.num_key_value_heads == 4


def test_continuous_cache_span_does_not_sum_independent_requests():
    cache_len = HybridEngineRollout._estimate_continuous_cache_len(64, [64] * 100, 100)

    assert cache_len == 128
    assert cache_len < 64 + 64 * 100


@pytest.mark.parametrize("adaptive_prefill", [False, True])
@pytest.mark.parametrize("length,max_positions", [(3, 4), (65536, 32768)])
def test_continuous_generation_validates_each_request_length(adaptive_prefill, length, max_positions):

    class LimitedModel(torch.nn.Module):

        _supports_cache_class = False

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(max_position_embeddings=max_positions)

    model = LimitedModel()
    rollout = HybridEngineRollout(SimpleNamespace(module=model), SimpleNamespace(eos_token_id=None),
                                  HybridEngineRolloutConfig(adaptive_prefill=adaptive_prefill))
    prompt = torch.ones((1, length), dtype=torch.long)
    request = RolloutRequest(prompt, torch.ones_like(prompt))

    with pytest.raises(ValueError, match="request exceeds"):
        rollout.generate(request, SamplingConfig(max_new_tokens=2, temperature=0, continuous_batch_size=1))


def test_continuous_generation_reports_cache_capacity_remedies():

    class CacheConfig(SimpleNamespace):

        def get_text_config(self, **_kwargs):
            return self

        @property
        def per_layer_config(self):
            # StaticCache on current Transformers main reads this before choosing layer types.
            return [self]

    class CacheClassModel(torch.nn.Module):
        _supports_cache_class = True

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = CacheConfig(
                max_position_embeddings=32,
                num_hidden_layers=1,
                num_attention_heads=1,
                num_key_value_heads=1,
                hidden_size=1,
                head_dim=1,
            )

        def forward(self, input_ids, attention_mask, past_key_values=None, use_cache=True, **kwargs):
            states = input_ids[:, None, :, None].to(dtype=torch.float32)
            kwargs.pop("cache_position", None)
            kwargs.pop("position_ids", None)
            past_key_values.update(states, states, layer_idx=0, **kwargs)
            logits = torch.zeros((input_ids.shape[0], input_ids.shape[1], 4))
            logits[:, :, 1] = 1
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    rollout = HybridEngineRollout(
        SimpleNamespace(module=CacheClassModel()),
        SimpleNamespace(pad_token_id=0, eos_token_id=2),
        cfg=HybridEngineRolloutConfig(align_decode_fronts=True, continuous_cache_capacity=2),
    )
    request = RolloutRequest(torch.tensor([[1], [3]]), torch.ones((2, 1), dtype=torch.long))

    with pytest.raises(ValueError, match=r"capacity \(2\).*continuous_cache_capacity.*enable_cache_trimming"):
        rollout.generate(request, SamplingConfig(max_new_tokens=3, temperature=0, continuous_batch_size=1))


def test_continuous_generation_rejects_legacy_cache_model():

    class LegacyModel(torch.nn.Module):
        _supports_cache_class = False

        _supports_cache_class = False

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(max_position_embeddings=32)

    model = LegacyModel()
    rollout = HybridEngineRollout(SimpleNamespace(module=model),
                                  SimpleNamespace(eos_token_id=None),
                                  cfg=HybridEngineRolloutConfig())
    request = RolloutRequest(torch.tensor([[1, 2, 3]]), torch.ones((1, 3), dtype=torch.long))

    with pytest.raises(ValueError, match="cache-class support"):
        rollout.generate(request, SamplingConfig(max_new_tokens=2, temperature=0, continuous_batch_size=1))


def test_continuous_graph_generation_rejects_legacy_cache_model():

    class LegacyModel(torch.nn.Module):
        _supports_cache_class = False

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(max_position_embeddings=32)

    model = LegacyModel()
    rollout = HybridEngineRollout(
        SimpleNamespace(module=model),
        SimpleNamespace(eos_token_id=None),
        cfg=HybridEngineRolloutConfig(use_graph_capture=True),
    )
    request = RolloutRequest(torch.tensor([[1, 2, 3]]), torch.ones((1, 3), dtype=torch.long))

    with pytest.raises(ValueError, match="cache-class support"):
        rollout.generate(request, SamplingConfig(max_new_tokens=2, temperature=0, continuous_batch_size=1))


def test_continuous_generation_covers_modern_static_cache_path():

    class CacheClassModel(torch.nn.Module):
        _supports_cache_class = True

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.calls = []

            self.config = PretrainedConfig(
                max_position_embeddings=32,
                num_hidden_layers=1,
                num_attention_heads=1,
                num_key_value_heads=1,
                hidden_size=1,
                head_dim=1,
            )

        def forward(self, input_ids, attention_mask, past_key_values=None, use_cache=True, **kwargs):
            key_states = input_ids[:, None, :, None].to(dtype=torch.float32)
            _, cache_values = past_key_values.update(key_states, key_states, layer_idx=0, cache_kwargs=kwargs)
            cache_sums = cache_values[:, 0].sum(dim=(1, 2))
            next_tokens = torch.where(cache_sums == 6, 2, 7).long()
            self.calls.append((input_ids.shape[0], input_ids.shape[1]))
            logits = torch.zeros((input_ids.shape[0], input_ids.shape[1], 16))
            logits.scatter_(2, next_tokens[:, None, None].expand(-1, input_ids.shape[1], 1), 1)
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    model = CacheClassModel()
    rollout = HybridEngineRollout(SimpleNamespace(module=model),
                                  SimpleNamespace(pad_token_id=0, eos_token_id=2),
                                  cfg=HybridEngineRolloutConfig())
    request = RolloutRequest(
        torch.tensor([[1, 2, 3], [1, 2, 4], [1, 2, 5]]),
        torch.ones((3, 3), dtype=torch.long),
    )
    output = rollout.generate(request, SamplingConfig(max_new_tokens=3, temperature=0, continuous_batch_size=2))

    assert output.input_ids.shape == (3, 6)
    assert output.input_ids[:, :3].tolist() == request.prompt_ids.tolist()
    assert output.input_ids[:, 3:].tolist() == [[2, 0, 0], [7, 7, 7], [7, 7, 7]]
    assert output.attention_mask[:, 3:].tolist() == [[1, 0, 0], [1, 1, 1], [1, 1, 1]]
    assert output.response_start_idx.tolist() == [3, 3, 3]
    assert model.calls[0] == (2, 3)
    assert (1, 3) in model.calls


def test_continuous_prefill_requests_last_logits_only():

    class LastLogitsModel(torch.nn.Module):
        _supports_cache_class = True

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.prefill_logits_to_keep = []

            self.config = PretrainedConfig(
                max_position_embeddings=32,
                num_hidden_layers=1,
                num_attention_heads=1,
                num_key_value_heads=1,
                hidden_size=1,
                head_dim=1,
            )

        # Mirrors the Transformers contract: 0 returns logits for every position, k for the last k.
        def forward(self,
                    input_ids,
                    attention_mask,
                    past_key_values=None,
                    use_cache=True,
                    cache_position=None,
                    position_ids=None,
                    logits_to_keep=0):
            key_states = input_ids[:, None, :, None].to(dtype=torch.float32)
            past_key_values.update(key_states,
                                   key_states,
                                   layer_idx=0,
                                   cache_kwargs={"cache_position": cache_position})
            if input_ids.shape[1] > 1:
                self.prefill_logits_to_keep.append(logits_to_keep)
            # Each position predicts its own token + 5, so reading any position but the last changes the output.
            logits = torch.nn.functional.one_hot((input_ids + 5) % 16, num_classes=16).to(torch.float32)
            if logits_to_keep:
                logits = logits[:, -logits_to_keep:]
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    model = LastLogitsModel()
    rollout = HybridEngineRollout(SimpleNamespace(module=model),
                                  SimpleNamespace(pad_token_id=0, eos_token_id=2),
                                  cfg=HybridEngineRolloutConfig())
    request = RolloutRequest(torch.tensor([[1, 2, 3], [1, 2, 4]]), torch.ones((2, 3), dtype=torch.long))
    output = rollout.generate(request, SamplingConfig(max_new_tokens=2, temperature=0, continuous_batch_size=2))

    assert output.input_ids[:, 3:].tolist() == [[8, 13], [9, 14]]
    assert model.prefill_logits_to_keep == [1]


def _forward_with_logits_to_keep(input_ids, logits_to_keep=0):
    pass


def _forward_with_num_logits_to_keep(input_ids, num_logits_to_keep=0):
    pass


def _forward_without_logits_to_keep(input_ids):
    pass


@pytest.mark.parametrize("forward, argument", [
    (_forward_with_logits_to_keep, "logits_to_keep"),
    (_forward_with_num_logits_to_keep, "num_logits_to_keep"),
    (_forward_without_logits_to_keep, None),
])
def test_last_logits_kwargs_follow_the_transformers_argument_name(forward, argument):
    # Transformers 4.45-4.48 call the argument num_logits_to_keep.
    expected = {} if argument is None else {argument: 1}
    assert HybridEngineRollout._last_logits_kwargs(SimpleNamespace(forward=forward)) == expected


def test_aligned_continuous_generation_supports_mixed_effective_prompt_lengths():

    class CacheConfig(SimpleNamespace):

        def get_text_config(self, **_kwargs):
            return self

        @property
        def per_layer_config(self):
            # StaticCache on current Transformers main reads this before choosing layer types.
            return [self]

    class CacheClassModel(torch.nn.Module):
        _supports_cache_class = True

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.prefill_lengths = []
            self.decode_positions = []
            self.config = CacheConfig(
                max_position_embeddings=32,
                num_hidden_layers=1,
                num_attention_heads=1,
                num_key_value_heads=1,
                hidden_size=1,
                head_dim=1,
            )

        def forward(self, input_ids, attention_mask, past_key_values=None, use_cache=True, **kwargs):
            if input_ids.shape[1] > 1:
                self.prefill_lengths.append(input_ids.shape[1])
            else:
                write_position = getattr(past_key_values, "_write_position", None)
                if write_position is not None:
                    self.decode_positions.append(int(write_position[0].item()))
            states = input_ids[:, None, :, None].to(dtype=torch.float32)
            kwargs.pop("cache_position", None)
            kwargs.pop("position_ids", None)
            _, values = past_key_values.update(states, states, layer_idx=0, **kwargs)
            cache_sums = values[:, 0].sum(dim=(1, 2))
            next_tokens = torch.where(cache_sums == 6, 2, 7).long()
            logits = torch.zeros((input_ids.shape[0], input_ids.shape[1], 16))
            logits.scatter_(2, next_tokens[:, None, None].expand(-1, input_ids.shape[1], 1), 1)
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    model = CacheClassModel()
    rollout = HybridEngineRollout(
        SimpleNamespace(module=model),
        SimpleNamespace(pad_token_id=0, eos_token_id=2),
        cfg=HybridEngineRolloutConfig(align_decode_fronts=True, enable_cache_trimming=True),
    )
    request = RolloutRequest(
        torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4], [0, 0, 1, 2]]),
        torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1], [0, 0, 1, 1]]),
    )

    output = rollout.generate(request, SamplingConfig(max_new_tokens=2, temperature=0, continuous_batch_size=2))

    assert output.input_ids.tolist() == [
        [0, 1, 2, 3, 2, 0],
        [1, 2, 3, 4, 7, 7],
        [0, 0, 1, 2, 7, 7],
    ]
    assert output.attention_mask.tolist() == [
        [0, 1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1, 1],
        [0, 0, 1, 1, 1, 1],
    ]
    assert model.prefill_lengths == [4, 3, 2]
    assert model.decode_positions == [4, 3]
    stats = rollout.get_last_continuous_stats()
    assert stats["cache_capacity"] == 6
    assert stats["peak_cache_length"] == 5
    assert stats["trim_count"] == 1
    assert stats["trimmed_columns"] == 2
    assert stats["trim_frequency"] == pytest.approx(0.5)
    assert stats["trim_bytes_moved"] > 0
    assert stats["end_to_end_ms"] is None


def test_aligned_continuous_generation_reclaims_dead_prefix_when_cache_would_exhaust():

    class CacheConfig(SimpleNamespace):

        def get_text_config(self, **_kwargs):
            return self

        @property
        def per_layer_config(self):
            # StaticCache on current Transformers main reads this before choosing layer types.
            return [self]

    class CacheClassModel(torch.nn.Module):
        _supports_cache_class = True

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = CacheConfig(
                max_position_embeddings=32,
                num_hidden_layers=1,
                num_attention_heads=1,
                num_key_value_heads=1,
                hidden_size=1,
                head_dim=1,
            )

        def forward(self, input_ids, attention_mask, past_key_values=None, use_cache=True, **kwargs):
            states = input_ids[:, None, :, None].to(dtype=torch.float32)
            kwargs.pop("cache_position", None)
            kwargs.pop("position_ids", None)
            _, values = past_key_values.update(states, states, layer_idx=0, **kwargs)
            cache_sums = values[:, 0].sum(dim=(1, 2))
            next_tokens = torch.where(cache_sums == 20, 2, 7).long()
            logits = torch.zeros((input_ids.shape[0], input_ids.shape[1], 16))
            logits.scatter_(2, next_tokens[:, None, None].expand(-1, input_ids.shape[1], 1), 1)
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    rollout = HybridEngineRollout(
        SimpleNamespace(module=CacheClassModel()),
        SimpleNamespace(pad_token_id=0, eos_token_id=2),
        cfg=HybridEngineRolloutConfig(align_decode_fronts=True),
    )
    request = RolloutRequest(
        torch.tensor([[1, 2, 3], [1, 2, 4], [1, 2, 5]]),
        torch.ones((3, 3), dtype=torch.long),
    )

    output = rollout.generate(request, SamplingConfig(max_new_tokens=4, temperature=0, continuous_batch_size=2))

    assert output.input_ids[:, 3:].tolist() == [[7, 7, 2, 0], [7, 7, 7, 7], [7, 7, 7, 7]]
    assert output.attention_mask[:, 3:].tolist() == [[1, 1, 1, 0], [1, 1, 1, 1], [1, 1, 1, 1]]
    assert rollout.get_last_continuous_stats()["trim_count"] == 1


@pytest.mark.parametrize("adaptive_prefill", [False, True])
def test_continuous_generation_trims_cache_after_staggered_eos(adaptive_prefill):

    class CacheClassModel(torch.nn.Module):
        _supports_cache_class = True

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = PretrainedConfig(
                max_position_embeddings=32,
                num_hidden_layers=1,
                num_attention_heads=1,
                num_key_value_heads=1,
                hidden_size=1,
                head_dim=1,
            )

        def forward(self, input_ids, attention_mask, past_key_values=None, use_cache=True, **kwargs):
            states = input_ids[:, None, :, None].to(dtype=torch.float32)
            _, values = past_key_values.update(states, states, layer_idx=0, cache_kwargs=kwargs)
            cache_sums = values[:, 0].sum(dim=(1, 2))
            eos_rows = (cache_sums == 6) | (cache_sums == 8) | (cache_sums == 10)
            next_tokens = torch.where(eos_rows, 2, 7).long()
            logits = torch.zeros((input_ids.shape[0], input_ids.shape[1], 16))
            logits.scatter_(2, next_tokens[:, None, None].expand(-1, input_ids.shape[1], 1), 1)
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    model = CacheClassModel()
    rollout = HybridEngineRollout(
        SimpleNamespace(module=model),
        SimpleNamespace(pad_token_id=0, eos_token_id=2),
        cfg=HybridEngineRolloutConfig(enable_cache_trimming=True, adaptive_prefill=adaptive_prefill),
    )
    request = RolloutRequest(
        torch.tensor([[1, 2, 3], [1, 2, 4], [1, 2, 5], [1, 2, 6], [1, 2, 7], [1, 2, 8]]),
        torch.ones((6, 3), dtype=torch.long),
    )

    output = rollout.generate(request, SamplingConfig(max_new_tokens=4, temperature=0, continuous_batch_size=2))

    assert output.input_ids.shape == (6, 7)
    assert output.input_ids[:, 3:].tolist() == [
        [2, 0, 0, 0],
        [7, 7, 7, 7],
        [2, 0, 0, 0],
        [7, 7, 7, 7],
        [2, 0, 0, 0],
        [7, 7, 7, 7],
    ]
    assert output.attention_mask[:, 3:].tolist() == [
        [1, 0, 0, 0],
        [1, 1, 1, 1],
        [1, 0, 0, 0],
        [1, 1, 1, 1],
        [1, 0, 0, 0],
        [1, 1, 1, 1],
    ]


def test_continuous_generation_refills_padded_prompts_after_trim():

    class CacheConfig(SimpleNamespace):

        def get_text_config(self, **_kwargs):
            return self

        @property
        def per_layer_config(self):
            # StaticCache on current Transformers main reads this before choosing layer types.
            return [self]

    class CacheClassModel(torch.nn.Module):
        _supports_cache_class = True

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = CacheConfig(
                max_position_embeddings=32,
                num_hidden_layers=1,
                num_attention_heads=1,
                num_key_value_heads=1,
                hidden_size=1,
                head_dim=1,
            )

        def forward(self, input_ids, attention_mask, past_key_values=None, use_cache=True, **kwargs):
            states = input_ids[:, None, :, None].to(dtype=torch.float32)
            kwargs.pop("cache_position", None)
            kwargs.pop("position_ids", None)
            _, values = past_key_values.update(states, states, layer_idx=0, **kwargs)
            cache_sums = values[:, 0].sum(dim=(1, 2))
            next_tokens = torch.where(cache_sums == 6, 2, 7).long()
            logits = torch.zeros((input_ids.shape[0], input_ids.shape[1], 16))
            logits.scatter_(2, next_tokens[:, None, None].expand(-1, input_ids.shape[1], 1), 1)
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    model = CacheClassModel()
    rollout = HybridEngineRollout(
        SimpleNamespace(module=model),
        SimpleNamespace(pad_token_id=0, eos_token_id=2),
        cfg=HybridEngineRolloutConfig(enable_cache_trimming=True),
    )
    prompts = torch.tensor([[0, 1, 2, 3], [0, 0, 1, 2]] * 16)
    attention_mask = torch.tensor([[0, 1, 1, 1], [0, 0, 1, 1]] * 16)
    request = RolloutRequest(prompts, attention_mask)

    output = rollout.generate(request, SamplingConfig(max_new_tokens=3, temperature=0, continuous_batch_size=8))

    assert output.input_ids.shape == (32, 7)
    assert output.attention_mask[:, 4:].any(dim=1).all()
    assert rollout.get_last_continuous_stats()["trim_count"] > 0


_GREEDY = SamplingConfig(max_new_tokens=1, temperature=0)


def test_token_selector_applies_repetition_penalty():
    # Pin the real-model regression: a bare argmax would select the repeated
    # token 0, while Transformers' repetition processor must select token 1.
    tokens, _ = _TokenSelector(_GREEDY, repetition_penalty=1.5).first(torch.tensor([[6.0, 5.0]]), torch.tensor([[0]]))

    assert tokens.tolist() == [[1]]


def test_repetition_penalty_treats_none_as_one():
    module = SimpleNamespace(generation_config=SimpleNamespace(repetition_penalty=None))

    assert HybridEngineRollout._repetition_penalty(module) == 1.0


def test_token_selector_applies_repetition_penalty_before_warpers():
    selector = _TokenSelector(SamplingConfig(max_new_tokens=1, temperature=1.0, top_k=1), repetition_penalty=1.5)

    # generate() penalizes first: token 0 drops from 6 to 4, so top-k 1 keeps only token 1. Warping first would
    # keep only token 0.
    tokens, _ = selector.first(torch.tensor([[6.0, 5.0]]), torch.tensor([[0]]))

    assert tokens.tolist() == [[1]]


def test_token_selector_applies_repetition_penalty_in_float32():
    logits = torch.tensor([[6.03125, 4.03125]], dtype=torch.bfloat16)

    # generate() penalizes in float32: token 0 drops to 4.0208, below token 1. In bf16 it would round up to 4.03125,
    # tying with token 1, and argmax would keep token 0.
    tokens, _ = _TokenSelector(_GREEDY, repetition_penalty=1.5).first(logits, torch.tensor([[0]]))

    assert tokens.tolist() == [[1]]
    assert logits.tolist() == [[6.03125, 4.03125]]


def test_token_selector_keeps_each_rows_history():
    # Two cache rows of four; row 2's prompt holds token 0 and row 3's holds token 2.
    selector = _TokenSelector(_GREEDY, repetition_penalty=1.5, num_rows=4)
    logits = torch.tensor([[6.0, 5.0, 0.0], [6.0, 5.0, 0.0]])
    rows = torch.tensor([2, 3])

    tokens, _ = selector.first(logits, torch.tensor([[0], [2]]), rows=rows)
    assert tokens.tolist() == [[1], [0]]
    # Each pick joins its row's history: row 2 now penalizes 0 and 1 (4.0 beats 3.3), row 3 penalizes 0 (5.0 wins).
    tokens, _ = selector(logits, rows)
    assert tokens.tolist() == [[0], [1]]

    # A compaction moves rows 2 and 3 to the front, histories included: the old row 2 has not seen token 2 and
    # picks it (3.0 beats 2.7), the old row 3 has seen every token and keeps token 0 (2.7 beats 2.0).
    selector.keep(rows)
    tokens, _ = selector(torch.tensor([[4.0, 0.0, 3.0], [4.0, 0.0, 3.0]]))
    assert tokens.tolist() == [[2], [0]]


def test_continuous_prefill_applies_repetition_penalty():

    class Model(torch.nn.Module):
        _supports_cache_class = True
        config = PretrainedConfig(num_hidden_layers=1, num_attention_heads=1, hidden_size=1, head_dim=1)
        generation_config = SimpleNamespace(repetition_penalty=1.5)

        def forward(self, input_ids, **kwargs):
            # Token 0 is in the prompt and wins before the penalty; token 1 is not in the prompt.
            logits = torch.tensor([6.0, 5.0]).expand(input_ids.shape[0], 1, 2)
            return SimpleNamespace(logits=logits)

    rollout = HybridEngineRollout(SimpleNamespace(module=Model()),
                                  SimpleNamespace(pad_token_id=0, eos_token_id=-1),
                                  cfg=HybridEngineRolloutConfig())
    prompt_ids = torch.tensor([[0, 0]])

    sampling = SamplingConfig(max_new_tokens=1, temperature=0)
    selector = _TokenSelector(sampling, rollout._repetition_penalty(rollout.engine.module))
    tokens, _, _ = rollout._continuous_prefill_cache(rollout.engine.module, lambda *args, **kwargs: None, prompt_ids,
                                                     torch.ones_like(prompt_ids), torch.float32, torch.device("cpu"),
                                                     sampling, selector, None)

    assert tokens.tolist() == [[1]]


@pytest.mark.parametrize("supports_cache_class", [True, None])
def test_continuous_prefill_log_prob_is_penalized_once(supports_cache_class):

    class Model(torch.nn.Module):
        _supports_cache_class = supports_cache_class
        config = PretrainedConfig(num_hidden_layers=1, num_attention_heads=1, hidden_size=1, head_dim=1)
        generation_config = SimpleNamespace(repetition_penalty=1.5)

        def forward(self, input_ids, **kwargs):
            # Token 0 is in the prompt and wins before the penalty; token 1 is not in the prompt.
            return SimpleNamespace(logits=torch.tensor([[[6.0, 5.0]]]).repeat(input_ids.shape[0], 1, 1))

        def generate(self, input_ids, **kwargs):
            # As in Transformers 4.38 and 4.39, the penalty changes the logits it is given, which are also the ones
            # output_logits returns.
            logits = self(input_ids).logits[:, -1, :]
            logits[:, 0] /= 1.5
            tokens = logits.argmax(dim=-1, keepdim=True)
            return SimpleNamespace(sequences=torch.cat([input_ids, tokens], dim=1),
                                   past_key_values=None,
                                   logits=(logits, ) if kwargs.get("output_logits") else None)

    rollout = HybridEngineRollout(SimpleNamespace(module=Model()),
                                  SimpleNamespace(pad_token_id=0, eos_token_id=-1),
                                  cfg=HybridEngineRolloutConfig(return_log_probs=True))
    prompt_ids = torch.tensor([[0, 0]])

    sampling = SamplingConfig(max_new_tokens=1, temperature=0)
    selector = _TokenSelector(sampling, rollout._repetition_penalty(rollout.engine.module), return_log_probs=True)
    tokens, log_probs, _ = rollout._continuous_prefill_cache(rollout.engine.module, lambda *args, **kwargs: None,
                                                             prompt_ids, torch.ones_like(prompt_ids), torch.float32,
                                                             torch.device("cpu"), sampling, selector, None)

    assert tokens.tolist() == [[1]]
    expected = torch.log_softmax(torch.tensor([6.0 / 1.5, 5.0]), dim=-1)[1]
    assert torch.allclose(log_probs, expected.view(1, 1))


def _reference_probs(logits, temperature, top_k, top_p):
    """The distribution ``SamplingConfig`` describes, derived from ``logits`` independently of the rollout."""
    scores = logits / temperature
    if top_k > 0:
        kth_score = scores.topk(top_k).values[-1]
        scores = scores.masked_fill(scores < kth_score, float("-inf"))
    probs = scores.softmax(dim=-1)
    if top_p < 1.0:
        sorted_probs, order = probs.sort(descending=True)
        # A token is kept while the more likely tokens hold less than top_p of the mass.
        keep_sorted = (sorted_probs.cumsum(dim=-1) - sorted_probs) < top_p
        keep = torch.zeros_like(keep_sorted).scatter(0, order, keep_sorted)
        probs = torch.where(keep, probs, torch.zeros_like(probs))
        probs = probs / probs.sum()
    return probs


@pytest.mark.parametrize("temperature, top_k, top_p", [(1.0, -1, 1.0), (0.5, -1, 1.0), (1.0, 3, 1.0), (1.0, -1, 0.7),
                                                       (0.7, 4, 0.9)])
def test_token_selector_samples_the_configured_distribution(temperature, top_k, top_p):
    logits = torch.tensor([2.0, 1.5, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0])
    expected = _reference_probs(logits, temperature, top_k, top_p)
    select = _TokenSelector(SamplingConfig(max_new_tokens=1, temperature=temperature, top_k=top_k, top_p=top_p))
    draws = 20000

    torch.manual_seed(0)
    tokens = select(logits.expand(draws, -1))[0].squeeze(1)

    observed = torch.bincount(tokens, minlength=logits.numel()).float() / draws
    assert (observed[expected == 0] == 0).all(), "sampled a token outside the top-k / top-p support"
    tolerance = 4 * (expected * (1 - expected) / draws).sqrt() + 1e-6
    assert ((observed - expected).abs() <= tolerance).all(), f"observed {observed}, expected {expected}"


def test_token_selector_is_argmax_without_temperature():
    logits = torch.tensor([[0.1, 3.0, 2.0], [5.0, -1.0, 4.9]])
    select = _TokenSelector(SamplingConfig(max_new_tokens=1, temperature=0))

    assert select(logits)[0].tolist() == [[1], [0]]


@pytest.mark.parametrize("temperature", [0.0, 0.5])
def test_token_selector_returns_log_probs_after_temperature(temperature):
    logits = torch.tensor([[0.1, 3.0, 2.0], [5.0, -1.0, 4.9]])
    select = _TokenSelector(SamplingConfig(max_new_tokens=1, temperature=temperature), return_log_probs=True)

    torch.manual_seed(0)
    tokens, log_probs = select(logits)

    # Greedy decoding reads the log-probs at temperature 1, as generate() scores it.
    scale = temperature if temperature > 0 else 1.0
    assert torch.allclose(log_probs, torch.log_softmax(logits / scale, dim=-1).gather(1, tokens))
    assert _TokenSelector(SamplingConfig(max_new_tokens=1, temperature=temperature))(logits)[1] is None


@pytest.mark.parametrize("top_k, top_p", [(4, 1.0), (-1, 0.9)])
def test_log_probs_reject_truncated_sampling(top_k, top_p):
    rollout = HybridEngineRollout(_make_engine(), _make_tokenizer(), HybridEngineRolloutConfig(return_log_probs=True))
    request = RolloutRequest(torch.tensor([[1, 2]]), torch.ones((1, 2), dtype=torch.long))

    with pytest.raises(ValueError, match="return_log_probs requires top_p=1 and top_k<=0"):
        rollout.generate(request, SamplingConfig(max_new_tokens=2, temperature=1.0, top_k=top_k, top_p=top_p))


@pytest.mark.parametrize("temperature", [0.0, 0.7])
@pytest.mark.parametrize("continuous_batch_size, adaptive_prefill", [(None, False), (1, False), (2, True)])
def test_log_probs_match_a_forward_pass(continuous_batch_size, adaptive_prefill, temperature):
    if adaptive_prefill and temperature > 0:
        pytest.skip("adaptive prefill supports greedy decoding only")
    model = _make_small_qwen()
    device = next(model.parameters()).device
    pad = 31
    prompt = torch.tensor([[1, 4, 5, 6], [pad, pad, 4, 5]], device=device)
    mask = prompt.ne(pad).long()
    rollout = HybridEngineRollout(SimpleNamespace(module=model), SimpleNamespace(pad_token_id=pad, eos_token_id=None),
                                  HybridEngineRolloutConfig(return_log_probs=True, adaptive_prefill=adaptive_prefill))

    torch.manual_seed(0)
    result = rollout.generate(
        RolloutRequest(prompt, mask),
        SamplingConfig(max_new_tokens=4, temperature=temperature, continuous_batch_size=continuous_batch_size))

    prompt_len = prompt.shape[1]
    response = result.input_ids[:, prompt_len:]
    assert result.rollout_log_probs.shape == response.shape
    # Score every generated token in the context it was sampled in.
    attention_mask = torch.cat((mask, torch.ones_like(response)), dim=1)
    with torch.no_grad():
        position_ids = (attention_mask.cumsum(dim=1) - 1).clamp(min=0)
        logits = model(result.input_ids, attention_mask=attention_mask, position_ids=position_ids).logits
    scale = temperature if temperature > 0 else 1.0
    log_probs = torch.log_softmax(logits[:, prompt_len - 1:-1].float() / scale, dim=-1)
    expected = log_probs.gather(2, response.unsqueeze(-1)).squeeze(-1)
    generated = result.attention_mask[:, prompt_len:].bool()
    assert generated.any()
    assert torch.allclose(result.rollout_log_probs[generated], expected[generated], atol=1e-4)
    assert (result.rollout_log_probs[~generated] == 0).all()


def test_log_probs_are_zero_after_eos():
    engine = _make_engine()
    rollout = HybridEngineRollout(engine, _make_tokenizer(), HybridEngineRolloutConfig(return_log_probs=True))
    vocab = 16

    def generate(prompt_ids, logits_processor, **kwargs):
        # Emit tokens 5, EOS (2), 7 and run the recorder over uniform scores, as generate() would.
        tokens = torch.tensor([[5, 2, 7]])
        sequence = prompt_ids
        for step in range(tokens.shape[1]):
            logits_processor[0](sequence, torch.zeros((1, vocab)))
            sequence = torch.cat((sequence, tokens[:, step:step + 1]), dim=1)
        return sequence

    engine.module.generate.side_effect = generate
    result = rollout.generate(RolloutRequest(torch.tensor([[10, 11]]), torch.ones((1, 2), dtype=torch.long)),
                              SamplingConfig(max_new_tokens=3, temperature=0))

    uniform = -math.log(vocab)
    assert result.rollout_log_probs[0].tolist() == pytest.approx([uniform, uniform, 0.0])


def test_continuous_generation_samples_when_temperature_is_set():

    class TiedLogitsModel(torch.nn.Module):
        """Tokens 7 and 8 share the top logit at every position, so greedy decoding always picks 7."""
        _supports_cache_class = True

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = PretrainedConfig(
                max_position_embeddings=32,
                num_hidden_layers=1,
                num_attention_heads=1,
                num_key_value_heads=1,
                hidden_size=1,
                head_dim=1,
            )

        def forward(self, input_ids, attention_mask, past_key_values=None, use_cache=True, **kwargs):
            states = input_ids[:, None, :, None].to(dtype=torch.float32)
            past_key_values.update(states, states, layer_idx=0, cache_kwargs=kwargs)
            logits = torch.zeros((input_ids.shape[0], input_ids.shape[1], 16))
            logits[..., 7] = 5.0
            logits[..., 8] = 5.0
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    rollout = HybridEngineRollout(SimpleNamespace(module=TiedLogitsModel()),
                                  SimpleNamespace(pad_token_id=0, eos_token_id=2),
                                  cfg=HybridEngineRolloutConfig())
    request = RolloutRequest(torch.tensor([[1, 2, 3]] * 8), torch.ones((8, 3), dtype=torch.long))
    sampling = SamplingConfig(max_new_tokens=4, temperature=1.0, top_k=2, continuous_batch_size=2)

    torch.manual_seed(0)
    output = rollout.generate(request, sampling)

    generated = output.input_ids[:, 3:]
    # Top-k 2 keeps only tokens 7 and 8, each with probability 1/2.
    assert set(generated.flatten().tolist()) == {7, 8}


def test_global_work_remaining_uses_requested_group(monkeypatch):
    process_group = object()
    all_reduce = MagicMock(side_effect=lambda flag, **kwargs: flag.fill_(1))
    monkeypatch.setattr("deepspeed.runtime.rollout.hybrid_engine_rollout.dist.is_initialized", lambda: True)
    monkeypatch.setattr("deepspeed.runtime.rollout.hybrid_engine_rollout.dist.get_world_size", lambda group: 2)
    monkeypatch.setattr("deepspeed.runtime.rollout.hybrid_engine_rollout.dist.all_reduce", all_reduce)

    assert GlobalWorkRemaining(process_group)(torch.tensor(0)) is True
    assert all_reduce.call_args.kwargs["group"] is process_group


def test_global_eos_stops_only_when_no_global_work_remains():
    rendezvous = MagicMock(side_effect=[True, False])
    criterion = _GlobalEosStoppingCriteria(response_start=2, eos_token_id=2, work_remaining=rendezvous)

    keep_going = criterion(torch.tensor([[10, 11, 2], [10, 11, 5]]), scores=None)
    stop = criterion(torch.tensor([[10, 11, 2], [10, 11, 2]]), scores=None)

    assert keep_going is False
    assert stop is True
    # Transformers 4.32 applies Python any() to criterion results.
    assert any([keep_going]) is False
    assert any([stop]) is True
    assert [call.args[0].item() for call in rendezvous.call_args_list] == [1, 0]


def test_zero3_rendezvous_uses_optimizer_dp_group(monkeypatch):
    engine = _make_engine()
    process_group = object()
    engine.zero_optimization_partition_weights.return_value = True
    engine.optimizer.dp_process_group = process_group
    monkeypatch.setattr("deepspeed.runtime.rollout.hybrid_engine_rollout.dist.is_initialized", lambda: True)

    rendezvous = HybridEngineRollout(engine, _make_tokenizer())._zero3_work_remaining()

    assert rendezvous.process_group is process_group


def test_full_vocabulary_logits_gathers_only_vocabulary_parallel_heads_and_restores_them():
    head = torch.nn.Linear(2, 2)
    head.is_vocab_parallel_lm_head = True
    head.gather_output = False
    column_parallel = torch.nn.Linear(2, 2)
    column_parallel.gather_output = False
    module = torch.nn.Sequential(column_parallel, head)

    with _full_vocabulary_logits(module):
        assert head.gather_output is True
        assert column_parallel.gather_output is False
    assert head.gather_output is False

    with pytest.raises(RuntimeError):
        with _full_vocabulary_logits(module):
            raise RuntimeError("generation failed")
    # Training must get rank-local logits back even when generation fails.
    assert head.gather_output is False


def test_generate_decodes_with_full_vocabulary_logits():
    engine = _make_engine()
    engine.zero_optimization_partition_weights.return_value = False
    head = SimpleNamespace(is_vocab_parallel_lm_head=True, gather_output=False)
    engine.module.modules.return_value = [head]
    gathered = []

    def generate(*args, **kwargs):
        gathered.append(head.gather_output)
        return torch.tensor([[0, 1, 2, 5, 6], [0, 3, 4, 7, 8]])

    engine.module.generate.side_effect = generate
    HybridEngineRollout(engine, _make_tokenizer()).generate(_make_request(), _make_sampling())

    assert gathered == [True]
    assert head.gather_output is False


def test_full_vocabulary_logits_accepts_a_head_without_gather_output():
    from deepspeed.runtime.rollout.hybrid_engine_rollout import _full_vocabulary_logits

    head = SimpleNamespace(is_vocab_parallel_lm_head=True)
    with _full_vocabulary_logits(SimpleNamespace(modules=lambda: [head])):
        assert head.gather_output is True
    assert head.gather_output is False


def _patch_random_state_sync(monkeypatch, events, src_rank=3):
    """Have the broadcast copy a source-rank state into the tensor, and record the state the rank then sets."""
    group = object()
    source_state = torch.arange(8, dtype=torch.uint8)
    accelerator = get_accelerator()

    def broadcast(tensor, src, group=None):
        events.append(("broadcast", src, group))
        tensor.copy_(source_state.to(tensor.device))

    def set_rng_state(state, *args, **kwargs):
        events.append(("set_rng_state", state.clone()))

    monkeypatch.setattr("deepspeed.runtime.rollout.hybrid_engine_rollout.dist.broadcast", broadcast)
    monkeypatch.setattr(accelerator, "get_rng_state", lambda *args, **kwargs: torch.zeros(8, dtype=torch.uint8))
    monkeypatch.setattr(accelerator, "set_rng_state", set_rng_state)
    monkeypatch.setattr("deepspeed.utils.groups.get_tensor_model_parallel_src_rank", lambda: src_rank)
    monkeypatch.setattr("deepspeed.utils.groups.get_tensor_model_parallel_group", lambda: group)
    return group, source_state


@pytest.mark.parametrize("autotp_size", [2, 1])
def test_generate_shares_the_random_state_across_the_autotp_group(autotp_size, monkeypatch):
    engine = _make_engine()
    engine.zero_optimization_partition_weights.return_value = False
    engine.autotp_size.return_value = autotp_size
    events = []

    def generate(*args, **kwargs):
        events.append(("generate", ))
        return torch.tensor([[0, 1, 2, 5, 6], [0, 3, 4, 7, 8]])

    engine.module.generate.side_effect = generate
    group, source_state = _patch_random_state_sync(monkeypatch, events)

    HybridEngineRollout(engine, _make_tokenizer()).generate(_make_request(), _make_sampling())

    if autotp_size == 1:
        assert events == [("generate", )]
        return
    # The rank adopts the source rank's state before it samples anything.
    assert [event[0] for event in events] == ["broadcast", "set_rng_state", "generate"]
    assert events[0][1:] == (3, group)
    assert torch.equal(events[1][1].cpu(), source_state)


def test_generate_shares_the_random_state_when_the_engine_is_wrapped(monkeypatch):
    engine = _make_engine()
    engine.zero_optimization_partition_weights.return_value = False
    engine.module.generate.return_value = torch.tensor([[0, 1, 2, 5, 6], [0, 3, 4, 7, 8]])
    # A wrapper that exposes the module but not autotp_size(), as tests/integration/zero3_arena_e2e.py does.
    wrapper = SimpleNamespace(module=engine.module)
    events = []
    _patch_random_state_sync(monkeypatch, events)
    monkeypatch.setattr("deepspeed.runtime.rollout.hybrid_engine_rollout.dist.is_initialized", lambda: True)
    monkeypatch.setattr("deepspeed.utils.groups.get_tensor_model_parallel_world_size", lambda: 2)

    HybridEngineRollout(wrapper, _make_tokenizer()).generate(_make_request(), _make_sampling())

    assert [event[0] for event in events] == ["broadcast", "set_rng_state"]


def test_tp_input_check_treats_deepspeed_static_cache_as_a_cache():
    from deepspeed.runtime.utils import compare_tensors_in_structures

    # Each rank builds its own cache, so the check must not compare the objects themselves.
    first, second = (DeepSpeedStaticCache(_cache_config(), max_cache_len=4) for _ in range(2))

    assert compare_tensors_in_structures([torch.ones(2), first], [torch.ones(2), second])
    assert compare_tensors_in_structures({"past_key_values": first}, {"past_key_values": second})


def test_tp_input_check_payload_carries_no_device_tensors():
    from torch.utils._pytree import tree_flatten
    from deepspeed.runtime.utils import _to_check_payload
    from deepspeed.accelerator import get_accelerator

    device = torch.device(get_accelerator().device_name()) if get_accelerator().is_available() else torch.device("cpu")
    cache = DeepSpeedStaticCache(_cache_config(), max_cache_len=4)
    payload = {
        "input_ids": torch.ones(2, 4, dtype=torch.long, device=device),
        "attention_mask": torch.ones(2, 4, dtype=torch.long, device=device),
        "past_key_values": cache,
        "num_beams": 3,
    }

    checked = _to_check_payload(payload)

    # Nothing that would be pickled with a device index may survive: tensors are CPU copies and
    # caches (whose contents the check never compares) collapse to their type.
    for leaf in tree_flatten(checked)[0]:
        assert not torch.is_tensor(leaf) or leaf.device.type == "cpu"
    assert checked["past_key_values"] is type(cache)
    assert checked["num_beams"] == 3
    # The original payload the model runs on is untouched.
    assert payload["input_ids"].device.type == device.type
    assert payload["past_key_values"] is cache


@pytest.mark.parametrize("tokenizer_eos, config_eos, expected", [
    (2, None, [2]),
    (2, 7, [2, 7]),
    (2, [7, 2, 9], [2, 7, 9]),
    (None, [7, 9], [7, 9]),
    (None, None, []),
    (-1, [7], [7]),
])
def test_eos_token_ids_merge_tokenizer_and_generation_config(tokenizer_eos, config_eos, expected):
    module = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=config_eos))
    rollout = HybridEngineRollout(SimpleNamespace(module=module),
                                  SimpleNamespace(pad_token_id=0, eos_token_id=tokenizer_eos))

    assert rollout._eos_token_ids() == expected


def test_continuous_rows_end_on_a_generation_config_eos_id():
    module = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[2, 7]))
    rollout = HybridEngineRollout(SimpleNamespace(module=module), SimpleNamespace(pad_token_id=0, eos_token_id=2))

    assert rollout._is_eos(torch.tensor([[7]]))
    assert not rollout._is_eos(torch.tensor([[5]]))


def test_non_zero3_generation_stops_on_every_eos_id():
    engine = _make_engine()
    engine.zero_optimization_partition_weights.return_value = False
    engine.module.generation_config = SimpleNamespace(eos_token_id=[2, 7])
    engine.module.generate.return_value = torch.tensor([[0, 1, 2, 7, 6], [0, 3, 4, 5, 8]])
    rollout = HybridEngineRollout(engine, _make_tokenizer())

    output = rollout.generate(_make_request(), _make_sampling())

    # generate() takes the list in place of generation_config.eos_token_id, so the tokenizer's id alone would drop 7.
    assert engine.module.generate.call_args.kwargs["eos_token_id"] == [2, 7]
    # A row ends at its first id of either kind, and everything after it is padding.
    assert output.attention_mask[:, 3:].tolist() == [[1, 0], [1, 1]]
    assert engine.module.generate.call_args.kwargs["stopping_criteria"] is None
    # Non-ZeRO-3 generation must keep the Transformers default.
    assert engine.module.generate.call_args.kwargs["synced_gpus"] is None


def test_zero3_generation_disables_native_synced_gpus(monkeypatch):
    engine = _make_engine()
    engine.zero_optimization_partition_weights.return_value = True
    engine.optimizer.dp_process_group = object()
    engine.module.generate.return_value = torch.tensor([[0, 1, 2, 5, 6], [0, 3, 4, 7, 8]])
    monkeypatch.setattr("deepspeed.runtime.rollout.hybrid_engine_rollout.dist.is_initialized", lambda: True)
    monkeypatch.setattr("deepspeed.runtime.rollout.hybrid_engine_rollout.dist.get_world_size", lambda group: 1)

    HybridEngineRollout(engine, _make_tokenizer()).generate(_make_request(), _make_sampling())

    kwargs = engine.module.generate.call_args.kwargs
    # Transformers would otherwise derive synced_gpus from the default world
    # size and issue an ungrouped world all-reduce inside the decode loop.
    assert kwargs["synced_gpus"] is False
    assert kwargs["eos_token_id"] is None
    assert kwargs["stopping_criteria"] is not None


class TestGlobalWorkRemainingSubgroups(DistributedTest):
    world_size = 4
    backend = "gloo"
    requires_cuda_env = False
    init_distributed = False

    def test(self):
        # This is a CPU/Gloo topology test. Avoid binding the Gloo default
        # group to the host's visible accelerator when running on a GPU node.
        with patch("deepspeed.comm.torch.get_accelerator") as mock_accelerator:
            mock_accelerator.return_value.device_name.return_value = "cpu"
            deepspeed.init_distributed(dist_backend="gloo")
        first_group = dist.new_group(ranks=[0, 1])
        second_group = dist.new_group(ranks=[2, 3])
        rank = dist.get_rank()
        process_group = first_group if rank < 2 else second_group

        # Only rank 0 has local work. Its DP sibling must continue, while the
        # independent DP subgroup must be able to stop.
        local_work_remaining = torch.tensor(rank == 0, dtype=torch.int32)
        global_work_remaining = GlobalWorkRemaining(process_group)(local_work_remaining)

        assert global_work_remaining is (rank < 2)


class TestZero3SubgroupGeneration(DistributedTest):
    """ZeRO-3 rollout inside one data-parallel subgroup must not touch WORLD.

    When Transformers can observe ZeRO-3 it derives ``synced_gpus`` from the
    default world size, and the decode loop then issues an ungrouped world
    all-reduce. A subgroup that enters rollout while the remaining WORLD ranks
    stay out would block forever on that collective. Here ranks 0-1 generate
    inside one subgroup and ranks 2-3 never enter rollout at all.
    """
    world_size = 4
    backend = "gloo"
    requires_cuda_env = False
    init_distributed = False

    def test(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from transformers.integrations.deepspeed import HfDeepSpeedConfig, is_deepspeed_zero3_enabled

        # This is a CPU/Gloo topology test. Avoid binding the Gloo default
        # group to the host's visible accelerator when running on a GPU node.
        with patch("deepspeed.comm.torch.get_accelerator") as mock_accelerator:
            mock_accelerator.return_value.device_name.return_value = "cpu"
            deepspeed.init_distributed(dist_backend="gloo")
        first_group = dist.new_group(ranks=[0, 1])
        dist.new_group(ranks=[2, 3])
        rank = dist.get_rank()
        dist.barrier()

        # Make ZeRO-3 visible to Transformers so the native default for
        # synced_gpus would be True. Keep the config alive for the process.
        deepspeed_config = HfDeepSpeedConfig({"zero_optimization": {"stage": 3}})
        assert is_deepspeed_zero3_enabled()

        if rank >= 2:
            # Non-participating WORLD ranks must not be required by rollout.
            del deepspeed_config
            return

        model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=32,
                max_position_embeddings=16,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=4,
                bos_token_id=1,
                eos_token_id=2,
                pad_token_id=0,
            ))
        engine = SimpleNamespace(
            module=model,
            zero_optimization_partition_weights=lambda: True,
            optimizer=SimpleNamespace(dp_process_group=first_group),
        )
        rollout = HybridEngineRollout(engine, SimpleNamespace(pad_token_id=0, eos_token_id=2))
        request = RolloutRequest(
            prompt_ids=torch.tensor([[5, 6]]),
            prompt_attention_mask=torch.ones(1, 2, dtype=torch.long),
        )

        result = rollout.generate(request, SamplingConfig(max_new_tokens=3, temperature=0))

        assert result.input_ids.shape == (1, 5)
        assert result.attention_mask.shape == (1, 5)
        assert result.input_ids[0, :2].tolist() == [5, 6]
        del deepspeed_config


class TestZero3SynchronizedEarlyStop(DistributedTest):
    world_size = 2

    def test(self):
        """Different local EOS steps stop at the latest EOS, not max length."""
        from transformers import Qwen2Config, Qwen2ForCausalLM

        rank = dist.get_rank()
        device = torch.device(get_accelerator().current_device_name())
        model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=32,
                max_position_embeddings=16,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=4,
                bos_token_id=1,
                eos_token_id=2,
                pad_token_id=0,
            ))
        ds_config = {
            "train_micro_batch_size_per_gpu": 1,
            "optimizer": {
                "type": "AdamW",
                "params": {
                    "lr": 1e-5,
                    "torch_adam": True
                },
            },
            "zero_optimization": {
                "stage": 3
            },
            "hybrid_engine": {
                "enabled": True,
                "inference_tp_size": 1,
                "pin_parameters": True,
            },
        }
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=ds_config)
        engine.eval()

        target_eos_step = 2 if rank == 0 else 5
        forward_count = 0
        original_forward = engine.module.forward

        def scripted_forward(_module, *args, **kwargs):
            nonlocal forward_count
            output = original_forward(*args, **kwargs)
            forward_count += 1
            scripted_token = 2 if forward_count >= target_eos_step else 3
            logits = torch.full_like(output.logits, torch.finfo(output.logits.dtype).min)
            logits[:, -1, scripted_token] = 0
            output.logits = logits
            return output

        engine.module.forward = MethodType(scripted_forward, engine.module)
        tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=2)
        rollout = HybridEngineRollout(engine, tokenizer)
        request = RolloutRequest(
            prompt_ids=torch.tensor([[5, 6]], device=device),
            prompt_attention_mask=torch.ones(1, 2, dtype=torch.long, device=device),
        )
        result = rollout.generate(request, SamplingConfig(max_new_tokens=8, temperature=0))

        counts = [torch.zeros(1, dtype=torch.int32, device=device) for _ in range(2)]
        dist.all_gather(counts, torch.tensor([forward_count], dtype=torch.int32, device=device))
        assert [count.item() for count in counts] == [5, 5]
        assert int(result.attention_mask[:, 2:].sum()) == target_eos_step
        assert result.input_ids[0, 1 + target_eos_step].item() == 2


class TestZero3SynchronizedRowBudgets(DistributedTest):
    world_size = 2

    def test(self):
        """A rank with a smaller limit, given as a list or an int, decodes as far as its peer and keeps its own."""
        from transformers import Qwen2Config, Qwen2ForCausalLM

        rank = dist.get_rank()
        device = torch.device(get_accelerator().current_device_name())
        model = Qwen2ForCausalLM(
            Qwen2Config(vocab_size=32,
                        max_position_embeddings=16,
                        hidden_size=32,
                        intermediate_size=64,
                        num_hidden_layers=2,
                        num_attention_heads=4,
                        num_key_value_heads=4,
                        bos_token_id=1,
                        eos_token_id=2,
                        pad_token_id=0))
        ds_config = {
            "train_micro_batch_size_per_gpu": 1,
            "optimizer": {
                "type": "AdamW",
                "params": {
                    "lr": 1e-5,
                    "torch_adam": True
                }
            },
            "zero_optimization": {
                "stage": 3
            },
            "hybrid_engine": {
                "enabled": True,
                "inference_tp_size": 1,
                "pin_parameters": True
            },
        }
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=ds_config)
        engine.eval()
        forward_count = 0
        original_forward = engine.module.forward

        def scripted_forward(_module, *args, **kwargs):
            # Never EOS, so only the limits end the rows.
            nonlocal forward_count
            output = original_forward(*args, **kwargs)
            forward_count += 1
            logits = torch.full_like(output.logits, torch.finfo(output.logits.dtype).min)
            logits[:, -1, 3] = 0
            output.logits = logits
            return output

        engine.module.forward = MethodType(scripted_forward, engine.module)
        rollout = HybridEngineRollout(engine, SimpleNamespace(pad_token_id=0, eos_token_id=2))
        request = RolloutRequest(prompt_ids=torch.tensor([[5, 6]], device=device),
                                 prompt_attention_mask=torch.ones(1, 2, dtype=torch.long, device=device))
        limit = [3] if rank == 0 else 6
        result = rollout.generate(request, SamplingConfig(max_new_tokens=limit, temperature=0))

        counts = [torch.zeros(1, dtype=torch.int32, device=device) for _ in range(2)]
        dist.all_gather(counts, torch.tensor([forward_count], dtype=torch.int32, device=device))
        assert [count.item() for count in counts] == [6, 6]
        assert result.response_lengths.tolist() == [3 if rank == 0 else 6]
        assert result.finish_reasons.tolist() == [FinishState.TRUNCATED]


def _init_gloo_topology(ranks):
    """Initialize a CPU/Gloo topology and return the requested subgroup.

    This is a topology test, so the device lookup that would bind Gloo to a visible
    accelerator is patched exactly as in the other rollout topology tests.
    """
    with patch("deepspeed.comm.torch.get_accelerator") as mock_accelerator:
        mock_accelerator.return_value.device_name.return_value = "cpu"
        deepspeed.init_distributed(dist_backend="gloo")
    return dist.new_group(ranks=ranks)


def _hybrid_tp_engine(model, mp_group):
    """An engine whose decode forward is sharded over a two-rank inference TP group."""
    engine = DeepSpeedHybridEngine.__new__(DeepSpeedHybridEngine)
    # nn.Module.__setattr__ needs an initialized module; rollout only reads these.
    object.__setattr__(engine, "module", model)
    object.__setattr__(engine, "mp_group", mp_group)
    object.__setattr__(engine, "autotp_size", lambda: 1)
    object.__setattr__(engine, "zero_optimization_partition_weights", lambda: False)
    return engine


class TestContinuousGraphCaptureAgreement(DistributedTest):
    """Capture must take the same path on every rank of the model-parallel group.

    A capture runs a fixed count of forwards that hold the group's collectives, so a rank
    that captured or fell back alone would leave later collectives unpaired and hang it.
    """
    world_size = 2
    backend = "gloo"
    requires_cuda_env = False
    init_distributed = False

    def test(self):
        group = _init_gloo_topology([0, 1])
        rank = dist.get_rank()
        with patch("deepspeed.runtime.rollout.hybrid_engine_rollout.get_accelerator") as mock_accelerator:
            _mock_graph_accelerator(mock_accelerator)
            rollout = HybridEngineRollout(_hybrid_tp_engine(_RetiringModel(), group),
                                          SimpleNamespace(pad_token_id=0, eos_token_id=2),
                                          cfg=HybridEngineRolloutConfig(use_graph_capture=True))
            request = _retiring_request(rows=2)
            sampling = SamplingConfig(max_new_tokens=2, temperature=0, continuous_batch_size=2)
            first = rollout.generate(request, sampling)
            assert rollout.get_last_continuous_stats()["graph_captures"] == 1
            rollout.generate(request, sampling)
            assert rollout.get_last_continuous_stats()["graph_captures"] == 0

            # A rank-local signature change (state dropped on this rank only) must not let
            # that rank capture alone: the group agrees, so every rank rebuilds its state
            # and re-captures the width the loop needs. Gathering the counts fails on every
            # rank when the decisions diverge, so the test cannot pass by rank majority.
            if rank == 1:
                rollout._continuous_graph_state = None
            output = rollout.generate(request, sampling)
            captures = [torch.zeros(1, dtype=torch.int32) for _ in range(2)]
            dist.all_gather(captures,
                            torch.tensor([rollout.get_last_continuous_stats()["graph_captures"]], dtype=torch.int32))

        assert [capture.item() for capture in captures] == [1, 1]
        assert torch.equal(output.input_ids, first.input_ids)


class TestContinuousGraphCaptureFailure(DistributedTest):
    """A capture failure in a model-parallel group must fail the rollout, not fall back here.

    The failed rank has already run some of the capture's collective forwards, so running
    the step eagerly would leave the group's collectives to pair across ranks.
    """
    world_size = 2
    backend = "gloo"
    requires_cuda_env = False
    init_distributed = False

    def test(self):
        group = _init_gloo_topology([0, 1])
        with patch("deepspeed.runtime.rollout.hybrid_engine_rollout.get_accelerator") as mock_accelerator:
            _mock_graph_accelerator(mock_accelerator)
            rollout = HybridEngineRollout(_hybrid_tp_engine(_RetiringModel(), group),
                                          SimpleNamespace(pad_token_id=0, eos_token_id=2),
                                          cfg=HybridEngineRolloutConfig(use_graph_capture=True))
            with patch.object(rollout, "_capture_continuous_graph", side_effect=RuntimeError("simulated capture OOM")):
                with pytest.raises(RuntimeError, match="tensor-parallel group"):
                    rollout.generate(_retiring_request(rows=2),
                                     SamplingConfig(max_new_tokens=2, temperature=0, continuous_batch_size=2))


class TestContinuousGraphCaptureAgreementDevice(DistributedTest):
    """Capture agreement on real accelerator devices, sharded over an AutoTP tensor-parallel group.

    The Gloo tests above pin the decision logic; here two ranks capture and replay real
    device graphs whose forwards hold the TP group's collectives, so a rank that captured
    or fell back on its own would hang on unpaired collectives instead of merely
    diverging. The model keeps its native HuggingFace forwards (the rollout drives its
    own static KV cache), so AutoTP shards the layers rather than the hybrid engine's
    inference containers, whose own KV store the continuous path does not use. ZeRO
    stays at stage 0 because partitioned-parameter fetches wait on a side stream, which
    stream capture does not allow.
    """
    world_size = 2

    def test(self):
        accelerator = get_accelerator()
        if accelerator.create_graph() is None:
            # Without capture the continuous path falls back to eager batching, which has no
            # graph stats to assert on; the CPU multi-rank job otherwise runs this test.
            pytest.skip("requires graph capture")

        from transformers import LlamaConfig, LlamaForCausalLM

        rank = dist.get_rank()
        device = torch.device(accelerator.current_device_name())
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=32,
                max_position_embeddings=32,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=4,
                eos_token_id=None,
                tie_word_embeddings=False,
            ))
        ds_config = {
            "train_micro_batch_size_per_gpu": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-6,
                    "torch_adam": True
                },
            },
            "tensor_parallel": {
                "autotp_size": 2,
                "vocab_parallel_lm_head": True,
            },
            "zero_optimization": {
                "stage": 0
            },
        }
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=ds_config)
        rollout = HybridEngineRollout(engine,
                                      SimpleNamespace(pad_token_id=0, eos_token_id=None),
                                      cfg=HybridEngineRolloutConfig(use_graph_capture=True, enable_profiling=True))
        request = RolloutRequest(
            prompt_ids=torch.tensor([[5, 6], [7, 8]], device=device),
            prompt_attention_mask=torch.ones(2, 2, dtype=torch.long, device=device),
        )
        sampling = SamplingConfig(max_new_tokens=4, temperature=0, continuous_batch_size=2)

        def gather(value):
            values = [torch.zeros(1, dtype=torch.int32, device=device) for _ in range(2)]
            dist.all_gather(values, torch.tensor([value], dtype=torch.int32, device=device))
            return [tensor.item() for tensor in values]

        # The weights are random, so an EOS id could end either row early and change the decode
        # width. Without one, both rows decode to the end at one width: the first rollout
        # captures exactly once, and the capture's warmup and record forwards keep both ranks'
        # collective counts in step.
        first = rollout.generate(request, sampling)
        assert gather(rollout.get_last_continuous_stats()["graph_captures"]) == [1, 1]

        # A rank-local state drop must not let that rank re-capture alone: without the
        # agreement its peer would replay its kept graph while this rank ran the capture's
        # extra forwards, leaving the group's collectives unpaired. Every rank rebuilds
        # instead, and the replayed tokens stay identical to the agreed first pass.
        if rank == 1:
            rollout._continuous_graph_state = None
        second = rollout.generate(request, sampling)
        assert gather(rollout.get_last_continuous_stats()["graph_captures"]) == [1, 1]
        assert gather(rollout.get_last_profile()["num_graph_captures"]) == [1, 1]
        assert torch.equal(second.input_ids, first.input_ids)

        # A capture failure inside the TP group must fail the rollout on every rank instead
        # of falling back eagerly here. The patch is deterministic on both ranks, so both
        # raise locally at the same point and no collective is left unpaired.
        rollout._continuous_graph_state = None
        with patch.object(rollout, "_capture_continuous_graph", side_effect=RuntimeError("simulated capture OOM")):
            with pytest.raises(RuntimeError, match="tensor-parallel group"):
                rollout.generate(request, sampling)


def test_continuous_repetition_penalty_matches_hf_in_bfloat16():
    from transformers import RepetitionPenaltyLogitsProcessor

    logits = torch.tensor([[1.0, 0.333984375]], dtype=torch.bfloat16)
    prompt = torch.tensor([[0]])
    expected = RepetitionPenaltyLogitsProcessor(3.0)(prompt, logits.float()).argmax(dim=-1, keepdim=True)
    # Pin the BF16 rounding bug: dividing in BF16 ties the scores and incorrectly selects token 0.
    actual, _ = _TokenSelector(SamplingConfig(max_new_tokens=1, temperature=0),
                               repetition_penalty=3.0).first(logits, prompt)
    assert expected.tolist() == [[1]]
    assert torch.equal(actual, expected)


@patch("deepspeed.runtime.rollout.hybrid_engine_rollout.time.perf_counter")
@patch("deepspeed.runtime.rollout.hybrid_engine_rollout.get_accelerator")
def test_generate_records_profile_when_enabled(mock_get_accelerator, mock_perf_counter):
    engine = _make_engine()
    tok = _make_tokenizer()
    cfg = HybridEngineRolloutConfig(enable_profiling=True)
    rollout = HybridEngineRollout(engine, tok, cfg=cfg)
    rollout.engine.module.generate.return_value = torch.tensor([
        [0, 1, 2, 5, 6],
        [0, 1, 2, 7, 8],
        [0, 3, 4, 9, 10],
        [0, 3, 4, 11, 12],
    ])
    mock_perf_counter.side_effect = [1.0, 1.001, 1.011, 1.013]

    output = rollout.generate(_make_request(), _make_sampling(n_samples_per_prompt=2))

    profile = rollout.get_last_profile()
    assert profile["prompt_expansion_ms"] == pytest.approx(1.0)
    assert profile["generation_ms"] == pytest.approx(10.0)
    assert profile["prefill_forward_ms"] is None
    assert profile["decode_forward_ms"] is None
    assert profile["generation_overhead_ms"] == pytest.approx(10.0)
    assert profile["num_decode_forwards"] == 0
    assert profile["post_processing_ms"] == pytest.approx(2.0)
    assert profile["total_ms"] == pytest.approx(13.0)
    assert profile["num_generated_tokens"] == 8
    assert profile["tokens_per_second"] == pytest.approx(8 / 0.013)
    assert profile["batch_size"] == 2
    assert profile["num_samples_per_prompt"] == 2
    assert profile["prompt_length"] == 3
    assert profile["response_length"] == 2
    expected_prompt_masks = [[0, 1, 1], [0, 1, 1], [0, 1, 1], [0, 1, 1]]
    assert output.attention_mask[:, :3].tolist() == expected_prompt_masks
    assert mock_get_accelerator.return_value.synchronize.call_count == 4


@patch("deepspeed.runtime.rollout.hybrid_engine_rollout.get_accelerator")
def test_generate_does_not_profile_when_disabled(mock_get_accelerator):
    engine = _make_engine()
    rollout = HybridEngineRollout(engine, _make_tokenizer())
    engine.module.generate.return_value = torch.tensor([[0, 1, 2, 5, 6], [0, 3, 4, 7, 8]])

    rollout.generate(_make_request(), _make_sampling())

    assert rollout.get_last_profile() is None
    mock_get_accelerator.assert_not_called()


def test_profiling_does_not_change_rollout_output():
    generated = torch.tensor([[0, 1, 2, 5, 6], [0, 3, 4, 7, 8]])
    engine_without_profiling = _make_engine()
    engine_without_profiling.module.generate.return_value = generated
    rollout_without_profiling = HybridEngineRollout(engine_without_profiling, _make_tokenizer())
    engine_with_profiling = _make_engine()
    engine_with_profiling.module.generate.return_value = generated
    rollout_with_profiling = HybridEngineRollout(
        engine_with_profiling,
        _make_tokenizer(),
        cfg=HybridEngineRolloutConfig(enable_profiling=True),
    )

    output_without_profiling = rollout_without_profiling.generate(_make_request(), _make_sampling())
    with patch("deepspeed.runtime.rollout.hybrid_engine_rollout.get_accelerator"):
        output_with_profiling = rollout_with_profiling.generate(_make_request(), _make_sampling())

    assert torch.equal(output_with_profiling.input_ids, output_without_profiling.input_ids)
    assert torch.equal(output_with_profiling.attention_mask, output_without_profiling.attention_mask)
    assert torch.equal(output_with_profiling.response_start_idx, output_without_profiling.response_start_idx)


def test_generate_preserves_zero_pad_token_id():
    engine = _make_engine()
    # Row 0 ends on EOS (2) and is padded after it; row 1 generates the pad id 0 as a real token.
    engine.module.generate.return_value = torch.tensor([[0, 1, 2, 2, 9], [0, 3, 4, 0, 5]])
    rollout = HybridEngineRollout(engine, _make_tokenizer())

    output = rollout.generate(_make_request(), _make_sampling())

    assert output.input_ids[:, 3:].tolist() == [[2, 0], [0, 5]]
    assert output.attention_mask[:, 3:].tolist() == [[1, 0], [1, 1]]


def test_native_repeat_kv_cache_fp16_reverse_copy():
    """Exercise the native reverse copy with multiple source cache rows."""
    if not torch.cuda.is_available():  #ignore-cuda
        pytest.skip("CUDA is required for the native inference kernel")

    from deepspeed.ops.op_builder import InferenceBuilder

    builder = InferenceBuilder()
    try:
        is_compatible = builder.is_compatible()
    except Exception as exc:
        pytest.skip(f"Unable to inspect native transformer inference compatibility: {exc}")
    if not is_compatible:
        pytest.skip("The native transformer inference extension is not compatible")
    try:
        inference_op = builder.load()
    except Exception as exc:
        pytest.skip(f"Unable to load the native transformer inference extension: {exc}")

    repeat_kv_cache = getattr(inference_op, "repeat_kv_cache_fp16", None)
    if repeat_kv_cache is None:
        pytest.skip("The native transformer inference extension lacks repeat_kv_cache_fp16")

    device = torch.device("cuda")
    source_batch_size = 2
    repeats = 2
    target_batch_size = source_batch_size * repeats
    prompt_length = 2
    hidden_dim = 8  # The FP16 transform kernel processes eight values per thread.
    num_heads = 1

    inference_op.allocate_workspace_fp16(
        hidden_dim,
        num_heads,
        prompt_length,
        target_batch_size,
        1,
        1,
        False,
        0,
        4,
        1,
    )
    try:
        query_key_value = torch.zeros((source_batch_size, prompt_length, hidden_dim * 3),
                                      dtype=torch.float16,
                                      device=device)
        query_key_value = query_key_value.view(source_batch_size, prompt_length, 3, num_heads, hidden_dim)
        query_key_value[0, :, 1, :, :] = 1
        query_key_value[0, :, 2, :, :] = 10
        query_key_value[1, :, 1, :, :] = 3
        query_key_value[1, :, 2, :, :] = 30
        query_key_value = query_key_value.reshape(source_batch_size, prompt_length, hidden_dim * 3)

        empty_mask = torch.empty(1, dtype=torch.float16, device=device)
        inference_op.softmax_context_fp16(
            query_key_value,
            empty_mask,
            0,
            False,
            False,
            num_heads,
            0,
            1.0,
            False,
            False,
            1,
            True,
            0,
            1,
            empty_mask,
            1.0,
            True,
            None,
            None,
        )
        torch.cuda.synchronize()  #ignore-cuda

        repeated_cache = repeat_kv_cache(source_batch_size, repeats)
        torch.cuda.synchronize()  #ignore-cuda

        assert len(repeated_cache) == 2
        expected_key = torch.empty((target_batch_size, 1, prompt_length, hidden_dim),
                                   dtype=torch.float16,
                                   device=device)
        expected_key[:source_batch_size] = 1
        expected_key[source_batch_size:] = 3
        expected_value = expected_key * 10
        assert torch.equal(repeated_cache[0], expected_key)
        assert torch.equal(repeated_cache[1], expected_value)
    finally:
        inference_op.release_workspace()


def test_shared_prefill_hooks_reduce_prompt_and_expand_output():

    class PromptModule(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.forward_batch_sizes = []

        def forward(self, input_ids, attention_mask=None):
            self.forward_batch_sizes.append(input_ids.shape[0])
            values = input_ids[:, None, :, None].float()
            return SimpleNamespace(logits=input_ids[:, :, None].float(), past_key_values=((values, values), ))

    engine = _make_engine()
    engine.repeat_shared_prefill_cache.return_value = ((torch.zeros(4, 1, 2, 1), torch.zeros(4, 1, 2, 1)), )
    module = PromptModule()
    rollout = HybridEngineRollout(engine, _make_tokenizer())
    handles = rollout._register_shared_prefill_hooks(module, batch_size=2, repeats=2)
    prompt_ids = torch.tensor([[1, 2], [1, 2], [3, 4], [3, 4]])

    output = module(input_ids=prompt_ids, attention_mask=torch.ones_like(prompt_ids))
    decode_output = module(input_ids=torch.ones(4, 1, dtype=torch.long))
    for handle in handles:
        handle.remove()

    assert module.forward_batch_sizes == [2, 4]
    assert output.logits.shape[0] == 4
    assert output.past_key_values[0][0].shape[0] == 4
    assert decode_output.logits.shape[0] == 4
    engine.repeat_shared_prefill_cache.assert_called_once_with(2, 2)


def test_generate_uses_shared_prefill_for_multiple_samples():

    class GenerateModule(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.forward_batch_sizes = []

        def forward(self, input_ids, attention_mask=None):
            self.forward_batch_sizes.append(input_ids.shape[0])
            values = input_ids[:, None, :, None].float()
            return SimpleNamespace(logits=input_ids[:, :, None].float(), past_key_values=((values, values), ))

        def generate(self, input_ids, attention_mask=None, max_new_tokens=1, **_kwargs):
            self(input_ids=input_ids, attention_mask=attention_mask)
            response = torch.ones(input_ids.shape[0], max_new_tokens, dtype=input_ids.dtype)
            return torch.cat((input_ids, response), dim=1)

    engine = _make_engine()
    engine.module = GenerateModule()
    config = HybridEngineRolloutConfig(use_shared_prefill=True)
    rollout = HybridEngineRollout(engine, _make_tokenizer(), config)

    output = rollout.generate(_make_request(), _make_sampling(n_samples_per_prompt=2))

    assert engine.module.forward_batch_sizes == [2]
    assert output.input_ids[:, 3:].shape == (4, 2)
    engine.prepare_shared_prefill.assert_called_once_with(2, 2, 3)
    engine.repeat_shared_prefill_cache.assert_called_once_with(2, 2)


def test_shared_prefill_rejects_graph_capture():
    engine = _make_engine()
    config = HybridEngineRolloutConfig(use_graph_capture=True, use_shared_prefill=True)
    rollout = HybridEngineRollout(engine, _make_tokenizer(), config)

    with pytest.raises(RuntimeError, match="does not support graph capture"):
        rollout.generate(_make_request(), _make_sampling(n_samples_per_prompt=2))


def test_shared_prefill_fallback_repeats_prompt_cache():
    key_cache = torch.zeros(4, 1, 3, 1)
    value_cache = torch.zeros_like(key_cache)
    key_cache[:2, :, :2, :] = torch.tensor([[[[1.0], [2.0]]], [[[3.0], [4.0]]]])
    value_cache[:2, :, :2, :] = key_cache[:2, :, :2, :] + 10
    workspace = WorkspaceOp.__new__(WorkspaceOp)
    workspace.inference_context = SimpleNamespace(
        kv_cache_size=key_cache.shape,
        kv_cache=[(key_cache, value_cache)],
        current_tokens=lambda: 3,
    )

    repeated_cache = workspace.repeat_kv_cache_fallback(source_batch_size=2, repeats=2)

    expected_key = torch.tensor([1.0, 1.0, 3.0, 3.0])
    assert torch.equal(key_cache[:, 0, 0, 0], expected_key)
    assert torch.equal(value_cache[:, 0, 0, 0], expected_key + 10)
    assert repeated_cache[0].shape == (4, 1, 2, 1)
    assert repeated_cache[1].shape == (4, 1, 2, 1)


def test_engine_pairs_shared_prefill_cache_tensors():
    key_cache = torch.zeros(4, 1, 2, 1)
    value_cache = torch.ones_like(key_cache)
    workspace = MagicMock()
    workspace.repeat_kv_cache.return_value = [key_cache, value_cache]
    engine = SimpleNamespace(_shared_prefill_workspace=workspace)

    repeated_cache = DeepSpeedHybridEngine.repeat_shared_prefill_cache(engine, 2, 2)

    assert repeated_cache[0][0] is key_cache
    assert repeated_cache[0][1] is value_cache
    workspace.repeat_kv_cache.assert_called_once_with(2, 2)


# -- sync_weights invalidates derived caches ---------------------------


def test_sync_weights_drops_derived_caches():
    from deepspeed.module_inject.segment_ki import _register_refresh

    engine = _make_engine()
    engine.module = torch.nn.Identity()
    engine.module.cached_projection = object()
    _register_refresh(engine.module, lambda module: delattr(module, "cached_projection"))
    rollout = HybridEngineRollout(engine, _make_tokenizer())
    rollout.use_segki = True
    rollout.sync_weights(step=0)
    assert not hasattr(engine.module, "cached_projection")


@pytest.mark.parametrize("stateful", [False, True])
def test_sync_weights_continuous_graph_safe(monkeypatch, stateful):
    """Sync releases graphs that read derived weights and preserves direct reads."""
    from deepspeed.module_inject.kernel_reference import grouped_linear
    op = SimpleNamespace(grouped_linear=grouped_linear, refresh_weights=lambda: None) if stateful else None
    set_fused_glu_builder(monkeypatch, op)
    pytest.importorskip("transformers")
    from deepspeed.accelerator import get_accelerator
    accelerator = get_accelerator()
    if not accelerator.is_available() or not accelerator.is_graph_capture_supported():
        pytest.skip("requires graph capture")

    model = _make_small_qwen()
    device = next(model.parameters()).device

    def make_rollout():
        return HybridEngineRollout(SimpleNamespace(module=model), SimpleNamespace(pad_token_id=0, eos_token_id=None),
                                   HybridEngineRolloutConfig(use_segki=True, use_graph_capture=True))

    prompt = torch.randint(3, 28, (2, 8), device=device)
    sampling = SamplingConfig(max_new_tokens=8, temperature=0, continuous_batch_size=2)

    rollout = make_rollout()
    rollout.generate(RolloutRequest(prompt, torch.ones_like(prompt)), sampling)  # capture
    rollout.generate(RolloutRequest(prompt, torch.ones_like(prompt)), sampling)  # reuse -> retained
    # the hazard only exists when the graph actually survives across calls
    assert rollout._continuous_graph_state is not None, "expected the continuous graph to be retained"
    assert any(bucket.graph is not None for bucket in rollout._continuous_graph_state.decode.values())

    with torch.no_grad():
        for p in model.parameters():
            p.mul_(3.0)
    rollout.sync_weights(step=0)
    assert (rollout._continuous_graph_state is None) == stateful, \
        "only a graph that depends on a derived-weight cache must be released"
    synced = rollout.generate(RolloutRequest(prompt, torch.ones_like(prompt)), sampling)

    fresh = make_rollout().generate(RolloutRequest(prompt, torch.ones_like(prompt)), sampling)
    assert torch.equal(synced.input_ids, fresh.input_ids), \
        "post-sync continuous generate must match a fresh injection"


def test_sync_weights_generate_matches_fresh_injection():
    """Rollout-path weight sync: inject -> generate -> in-place write ->
    sync_weights -> generate must equal a fresh injection of the same
    weights (derived caches rebuilt, live reads see the new values)."""
    pytest.importorskip("transformers")
    from deepspeed.accelerator import get_accelerator
    from transformers import AutoModelForCausalLM
    if get_accelerator().device_name() == "cpu":
        pytest.skip("segKI injection needs an accelerator")

    torch.manual_seed(0)
    device = torch.device(get_accelerator().device_name())
    try:
        model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B-Base", dtype=torch.bfloat16).to(device).eval()
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")

    def make_rollout():
        return HybridEngineRollout(SimpleNamespace(module=model), SimpleNamespace(pad_token_id=0, eos_token_id=None),
                                   HybridEngineRolloutConfig(use_segki=True, use_graph_capture=False))

    prompt = torch.randint(3, 1500, (2, 16), device=device)
    sampling = SamplingConfig(max_new_tokens=8, temperature=0)

    rollout = make_rollout()
    rollout.generate(RolloutRequest(prompt, torch.ones_like(prompt)), sampling)  # build caches

    # in-place weight write, the arena/reshard contract
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.01)
    rollout.sync_weights(step=0)
    synced = rollout.generate(RolloutRequest(prompt, torch.ones_like(prompt)), sampling)

    fresh = make_rollout().generate(RolloutRequest(prompt, torch.ones_like(prompt)), sampling)
    assert torch.equal(synced.input_ids, fresh.input_ids), "post-sync generate must match a fresh injection"


# -- generate dispatches correctly -------------------------------------


@pytest.mark.parametrize("temperature", [0, 0.7])
@patch("deepspeed.runtime.rollout.hybrid_engine_rollout.time.perf_counter")
@patch("deepspeed.runtime.rollout.hybrid_engine_rollout.get_accelerator")
def test_generate_calls_graph_capture_when_enabled(mock_get_accelerator, mock_perf_counter, temperature):
    mock_get_accelerator.return_value.is_graph_capture_supported.return_value = True
    engine = _make_engine()
    tok = _make_tokenizer()
    cfg = HybridEngineRolloutConfig(use_graph_capture=True, enable_profiling=True)
    rollout = HybridEngineRollout(engine, tok, cfg=cfg)
    rollout._generate_graph = MagicMock(return_value=(torch.zeros(1, 5, dtype=torch.long), None))
    mock_perf_counter.side_effect = [1.0, 1.001, 1.011, 1.013]

    req = MagicMock()
    req.prompt_ids = torch.tensor([[1, 2]])
    req.prompt_attention_mask = torch.ones(1, 2, dtype=torch.long)
    sampling = MagicMock()
    sampling.temperature = temperature
    sampling.n_samples_per_prompt = 1
    sampling.max_new_tokens = 3
    sampling.continuous_batch_size = None

    rollout.generate(req, sampling)
    rollout._generate_graph.assert_called_once()
    # Sampling must not fall back to Hugging Face generate().
    engine.module.generate.assert_not_called()
    profile = rollout.get_last_profile()
    assert profile["prefill_forward_ms"] is None
    assert profile["decode_forward_ms"] is None
    assert profile["generation_overhead_ms"] == pytest.approx(10.0)
    assert profile["num_decode_forwards"] == 0


@patch("deepspeed.runtime.rollout.hybrid_engine_rollout.get_accelerator")
def test_generate_falls_back_to_eager_without_graph_capture_opt_in(mock_get_accelerator):
    # A backend that exposes a graph API but has not opted in must not have
    # its unvalidated graph path selected by use_graph_capture.
    mock_get_accelerator.return_value.is_graph_capture_supported.return_value = False
    engine = _make_engine()
    engine.module.generate.return_value = torch.tensor([[10, 11, 5, 6]])
    rollout = HybridEngineRollout(engine, _make_tokenizer(), cfg=HybridEngineRolloutConfig(use_graph_capture=True))
    rollout._generate_graph = MagicMock()

    req = MagicMock()
    req.prompt_ids = torch.tensor([[10, 11]])
    req.prompt_attention_mask = torch.ones(1, 2, dtype=torch.long)
    sampling = MagicMock()
    sampling.temperature = 0
    sampling.n_samples_per_prompt = 1
    sampling.max_new_tokens = 2
    sampling.top_p = 1.0
    sampling.continuous_batch_size = None

    result = rollout.generate(req, sampling)

    rollout._generate_graph.assert_not_called()
    engine.module.generate.assert_called_once()
    assert result.input_ids.tolist() == [[10, 11, 5, 6]]


def test_generate_keeps_ranks_in_lockstep_and_pads_after_eos():
    engine = _make_engine()
    engine.zero_optimization_partition_weights.return_value = True
    tok = _make_tokenizer()
    rollout = HybridEngineRollout(engine, tok)
    engine.module.generate.return_value = torch.tensor([[10, 11, 5, 2, 7, 8]])

    req = MagicMock()
    req.prompt_ids = torch.tensor([[10, 11]])
    req.prompt_attention_mask = torch.ones(1, 2, dtype=torch.long)
    sampling = MagicMock()
    sampling.temperature = 0
    sampling.n_samples_per_prompt = 1
    sampling.max_new_tokens = 4
    sampling.top_p = 1.0
    sampling.continuous_batch_size = None

    result = rollout.generate(req, sampling)

    assert engine.module.generate.call_args.kwargs['eos_token_id'] is None
    assert result.input_ids.tolist() == [[10, 11, 5, 2, 0, 0]]
    assert result.attention_mask.tolist() == [[1, 1, 1, 1, 0, 0]]


def test_generate_forwards_top_k_for_sampling_with_multiple_samples_and_eos():
    engine = _make_engine()
    engine.zero_optimization_partition_weights.return_value = True
    tok = _make_tokenizer()
    rollout = HybridEngineRollout(engine, tok)
    engine.module.generate.return_value = torch.tensor([
        [10, 11, 5, 2, 7, 8],
        [10, 11, 6, 7, 2, 8],
    ])
    request = RolloutRequest(torch.tensor([[10, 11]]), torch.ones((1, 2), dtype=torch.long))
    sampling = SamplingConfig(max_new_tokens=4, temperature=0.7, top_p=0.8, top_k=5, n_samples_per_prompt=2)

    result = rollout.generate(request, sampling)

    generate_call = engine.module.generate.call_args
    assert generate_call.args[0].tolist() == [[10, 11], [10, 11]]
    assert generate_call.kwargs["attention_mask"].tolist() == [[1, 1], [1, 1]]
    assert generate_call.kwargs["do_sample"] is True
    assert generate_call.kwargs["temperature"] == 0.7
    assert generate_call.kwargs["top_p"] == 0.8
    assert generate_call.kwargs["top_k"] == 5
    assert generate_call.kwargs["eos_token_id"] is None
    assert result.input_ids.tolist() == [[10, 11, 5, 2, 0, 0], [10, 11, 6, 7, 2, 0]]
    assert result.attention_mask.tolist() == [[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0]]


@pytest.mark.parametrize("top_k", [-1, 0])
def test_generate_disables_top_k_for_sampling(top_k):
    engine = _make_engine()
    rollout = HybridEngineRollout(engine, _make_tokenizer())
    engine.module.generate.return_value = torch.tensor([[10, 11, 5]])
    request = RolloutRequest(torch.tensor([[10, 11]]), torch.ones((1, 2), dtype=torch.long))

    rollout.generate(request, SamplingConfig(max_new_tokens=1, temperature=0.7, top_k=top_k))

    assert engine.module.generate.call_args.kwargs["top_k"] == 0


def test_finish_responses_handles_different_lengths_and_missing_eos():
    output_ids = torch.tensor([
        [10, 11, 2, 7, 8, 9],
        [10, 11, 5, 6, 2, 9],
        [10, 11, 5, 6, 7, 8],
    ])

    padded, response_attn, lengths, reasons = HybridEngineRollout._finish_responses(output_ids,
                                                                                    2,
                                                                                    eos_token_id=2,
                                                                                    pad_token_id=0,
                                                                                    max_new_tokens=4)

    assert padded.tolist() == [
        [10, 11, 2, 0, 0, 0],
        [10, 11, 5, 6, 2, 0],
        [10, 11, 5, 6, 7, 8],
    ]
    assert response_attn.tolist() == [
        [1, 0, 0, 0],
        [1, 1, 1, 0],
        [1, 1, 1, 1],
    ]
    assert lengths.tolist() == [1, 3, 4]
    assert reasons.tolist() == [FinishState.EXIT, FinishState.EXIT, FinishState.TRUNCATED]


def test_finish_responses_keeps_eos_attended_when_eos_is_pad():
    output_ids = torch.tensor([[10, 11, 5, 2, 7, 8]])

    padded, response_attn, lengths, reasons = HybridEngineRollout._finish_responses(output_ids,
                                                                                    2,
                                                                                    eos_token_id=2,
                                                                                    pad_token_id=2,
                                                                                    max_new_tokens=4)

    assert padded.tolist() == [[10, 11, 5, 2, 2, 2]]
    assert response_attn.tolist() == [[1, 1, 0, 0]]
    assert lengths.tolist() == [2]
    assert reasons.tolist() == [FinishState.EXIT]


def test_finish_responses_supports_multiple_eos_ids():
    output_ids = torch.tensor([[10, 11, 5, 3, 7, 2]])

    padded, response_attn, lengths, _ = HybridEngineRollout._finish_responses(output_ids,
                                                                              2,
                                                                              eos_token_id=[2, 3],
                                                                              pad_token_id=0,
                                                                              max_new_tokens=4)

    assert padded.tolist() == [[10, 11, 5, 3, 0, 0]]
    assert response_attn.tolist() == [[1, 1, 0, 0]]
    assert lengths.tolist() == [2]


def test_finish_responses_keeps_a_generated_pad_id():
    # Row 0 generates the pad id before its EOS; row 1 generates it as its last token.
    output_ids = torch.tensor([[10, 0, 5, 2], [10, 5, 6, 0]])

    padded, response_attn, lengths, reasons = HybridEngineRollout._finish_responses(output_ids,
                                                                                    1,
                                                                                    eos_token_id=2,
                                                                                    pad_token_id=0,
                                                                                    max_new_tokens=3)

    assert torch.equal(padded, output_ids)
    assert response_attn.tolist() == [[1, 1, 1], [1, 1, 1]]
    assert lengths.tolist() == [3, 3]
    assert reasons.tolist() == [FinishState.EXIT, FinishState.TRUNCATED]


def test_finish_responses_ends_each_row_at_its_budget():
    # Row 0 emits EOS after its budget, so it ends at the budget, TRUNCATED; row 1 emits it within.
    output_ids = torch.tensor([[10, 5, 6, 2, 7], [10, 5, 2, 8, 9]])

    padded, response_attn, lengths, reasons = HybridEngineRollout._finish_responses(output_ids,
                                                                                    1,
                                                                                    eos_token_id=2,
                                                                                    pad_token_id=0,
                                                                                    max_new_tokens=torch.tensor([2,
                                                                                                                 4]))

    assert padded.tolist() == [[10, 5, 6, 0, 0], [10, 5, 2, 0, 0]]
    assert lengths.tolist() == [2, 2]
    assert reasons.tolist() == [FinishState.TRUNCATED, FinishState.EXIT]


@patch("deepspeed.runtime.rollout.hybrid_engine_rollout.get_accelerator")
def test_static_profile_counts_each_rows_generated_tokens(_mock_get_accelerator):
    engine = _make_engine()
    engine.zero_optimization_partition_weights.return_value = False
    rollout = HybridEngineRollout(engine, _make_tokenizer(), cfg=HybridEngineRolloutConfig(enable_profiling=True))
    # Row 0 stops on EOS (2) after one token, and HF pads it; row 1 runs two.
    engine.module.generate.return_value = torch.tensor([[0, 1, 2, 2, 0], [0, 3, 4, 7, 8]])

    output = rollout.generate(_make_request(), _make_sampling())

    assert output.response_lengths.tolist() == [1, 2]
    assert output.finish_reasons.tolist() == [FinishState.EXIT, FinishState.TRUNCATED]
    assert rollout.get_last_profile()["num_generated_tokens"] == 3


def test_continuous_batch_reports_lengths_and_finish_reasons():
    rollout = HybridEngineRollout(_make_engine(), _make_tokenizer())
    prompt = torch.tensor([[0, 1, 5], [0, 3, 4]])
    request = RolloutRequest(prompt, prompt.ne(0).long())
    # Row 0 ends on EOS (2) after generating the pad id; row 1 reaches its budget.
    responses = {0: [torch.tensor([[0]]), torch.tensor([[2]])], 1: [torch.tensor([[6]])]}

    output = rollout._build_continuous_batch(request, responses)

    assert output.response_lengths.tolist() == [2, 1]
    assert output.finish_reasons.tolist() == [FinishState.EXIT, FinishState.TRUNCATED]
    assert output.attention_mask[:, 3:].tolist() == [[1, 1], [1, 0]]


def test_generate_accepts_zero_pad_token_id():
    engine = _make_engine()
    tok = _make_tokenizer()
    rollout = HybridEngineRollout(engine, tok)
    engine.module.generate.return_value = torch.tensor([[10, 11, 5, 6]])

    req = MagicMock()
    req.prompt_ids = torch.tensor([[10, 11]])
    req.prompt_attention_mask = torch.ones(1, 2, dtype=torch.long)
    sampling = MagicMock(temperature=0,
                         n_samples_per_prompt=1,
                         max_new_tokens=2,
                         top_p=1.0,
                         continuous_batch_size=None)

    rollout.generate(req, sampling)

    assert engine.module.generate.call_args.kwargs['pad_token_id'] == 0


def _cache_config(head_dim=None):
    config = SimpleNamespace(num_hidden_layers=2, hidden_size=64, num_attention_heads=4, num_key_value_heads=2)
    if head_dim is not None:
        config.head_dim = head_dim
    return config


def test_static_cache_preallocates_with_config_head_dim():
    cache = DeepSpeedStaticCache(_cache_config(head_dim=32),
                                 batch_size=1,
                                 max_cache_len=8,
                                 device="cpu",
                                 dtype=torch.float32)

    assert tuple(cache.layers[0].keys.shape) == (1, 2, 8, 32)
    assert tuple(cache.layers[0].values.shape) == (1, 2, 8, 32)


def test_static_cache_falls_back_to_derived_head_dim():
    cache = DeepSpeedStaticCache(_cache_config(), batch_size=1, max_cache_len=8, device="cpu", dtype=torch.float32)

    assert tuple(cache.layers[0].keys.shape) == (1, 2, 8, 16)


@patch("deepspeed.runtime.rollout.hybrid_engine_rollout.get_accelerator")
def test_static_graph_capture_receives_a_prebuilt_4d_mask(mock_get_accelerator):
    """The captured decode forward must not get a 2-D attention_mask.

    Transformers builds its SDPA mask from a 2-D mask with host-side checks (``padding_mask.all()``), which
    synchronize the stream and invalidate CUDA graph capture. The captured forward therefore receives a
    pre-built 4-D mask, and every replay must see exactly the prompt's valid columns plus the decode
    positions written so far. Additive (finite min) and boolean (False) masks are both accepted.
    """

    class CacheClassModel(torch.nn.Module):
        _supports_cache_class = True

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.capturing = False
            self.captured_masks = []
            self.config = PretrainedConfig(
                max_position_embeddings=32,
                num_hidden_layers=1,
                num_attention_heads=1,
                num_key_value_heads=1,
                hidden_size=1,
                head_dim=1,
            )

        def forward(self, input_ids, attention_mask, past_key_values=None, use_cache=True, **kwargs):
            if self.capturing:
                self.captured_masks.append(attention_mask)
            key_states = input_ids[:, None, :, None].to(dtype=torch.float32)
            past_key_values.update(key_states, key_states, layer_idx=0, cache_kwargs=kwargs)
            return SimpleNamespace(logits=torch.zeros((input_ids.shape[0], input_ids.shape[1], 8)))

    def masked_columns(mask):
        if mask.dtype == torch.bool:
            return ~mask[:, 0, 0, :]
        return mask[:, 0, 0, :] < 0

    module = CacheClassModel()
    prompt_attention = torch.tensor([[0, 1, 1], [1, 1, 1]])
    prompt_len = prompt_attention.shape[1]
    max_new_tokens = 4
    replay_views = []

    @contextmanager
    def capture(_graph):
        module.capturing = True
        try:
            yield
        finally:
            module.capturing = False

    stream = MagicMock()
    accelerator = mock_get_accelerator.return_value
    accelerator.Stream.return_value = stream
    accelerator.current_stream.return_value = stream
    accelerator.stream.side_effect = lambda _stream: nullcontext()
    accelerator.capture_to_graph.side_effect = capture

    def replay(decode_step):
        replay_views.append(masked_columns(module.captured_masks[0]).clone())
        decode_step()

    accelerator.replay_graph.side_effect = replay

    rollout = HybridEngineRollout(SimpleNamespace(module=module),
                                  _make_tokenizer(),
                                  cfg=HybridEngineRolloutConfig(use_graph_capture=True))
    capture_static_graph = rollout._capture_static_graph

    def capture_replayable_graph(module, state, decode_step, *args):
        capture_static_graph(module, state, decode_step, *args)
        # A replay reruns the captured step, which also advances the mask for the next replay.
        state.graph = decode_step

    rollout._capture_static_graph = capture_replayable_graph
    request = RolloutRequest(torch.tensor([[1, 3, 4], [5, 6, 7]]), prompt_attention)
    batch = rollout.generate(request, SamplingConfig(max_new_tokens=max_new_tokens, temperature=0))

    assert batch.input_ids.shape == (2, prompt_len + max_new_tokens)
    assert len(module.captured_masks) == 1
    captured = module.captured_masks[0]
    assert captured.ndim == 4 and captured.shape == (2, 1, 1, prompt_len + max_new_tokens)
    # The first token comes from prefill; every later token comes from one replay.
    assert len(replay_views) == max_new_tokens - 1
    for step, masked in enumerate(replay_views):
        position = prompt_len + step
        expected = torch.ones_like(masked)
        expected[:, :prompt_len] = prompt_attention == 0
        expected[:, prompt_len:position + 1] = False
        assert torch.equal(masked, expected), f"replay {step}"


def _make_small_qwen(max_position_embeddings=64):
    from transformers import Qwen2Config, Qwen2ForCausalLM
    from deepspeed.accelerator import get_accelerator

    torch.manual_seed(8497)
    device = get_accelerator().device_name()
    config = Qwen2Config(vocab_size=32,
                         hidden_size=32,
                         intermediate_size=64,
                         num_hidden_layers=2,
                         num_attention_heads=4,
                         num_key_value_heads=2,
                         max_position_embeddings=max_position_embeddings,
                         pad_token_id=0,
                         eos_token_id=None)
    return Qwen2ForCausalLM(config).to(device).eval()


@pytest.mark.parametrize("lengths,capacity,strategy", [
    ([4, 4, 3, 3], 4, "batched"),
    ([4, 4, 3, 3], 2, "bucketed"),
    ([16, 1, 1, 1], 4, "batched"),
    ([4, 2, 1, 1], 4, "batched"),
    ([1], 1, "batched"),
])
def test_adaptive_generation_matches_single_request_eager(lengths, capacity, strategy):
    model = _make_small_qwen()
    device = next(model.parameters()).device
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=None)
    width = max(lengths)
    prompt_ids = torch.zeros((len(lengths), width), dtype=torch.long, device=device)
    mask = torch.zeros_like(prompt_ids, dtype=torch.float32)
    expected = []
    with torch.no_grad():
        for row, length in enumerate(lengths):
            prompt = torch.arange(1, length + 1, device=device).unsqueeze(0)
            prompt_ids[row, -length:] = prompt
            mask[row, -length:] = 1
            expected.append(model.generate(prompt, max_new_tokens=3, do_sample=False)[0, length:])
        rollout = HybridEngineRollout(
            SimpleNamespace(module=model), tokenizer,
            HybridEngineRolloutConfig(adaptive_prefill=True, enable_profiling=True, align_decode_fronts=True))
        sampling = SamplingConfig(max_new_tokens=3, temperature=0, continuous_batch_size=capacity)
        result = rollout.generate(RolloutRequest(prompt_ids, mask), sampling)

    assert torch.equal(result.input_ids[:, width:], torch.stack(expected))
    assert torch.equal(result.input_ids[:, :width], prompt_ids)
    assert torch.equal(result.attention_mask[:, :width], mask)
    assert result.response_start_idx.tolist() == [width] * len(lengths)
    assert rollout.get_last_profile()["generation_strategy"] == strategy
    assert sampling.continuous_batch_size == capacity
    assert rollout.align_decode_fronts is True
    if strategy == "batched":
        assert rollout.get_last_continuous_stats() is None
    else:
        assert rollout.get_last_profile()["active_batch_size"] <= capacity


@pytest.mark.parametrize("adaptive_prefill", [False, True])
def test_continuous_opt_matches_eager_with_static_cache(adaptive_prefill):
    from deepspeed.accelerator import get_accelerator
    from transformers import OPTConfig, OPTForCausalLM

    torch.manual_seed(8497)
    config = OPTConfig(vocab_size=32,
                       hidden_size=32,
                       ffn_dim=64,
                       num_hidden_layers=2,
                       num_attention_heads=4,
                       max_position_embeddings=32,
                       pad_token_id=0,
                       eos_token_id=None,
                       attn_implementation="sdpa")
    model = OPTForCausalLM(config).to(get_accelerator().device_name()).eval()
    prompt = torch.tensor([[1, 4, 5], [0, 4, 5]], device=next(model.parameters()).device)
    mask = prompt.ne(0).long()
    with torch.no_grad():
        expected = model.generate(prompt, attention_mask=mask, max_new_tokens=3, do_sample=False)
    rollout = HybridEngineRollout(SimpleNamespace(module=model), SimpleNamespace(pad_token_id=0, eos_token_id=None),
                                  HybridEngineRolloutConfig(adaptive_prefill=adaptive_prefill))
    result = rollout.generate(RolloutRequest(prompt, mask),
                              SamplingConfig(max_new_tokens=3, temperature=0, continuous_batch_size=1))
    assert torch.equal(result.input_ids, expected)
    assert result.attention_mask[:, :3].tolist() == mask.tolist()


@pytest.mark.parametrize("name,value", [
    ("prefill_fixed_cost_ms", -1.0),
    ("prefill_token_cost_ms", float("nan")),
    ("prefill_attention_cost_ms", float("inf")),
    ("prefill_max_tokens", 0),
])
def test_adaptive_prefill_rejects_invalid_cost_settings(name, value):
    with pytest.raises(ValueError, match=name):
        HybridEngineRollout(_make_engine(), _make_tokenizer(),
                            HybridEngineRolloutConfig(adaptive_prefill=True, **{name: value}))


@patch("deepspeed.comm.get_world_size", return_value=2)
@patch("deepspeed.comm.is_initialized", return_value=True)
def test_adaptive_prefill_rejects_unsynchronized_distributed_selection(_initialized, _world_size):
    rollout = HybridEngineRollout(_make_engine(), _make_tokenizer(), HybridEngineRolloutConfig(adaptive_prefill=True))
    with pytest.raises(ValueError, match="single-process"):
        rollout.generate(_make_request(), SamplingConfig(max_new_tokens=2, temperature=0, continuous_batch_size=2))


def test_config_preserves_legacy_positional_arguments():
    cfg = HybridEngineRolloutConfig(False, False, False, False, True, 16)
    assert cfg.enable_cache_trimming is True
    assert cfg.continuous_cache_capacity == 16
    assert cfg.adaptive_prefill is False
    assert cfg.prefill_max_tokens == 65536


@pytest.mark.parametrize("setting,value", [
    ("no_repeat_ngram_size", 1),
    ("num_beams", 2),
    ("return_dict_in_generate", True),
])
@pytest.mark.parametrize("config_source", ["generation", "model"])
def test_adaptive_generation_rejects_unsupported_generation_settings(setting, value, config_source):
    model = _make_small_qwen()
    config = model.generation_config if config_source == "generation" else model.config
    setattr(config, setting, value)
    prompt = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]], device=next(model.parameters()).device)
    rollout = HybridEngineRollout(SimpleNamespace(module=model), SimpleNamespace(pad_token_id=0, eos_token_id=None),
                                  HybridEngineRolloutConfig(adaptive_prefill=True))
    with pytest.raises(ValueError, match=setting):
        rollout.generate(RolloutRequest(prompt, torch.ones_like(prompt)),
                         SamplingConfig(max_new_tokens=4, temperature=0, continuous_batch_size=2))


@pytest.mark.parametrize("value", [True, False, None])
@pytest.mark.parametrize("config_source", ["generation", "prepared"])
def test_adaptive_generation_rejects_unknown_public_settings(value, config_source):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    model = Qwen2ForCausalLM(
        Qwen2Config(vocab_size=32,
                    hidden_size=32,
                    intermediate_size=64,
                    num_hidden_layers=1,
                    num_attention_heads=4,
                    num_key_value_heads=2)).eval()
    native_prepare = model._prepare_generation_config
    if config_source == "generation":
        model.generation_config.custom_generation_switch = value

    def prepare(*args, **kwargs):
        config, model_kwargs = native_prepare(*args, **kwargs)
        if config_source == "prepared":
            config.custom_generation_switch = value
        return config, model_kwargs

    prompt = torch.tensor([[1, 2, 3]])
    rollout = HybridEngineRollout(SimpleNamespace(module=model), SimpleNamespace(pad_token_id=0, eos_token_id=None),
                                  HybridEngineRolloutConfig(adaptive_prefill=True))
    with patch.object(model, "_prepare_generation_config", side_effect=prepare):
        with pytest.raises(ValueError, match="custom_generation_switch"):
            rollout.generate(RolloutRequest(prompt, torch.ones_like(prompt)),
                             SamplingConfig(max_new_tokens=1, temperature=0, continuous_batch_size=1))


@pytest.mark.parametrize("capacity", [1, 2])
@pytest.mark.parametrize("stop_at_first", [True, False])
def test_adaptive_profile_counts_only_productive_tokens_after_eos(capacity, stop_at_first):
    model = _make_small_qwen()
    device = next(model.parameters()).device
    prompt_tokens = [1, 2, 3, 4] if stop_at_first else [1, 5]
    width = len(prompt_tokens)
    prompt = torch.tensor([prompt_tokens, prompt_tokens], device=device)
    with torch.no_grad():
        if stop_at_first:
            eos = model.generate(prompt[:1], max_new_tokens=1, do_sample=False)[0, -1].item()
        else:
            # A zero output head deterministically emits PAD 0 before EOS 2.
            model.lm_head.weight.zero_()
            eos = 2
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=eos)
    rollout = HybridEngineRollout(SimpleNamespace(module=model), tokenizer,
                                  HybridEngineRolloutConfig(adaptive_prefill=True, enable_profiling=True))
    result = rollout.generate(
        RolloutRequest(prompt, torch.ones_like(prompt)),
        SamplingConfig(max_new_tokens=4 if stop_at_first else 1, temperature=0, continuous_batch_size=capacity))
    profile = rollout.get_last_profile()
    assert result.attention_mask[:, width:].sum().item() == 2
    if not stop_at_first:
        assert result.input_ids[:, width:].tolist() == [[0], [0]]
    assert profile["num_generated_tokens"] == 2
    if stop_at_first:
        assert profile["num_decode_forwards"] == 0
        assert result.input_ids.shape[1] == width + 1
    assert profile["tokens_per_second"] == pytest.approx(2 * 1000 / profile["total_ms"])
    assert profile["active_batch_size"] == min(capacity, 2)
    assert profile["continuous_batch_size"] == capacity


@pytest.mark.parametrize("capacity", [1, 2])
@pytest.mark.parametrize("config_source", ["generation", "model"])
def test_adaptive_generation_applies_repetition_penalty_from_first_token(capacity, config_source):
    from transformers import GenerationConfig

    model = _make_small_qwen()
    model._supports_cache_class = True
    if config_source == "generation":
        # An explicitly changed generation config takes precedence over legacy model settings.
        if hasattr(model.config, "_get_non_default_generation_parameters"):
            model.config.num_beams = 2
        model.generation_config.repetition_penalty = 3.0
        expected_config = model.generation_config
    else:
        model.config.repetition_penalty = 3.0
        expected_config = GenerationConfig.from_model_config(model.config)
    prompt = torch.tensor([[11, 1, 2, 3, 4], [11, 1, 2, 3, 4]], device=next(model.parameters()).device)
    if config_source == "model" and not hasattr(model.config, "_get_non_default_generation_parameters"):
        with pytest.raises(ValueError, match="model.generation_config"):
            model.generate(prompt, max_new_tokens=2, do_sample=False)
        rollout = HybridEngineRollout(SimpleNamespace(module=model), SimpleNamespace(pad_token_id=0,
                                                                                     eos_token_id=None),
                                      HybridEngineRolloutConfig(adaptive_prefill=True))
        with pytest.raises(ValueError, match="model.generation_config"):
            rollout.generate(RolloutRequest(prompt, torch.ones_like(prompt)),
                             SamplingConfig(max_new_tokens=2, temperature=0, continuous_batch_size=capacity))
        return
    with torch.no_grad():
        # Passing the oracle config explicitly leaves the target's stale default untouched.
        expected = model.generate(prompt[:1], generation_config=expected_config, max_new_tokens=2, do_sample=False)[0,
                                                                                                                    5:]
    rollout = HybridEngineRollout(SimpleNamespace(module=model), SimpleNamespace(pad_token_id=0, eos_token_id=None),
                                  HybridEngineRolloutConfig(adaptive_prefill=True))
    result = rollout.generate(RolloutRequest(prompt, torch.ones_like(prompt)),
                              SamplingConfig(max_new_tokens=2, temperature=0, continuous_batch_size=capacity))
    assert torch.equal(result.input_ids[:, 5:], expected.unsqueeze(0).expand(2, -1))


@pytest.mark.parametrize("cache_support,bucketed,adaptive_prefill", [(True, True, True), (True, False, True),
                                                                     (None, True, True), (None, False, True),
                                                                     (True, True, False)])
def test_adaptive_generation_preserves_padded_repetition_history(cache_support, bucketed, adaptive_prefill):
    model = _make_small_qwen()
    model._supports_cache_class = cache_support
    model.generation_config.repetition_penalty = 3.0
    device = next(model.parameters()).device
    prompt = torch.full((8, 16), 11, dtype=torch.long, device=device)
    mask = torch.zeros_like(prompt)
    prompt[0] = torch.arange(1, 17, device=device)
    mask[0] = 1
    prompt[1:, -4:] = torch.arange(1, 5, device=device)
    mask[1:, -4:] = 1
    with torch.no_grad():
        expected = torch.cat([
            model.generate(prompt[row:row + 1],
                           attention_mask=mask[row:row + 1],
                           max_new_tokens=1,
                           do_sample=False,
                           eos_token_id=None,
                           pad_token_id=11)[:, -1:] for row in range(8)
        ])
    rollout = HybridEngineRollout(
        SimpleNamespace(module=model), SimpleNamespace(pad_token_id=11, eos_token_id=11),
        HybridEngineRolloutConfig(adaptive_prefill=adaptive_prefill,
                                  align_decode_fronts=not adaptive_prefill,
                                  prefill_fixed_cost_ms=0.01 if bucketed else 1e6,
                                  prefill_token_cost_ms=1.0,
                                  prefill_attention_cost_ms=0.0,
                                  prefill_kv_cost_ms=0.0,
                                  continuous_decode_cost_ms=0.0))
    result = rollout.generate(RolloutRequest(prompt, mask),
                              SamplingConfig(max_new_tokens=1, temperature=0, continuous_batch_size=8))
    assert torch.equal(result.input_ids[:, 16:], expected)
    assert result.attention_mask[:, 16:].tolist() == [[1]] * 8


@pytest.mark.parametrize("cache_support", [True, None])
@pytest.mark.parametrize("capacity,prefill_forwards", [(4, 2), (2, 3)])
def test_dp_prefill_groups_requests_and_matches_eager(cache_support, capacity, prefill_forwards):
    model = _make_small_qwen()
    model._supports_cache_class = cache_support
    device = next(model.parameters()).device
    lengths = [1, 16, 2, 3]
    prompt = torch.zeros((4, 16), dtype=torch.long, device=device)
    mask = torch.zeros_like(prompt)
    expected = []
    with torch.no_grad():
        for row, length in enumerate(lengths):
            prompt[row, -length:] = torch.arange(1, length + 1, device=device)
            mask[row, -length:] = 1
            expected.append(
                model.generate(prompt[row:row + 1],
                               attention_mask=mask[row:row + 1],
                               max_new_tokens=3,
                               do_sample=False)[0, 16:])
    cfg = HybridEngineRolloutConfig(adaptive_prefill=True,
                                    enable_profiling=True,
                                    prefill_fixed_cost_ms=2.0,
                                    prefill_token_cost_ms=1.0,
                                    prefill_attention_cost_ms=0.0,
                                    prefill_kv_cost_ms=0.0,
                                    continuous_decode_cost_ms=0.0)
    rollout = HybridEngineRollout(SimpleNamespace(module=model), SimpleNamespace(pad_token_id=0, eos_token_id=None),
                                  cfg)
    result = rollout.generate(RolloutRequest(prompt, mask),
                              SamplingConfig(max_new_tokens=3, temperature=0, continuous_batch_size=capacity))
    assert torch.equal(result.input_ids[:, 16:], torch.stack(expected))
    assert torch.equal(result.attention_mask[:, :16], mask)
    assert result.response_start_idx.tolist() == [16] * 4
    assert rollout.get_last_profile()["generation_strategy"] == "bucketed"
    assert rollout.get_last_profile()["num_prefill_forwards"] == prefill_forwards


def test_dp_prefill_rejects_single_prompt_above_forward_limit():
    model = _make_small_qwen()
    prompt = torch.ones((1, 17), dtype=torch.long, device=next(model.parameters()).device)
    rollout = HybridEngineRollout(SimpleNamespace(module=model), SimpleNamespace(pad_token_id=0, eos_token_id=None),
                                  HybridEngineRolloutConfig(adaptive_prefill=True, prefill_max_tokens=16))
    with pytest.raises(ValueError, match="prefill.*limit"):
        rollout.generate(RolloutRequest(prompt, torch.ones_like(prompt)),
                         SamplingConfig(max_new_tokens=1, temperature=0, continuous_batch_size=1))


def test_adaptive_short_batch_does_not_read_one_gpu_scalar_per_request():
    model = _make_small_qwen()
    prompt = torch.ones((128, 4), dtype=torch.long, device=next(model.parameters()).device)
    request = RolloutRequest(prompt, torch.ones_like(prompt))
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=None)
    scalar_reads = []
    outputs = []
    for adaptive in (False, True):
        rollout = HybridEngineRollout(SimpleNamespace(module=model), tokenizer,
                                      HybridEngineRolloutConfig(adaptive_prefill=adaptive))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            output = rollout.generate(
                request,
                SamplingConfig(max_new_tokens=2, temperature=0, continuous_batch_size=128 if adaptive else None))
        outputs.append(output.input_ids)
        # Pin the reported regression: per-row mask.any() caused 128 device-to-host scalar reads.
        scalar_reads.append(
            sum(event.count for event in profile.key_averages() if event.key == "aten::_local_scalar_dense"))
    assert torch.equal(*outputs)
    assert scalar_reads[1] <= scalar_reads[0] + 4


@pytest.mark.parametrize("capacity", [1, 2])
@pytest.mark.parametrize("trigger", ["budget", "eos"])
@pytest.mark.parametrize(("name", "value"), [("min_length", 5), ("do_sample", True), ("max_new_tokens", 1)])
def test_adaptive_generation_resolves_custom_generation_config(capacity, trigger, name, value):
    model = _make_small_qwen()
    native_prepare = model._prepare_generation_config

    def prepare(*args, **kwargs):
        config, model_kwargs = native_prepare(*args, **kwargs)
        if ((trigger == "budget" and kwargs.get("max_new_tokens") == 2)
                or (trigger == "eos" and kwargs.get("eos_token_id") == 2)):
            setattr(config, name, value)
        return config, model_kwargs

    prompt = torch.ones((2, 4), dtype=torch.long, device=next(model.parameters()).device)
    rollout = HybridEngineRollout(SimpleNamespace(module=model), SimpleNamespace(pad_token_id=0, eos_token_id=2),
                                  HybridEngineRolloutConfig(adaptive_prefill=True))
    with patch.object(model, "_prepare_generation_config", side_effect=prepare):
        with pytest.raises(ValueError, match=name):
            rollout.generate(RolloutRequest(prompt, torch.ones_like(prompt)),
                             SamplingConfig(max_new_tokens=2, temperature=0, continuous_batch_size=capacity))


@pytest.mark.parametrize("capacity", [1, 2])
@pytest.mark.parametrize("mode", ["clone", "in_place", "drop"])
def test_adaptive_generation_rejects_mask_changed_by_custom_preparer(capacity, mode):
    model = _make_small_qwen()
    native_prepare = model._prepare_generation_config

    def prepare(*args, **kwargs):
        config, model_kwargs = native_prepare(*args, **kwargs)
        if mode == "drop":
            # generate() would infer an all-ones mask instead of using the request mask.
            del model_kwargs["attention_mask"]
            return config, model_kwargs
        mask = model_kwargs["attention_mask"]
        if mode == "clone":
            mask = model_kwargs["attention_mask"] = mask.clone()
        # Hide the first prompt token from generate() only.
        mask[:, 0] = 0
        return config, model_kwargs

    prompt = torch.ones((2, 4), dtype=torch.long, device=next(model.parameters()).device)
    rollout = HybridEngineRollout(SimpleNamespace(module=model), SimpleNamespace(pad_token_id=0, eos_token_id=2),
                                  HybridEngineRolloutConfig(adaptive_prefill=True))
    with patch.object(model, "_prepare_generation_config", side_effect=prepare):
        with pytest.raises(ValueError, match="model kwargs"):
            rollout.generate(RolloutRequest(prompt, torch.ones_like(prompt)),
                             SamplingConfig(max_new_tokens=2, temperature=0, continuous_batch_size=capacity))


@pytest.mark.parametrize("align_decode_fronts", [False, True])
def test_aligned_generation_counts_bfloat16_mask_lengths_exactly(align_decode_fronts):
    if not get_accelerator().is_bf16_supported():
        pytest.skip("BF16 is not supported on this accelerator")
    model = _make_small_qwen(max_position_embeddings=512)
    # A BF16 sum rounds 257 real tokens to 256, which no longer matches the selected prompt tokens.
    prompt = torch.ones((2, 257), dtype=torch.long, device=next(model.parameters()).device)
    cfg = HybridEngineRolloutConfig(adaptive_prefill=not align_decode_fronts, align_decode_fronts=align_decode_fronts)
    rollout = HybridEngineRollout(SimpleNamespace(module=model), SimpleNamespace(pad_token_id=0, eos_token_id=None),
                                  cfg)
    sampling = SamplingConfig(max_new_tokens=2, temperature=0, continuous_batch_size=1)

    expected = rollout.generate(RolloutRequest(prompt, torch.ones_like(prompt)), sampling)
    actual = rollout.generate(RolloutRequest(prompt, torch.ones_like(prompt, dtype=torch.bfloat16)), sampling)

    assert torch.equal(actual.input_ids, expected.input_ids)


@pytest.mark.parametrize("cache_support", [True, None])
@pytest.mark.parametrize("capacity", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_adaptive_generation_uses_resolved_penalty_on_both_routes(cache_support, capacity, dtype):
    from transformers import GenerationConfig

    if dtype == torch.bfloat16 and not get_accelerator().is_bf16_supported():
        pytest.skip("BF16 is not supported on this accelerator")
    model = _make_small_qwen().to(dtype=dtype)
    model._supports_cache_class = cache_support
    native_prepare = model._prepare_generation_config
    original_penalty = model.generation_config.repetition_penalty
    prompt = torch.tensor([[11, 1, 2, 3, 4], [11, 1, 2, 3, 4]], device=next(model.parameters()).device)
    expected_config = GenerationConfig.from_model_config(model.config)
    expected_config.repetition_penalty = 3.0
    with torch.no_grad():
        expected = model.generate(prompt, generation_config=expected_config, max_new_tokens=3, do_sample=False)
        unpenalized = model.generate(prompt, max_new_tokens=3, do_sample=False)
    assert not torch.equal(expected[:, 5:], unpenalized[:, 5:])

    prepared_penalties = []

    def prepare(*args, **kwargs):
        config, model_kwargs = native_prepare(*args, **kwargs)
        config.repetition_penalty = (config.repetition_penalty or 1.0) * 3.0
        prepared_penalties.append(config.repetition_penalty)
        return config, model_kwargs

    rollout = HybridEngineRollout(SimpleNamespace(module=model), SimpleNamespace(pad_token_id=0, eos_token_id=None),
                                  HybridEngineRolloutConfig(adaptive_prefill=True))
    with patch.object(model, "_prepare_generation_config", side_effect=prepare):
        result = rollout.generate(RolloutRequest(prompt, torch.ones_like(prompt)),
                                  SamplingConfig(max_new_tokens=3, temperature=0, continuous_batch_size=capacity))
    assert torch.equal(result.input_ids, expected)
    assert prepared_penalties and all(penalty == 3.0 for penalty in prepared_penalties)
    assert model.generation_config.repetition_penalty == original_penalty
    assert (rollout.get_last_continuous_stats() is None) == (capacity == 2)


@pytest.mark.parametrize("align_decode_fronts", [False, True])
def test_manual_continuous_generation_omits_unsupported_output_logits(align_decode_fronts):
    model = _make_small_qwen()
    model._supports_cache_class = None
    native_generate = model.generate
    prompt = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]], device=next(model.parameters()).device)
    with torch.no_grad():
        expected = native_generate(prompt, max_new_tokens=2, do_sample=False)

    def legacy_generate(*args, **kwargs):
        if "output_logits" in kwargs:
            raise ValueError("output_logits is not supported by this generation API")
        return native_generate(*args, **kwargs)

    rollout = HybridEngineRollout(SimpleNamespace(module=model), SimpleNamespace(pad_token_id=0, eos_token_id=None),
                                  HybridEngineRolloutConfig(align_decode_fronts=align_decode_fronts))
    with patch.object(model, "generate", side_effect=legacy_generate):
        result = rollout.generate(RolloutRequest(prompt, torch.ones_like(prompt)),
                                  SamplingConfig(max_new_tokens=2, temperature=0, continuous_batch_size=1))
    assert torch.equal(result.input_ids, expected)


@pytest.mark.parametrize("force_cb", [False, True])
def test_adaptive_profile_includes_route_planning_time(force_cb):
    model = _make_small_qwen()
    native_prepare = model._prepare_generation_config
    device = next(model.parameters()).device
    prompt = torch.ones((1024, 4), dtype=torch.long, device=device)
    rollout = HybridEngineRollout(
        SimpleNamespace(module=model), SimpleNamespace(pad_token_id=0, eos_token_id=None),
        HybridEngineRolloutConfig(adaptive_prefill=True, enable_profiling=True, enable_cache_trimming=force_cb))
    # The clock advances only inside the model's generation-config preparer, which Auto calls while planning.
    clock = [0.0]

    def slow_prepare(*args, **kwargs):
        clock[0] += 1.0
        return native_prepare(*args, **kwargs)

    with patch("deepspeed.runtime.rollout.hybrid_engine_rollout.time.perf_counter", side_effect=lambda: clock[0]):
        with patch.object(model, "_prepare_generation_config", side_effect=slow_prepare):
            result = rollout.generate(RolloutRequest(prompt, torch.ones_like(prompt)),
                                      SamplingConfig(max_new_tokens=1, temperature=0, continuous_batch_size=1024))
    profile = rollout.get_last_profile()
    # The former profile excluded initial DP planning and over-reported throughput.
    assert profile["generation_strategy"] == ("bucketed" if force_cb else "batched")
    assert clock[0] > 0
    assert profile["total_ms"] == pytest.approx(clock[0] * 1000)
    assert profile["num_generated_tokens"] == result.attention_mask[:, 4:].sum().item()
    if force_cb:
        assert rollout.get_last_continuous_stats()["end_to_end_ms"] == pytest.approx(clock[0] * 1000)


# -- per-row token budgets -----------------------------------------------


@pytest.mark.parametrize("max_new_tokens, message", [
    ([], "empty"),
    ([1, 0], "positive integer"),
    ([1, True], "positive integer"),
    ([1, 2.0], "positive integer"),
])
def test_sampling_validates_row_budgets(max_new_tokens, message):
    with pytest.raises(ValueError, match=message):
        SamplingConfig(max_new_tokens=max_new_tokens)


def test_generate_needs_one_budget_per_prompt_row():
    rollout = HybridEngineRollout(_make_engine(), _make_tokenizer())

    with pytest.raises(ValueError, match="1 entries for 2 prompt rows"):
        rollout.generate(_make_request(), SamplingConfig(max_new_tokens=[3]))


def test_static_generate_stops_each_row_at_its_budget():
    engine = _make_engine()
    engine.zero_optimization_partition_weights.return_value = False
    engine.module.generate.return_value = torch.tensor([[0, 1, 2, 5, 0], [0, 1, 2, 5, 0], [0, 3, 4, 7, 8],
                                                        [0, 3, 4, 7, 8]])
    rollout = HybridEngineRollout(engine, _make_tokenizer())

    rollout.generate(_make_request(), SamplingConfig(max_new_tokens=[1, 3], n_samples_per_prompt=2))

    kwargs = engine.module.generate.call_args.kwargs
    # The batch decodes to the largest budget, and the criterion finishes each sample at its prompt's budget.
    assert kwargs["max_new_tokens"] == 3
    criterion = kwargs["stopping_criteria"][0]
    assert isinstance(criterion, _RowBudgetStoppingCriteria)
    assert criterion.row_budgets.tolist() == [1, 1, 3, 3]


def _budget_rollout(model, pad, adaptive_prefill=False, align_decode_fronts=False):
    return HybridEngineRollout(
        SimpleNamespace(module=model), SimpleNamespace(pad_token_id=pad, eos_token_id=None),
        HybridEngineRolloutConfig(adaptive_prefill=adaptive_prefill, align_decode_fronts=align_decode_fronts))


@pytest.mark.parametrize("continuous_batch_size, adaptive_prefill", [(None, False), (2, False), (2, True)])
def test_each_row_generates_its_own_budget(continuous_batch_size, adaptive_prefill):
    model = _make_small_qwen()
    device = next(model.parameters()).device
    pad = 31
    prompt = torch.tensor([[1, 4, 5, 6], [pad, pad, 4, 5], [2, 3, 4, 5]], device=device)
    mask = prompt.ne(pad).long()
    budgets = [2, 5, 1]
    rollout = _budget_rollout(model, pad, adaptive_prefill)

    result = rollout.generate(
        RolloutRequest(prompt, mask),
        SamplingConfig(max_new_tokens=budgets, temperature=0, continuous_batch_size=continuous_batch_size))

    prompt_len = prompt.shape[1]
    for row, budget in enumerate(budgets):
        response_mask = result.attention_mask[row, prompt_len:]
        assert response_mask.sum().item() == budget
        assert not response_mask[budget:].any()
        with torch.no_grad():
            expected = model.generate(prompt[row:row + 1, mask[row].bool()],
                                      max_new_tokens=budget,
                                      do_sample=False,
                                      pad_token_id=pad)[0, -budget:]
        assert result.input_ids[row, prompt_len:prompt_len + budget].tolist() == expected.tolist()
    assert torch.equal(result.input_ids[:, :prompt_len], prompt)
    # Without EOS ids every row runs to its budget.
    assert result.response_lengths.tolist() == budgets
    assert result.finish_reasons.tolist() == [FinishState.TRUNCATED] * len(budgets)


@pytest.mark.parametrize("align_decode_fronts", [False, True])
def test_continuous_rows_that_each_fit_share_a_wider_cache(align_decode_fronts):
    # Each row fits in 16 positions on its own, but the longest prompt plus the largest budget (14 + 8) does not.
    model = _make_small_qwen(max_position_embeddings=16)
    device = next(model.parameters()).device
    pad = 31
    prompt = torch.full((2, 14), pad, device=device)
    prompt[0, -2:] = torch.tensor([1, 4])
    prompt[1] = torch.arange(1, 15)
    mask = prompt.ne(pad).long()
    rollout = _budget_rollout(model, pad, align_decode_fronts=align_decode_fronts)

    result = rollout.generate(RolloutRequest(prompt, mask),
                              SamplingConfig(max_new_tokens=[8, 2], temperature=0, continuous_batch_size=2))

    assert result.attention_mask[:, 14:].sum(dim=1).tolist() == [8, 2]


def test_zero3_ranks_join_the_stopping_rendezvous_without_eos_ids(monkeypatch):
    # The criterion all-reduces each step, so a rank must install it whatever its EOS ids or row budgets are.
    engine = _make_engine()
    engine.zero_optimization_partition_weights.return_value = True
    engine.optimizer.dp_process_group = object()
    engine.module.generate.return_value = torch.tensor([[0, 1, 2, 5, 6], [0, 3, 4, 7, 8]])
    monkeypatch.setattr("deepspeed.runtime.rollout.hybrid_engine_rollout.dist.is_initialized", lambda: True)
    monkeypatch.setattr("deepspeed.runtime.rollout.hybrid_engine_rollout.dist.get_world_size", lambda group: 1)

    HybridEngineRollout(engine, SimpleNamespace(pad_token_id=0,
                                                eos_token_id=None)).generate(_make_request(), _make_sampling())

    assert isinstance(engine.module.generate.call_args.kwargs["stopping_criteria"][0], _GlobalEosStoppingCriteria)


@pytest.mark.parametrize("max_new_tokens, expected_budgets", [(2, [2, 2]), ([1, 2], [1, 2])])
def test_zero3_ranks_agree_on_the_decode_length(monkeypatch, max_new_tokens, expected_budgets):
    # Another rank's largest limit is 5: this rank decodes as far, and its rows still stop at their own limits.
    engine = _make_engine()
    engine.zero_optimization_partition_weights.return_value = True
    engine.optimizer.dp_process_group = object()
    engine.module.generate.return_value = torch.tensor([[0, 1, 2, 5, 6], [0, 3, 4, 7, 8]])
    monkeypatch.setattr("deepspeed.runtime.rollout.hybrid_engine_rollout.dist.is_initialized", lambda: True)
    monkeypatch.setattr("deepspeed.runtime.rollout.hybrid_engine_rollout.dist.get_world_size", lambda group: 2)
    monkeypatch.setattr("deepspeed.runtime.rollout.hybrid_engine_rollout.dist.all_reduce",
                        lambda tensor, op=None, group=None: tensor.fill_(max(int(tensor), 5)))

    HybridEngineRollout(engine, _make_tokenizer()).generate(_make_request(),
                                                            SamplingConfig(max_new_tokens=max_new_tokens))

    kwargs = engine.module.generate.call_args.kwargs
    assert kwargs["max_new_tokens"] == 5
    assert kwargs["stopping_criteria"][0].row_budgets.tolist() == expected_budgets


def test_zero3_stopping_counts_each_rows_budget():
    criterion = _GlobalEosStoppingCriteria(response_start=2,
                                           eos_token_id=None,
                                           work_remaining=lambda local: bool(local),
                                           row_budgets=torch.tensor([1, 3]))

    assert criterion(torch.ones((2, 3), dtype=torch.long), None) is False
    assert criterion(torch.ones((2, 5), dtype=torch.long), None) is True
