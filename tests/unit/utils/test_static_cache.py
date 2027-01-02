# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import pytest
import torch

from deepspeed.accelerator import get_accelerator
from deepspeed.utils.static_cache import DeepSpeedStaticCache, DeepSpeedStaticLayer


def test_dense_static_cache_decode_replay_hooks_are_noops():
    config = type("Config", (), {"num_hidden_layers": 1, "num_attention_heads": 1, "hidden_size": 2})()
    cache = DeepSpeedStaticCache(config, batch_size=1, max_cache_len=4, device="cpu", dtype=torch.float32)

    assert cache.graph_signature_extra() == ()
    assert cache.supports_prepare_decode_replay is False
    assert cache.supports_graph_metadata_hook is False
    assert cache.supports_fused_decode_step is True
    assert cache.prepare_decode_replay(object()) is None
    assert cache.update_graph_metadata(torch.tensor([1], dtype=torch.long)) is None


@pytest.mark.parametrize("position, expected", [(None, 0), (0, 0), (3, 3), ([1, 3, -1], 3)])
def test_static_cache_query_offset_precedes_current_write(position, expected):
    config = type("Config", (), {"num_hidden_layers": 2, "num_attention_heads": 1, "hidden_size": 2})()
    cache = DeepSpeedStaticCache(config, batch_size=3, max_cache_len=6, device="cpu", dtype=torch.float32)
    if position is not None:
        cache.set_write_position(torch.tensor(position, dtype=torch.long))

    for layer_idx in range(2):
        assert cache.get_query_offset(layer_idx) == expected
        if position is not None:
            assert cache.get_seq_length(layer_idx) == expected + 1
    assert cache.get_query_offset(2) == 0


@pytest.mark.parametrize("position, allowed", [
    (None, [[1, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0]]),
    (2, [[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0]]),
    ([1, 3], [[1, 1, 1, 1, 0, 0]]),
])
def test_static_cache_query_offset_builds_native_causal_mask(position, allowed):
    from transformers import LlamaConfig
    from transformers.cache_utils import Cache

    if not hasattr(Cache, "get_query_offset"):
        pytest.skip("requires Transformers cache query-offset API")

    from transformers.masking_utils import create_causal_mask

    config = LlamaConfig(num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1, hidden_size=2)
    config._attn_implementation = "eager"
    cache = DeepSpeedStaticCache(config, batch_size=2, max_cache_len=6, device="cpu", dtype=torch.float32)
    if position is not None:
        cache.set_write_position(torch.tensor(position, dtype=torch.long))

    mask = create_causal_mask(config, torch.zeros((2, len(allowed), 2)), attention_mask=None, past_key_values=cache)

    expected = torch.tensor(allowed, dtype=torch.bool).expand(2, 1, -1, -1)
    assert torch.equal(mask == 0, expected)


def test_static_cache_query_offset_supports_graph_replay():
    accelerator = get_accelerator()
    graph = accelerator.create_graph()
    if graph is None:
        pytest.skip("requires graph capture")

    config = type("Config", (), {"num_hidden_layers": 1})()
    cache = DeepSpeedStaticCache(config, max_cache_len=6)
    positions = torch.tensor([1, 2], device=accelerator.device_name())
    cache.set_write_position(positions)
    with accelerator.capture_to_graph(graph):
        allowed = torch.arange(6, device=positions.device) <= cache.get_query_offset()

    positions.copy_(torch.tensor([3, 4], device=positions.device))
    accelerator.replay_graph(graph)

    assert allowed.tolist() == [True, True, True, True, True, False]


def test_static_layer_supports_per_row_decode_positions():
    layer = DeepSpeedStaticLayer(max_cache_len=4)
    keys = torch.zeros((2, 1, 1, 2))
    values = torch.zeros_like(keys)
    layer.lazy_initialization(keys, values)
    layer.set_write_position(torch.tensor([1, 3], dtype=torch.long))

    keys[:, :, 0, :] = torch.tensor([[[2.0, 2.0]], [[4.0, 4.0]]])
    values.copy_(keys * 10)
    layer.update(keys, values)

    assert layer.keys[0, 0, 1].tolist() == [2.0, 2.0]
    assert layer.keys[1, 0, 3].tolist() == [4.0, 4.0]
    # transformers >= 5.20 protocol: seq_length counts the slot being
    # written (write_position + 1); position math uses get_query_offset()
    assert torch.equal(layer.get_seq_length(), torch.tensor([2, 4]))


def test_static_layer_per_row_positions_support_graph_replay():
    accelerator = get_accelerator()
    graph = accelerator.create_graph()
    if graph is None:
        pytest.skip("requires graph capture")

    device = accelerator.device_name()
    layer = DeepSpeedStaticLayer(max_cache_len=4)
    keys = torch.ones((2, 1, 1, 2), device=device)
    values = keys * 10
    positions = torch.tensor([0, 1], dtype=torch.long, device=device)
    layer.set_write_position(positions)
    stream = accelerator.Stream()
    stream.wait_stream(accelerator.current_stream())
    with accelerator.stream(stream):
        layer.update(keys, values)
    accelerator.current_stream().wait_stream(stream)

    with accelerator.capture_to_graph(graph):
        layer.update(keys, values)

    positions.copy_(torch.tensor([2, 3], dtype=torch.long, device=device))
    keys.fill_(2)
    values.fill_(20)
    accelerator.replay_graph(graph)

    assert layer.keys[0, 0, 2].tolist() == [2.0, 2.0]
    assert layer.keys[1, 0, 3].tolist() == [2.0, 2.0]
    assert layer.values[0, 0, 2].tolist() == [20.0, 20.0]
    assert layer.values[1, 0, 3].tolist() == [20.0, 20.0]


@pytest.mark.parametrize("position", [-1, 4])
def test_static_layer_rejects_out_of_bounds_per_row_positions(position):
    layer = DeepSpeedStaticLayer(max_cache_len=4)
    keys = torch.zeros((1, 1, 1, 2))
    layer.set_write_position(torch.tensor([position], dtype=torch.long))
    with pytest.raises(ValueError, match="within the cache bounds"):
        layer.update(keys, keys)


def test_static_cache_compact_preserves_rows_and_positions():
    config = type("Config", (), {"num_hidden_layers": 1, "num_attention_heads": 1, "hidden_size": 2})()
    cache = DeepSpeedStaticCache(config=config,
                                 batch_size=3,
                                 max_cache_len=4,
                                 device=torch.device("cpu"),
                                 dtype=torch.float32)
    cache.set_write_position(torch.tensor([1, 2, 3], dtype=torch.long))
    layer = cache.layers[0]
    layer.keys[:, 0, 0, :] = torch.tensor([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]])
    layer.values.copy_(layer.keys)

    cache.compact(torch.tensor([2, 0], dtype=torch.long))

    assert layer.keys[:2, 0, 0, 0].tolist() == [30.0, 10.0]
    assert cache.get_seq_length().item() == 4
    assert layer.keys[2].abs().sum().item() == 0


def test_static_cache_compact_identity_keeps_active_rows_and_clears_tail():
    config = type("Config", (), {"num_hidden_layers": 1, "num_attention_heads": 1, "hidden_size": 2})()
    cache = DeepSpeedStaticCache(config=config,
                                 batch_size=3,
                                 max_cache_len=4,
                                 device=torch.device("cpu"),
                                 dtype=torch.float32)
    cache.set_write_position(torch.tensor([1, 2, 3], dtype=torch.long))
    layer = cache.layers[0]
    layer.keys[:, 0, 0, :] = torch.tensor([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]])
    layer.values.copy_(layer.keys)

    cache.compact(torch.tensor([0, 1], dtype=torch.long))

    assert layer.keys[:2, 0, 0, 0].tolist() == [10.0, 20.0]
    # cleared rows reset to -1 (the empty-row marker used at cache init)
    assert layer.get_seq_length().tolist() == [2, 3, 0]
    assert layer.keys[2].abs().sum().item() == 0


def test_static_cache_trim_left_shifts_values_and_clears_tail():
    config = type("Config", (), {"num_hidden_layers": 1, "num_attention_heads": 1, "hidden_size": 1})()
    cache = DeepSpeedStaticCache(config=config,
                                 batch_size=1,
                                 max_cache_len=4,
                                 device=torch.device("cpu"),
                                 dtype=torch.float32)
    layer = cache.layers[0]
    layer.keys[0, 0, :, 0] = torch.tensor([0.0, 1.0, 2.0, 3.0])
    layer.values.copy_(layer.keys)

    cache.trim_left(1)

    assert layer.keys[0, 0, :, 0].tolist() == [1.0, 2.0, 3.0, 0.0]
    assert layer.values[0, 0, :, 0].tolist() == [1.0, 2.0, 3.0, 0.0]


def test_static_layer_rejects_mismatched_per_row_positions():
    layer = DeepSpeedStaticLayer(max_cache_len=4)
    keys = torch.zeros((2, 1, 1, 2))
    layer.lazy_initialization(keys, keys)
    layer.set_write_position(torch.tensor([1], dtype=torch.long))
    with pytest.raises(ValueError, match="cover the active batch size"):
        layer.update(keys, keys)


def test_static_layer_accepts_active_prefix_of_cache_rows():
    layer = DeepSpeedStaticLayer(max_cache_len=4)
    keys = torch.zeros((3, 1, 1, 2))
    layer.lazy_initialization(keys, keys)
    layer.set_write_position(torch.tensor([1, 2, -1], dtype=torch.long))
    active_keys = torch.ones((2, 1, 1, 2))

    layer.update(active_keys, active_keys)

    assert layer.keys[:2, 0, 1:3].sum().item() == 4


def test_hybrid_cache_exposes_hf_gdn_protocol():
    """HF >= 5.19 GDN forwards fetch state through get_conv_state/
    get_recurrent_state and branch on is_recording_past — the top-level
    cache must delegate these to the bound hybrid slots. A regression here
    crashes every graph-capture rollout that leaves use_segki off."""
    from types import SimpleNamespace

    config = type(
        "Config", (), {
            "num_hidden_layers": 2,
            "num_attention_heads": 1,
            "hidden_size": 2,
            "layer_types": ["linear_attention", "full_attention"],
        })()
    cache = DeepSpeedStaticCache(config=config, batch_size=1, max_cache_len=4, device="cpu", dtype=torch.float32)
    conv = torch.zeros(1)
    rec = torch.zeros(1, 2)
    slot = SimpleNamespace(conv_states={0: conv},
                           recurrent_states={0: rec},
                           is_recording_past=lambda state_idx=0: False)
    cache.layers[0].bind(slot)

    assert cache.get_conv_state(0) is conv
    assert cache.get_recurrent_state(0) is rec
    assert cache.is_recording_past(0) is False
    # KV layers carry no GDN notion; the behavioral query answers False
    # instead of raising so generic per-layer probing stays safe.
    assert cache.is_recording_past(1) is False


def test_static_cache_memory_skips_layers_without_kv():
    config = type("Config", (), {"num_hidden_layers": 2})()
    cache = DeepSpeedStaticCache(config, max_cache_len=4)
    keys = torch.zeros((2, 3, 1, 5), dtype=torch.float16)
    values = torch.zeros((2, 3, 1, 7), dtype=torch.float16)
    cache.layers[0].lazy_initialization(keys, values, max_batch_size=4)

    # Only layer 0 holds KV: 4 rows x 3 heads x 4 positions x (5 key + 7 value dims) x 2 bytes.
    assert cache.memory_bytes() == 4 * 3 * 4 * (5 + 7) * 2


@pytest.mark.parametrize("per_row_decode", [False, True])
def test_static_layer_accepts_values_in_a_different_dtype_than_keys(per_row_decode):
    # Under autocast, rotary embeddings promote bf16 key projections to fp32 while the value
    # projections stay bf16, so one update carries keys and values of different dtypes (#9102).
    layer = DeepSpeedStaticLayer(max_cache_len=4)
    seq_len = 1 if per_row_decode else 3
    keys = torch.randn((2, 1, seq_len, 2), dtype=torch.float32)
    values = torch.randn((2, 1, seq_len, 2), dtype=torch.bfloat16)
    if per_row_decode:
        layer.lazy_initialization(keys, values)
        layer.set_write_position(torch.tensor([0, 2]))

    cached_keys, cached_values = layer.update(keys, values)

    assert cached_values.dtype == torch.float32
    if per_row_decode:
        written = cached_values[torch.arange(2), :, torch.tensor([0, 2]), :]
        assert torch.equal(written, values[:, :, 0, :].float())
    else:
        assert torch.equal(cached_values[:, :, :seq_len, :], values.float())
        assert torch.equal(cached_keys[:, :, :seq_len, :], keys)


def test_hybrid_cache_trim_left_memory_bytes_and_query_offset():
    config = type(
        "Config", (), {
            "num_hidden_layers": 2,
            "num_attention_heads": 1,
            "hidden_size": 2,
            "layer_types": ["linear_attention", "full_attention"],
        })()
    cache = DeepSpeedStaticCache(config=config, batch_size=1, max_cache_len=4, device="cpu", dtype=torch.float32)
    cache.set_write_position(torch.tensor(2, dtype=torch.long))
    kv_layer = cache.layers[1]
    kv_layer.keys[0, 0, :, 0] = torch.tensor([0.0, 1.0, 2.0, 3.0])
    kv_layer.values.copy_(kv_layer.keys)

    # Hybrid container methods must handle a leading linear-attention slot without crashing.
    assert cache.memory_bytes() == 1 * 1 * 4 * (2 + 2) * 4
    assert cache.get_query_offset().item() == 2
    assert cache.get_max_cache_shape(0) == 4
    assert cache.get_max_cache_shape(1) == 4


    all_gdn_config = type(
        "Config", (), {
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "hidden_size": 2,
            "layer_types": ["linear_attention"],
        })()
    all_gdn_cache = DeepSpeedStaticCache(config=all_gdn_config, batch_size=1, max_cache_len=4)
    assert all_gdn_cache.get_max_cache_shape(0) == 0

    cache.trim_left(1)
    assert kv_layer.keys[0, 0, :, 0].tolist() == [1.0, 2.0, 3.0, 0.0]
    assert kv_layer.values[0, 0, :, 0].tolist() == [1.0, 2.0, 3.0, 0.0]


def test_static_cache_compact_and_trim_left_handle_uninitialized_cache():
    config = type("Config", (), {"num_hidden_layers": 1, "num_attention_heads": 1, "hidden_size": 2})()
    cache = DeepSpeedStaticCache(config=config, max_cache_len=4)

    cache.compact(torch.tensor([0], dtype=torch.long))
    with pytest.raises(ValueError, match="out-of-range"):
        cache.compact(torch.tensor([-1], dtype=torch.long))
    with pytest.raises(ValueError, match="duplicates"):
        cache.compact(torch.tensor([0, 0], dtype=torch.long))
    cache.trim_left(1)
    assert not cache.layers[0].is_initialized


def test_static_cache_query_offset_and_seq_length_clamp_after_empty_compact():
    config = type("Config", (), {"num_hidden_layers": 1, "num_attention_heads": 1, "hidden_size": 2})()
    cache = DeepSpeedStaticCache(config=config,
                                 batch_size=2,
                                 max_cache_len=4,
                                 device=torch.device("cpu"),
                                 dtype=torch.float32)
    cache.set_write_position(torch.tensor([1, 2], dtype=torch.long))

    cache.compact(torch.empty(0, dtype=torch.long))

    assert cache.get_query_offset().item() == 0
    assert cache.get_seq_length().item() == 0


def test_static_cache_rejects_negative_layer_idx():
    config = type("Config", (), {"num_hidden_layers": 2, "num_attention_heads": 1, "hidden_size": 2})()
    cache = DeepSpeedStaticCache(config=config, batch_size=1, max_cache_len=4, device="cpu", dtype=torch.float32)

    with pytest.raises(IndexError, match="out of range"):
        cache.update(torch.zeros(1, 1, 1, 2), torch.zeros(1, 1, 1, 2), -1)
    with pytest.raises(IndexError, match="out of range"):
        cache.get_conv_state(-1)
    with pytest.raises(IndexError, match="out of range"):
        cache.get_recurrent_state(-1)
    with pytest.raises(IndexError, match="out of range"):
        cache.update_conv_state(torch.zeros(1), -1)
    with pytest.raises(IndexError, match="out of range"):
        cache.update_recurrent_state(torch.zeros(1), -1)
    with pytest.raises(IndexError, match="out of range"):
        cache.is_recording_past(-1)

    assert cache.get_seq_length(-1) == 0
    assert cache.get_query_offset(-1) == 0
    assert cache.get_mask_sizes(1, -1) == (1, 0)
    assert cache.has_previous_state(-1) is False
    assert cache.get_max_cache_shape(-1) == 4
