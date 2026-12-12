# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""v1 regression tests for SegKI cache keyword normalization (Transformers >= 5.24)."""

import copy
import inspect
from types import SimpleNamespace

import pytest
import torch

from deepspeed.module_inject.segment_ki import _fused_gdn_forward, install_fused_norm


class _StubNorm(torch.nn.Module):

    def __init__(self, hidden_size: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(hidden_size, dtype=torch.bfloat16))
        self.eps = 1e-6

    def forward(self, x):
        return x


class _StubFusedNormOp:

    def __init__(self):
        self.calls = 0

    def fused_add_norm(self, residual, delta, weight, eps):
        self.calls += 1
        residual.add_(delta)
        x = residual.float()
        var = x.pow(2).mean(-1, keepdim=True)
        return (x * torch.rsqrt(var + eps) * weight.float()).to(residual.dtype)


class _StrictCacheSelfAttn(torch.nn.Module):
    """Native Transformers >= 5.24 style attention accepting only `cache=` (no `past_key_values=`)."""

    def __init__(self):
        super().__init__()
        self.received_caches = []

    def forward(self, hidden_states, position_embeddings, attention_mask=None, position_ids=None, cache=None):
        self.received_caches.append(cache)
        return hidden_states, None


class _StrictCacheLinearAttn(torch.nn.Module):
    """Native Transformers >= 5.24 style linear attention accepting only `cache=` (no `cache_params=`)."""

    def __init__(self):
        super().__init__()
        self.received_caches = []

    def forward(self, hidden_states, cache=None, attention_mask=None):
        self.received_caches.append(cache)
        return hidden_states


class _LegacySelfAttn(torch.nn.Module):
    """Transformers < 5.24 style attention accepting only `past_key_values=`."""

    def __init__(self):
        super().__init__()
        self.received_caches = []

    def forward(self,
                hidden_states,
                position_embeddings,
                attention_mask=None,
                position_ids=None,
                past_key_values=None):
        self.received_caches.append(past_key_values)
        return hidden_states, None


class _LegacyLinearAttn(torch.nn.Module):
    """Transformers < 5.24 style linear attention accepting only `cache_params=`."""

    def __init__(self):
        super().__init__()
        self.received_caches = []

    def forward(self, hidden_states, cache_params=None, attention_mask=None):
        self.received_caches.append(cache_params)
        return hidden_states


class _StubDecoderLayer(torch.nn.Module):

    def __init__(self, block_type: str, child: torch.nn.Module, hidden_size: int = 16, strict_cache_kw: bool = True):
        super().__init__()
        self.block_type = block_type
        self.strict_cache_kw = strict_cache_kw
        self.input_layernorm = _StubNorm(hidden_size)
        self.post_attention_layernorm = _StubNorm(hidden_size)
        self.mlp = torch.nn.Identity()
        if block_type == "linear_attention":
            self.linear_attn = child
        else:
            self.self_attn = child
        self.fallback_caches = []

    def forward(self, hidden_states, position_embeddings, attention_mask=None, position_ids=None, cache=None):
        self.fallback_caches.append(cache)
        return hidden_states


@pytest.mark.parametrize("block_type,child_cls", [
    ("full_attention", _StrictCacheSelfAttn),
    ("linear_attention", _StrictCacheLinearAttn),
])
def test_fused_norm_preserves_cache_kwarg_for_native_v524_children(block_type, child_cls):
    """When child attention stays native on Transformers >= 5.24, fused decode must pass `cache=`."""
    child = child_cls()
    layer = _StubDecoderLayer(block_type=block_type, child=child)
    op = _StubFusedNormOp()
    assert install_fused_norm(layer, op) == 1

    sentinel_cache = object()
    x_decode = torch.randn(1, 1, 16, dtype=torch.bfloat16)
    x_prefill = torch.randn(1, 4, 16, dtype=torch.bfloat16)
    pos_emb = (torch.ones(1, 1, 16), torch.zeros(1, 1, 16))

    with torch.no_grad():
        layer(x_prefill, pos_emb, cache=sentinel_cache)
        layer(x_decode, pos_emb, cache=sentinel_cache)
        # Positional cache argument must also forward via `cache=` to native v5.24 children.
        layer(x_decode, pos_emb, None, None, sentinel_cache)

    assert op.calls == 2
    assert layer.fallback_caches == [sentinel_cache]
    assert child.received_caches == [sentinel_cache, sentinel_cache]


@pytest.mark.parametrize("block_type,child_cls", [
    ("full_attention", _LegacySelfAttn),
    ("linear_attention", _LegacyLinearAttn),
])
def test_fused_norm_preserves_legacy_cache_kwarg_for_pre_v524_children(block_type, child_cls):
    """Legacy native children expecting `past_key_values=` / `cache_params=` continue receiving them."""
    child = child_cls()
    layer = _StubDecoderLayer(block_type=block_type, child=child, strict_cache_kw=False)
    op = _StubFusedNormOp()
    assert install_fused_norm(layer, op) == 1

    sentinel_cache = object()
    x_decode = torch.randn(1, 1, 16, dtype=torch.bfloat16)
    pos_emb = (torch.ones(1, 1, 16), torch.zeros(1, 1, 16))

    with torch.no_grad():
        layer(x_decode, pos_emb, past_key_values=sentinel_cache)

    assert op.calls == 1
    assert child.received_caches == [sentinel_cache]


def test_fused_norm_qwen3_5_native_child_matches_reference():
    """Real Qwen3_5ForCausalLM with install_fused_norm alone must match unpatched forward across prefill + decode."""
    pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    from transformers.cache_utils import DynamicCache

    cfg = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["full_attention"],
        num_hidden_layers=1,
    )
    torch.manual_seed(7)
    model = Qwen3_5ForCausalLM(cfg).bfloat16().eval()
    ref_model = copy.deepcopy(model)
    op = _StubFusedNormOp()
    assert install_fused_norm(model, op) == 1

    prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    tok = torch.tensor([[5]], dtype=torch.long)
    cache_patched = DynamicCache(config=cfg)
    cache_ref = DynamicCache(config=cfg)

    with torch.no_grad():
        out_p1 = model(input_ids=prompt, past_key_values=cache_patched, use_cache=True)
        out_r1 = ref_model(input_ids=prompt, past_key_values=cache_ref, use_cache=True)
        out_p2 = model(input_ids=tok, past_key_values=cache_patched, use_cache=True)
        out_r2 = ref_model(input_ids=tok, past_key_values=cache_ref, use_cache=True)

    assert op.calls == 1
    assert cache_patched.get_seq_length(0) == cache_ref.get_seq_length(0) == 5
    torch.testing.assert_close(out_p1.logits.float(), out_r1.logits.float(), atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_p2.logits.float(), out_r2.logits.float(), atol=2e-2, rtol=2e-2)


def test_fused_gdn_forward_accepts_both_cache_and_cache_params():
    """_fused_gdn_forward must consume `cache=` identically to `cache_params=` without leaking kwargs."""
    pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    cfg = Qwen3_5TextConfig(
        hidden_size=64,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention"],
        num_hidden_layers=1,
    )
    torch.manual_seed(0)
    gdn = Qwen3_5GatedDeltaNet(cfg, layer_idx=0).eval()

    class _DummyGDNCache:

        def __init__(self, conv_dim, d_conv, bsz, n_v_heads, k_dim, v_dim):
            self.layers = [
                SimpleNamespace(
                    record_past=False,
                    conv_states=[torch.zeros(bsz, conv_dim, d_conv)],
                    recurrent_states=[torch.zeros(bsz, n_v_heads, k_dim, v_dim)],
                )
            ]
            self.updated_conv = 0
            self.updated_rec = 0
            self._has_prev = False

        def has_previous_state(self, layer_idx=0):
            return self._has_prev

        def update_conv_state(self, state, layer_idx, conv_kernel_size=4):
            self.updated_conv += 1
            self._has_prev = True
            return state

        def update_recurrent_state(self, state, layer_idx):
            self.updated_rec += 1
            self.layers[layer_idx].recurrent_states[0] = state

    gdn._ki_gdn_op = None
    gdn._ki_gdn_conv_fn = lambda x, **kw: x
    gdn._ki_gdn_conv_update = lambda x, s: x
    gdn._ki_gdn_scan = lambda q, k, v, **kw: (v, torch.ones(q.shape[0], q.shape[2], q.shape[3], v.shape[3]))

    x = torch.randn(1, 2, 64)
    c_legacy = _DummyGDNCache(gdn.conv_dim, 4, 1, 4, 16, 16)
    c_new = _DummyGDNCache(gdn.conv_dim, 4, 1, 4, 16, 16)
    with torch.no_grad():
        y_legacy = _fused_gdn_forward(gdn, x, cache_params=c_legacy)
        y_new = _fused_gdn_forward(gdn, x, cache=c_new)

    assert c_legacy.updated_conv == 1 and c_legacy.updated_rec == 1
    assert c_new.updated_conv == 1 and c_new.updated_rec == 1
    assert torch.equal(y_legacy, y_new)


@pytest.mark.parametrize("block_type,child_cls", [
    ("full_attention", _StrictCacheSelfAttn),
    ("linear_attention", _StrictCacheLinearAttn),
])
def test_fused_norm_forwards_falsy_cache_via_child_kwarg(block_type, child_cls):
    """An explicit ``cache=None`` must still reach the child under the child's own keyword."""
    child = child_cls()
    layer = _StubDecoderLayer(block_type=block_type, child=child)
    op = _StubFusedNormOp()
    assert install_fused_norm(layer, op) == 1

    x_decode = torch.randn(1, 1, 16, dtype=torch.bfloat16)
    pos_emb = (torch.ones(1, 1, 16), torch.zeros(1, 1, 16))
    with torch.no_grad():
        layer(x_decode, pos_emb, cache=None)

    assert op.calls == 1
    assert child.received_caches == [None]


@pytest.mark.parametrize("block_type,child_cls,default_kwarg", [
    ("full_attention", _StrictCacheSelfAttn, "past_key_values"),
    ("linear_attention", _StrictCacheLinearAttn, "cache_params"),
])
def test_fused_norm_child_cache_kwarg_is_stable_across_reinstall(block_type, child_cls, default_kwarg):
    """Re-running ``install_fused_norm`` after the child's forward was replaced by a ``**kwargs``
    wrapper must keep the keyword detected from the child's original forward."""
    child = child_cls()
    # Mimic the segment installers: stash the native forward, then swap in a ``**kwargs`` wrapper.
    stash = "_ki_orig_attn_forward" if block_type == "full_attention" else "_ki_orig_gdn_forward"
    setattr(child, stash, child.forward)
    native = child.forward
    child.forward = lambda *args, **kwargs: native(*args, **kwargs)

    layer = _StubDecoderLayer(block_type=block_type, child=child)
    op = _StubFusedNormOp()
    assert install_fused_norm(layer, op) == 1
    assert layer._ki_child_cache_kwarg == "cache"
    assert install_fused_norm(layer, op) == 1
    assert layer._ki_child_cache_kwarg == "cache"

    x_decode = torch.randn(1, 1, 16, dtype=torch.bfloat16)
    pos_emb = (torch.ones(1, 1, 16), torch.zeros(1, 1, 16))
    sentinel = object()
    with torch.no_grad():
        layer(x_decode, pos_emb, cache=sentinel)
    assert child.received_caches == [sentinel]


@pytest.mark.parametrize("block_type,default_kwarg", [
    ("full_attention", "past_key_values"),
    ("linear_attention", "cache_params"),
])
def test_fused_norm_missing_child_falls_back_to_default_kwarg(block_type, default_kwarg):
    layer = _StubDecoderLayer(block_type=block_type, child=None)
    assert install_fused_norm(layer, _StubFusedNormOp()) == 1
    assert layer._ki_child_cache_kwarg == default_kwarg


def test_fused_norm_native_child_grad_enabled_fallback_and_graph_capture():
    """Grad-enabled forwards take the original path after injection; on an accelerator, repeated
    graph-capture rollouts through the fused norm path stay deterministic."""
    pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from types import SimpleNamespace

    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    cfg = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        layer_types=["full_attention"],
        num_hidden_layers=1,
    )
    torch.manual_seed(7)
    model = Qwen3_5ForCausalLM(cfg).bfloat16().train()
    assert install_fused_norm(model, _StubFusedNormOp()) == 1
    ids = torch.randint(5, 100, (2, 6))
    model(input_ids=ids, use_cache=False).logits.float().sum().backward()
    assert model.model.layers[0].post_attention_layernorm.weight.grad is not None

    from deepspeed.accelerator import get_accelerator
    accelerator = get_accelerator()
    builder = accelerator.create_op_builder("FusedGLUBuilder")
    if accelerator.device_name() == "cpu" or builder is None or type(builder).__name__ == "NotImplementedBuilder":
        pytest.skip("graph capture needs an accelerator with the fused GLU op")

    from deepspeed.runtime.rollout.base import RolloutRequest, SamplingConfig
    from deepspeed.runtime.rollout.hybrid_engine_rollout import HybridEngineRollout, HybridEngineRolloutConfig

    device = accelerator.device_name()
    gpu_model = Qwen3_5ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
    rollout = HybridEngineRollout(SimpleNamespace(module=gpu_model), SimpleNamespace(pad_token_id=0,
                                                                                     eos_token_id=None),
                                  HybridEngineRolloutConfig(use_graph_capture=True, use_segki=True))
    prompt = torch.randint(5, 100, (2, 8), device=device)
    req = RolloutRequest(prompt_ids=prompt, prompt_attention_mask=torch.ones_like(prompt))
    sampling = SamplingConfig(max_new_tokens=4, temperature=0.0)
    out1 = rollout.generate(req, sampling)
    assert getattr(gpu_model.model.layers[0], "_ki_norm_op", None) is not None
    out2 = rollout.generate(req, sampling)
    assert torch.equal(out1.input_ids, out2.input_ids)
    rollout.shutdown()


def test_install_gdn_segment_keeps_native_forward_for_cache_kwarg_detection(monkeypatch):
    """After ``_install_gdn_segment`` swaps ``forward``, the child's original signature must stay
    discoverable, so re-detection keeps ``cache`` instead of falling back to ``cache_params``."""
    m5 = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    import deepspeed.module_inject.segment_ki as ki

    cfg = Qwen3_5TextConfig(hidden_size=64,
                            linear_conv_kernel_dim=4,
                            linear_key_head_dim=16,
                            linear_value_head_dim=16,
                            linear_num_key_heads=2,
                            linear_num_value_heads=4,
                            layer_types=["linear_attention"],
                            num_hidden_layers=1)
    gdn = m5.Qwen3_5GatedDeltaNet(cfg, layer_idx=0)
    if "cache" not in inspect.signature(gdn.forward).parameters:
        pytest.skip("native GatedDeltaNet.forward does not take `cache=` on this Transformers version")

    monkeypatch.setattr(m5, "causal_conv1d_update", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(m5, "causal_conv1d_fn", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(ki, "_load_native_op", lambda: object())
    seg = ki.GDNSegment(parent=gdn,
                        in_proj_qkv=gdn.in_proj_qkv,
                        in_proj_z=gdn.in_proj_z,
                        in_proj_b=gdn.in_proj_b,
                        in_proj_a=gdn.in_proj_a)
    assert ki._install_gdn_segment(seg)
    assert ki._detect_child_cache_kwarg(gdn, "cache_params") == "cache"
    assert ki._install_gdn_segment(seg)
    assert ki._detect_child_cache_kwarg(gdn, "cache_params") == "cache"
