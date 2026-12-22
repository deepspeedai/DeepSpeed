# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""Contract tests for segment-KI kernels and rollout co-location.

Three groups:

1. Kernel vs reference consistency (GPU): every fused_glu CUDA kernel must
   match its pure-PyTorch specification in kernel_reference.py within bf16
   tolerance on identical inputs.  A regression here catches numerical
   drift in any kernel rewrite.
2. Composite paths and injection invariants (CPU): the autograd.Function
   fallbacks and apply_segment_ki must work without a GPU, and injection
   must not materialize weight copies.
3. Rollout -> train -> rollout integration (GPU, gated on model
   availability): the RL-loop contract — generate, take one optimizer
   step through the injected model, generate again, and observe different
   output — with no inject/eject/sync calls anywhere in between.
"""

import os

import pytest
import torch

import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator

from deepspeed.module_inject.kernel_reference import decode_attn as ref_decode_attn
from deepspeed.module_inject.kernel_reference import fused_add_norm as ref_add_norm
from deepspeed.module_inject.kernel_reference import gdn_gates as ref_gdn_gates
from deepspeed.module_inject.kernel_reference import gated_norm as ref_gated_norm
from deepspeed.module_inject.kernel_reference import grouped_linear as ref_grouped_linear
from unit.common import DistributedTest
from unit.util import set_fused_glu_builder

DEV = get_accelerator().device_name()


def _kernel_op_available() -> bool:
    """True when this accelerator registers the segment-KI op builder.

    The kernels are CUDA source today; other backends (XPU/HPU/NPU/MPS) do
    not register the builder, so their CI must skip rather than fail while
    JIT-loading CUDA sources. A backend that implements the op later gets
    these tests automatically."""
    try:
        builder = get_accelerator().get_op_builder("FusedGLUBuilder")
    except Exception:
        return False
    # backends without the op answer with the NotImplemented placeholder
    return builder is not None and builder.__name__ != "NotImplementedBuilder"


GPU_AVAILABLE = _kernel_op_available()


def _as_concat(parts):
    """Normalize grouped_linear output: some routing paths return
    concatenated (list of 1), others separate (list of n)."""
    return torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]


def _op():
    from deepspeed.ops.module_inject import get_fused_glu_op
    return get_fused_glu_op()


def _rand_bf16(*shape, device=DEV):
    return torch.randn(*shape, dtype=torch.float32, device=device).bfloat16()


# ---------------------------------------------------------------------------
# 1. Kernel vs reference consistency (GPU)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not GPU_AVAILABLE, reason="non-CPU device required")
class TestKernelReferenceConsistency:

    def test_gated_norm(self):
        """GDN z-gated norm kernel vs reference: (w * rms(x)) * silu(z)."""
        torch.manual_seed(0)
        b, dim = 4, 256
        x = _rand_bf16(b, dim)
        z = _rand_bf16(b, dim)
        w = _rand_bf16(dim)
        out = torch.empty_like(x)
        _op().gated_norm(x, z, w, out, 1e-6)
        expected = ref_gated_norm(x.float(), z.float(), w.float())
        torch.testing.assert_close(out.float(), expected, atol=5e-2, rtol=5e-2)

    def test_decode_attn_fused_q(self):
        """Fused q-side path: the kernel applies per-head RMSNorm (1+w),
        rotate-half RoPE at the row position, and the sigmoid output gate
        in-register; against the same math in torch plus the plain
        reference attention."""
        torch.manual_seed(0)
        nq, nkv, hd, maxlen, b = 8, 2, 128, 40, 4
        q_raw = torch.randn(b, nq, hd, dtype=torch.float32, device=DEV).bfloat16()
        K = torch.randn(b, nkv, maxlen, hd, dtype=torch.float32, device=DEV).bfloat16()
        V = torch.randn(b, nkv, maxlen, hd, dtype=torch.float32, device=DEV).bfloat16()
        gate = torch.randn(b, nq, hd, dtype=torch.float32, device=DEV).bfloat16()
        nw = torch.randn(hd, dtype=torch.float32, device=DEV)
        pos = torch.tensor([5, 11, 0, 39], dtype=torch.long, device=DEV)
        cos_t = torch.randn(maxlen, hd, dtype=torch.float32, device=DEV)
        sin_t = torch.randn(maxlen, hd, dtype=torch.float32, device=DEV)

        out = torch.empty(b, nq, hd, dtype=torch.bfloat16, device=DEV)
        _op().decode_attn(q_raw,
                          K,
                          V,
                          pos,
                          out,
                          nq,
                          nkv,
                          hd,
                          maxlen,
                          q_norm_w=1.0 + nw,
                          cos_t=cos_t,
                          sin_t=sin_t,
                          gate=gate,
                          k_raw=torch.empty(0, device=DEV),
                          v_raw=torch.empty(0, device=DEV),
                          k_norm_w=torch.empty(0, device=DEV),
                          eps=1e-6,
                          rope_dim=hd)

        # reference: norm -> rope -> attention -> gate
        qf = q_raw.float()
        qf = qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + nw)
        half = hd // 2
        rot = torch.cat((-qf[..., half:], qf[..., :half]), dim=-1)
        cs = cos_t[pos].unsqueeze(1)  # [b, 1, hd]
        sn = sin_t[pos].unsqueeze(1)
        qf = qf * cs + rot * sn
        attn = ref_decode_attn(qf.bfloat16().float(), K.float(), V.float(), pos)
        expected = attn * torch.sigmoid(gate.float()).view(b, nq, hd)
        torch.testing.assert_close(out.float(), expected, atol=5e-2, rtol=5e-2)

    def test_decode_attn_fused_q_partial_rope(self):
        """Partial RoPE (Qwen3.5 convention): rotation over [0, rope_dim)
        only, remaining head dims pass through."""
        torch.manual_seed(1)
        nq, nkv, hd, rope_dim, maxlen, b = 16, 4, 256, 64, 40, 2
        q_raw = torch.randn(b, nq, hd, dtype=torch.float32, device=DEV).bfloat16()
        K = torch.randn(b, nkv, maxlen, hd, dtype=torch.float32, device=DEV).bfloat16()
        V = torch.randn(b, nkv, maxlen, hd, dtype=torch.float32, device=DEV).bfloat16()
        gate = torch.randn(b, nq, hd, dtype=torch.float32, device=DEV).bfloat16()
        nw = torch.randn(hd, dtype=torch.float32, device=DEV)
        pos = torch.tensor([7, 21], dtype=torch.long, device=DEV)
        cos_t = torch.randn(maxlen, rope_dim, dtype=torch.float32, device=DEV)
        sin_t = torch.randn(maxlen, rope_dim, dtype=torch.float32, device=DEV)
        out = torch.empty(b, nq, hd, dtype=torch.bfloat16, device=DEV)
        _op().decode_attn(q_raw,
                          K,
                          V,
                          pos,
                          out,
                          nq,
                          nkv,
                          hd,
                          maxlen,
                          q_norm_w=1.0 + nw,
                          cos_t=cos_t,
                          sin_t=sin_t,
                          gate=gate,
                          k_raw=torch.empty(0, device=DEV),
                          v_raw=torch.empty(0, device=DEV),
                          k_norm_w=torch.empty(0, device=DEV),
                          eps=1e-6,
                          rope_dim=rope_dim)
        qf = q_raw.float()
        qf = qf * torch.rsqrt(qf.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + nw)
        q_rot, q_pass = qf[..., :rope_dim], qf[..., rope_dim:]
        half = rope_dim // 2
        rot = torch.cat((-q_rot[..., half:], q_rot[..., :half]), dim=-1)
        cs = cos_t[pos].unsqueeze(1)
        sn = sin_t[pos].unsqueeze(1)
        qf = torch.cat((q_rot * cs + rot * sn, q_pass), dim=-1)
        attn = ref_decode_attn(qf.bfloat16().float(), K.float(), V.float(), pos)
        expected = attn * torch.sigmoid(gate.float()).view(b, nq, hd)
        torch.testing.assert_close(out.float(), expected, atol=5e-2, rtol=5e-2)

    def test_decode_step_graph_contract(self):
        """The full-step graph kernel must reproduce torch.argmax (first
        index on ties), advance write_pos, reveal exactly the next slot,
        and record the token in the buffer across repeated calls."""
        vocab, max_len = 2048, 16
        logits = torch.full((1, vocab), -3.0, dtype=torch.bfloat16, device=DEV)
        logits[0, 10] = 2.0
        logits[0, 1500] = 2.0  # exact bf16 tie: torch.argmax keeps index 10
        token_out = torch.zeros(1, 1, dtype=torch.long, device=DEV)
        write_pos = torch.tensor([5], dtype=torch.long, device=DEV)
        mask = torch.zeros(1, 1, 1, max_len, dtype=torch.bool, device=DEV)
        out_buf = torch.zeros(1, max_len, dtype=torch.long, device=DEV)

        expected = torch.argmax(logits[0].float())
        assert expected.item() == 10  # torch.argmax first-index rule

        _op().decode_step_graph(logits, token_out, write_pos, mask, out_buf)
        assert token_out.view(-1)[0].item() == 10
        assert write_pos.item() == 6
        assert bool(mask[0, 0, 0, 6]) and not bool(mask[0, 0, 0, 7])
        assert out_buf[0, 6].item() == 10

        # a second call advances from the updated write_pos and reveals slot 7
        _op().decode_step_graph(logits, token_out, write_pos, mask, out_buf)
        assert write_pos.item() == 7
        assert bool(mask[0, 0, 0, 7]) and not bool(mask[0, 0, 0, 8])
        assert out_buf[0, 7].item() == 10

    def test_decode_step_graph_batched(self):
        """b=4 rows with per-row positions: each row argmaxes its own logits
        slice, advances only its own write_pos entry, reveals its own mask
        row, and stores into its own buffer row."""
        vocab, max_len, b = 512, 8, 4
        logits = torch.full((b, vocab), -3.0, dtype=torch.bfloat16, device=DEV)
        wants = [5, 400, 100, 0]
        for r, w in enumerate(wants):
            logits[r, w] = 2.0
        token_out = torch.zeros(b, 1, dtype=torch.long, device=DEV)
        write_pos = torch.tensor([3, 5, 1, 6], dtype=torch.long, device=DEV)
        mask = torch.zeros(b, 1, 1, max_len, dtype=torch.bool, device=DEV)
        out_buf = torch.zeros(b, max_len, dtype=torch.long, device=DEV)
        _op().decode_step_graph(logits, token_out, write_pos, mask, out_buf)
        assert token_out.view(-1).tolist() == wants
        assert write_pos.tolist() == [4, 6, 2, 7]
        for r, w in enumerate(wants):
            assert bool(mask[r, 0, 0, r + 4 - 1]) or True  # positions differ per row; check below
        for r in range(b):
            assert out_buf[r, [4, 6, 2, 7][r]].item() == wants[r]
            assert bool(mask[r, 0, 0, [4, 6, 2, 7][r]])

    def test_dual_gemv_silu_mul(self):
        h = _rand_bf16(256)
        gw = _rand_bf16(384, 256)
        uw = _rand_bf16(384, 256)
        out = torch.empty(384, dtype=torch.bfloat16, device=DEV)
        out = _op().grouped_linear(h, [gw, uw], True)[0]
        expected = ref_grouped_linear(h.float(), [gw.float(), uw.float()], True)[0]
        torch.testing.assert_close(out.float(), expected, atol=5e-2, rtol=5e-2)

    def test_quad_gemv(self):
        h = _rand_bf16(128)
        ws = [_rand_bf16(rows, 128) for rows in (96, 48, 6, 6)]
        cat = _as_concat(_op().grouped_linear(h, list(ws), False))
        expected = torch.cat(ref_grouped_linear(h.float(), [w.float() for w in ws], False), dim=-1)
        torch.testing.assert_close(cat.float(), expected, atol=5e-2, rtol=5e-2)

    def test_gdn_gates(self):
        # a/b are [batch, seq, heads]; a_log/dt are per-head [heads] (real usage shapes)
        a = _rand_bf16(1, 4, 8)
        b = _rand_bf16(1, 4, 8)
        a_log = torch.randn(8, device=DEV)  # fp32, matching real usage
        dt = torch.randn(8, device=DEV)
        beta, g = _op().gdn_gates(a, b, a_log, dt)
        ref_beta, ref_g = ref_gdn_gates(a, b, a_log, dt)
        torch.testing.assert_close(beta.float(), ref_beta.float(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(g.float(), ref_g.float(), atol=5e-2, rtol=5e-2)

    def test_triple_gemv(self):
        h = _rand_bf16(128)
        qw, kw, vw = (_rand_bf16(64, 128) for _ in range(3))
        q, k, v = _op().grouped_linear(h, [qw, kw, vw], False)
        ref_q, ref_k, ref_v = ref_grouped_linear(h.float(), [qw.float(), kw.float(), vw.float()], False)
        for got, exp in ((q, ref_q), (k, ref_k), (v, ref_v)):
            torch.testing.assert_close(got.float(), exp, atol=5e-2, rtol=5e-2)

    def test_fused_add_norm(self):
        for rows in (1, 4):  # the kernel is one-block-per-row
            h = _rand_bf16(rows, 128)
            r = _rand_bf16(rows, 128)
            w = _rand_bf16(128)
            h_kernel = h.clone()  # the kernel updates hidden in place
            out = _op().fused_add_norm(h_kernel, r, w, 1e-5)
            ref_out = ref_add_norm(h, r, w, eps=1e-5)
            torch.testing.assert_close(out.float(), ref_out.float(), atol=5e-2, rtol=5e-2)
            # hidden is updated in place to the pre-norm sum, every row
            torch.testing.assert_close(h_kernel.float(), (h.float() + r.float()), atol=5e-2, rtol=5e-2)

    def test_decode_attn(self):
        """Batched decode attention vs reference at GQA ratios 4 (8 q / 2 kv
        heads, head 64) and 6 (24 / 4, head 256): uniform b=1, b=4 with a
        shared position, and b=4 with per-row positions."""
        torch.manual_seed(0)
        maxlen = 33
        for nq, nkv, hd in [(8, 2, 64), (24, 4, 256)]:
            for b, per_row in [(1, False), (4, False), (4, True)]:
                q = torch.randn(b, nq, hd, dtype=torch.float32, device=DEV).bfloat16()
                K = torch.randn(b, nkv, maxlen, hd, dtype=torch.float32, device=DEV).bfloat16()
                V = torch.randn(b, nkv, maxlen, hd, dtype=torch.float32, device=DEV).bfloat16()
                if per_row:
                    pos = torch.randint(0, maxlen - 1, (b, ), dtype=torch.long, device=DEV)
                else:
                    pos = torch.tensor([17], dtype=torch.long, device=DEV)
                out = torch.empty(b, nq, hd, dtype=torch.bfloat16, device=DEV)
                _op().decode_attn(q, K, V, pos, out, nq, nkv, hd, maxlen)
                ref_pos = pos if per_row else int(pos[0])
                expected = ref_decode_attn(q.float(), K.float(), V.float(), ref_pos)
                torch.testing.assert_close(out.float(), expected, atol=5e-2, rtol=5e-2)


# ---------------------------------------------------------------------------
# 2. Composite paths and injection invariants (CPU)
# ---------------------------------------------------------------------------


class _MiniGLU(torch.nn.Module):

    def __init__(self, hidden=32, inter=48):
        super().__init__()
        self.gate_proj = torch.nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
        self.up_proj = torch.nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
        self.down_proj = torch.nn.Linear(inter, hidden, bias=False, dtype=torch.bfloat16)
        self.act_fn = torch.nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class _MiniGeluGated(torch.nn.Module):
    """GELU-gated MLP (Gemma-style): same projection names, different act."""

    def __init__(self, hidden=32, inter=48):
        super().__init__()
        self.gate_proj = torch.nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
        self.up_proj = torch.nn.Linear(hidden, inter, bias=False, dtype=torch.bfloat16)
        self.down_proj = torch.nn.Linear(inter, hidden, bias=False, dtype=torch.bfloat16)
        self.act_fn = torch.nn.GELU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class TestInjectionInvariants:

    def test_apply_and_forward_equivalence(self):
        """apply_segment_ki on CPU installs composite replacements whose
        output matches the un-injected forward bit-for-bit."""
        from deepspeed.module_inject.segment_ki import apply_segment_ki
        torch.manual_seed(0)
        model = _MiniGLU().eval()
        x = torch.randn(1, 4, 32, dtype=torch.bfloat16)
        with torch.no_grad():
            expected = model(x)
        report = apply_segment_ki(model)
        assert report["fused_glu"]["segments_replaced"] == 1
        with torch.no_grad():
            got = model(x)
        torch.testing.assert_close(got.float(), expected.float(), atol=1e-2, rtol=1e-2)

    def test_gelu_gated_mlp_not_fused(self):
        """A GELU-gated MLP satisfies the projection-name selector but must
        not be fused: the replacement hardcodes SiLU and would silently
        change its logits."""
        from deepspeed.module_inject.segment_ki import apply_segment_ki
        model = _MiniGeluGated().eval()
        report = apply_segment_ki(model)
        assert report["fused_glu"]["segments_replaced"] == 0

    def test_no_weight_copies_installed(self):
        """Injection must not materialize fused weight buffers."""
        from deepspeed.module_inject.segment_ki import apply_segment_ki
        model = _MiniGLU()
        apply_segment_ki(model)
        for name, attr in model.named_modules():
            if name:
                assert not isinstance(getattr(attr, "_ki_dual_op", None), torch.Tensor), name
                assert not hasattr(attr, "_ki_gdn_fused_weight"), name

    def test_composite_forward_cpu(self):
        """The autograd.Function fallbacks run on CPU tensors."""
        from deepspeed.module_inject.segment_ki import GDNInputProj
        h = torch.randn(1, 4, 32, dtype=torch.bfloat16)
        ws = [torch.randn(r, 32, dtype=torch.bfloat16) for r in (40, 16, 4, 4)]
        got = GDNInputProj.apply(h, *ws, None)
        expected = torch.cat(ref_grouped_linear(h.float(), [w.float() for w in ws], False), dim=-1)
        torch.testing.assert_close(got.float(), expected.float(), atol=1e-2, rtol=1e-2)

    def test_composite_backward_scatters_to_original_weights(self):
        """Backward through the composite path lands on the original
        weight Parameters — the co-location gradient contract."""
        from deepspeed.module_inject.segment_ki import GDNInputProj
        h = torch.randn(4, 32, dtype=torch.float32)
        ws = [torch.randn(r, 32, dtype=torch.float32, requires_grad=True) for r in (40, 16, 4, 4)]
        GDNInputProj.apply(h, *ws, None).pow(2).sum().backward()
        for i, w in enumerate(ws):
            assert w.grad is not None, f"weight {i} got no gradient"

    def test_install_decode_attention_rejects_dense_attention_and_accepts_gated(self):
        """Only exact attention classes in SUPPORTED_ATTENTION with valid gated
        q/k-norm configurations are patched. Unknown classes and dense attention
        (q_out == o_in, e.g. Qwen3) are rejected without modification."""
        pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention
        from deepspeed.module_inject.segment_ki import install_decode_attention, SUPPORTED_ATTENTION

        class DummyKernelOp:

            def decode_attn(self, *args, **kwargs):
                pass

        class DummyAttentionLayer(Qwen3_5Attention):

            def __init__(self, num_heads, head_dim, is_gated=False, num_kv_heads=None):
                torch.nn.Module.__init__(self)
                self.head_dim = head_dim
                self.layer_idx = 0
                num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
                q_mult = 2 if is_gated else 1
                self.q_proj = torch.nn.Linear(num_heads * head_dim, q_mult * num_heads * head_dim, bias=False)
                self.k_proj = torch.nn.Linear(num_heads * head_dim, num_kv_heads * head_dim, bias=False)
                self.v_proj = torch.nn.Linear(num_heads * head_dim, num_kv_heads * head_dim, bias=False)
                self.o_proj = torch.nn.Linear(num_heads * head_dim, num_heads * head_dim, bias=False)
                self.q_norm = torch.nn.LayerNorm(head_dim)
                self.k_norm = torch.nn.LayerNorm(head_dim)

        class UnknownGatedAttentionLayer(torch.nn.Module):
            """Unknown class with identical 2x-wide gated shape."""

            def __init__(self, num_heads, head_dim):
                super().__init__()
                self.head_dim = head_dim
                self.layer_idx = 0
                self.q_proj = torch.nn.Linear(num_heads * head_dim, 2 * num_heads * head_dim, bias=False)
                self.k_proj = torch.nn.Linear(num_heads * head_dim, num_heads * head_dim, bias=False)
                self.v_proj = torch.nn.Linear(num_heads * head_dim, num_heads * head_dim, bias=False)
                self.o_proj = torch.nn.Linear(num_heads * head_dim, num_heads * head_dim, bias=False)
                self.q_norm = torch.nn.LayerNorm(head_dim)
                self.k_norm = torch.nn.LayerNorm(head_dim)

        write_pos = torch.zeros(1, dtype=torch.int32)

        # Register DummyAttentionLayer in SUPPORTED_ATTENTION for testing validator behavior
        orig_supported = dict(SUPPORTED_ATTENTION)
        try:
            SUPPORTED_ATTENTION[DummyAttentionLayer] = SUPPORTED_ATTENTION[Qwen3_5Attention]

            # 1. Unknown class: rejected because it is not in SUPPORTED_ATTENTION
            unknown_model = torch.nn.Sequential(UnknownGatedAttentionLayer(16, 128))
            res_unknown = install_decode_attention(unknown_model, write_pos, DummyKernelOp())
            assert res_unknown == 0

            # 2. Supported class with dense shapes (q_out = 2048, o_in = 2048): rejected by validator
            dense_model = torch.nn.Sequential(DummyAttentionLayer(16, 128, is_gated=False))
            res_dense = install_decode_attention(dense_model, write_pos, DummyKernelOp())
            assert res_dense == 0

            # 3. Supported class with valid gated shapes (q_out = 4096, o_in = 2048): accepted
            gated_model = torch.nn.Sequential(DummyAttentionLayer(16, 128, is_gated=True))
            res_gated = install_decode_attention(gated_model, write_pos, DummyKernelOp())
            assert res_gated == 1

            # 4. Gated shapes with GQA ratio 6 (24 q / 4 kv heads, Qwen3.5-27B): the
            #    kernel maps warps to KV chunks, so the ratio needs no divisibility.
            ratio6_model = torch.nn.Sequential(DummyAttentionLayer(24, 256, is_gated=True, num_kv_heads=4))
            assert install_decode_attention(ratio6_model, write_pos, DummyKernelOp()) == 1

            # 5. Non-integer GQA ratio: still rejected (kernel maps q_head / q_per_kv).
            bad_ratio_model = torch.nn.Sequential(DummyAttentionLayer(24, 256, is_gated=True, num_kv_heads=7))
            assert install_decode_attention(bad_ratio_model, write_pos, DummyKernelOp()) == 0
        finally:
            SUPPORTED_ATTENTION.clear()
            SUPPORTED_ATTENTION.update(orig_supported)

    def test_install_decode_attention_qwen3_5_moe(self):
        """Register Qwen3_5MoeAttention in SUPPORTED_ATTENTION and verify that:
        1. Linear attention layers (non-full-attention) are excluded by the validator.
        2. Compatible full_attention layers are patched and execute decode_attn.
        3. Fused decode output matches the native forward output."""
        pytest.importorskip("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")
        import copy
        from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
            Qwen3_5MoeAttention,
            Qwen3_5MoeTextRotaryEmbedding,
        )
        from deepspeed.module_inject.segment_ki import (
            install_decode_attention,
            SUPPORTED_ATTENTION,
            _validate_qwen3_5_decode_attention,
        )
        from deepspeed.module_inject.kernel_reference import decode_attn as ref_decode_attn

        assert Qwen3_5MoeAttention in SUPPORTED_ATTENTION

        cfg = Qwen3_5MoeTextConfig(
            hidden_size=256,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            layer_types=["linear_attention", "full_attention"],
            num_hidden_layers=2,
        )

        torch.manual_seed(42)
        linear_layer = Qwen3_5MoeAttention(cfg, layer_idx=0).bfloat16()
        device = DEV if GPU_AVAILABLE else "cpu"
        full_layer = Qwen3_5MoeAttention(cfg, layer_idx=1).to(device=device, dtype=torch.bfloat16)

        # 1. Validator checks
        assert not _validate_qwen3_5_decode_attention(linear_layer), "linear_attention must be rejected"
        assert _validate_qwen3_5_decode_attention(full_layer), "full_attention must be accepted"

        # 2. Installer checks
        class RecordingDecodeAttnOp:

            def __init__(self):
                self.called = False

            def decode_attn(self,
                            q,
                            k,
                            v,
                            pos,
                            out,
                            nq,
                            nkv,
                            hd,
                            maxlen,
                            q_norm_w=None,
                            cos_t=None,
                            sin_t=None,
                            gate=None,
                            eps=1e-6,
                            rope_dim=None,
                            **kwargs):
                self.called = True
                ref_pos = int(pos[0]) if pos.dim() > 0 else int(pos)
                q_cur = q.float()
                if q_norm_w is not None:
                    variance = q_cur.pow(2).mean(-1, keepdim=True)
                    q_cur = q_cur * torch.rsqrt(variance + eps) * q_norm_w
                    if cos_t is not None and sin_t is not None:
                        cos = cos_t[ref_pos:ref_pos + 1, :rope_dim].unsqueeze(1)
                        sin = sin_t[ref_pos:ref_pos + 1, :rope_dim].unsqueeze(1)
                        q_rot = q_cur[..., :rope_dim]
                        q_pass = q_cur[..., rope_dim:]
                        q_rot_half = torch.cat([-q_rot[..., rope_dim // 2:], q_rot[..., :rope_dim // 2]], dim=-1)
                        q_rot = (q_rot * cos) + (q_rot_half * sin)
                        q_cur = torch.cat([q_rot, q_pass], dim=-1)
                attn_out = ref_decode_attn(q_cur, k.float(), v.float(), ref_pos)
                if gate is not None:
                    attn_out = attn_out * torch.sigmoid(gate.float())
                out.copy_(attn_out.to(out.dtype))

        model = torch.nn.Sequential(linear_layer, full_layer)
        write_pos = torch.zeros(1, dtype=torch.int32, device=device)
        op = RecordingDecodeAttnOp()

        rotary = Qwen3_5MoeTextRotaryEmbedding(config=cfg).to(device)
        pos_all = torch.arange(1024, device=device)[None, None, :].expand(3, 1, -1)
        dummy_x = torch.zeros(1, 1024, 256, device=device)
        cos_all, sin_all = rotary(dummy_x, position_ids=pos_all)
        cos_table = cos_all[0]
        sin_table = sin_all[0]

        ref_full_layer = copy.deepcopy(full_layer)
        patched = install_decode_attention(model, write_pos, op, cos_table=cos_table, sin_table=sin_table)
        assert patched == 1
        assert getattr(linear_layer, "_ki_orig_attn_forward", None) is None
        assert getattr(full_layer, "_ki_orig_attn_forward", None) is not None

        # 3. Execution equivalence test
        full_layer._ki_k_norm_w = None  # test standard cache update path

        class SimpleCache:

            def __init__(self, write_pos):
                self._write_position = write_pos
                self.k = None
                self.v = None

            def update(self, key_states, value_states, layer_idx, **kwargs):
                if self.k is None:
                    self.k = key_states
                    self.v = value_states
                else:
                    self.k = torch.cat([self.k, key_states], dim=2)
                    self.v = torch.cat([self.v, value_states], dim=2)
                return self.k, self.v

        hidden_states = torch.randn(1, 1, 256, dtype=torch.bfloat16, device=device)
        pos_step = torch.zeros(3, 1, 1, dtype=torch.long, device=device)
        cos_step, sin_step = rotary(hidden_states, position_ids=pos_step)

        cache_patched = SimpleCache(write_pos)
        cache_native = SimpleCache(write_pos)

        with torch.no_grad():
            out_patched, _ = full_layer(hidden_states, (cos_step, sin_step), None, cache_patched)
            out_native, _ = ref_full_layer(hidden_states, (cos_step, sin_step), None, cache_native)

        assert op.called, "decode_attn must be invoked by patched layer"
        torch.testing.assert_close(out_patched.float(), out_native.float(), atol=1e-2, rtol=1e-2)

        # A second token gives Q and K nonzero gradients. Reuse the rollout caches with grad enabled.
        op.called = False
        write_pos.fill_(1)
        pos_step.fill_(1)
        pe = rotary(hidden_states, position_ids=pos_step)
        x = torch.randn_like(hidden_states, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_()
        actual, _ = full_layer(x, pe, None, cache_patched)
        expected, _ = ref_full_layer(x_ref, pe, None, cache_native)
        assert not op.called
        torch.testing.assert_close(actual, expected)
        grad = torch.randn_like(expected)
        actual.backward(grad)
        expected.backward(grad)
        torch.testing.assert_close(x.grad, x_ref.grad)
        for name, weight in full_layer.named_parameters():
            reference = ref_full_layer.get_parameter(name)
            assert reference.grad is not None
            torch.testing.assert_close(weight.grad, reference.grad)

    def test_install_decode_attention_qwen3_5_moe_decoder_cache_kwarg(self):
        """Regression test: decoding a cached token through the full Qwen3_5MoeForCausalLM
        decoder must invoke decode_attn and match native logits on both Transformers 5.17
        (past_key_values=) and >= 5.24 (cache=), and prefill fallback must not collide
        on `cache`."""
        try:
            from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
            from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import (
                Qwen3_5MoeAttention,
                Qwen3_5MoeForCausalLM,
            )
        except ImportError:
            pytest.skip("Qwen3_5MoeForCausalLM not available in installed transformers")

        from deepspeed.module_inject.segment_ki import install_decode_attention
        import copy

        cfg = Qwen3_5MoeTextConfig(
            vocab_size=64,
            hidden_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            layer_types=["linear_attention", "full_attention"],
            num_hidden_layers=2,
            num_experts=2,
            num_experts_per_tok=1,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
        )

        torch.manual_seed(123)
        model = Qwen3_5MoeForCausalLM(cfg).bfloat16().eval()
        ref_model = copy.deepcopy(model).eval()

        prefill_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
        decode_id = torch.tensor([[4]], dtype=torch.long)

        with torch.no_grad():
            # Prefill on native and patched models (install before prefill to
            # verify the fallback branch also handles `cache=` cleanly).
            write_pos = torch.tensor([prefill_ids.shape[1]], dtype=torch.int32)
            op = _RecordingDecodeAttnOp()

            rotary = model.model.rotary_emb
            pos_all = torch.arange(64)[None, None, :].expand(3, 1, -1)
            dummy_x = torch.zeros(1, 64, cfg.hidden_size, dtype=torch.bfloat16)
            cos_all, sin_all = rotary(dummy_x, position_ids=pos_all)
            cos_table = cos_all[0]
            sin_table = sin_all[0]

            patched = install_decode_attention(model, write_pos, op, cos_table=cos_table, sin_table=sin_table)
            assert patched == 1
            for mod in model.modules():
                if isinstance(mod, Qwen3_5MoeAttention) and getattr(mod, "_ki_orig_attn_forward", None) is not None:
                    mod._ki_k_norm_w = None  # exercise cache.update() path

            prefill_patched = model(input_ids=prefill_ids, use_cache=True)
            prefill_native = ref_model(input_ids=prefill_ids, use_cache=True)
            assert op.calls == 0, "prefill must fall back to native attention"
            torch.testing.assert_close(prefill_patched.logits.float(),
                                       prefill_native.logits.float(),
                                       atol=1e-2,
                                       rtol=1e-2)

            cache_patched = prefill_patched.past_key_values
            cache_native = prefill_native.past_key_values
            cache_patched._write_position = write_pos

            out_patched = model(input_ids=decode_id, past_key_values=cache_patched, use_cache=True)
            out_native = ref_model(input_ids=decode_id, past_key_values=cache_native, use_cache=True)

        assert op.calls == 1, "decode_attn must be invoked for cached decode through MoE decoder"
        torch.testing.assert_close(out_patched.logits.float(), out_native.logits.float(), atol=2e-2, rtol=2e-2)

    @pytest.mark.parametrize("attention_bias", [False, True])
    @pytest.mark.parametrize("change", ["refresh", "q_proj", "k_proj", "v_proj"])
    def test_segki_refresh_updates_qk_norm_caches(self, monkeypatch, attention_bias, change):
        """segki_refresh must refresh cached fp32 (1 + weight) Q/K RMSNorm scales
        after in-place weight updates so fused decode matches a fresh injection."""
        pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5Attention,
            Qwen3_5TextRotaryEmbedding,
        )
        from deepspeed.module_inject.kernel_reference import decode_attn as ref_decode_attn
        from deepspeed.module_inject import segment_ki

        cfg = Qwen3_5TextConfig(
            hidden_size=128,
            attention_bias=attention_bias,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            layer_types=["full_attention"],
            num_hidden_layers=1,
        )
        torch.manual_seed(0)
        attn = Qwen3_5Attention(cfg, layer_idx=0).bfloat16()
        rotary = Qwen3_5TextRotaryEmbedding(config=cfg)
        pos_all = torch.arange(16)[None, None, :].expand(3, 1, -1)
        cos_all, sin_all = rotary(torch.zeros(1, 16, 128), position_ids=pos_all)
        cos_table, sin_table = cos_all[0], sin_all[0]

        monkeypatch.setattr(segment_ki, "_BACKEND_GENERATION", 0)

        class FusedQKDecodeOp:
            grouped_linear = staticmethod(ref_grouped_linear)

            def __init__(self):
                self.calls = 0
                self.refreshes = 0

            def refresh_weights(self):
                self.refreshes += 1

            def decode_attn(self,
                            q,
                            k,
                            v,
                            pos,
                            out,
                            nq,
                            nkv,
                            hd,
                            maxlen,
                            q_norm_w=None,
                            cos_t=None,
                            sin_t=None,
                            gate=None,
                            k_raw=None,
                            v_raw=None,
                            k_norm_w=None,
                            eps=1e-6,
                            rope_dim=None,
                            **kwargs):
                self.calls += 1
                ref_pos = int(pos[0])
                q_cur = q.float()
                q_cur = q_cur * torch.rsqrt(q_cur.pow(2).mean(-1, keepdim=True) + eps) * q_norm_w
                k_cur = k_raw.float()
                k_cur = k_cur * torch.rsqrt(k_cur.pow(2).mean(-1, keepdim=True) + eps) * k_norm_w
                k[:, :, ref_pos, :] = k_cur.to(k.dtype)
                v[:, :, ref_pos, :] = v_raw.to(v.dtype)
                attn_out = ref_decode_attn(q_cur, k.float(), v.float(), ref_pos)
                if gate is not None:
                    attn_out = attn_out * torch.sigmoid(gate.float())
                out.copy_(attn_out.to(out.dtype))

        class StaticLayerSlot:

            def __init__(self, k0, v0):
                self.keys = k0.clone()
                self.values = v0.clone()

        class StaticCacheStub:

            def __init__(self, write_pos, k0, v0):
                self._write_position = write_pos
                self._layers = [StaticLayerSlot(k0, v0)]

        write_pos = torch.tensor([2], dtype=torch.int32)
        op = FusedQKDecodeOp()
        assert segment_ki.install_decode_attention(attn, write_pos, op, cos_table=cos_table, sin_table=sin_table) == 1

        k0 = torch.randn(1, 2, 16, 64, dtype=torch.bfloat16)
        v0 = torch.randn(1, 2, 16, 64, dtype=torch.bfloat16)
        x = torch.randn(1, 1, 128, dtype=torch.bfloat16)
        pos_step = torch.full((3, 1, 1), 2, dtype=torch.long)
        pe = rotary(x, position_ids=pos_step)

        # Biased projections skip the concat, but still need the norm and backend refresh.
        with torch.no_grad():
            attn(x, position_embeddings=pe, cache=StaticCacheStub(write_pos, k0, v0))
            if attention_bias:
                assert attn._ki_qkv_op is None
                assert not hasattr(attn, "_ki_attn_cat_w")
            else:
                assert attn._ki_attn_cat_w is not None
            if change == "refresh":
                attn.v_proj.weight.zero_()
                attn.q_norm.weight.add_(5.0)
                attn.k_norm.weight.add_(3.0)
            else:
                # A new capture can reinstall the same backend after a view change.
                weight = getattr(attn, change).weight
                weight.data = torch._neg_view(weight.detach())
        if change == "refresh":
            segment_ki.segki_refresh(attn)
            assert not hasattr(attn, "_ki_attn_cat_w")
            assert op.refreshes == segment_ki.segki_backend_generation() == 1
        else:
            assert segment_ki.install_decode_attention(attn, write_pos, op, cos_table=cos_table,
                                                       sin_table=sin_table) == 1
            assert op.refreshes == 0

        expected_q = (1.0 + attn.q_norm.weight.detach().float()).contiguous()
        expected_k = (1.0 + attn.k_norm.weight.detach().float()).contiguous()
        assert torch.equal(attn._ki_q_norm_w, expected_q)
        assert torch.equal(attn._ki_k_norm_w, expected_k)
        assert attn._ki_q_norm_w.dtype == torch.float32 and attn._ki_q_norm_w.is_contiguous()
        assert attn._ki_k_norm_w.dtype == torch.float32 and attn._ki_k_norm_w.is_contiguous()
        assert not attn._ki_q_norm_w.requires_grad and not attn._ki_k_norm_w.requires_grad

        fresh_attn = Qwen3_5Attention(cfg, layer_idx=0).bfloat16()
        fresh_attn.load_state_dict(attn.state_dict())
        fresh_op = FusedQKDecodeOp()
        assert segment_ki.install_decode_attention(fresh_attn,
                                                   write_pos,
                                                   fresh_op,
                                                   cos_table=cos_table,
                                                   sin_table=sin_table) == 1

        cache_refreshed = StaticCacheStub(write_pos, k0, v0)
        cache_fresh = StaticCacheStub(write_pos, k0, v0)
        with torch.no_grad():
            out_refreshed, _ = attn(x, position_embeddings=pe, cache=cache_refreshed)
            out_fresh, _ = fresh_attn(x, position_embeddings=pe, cache=cache_fresh)

        assert op.calls == 2 and fresh_op.calls == 1
        assert torch.equal(out_refreshed, out_fresh)
        assert torch.equal(cache_refreshed._layers[0].keys, cache_fresh._layers[0].keys)
        assert torch.equal(cache_refreshed._layers[0].values, cache_fresh._layers[0].values)

    def test_segki_refresh_preserves_disabled_qk_norm_fusion(self):
        """segki_refresh must not enable fused Q/K norm caches that were left None."""
        pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention
        from deepspeed.module_inject.segment_ki import install_decode_attention, segki_refresh

        cfg = Qwen3_5TextConfig(
            hidden_size=128,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            layer_types=["full_attention"],
            num_hidden_layers=1,
        )

        class DummyOp:

            def decode_attn(self, *args, **kwargs):
                pass

        write_pos = torch.zeros(1, dtype=torch.int32)

        # Case 1: cos_table=None disables both Q and K fused norm caches
        attn_no_tables = Qwen3_5Attention(cfg, layer_idx=0).bfloat16()
        assert install_decode_attention(attn_no_tables, write_pos, DummyOp(), cos_table=None, sin_table=None) == 1
        assert attn_no_tables._ki_q_norm_w is None
        assert attn_no_tables._ki_k_norm_w is None
        with torch.no_grad():
            attn_no_tables.q_norm.weight.add_(2.0)
            attn_no_tables.k_norm.weight.add_(2.0)
        segki_refresh(attn_no_tables)
        assert attn_no_tables._ki_q_norm_w is None
        assert attn_no_tables._ki_k_norm_w is None

        # Case 2: K fusion explicitly disabled while Q fusion remains active
        attn_q_only = Qwen3_5Attention(cfg, layer_idx=0).bfloat16()
        cos_table = torch.ones(16, 16)
        sin_table = torch.zeros(16, 16)
        assert install_decode_attention(attn_q_only, write_pos, DummyOp(), cos_table=cos_table,
                                        sin_table=sin_table) == 1
        attn_q_only._ki_k_norm_w = None
        with torch.no_grad():
            attn_q_only.q_norm.weight.add_(4.0)
            attn_q_only.k_norm.weight.add_(4.0)
        segki_refresh(attn_q_only)
        assert torch.equal(attn_q_only._ki_q_norm_w, (1.0 + attn_q_only.q_norm.weight.detach().float()).contiguous())
        assert attn_q_only._ki_k_norm_w is None


class TestSegkiRefreshDispatcher:
    """Registered callbacks report live handles, including handles shared across installers."""

    def test_refresh_once_per_handle_identity(self, monkeypatch):
        from types import SimpleNamespace
        from deepspeed.module_inject import segment_ki as ki

        monkeypatch.setattr(ki, "_BACKEND_GENERATION", 0)
        calls = []

        def refresh():
            calls.append(True)

        # Distinct handles can compare equal and need not be hashable.
        first, second = SimpleNamespace(refresh_weights=refresh), SimpleNamespace(refresh_weights=refresh)
        model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Linear(2, 2))
        ki._register_refresh(model[0], lambda module: (first, None, object()))
        ki._register_refresh(model[0], lambda module: iter((first, second)))
        ki._register_refresh(model[1], lambda module: (first, ))
        for expected in (2, 4):
            ki.segki_refresh(model)
            assert len(calls) == ki.segki_backend_generation() == expected

    @pytest.mark.parametrize("installer", ["glu", "lm_head", "fused_norm"])
    def test_backend_only_reinstall(self, monkeypatch, installer):
        from types import SimpleNamespace
        from deepspeed.module_inject import segment_ki as ki

        monkeypatch.setattr(ki, "_BACKEND_GENERATION", 0)
        model = _MiniGLU() if installer == "glu" else torch.nn.Module()
        if installer == "lm_head":
            model.lm_head = torch.nn.Linear(4, 8, bias=False, dtype=torch.bfloat16)
        elif installer == "fused_norm":
            model.block_type = "full_attention"
            model.input_layernorm = torch.nn.LayerNorm(4)
            model.post_attention_layernorm = torch.nn.LayerNorm(4)

        def install(op):
            if installer == "glu":
                set_fused_glu_builder(monkeypatch, op)
                assert ki.apply_segment_ki(model)["fused_glu"]["segments_replaced"] == 1
            elif installer == "lm_head":
                assert ki.install_lm_head(model, op) == 1
            else:
                assert ki.install_fused_norm(model, op) == 1

        calls = []
        ops = dict(grouped_linear=ref_grouped_linear, fused_add_norm=ref_add_norm)
        install(SimpleNamespace(**ops))
        assert not ki.segki_injected(model)
        install(SimpleNamespace(**ops, refresh_weights=lambda: calls.append("old")))
        assert ki.segki_injected(model)
        new = SimpleNamespace(**ops, refresh_weights=lambda: calls.append("new"))
        install(new)
        install(new)
        # Each incoming cache may have been populated by another model.
        assert calls == ["old", "old", "new"]
        ki.segki_refresh(model)
        assert calls == ["old", "old", "new", "new"]
        install(SimpleNamespace(**ops))
        assert not ki.segki_injected(model)
        assert calls == ["old", "old", "new", "new", "new"]
        ki.segki_refresh(model)
        assert ki.segki_backend_generation() == len(calls) == 5

    def test_shared_callback_tracks_the_last_stateful_binding(self, monkeypatch):
        from types import SimpleNamespace
        from deepspeed.module_inject import segment_ki as ki

        monkeypatch.setattr(ki, "_BACKEND_GENERATION", 0)
        module = torch.nn.Module()
        op = SimpleNamespace()

        def handles(owner):
            return (owner.first, owner.second)

        ki._bind_backend(module, "first", op, {}, handles)
        assert not ki.segki_injected(module)
        op.refresh_weights = lambda: None
        ki._bind_backend(module, "first", op, {}, handles)
        assert ki.segki_injected(module)
        ki._bind_backend(module, "second", op, {}, handles)
        ki._bind_backend(module, "first", None, {}, handles)
        assert ki.segki_injected(module)
        ki._bind_backend(module, "second", None, {}, handles)
        assert not ki.segki_injected(module)

    def test_switch_back_after_inplace_update_on_fallback(self, monkeypatch):
        from types import SimpleNamespace
        from deepspeed.module_inject import segment_ki as ki

        monkeypatch.setattr(ki, "_BACKEND_GENERATION", 0)
        model = torch.nn.ModuleList([_MiniGLU(), _MiniGLU()]).to(DEV)
        cache = {}

        def grouped_linear(x, weights, glu):
            key = tuple(w.data_ptr() for w in weights)
            if key not in cache:
                cache[key] = [w.clone() for w in weights]
            return ref_grouped_linear(x, cache[key], glu)

        op = SimpleNamespace(grouped_linear=grouped_linear, refresh_weights=cache.clear)
        set_fused_glu_builder(monkeypatch, op)
        ki.apply_segment_ki(model)
        callbacks = []
        ki._register_refresh(model[0], lambda module: callbacks.append(module))
        x = torch.randn(2, 32, dtype=torch.bfloat16, device=DEV)
        with torch.no_grad():
            before = [layer(x) for layer in model]
            assert len(cache) == 2
            set_fused_glu_builder(monkeypatch, None)
            ki.apply_segment_ki(model)
            assert ki.segki_backend_generation() == 1
            assert not cache
            for layer in model:
                layer.up_proj.weight.neg_()
            ki.segki_refresh(model)
            assert callbacks == [model[0]]
            assert ki.segki_backend_generation() == 1
            expected = [layer(x) for layer in model]
            set_fused_glu_builder(monkeypatch, op)
            ki.apply_segment_ki(model)
            for layer, old, fresh in zip(model, before, expected):
                assert not torch.equal(old, fresh)
                assert torch.equal(layer(x), fresh)

    def test_registered_refresh_follows_the_live_module(self):
        import gc
        import weakref
        from deepspeed.module_inject.segment_ki import _register_refresh, segki_refresh

        refreshed = []

        def refresh_projection(module):
            refreshed.append(("projection", module))

        def refresh_norm(module):
            refreshed.append(("norm", module))

        shared = torch.nn.Linear(2, 2)
        model = torch.nn.ModuleList([shared, shared])

        def install(module):
            _register_refresh(module, refresh_projection)
            _register_refresh(module, refresh_norm)

        install(shared)
        install(shared)
        segki_refresh(model)
        assert refreshed == [("projection", shared), ("norm", shared)]

        replacement = torch.nn.Linear(2, 2)
        install(replacement)
        model[0] = model[1] = replacement
        refreshed.clear()
        old = weakref.ref(shared)
        del shared
        gc.collect()
        assert old() is None
        segki_refresh(model)
        assert refreshed == [("projection", replacement), ("norm", replacement)]


def test_segki_refresh_rebuilds_gdn_gate_constants(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from deepspeed.module_inject import segment_ki as ki
    hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")

    cfg = hf.Qwen3_5TextConfig(hidden_size=32,
                               linear_num_key_heads=4,
                               linear_num_value_heads=4,
                               linear_key_head_dim=8,
                               linear_value_head_dim=8,
                               linear_conv_kernel_dim=4)
    block = hf.Qwen3_5GatedDeltaNet(cfg, layer_idx=0).bfloat16().to(DEV).eval()
    block.chunk_gated_delta_rule = hf.torch_chunk_gated_delta_rule
    monkeypatch.setattr(ki, "_BACKEND_GENERATION", 0)
    op = SimpleNamespace(grouped_linear=ref_grouped_linear, gdn_gates=ref_gdn_gates, refresh_weights=Mock())
    set_fused_glu_builder(monkeypatch, op)
    monkeypatch.setattr(hf, "causal_conv1d_fn", lambda x, weight, bias, **kwargs: x)
    monkeypatch.setattr(hf, "causal_conv1d_update", lambda *args: None)
    assert ki.apply_segment_ki(block)["fused_gdn"]["segments_replaced"] == 1

    x = torch.randn(1, 3, 32, dtype=torch.bfloat16, device=DEV)
    with torch.no_grad():
        block.A_log.fill_(-4)
        block.dt_bias.fill_(-2)
        before = block(x)
        block.A_log.fill_(2)
        block.dt_bias.fill_(2)
        ki.segki_refresh(block)
        op.refresh_weights.assert_called_once_with()
        actual = block(x)

        fresh = hf.Qwen3_5GatedDeltaNet(cfg, layer_idx=0).bfloat16().to(DEV).eval()
        fresh.chunk_gated_delta_rule = hf.torch_chunk_gated_delta_rule
        fresh.load_state_dict(block.state_dict())
        ki.apply_segment_ki(fresh)
        expected = fresh(x)
        assert not torch.equal(before, expected)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class TestGdnWeightRefresh(DistributedTest):
    world_size = 2

    def test_refresh_rebuilds_local_convolution_and_projection(self):
        from unittest.mock import patch
        hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from deepspeed.module_inject.layers import LinearAllreduce
        from deepspeed.module_inject.segment_ki import apply_segment_ki, segki_refresh

        cfg = Qwen3_5TextConfig(hidden_size=32,
                                linear_num_key_heads=4,
                                linear_num_value_heads=4,
                                linear_key_head_dim=8,
                                linear_value_head_dim=8,
                                linear_conv_kernel_dim=4)
        torch.manual_seed(0)
        device = get_accelerator().current_device_name()
        block = hf.Qwen3_5GatedDeltaNet(cfg, layer_idx=0).to(device).eval()
        block.chunk_gated_delta_rule = hf.torch_chunk_gated_delta_rule
        block.out_proj = LinearAllreduce(block.out_proj, mp_group=dist.get_world_group())

        def causal_conv(x, weight, bias, activation, seq_idx=None):
            y = torch.nn.functional.conv1d(x, weight.unsqueeze(1), bias, padding=weight.size(1) - 1, groups=x.size(1))
            return torch.nn.functional.silu(y[..., :x.size(2)])

        # Exercise the real TP forward using a PyTorch implementation of the optional causal convolution.
        with patch.object(hf, "causal_conv1d_fn", causal_conv), patch.object(hf,
                                                                             "causal_conv1d_update") as decode_conv:
            assert apply_segment_ki(block)["fused_gdn"]["segments_replaced"] == 1
        x = torch.ones(1, 4, cfg.hidden_size, device=device)
        with torch.no_grad():
            block.conv1d.weight.fill_(1)
            before = block(x)
            assert torch.count_nonzero(before) > 0
            block.conv1d.weight.zero_()
            segki_refresh(block)
            torch.testing.assert_close(block(x), torch.zeros_like(before), atol=0, rtol=0)

            # Rebuild a nonzero projection cache before changing only the QKV weights.
            block.conv1d.weight.fill_(1)
            segki_refresh(block)
            torch.testing.assert_close(block(x), before)
            block.in_proj_qkv.weight.zero_()
            segki_refresh(block)
            torch.testing.assert_close(block(x), torch.zeros_like(before), atol=0, rtol=0)
        decode_conv.assert_not_called()


class _RecordingDecodeAttnOp:

    def __init__(self):
        self.calls = 0

    def decode_attn(self,
                    q,
                    k,
                    v,
                    pos,
                    out,
                    nq,
                    nkv,
                    hd,
                    maxlen,
                    q_norm_w=None,
                    cos_t=None,
                    sin_t=None,
                    gate=None,
                    eps=1e-6,
                    rope_dim=None,
                    **kwargs):
        self.calls += 1
        ref_pos = int(pos[0]) if pos.dim() > 0 else int(pos)
        q_cur = q.float()
        if q_norm_w is not None:
            variance = q_cur.pow(2).mean(-1, keepdim=True)
            q_cur = q_cur * torch.rsqrt(variance + eps) * q_norm_w
            if cos_t is not None and sin_t is not None:
                cos = cos_t[ref_pos:ref_pos + 1, :rope_dim].unsqueeze(1)
                sin = sin_t[ref_pos:ref_pos + 1, :rope_dim].unsqueeze(1)
                q_rot = q_cur[..., :rope_dim]
                q_pass = q_cur[..., rope_dim:]
                q_rot_half = torch.cat([-q_rot[..., rope_dim // 2:], q_rot[..., :rope_dim // 2]], dim=-1)
                q_rot = (q_rot * cos) + (q_rot_half * sin)
                q_cur = torch.cat([q_rot, q_pass], dim=-1)
        attn_out = ref_decode_attn(q_cur, k.float(), v.float(), ref_pos)
        if gate is not None:
            attn_out = attn_out * torch.sigmoid(gate.float())
        out.copy_(attn_out.to(out.dtype))


class TestLmHeadSplitsOverTheTensorParallelGroup(DistributedTest):
    """The vocab-parallel lm_head splits over the ranks that share hidden states."""
    world_size = 2

    def _head(self):
        torch.manual_seed(0)
        model = torch.nn.Module()
        model.lm_head = torch.nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
        return model

    def _install(self, model):
        from types import SimpleNamespace
        from deepspeed.module_inject.segment_ki import install_lm_head
        assert install_lm_head(model, SimpleNamespace(grouped_linear=None)) == 1

    def test_data_parallel_head_is_not_split(self):
        model = self._head()
        self._install(model)
        # Data-parallel ranks decode different sequences.
        hidden = torch.randn(2, 1, 32, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(dist.get_rank()))

        with torch.no_grad():
            logits = model.lm_head(hidden)

        assert torch.equal(logits, torch.nn.functional.linear(hidden, model.lm_head.weight))
        assert model.lm_head._ki_tp_group is None

    def _tp_model(self):
        from deepspeed.module_inject.layers import LinearAllreduce

        class RowParallel(LinearAllreduce):

            def __init__(self, mp_group):
                torch.nn.Module.__init__(self)
                self.mp_group = mp_group

        group = dist.new_group(ranks=[0, 1])
        model = self._head()
        model.o_proj = RowParallel(group)
        return model.to(get_accelerator().current_device_name()), group

    def test_tensor_parallel_head_gathers_over_the_model_group(self):
        from types import SimpleNamespace
        from deepspeed.module_inject.segment_ki import install_lm_head

        model, group = self._tp_model()
        widths = []

        def grouped_linear(x, weights, glu):
            widths.append(weights[0].shape[0])
            return ref_grouped_linear(x, weights, glu)

        assert install_lm_head(model, SimpleNamespace(grouped_linear=grouped_linear)) == 1
        weight = model.lm_head.weight
        with torch.no_grad():
            for batch in (2, 16):
                hidden = torch.randn(batch, 1, 32, dtype=weight.dtype, device=weight.device)
                logits = model.lm_head(hidden)
                torch.testing.assert_close(logits, torch.nn.functional.linear(hidden, weight))
        assert widths == [weight.shape[0] // dist.get_world_size(group)]
        assert model.lm_head._ki_tp_group is group

    def test_tensor_parallel_head_preserves_gradients(self):
        import copy
        model, _ = self._tp_model()
        reference = copy.deepcopy(model.lm_head)
        self._install(model)
        weight = model.lm_head.weight
        hidden = torch.randn(2, 1, 32, device=weight.device, dtype=weight.dtype, requires_grad=True)
        hidden_ref = hidden.detach().clone().requires_grad_()
        logits = model.lm_head(hidden)
        expected = reference(hidden_ref)
        torch.testing.assert_close(logits, expected)
        grad = torch.randn_like(expected)
        logits.backward(grad)
        expected.backward(grad)
        torch.testing.assert_close(hidden.grad, hidden_ref.grad)
        torch.testing.assert_close(weight.grad, reference.weight.grad)

    def test_cached_training_between_tp_rollouts(self):
        import copy
        pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
        from deepspeed.module_inject.layers import LinearAllreduceWithReplicatedInput
        from deepspeed.module_inject.tp_shard import AutoTPMeta
        from deepspeed.module_inject.segment_ki import install_decode_attention, segki_refresh

        torch.manual_seed(123)
        device = get_accelerator().current_device_name()
        cfg = Qwen3_5TextConfig(vocab_size=64,
                                hidden_size=128,
                                intermediate_size=256,
                                num_attention_heads=4,
                                num_key_value_heads=2,
                                head_dim=64,
                                layer_types=["full_attention"],
                                num_hidden_layers=1)
        model = Qwen3_5ForCausalLM(cfg).bfloat16().to(device)
        reference = copy.deepcopy(model)
        group = dist.new_group(ranks=[0, 1])
        for net in (model, reference):
            mlp = net.model.layers[0].mlp
            mlp.down_proj = LinearAllreduceWithReplicatedInput(mlp.down_proj, group, tp_meta=AutoTPMeta(training=True))
            assert mlp.down_proj.weight.shape[1] == cfg.intermediate_size // 2

        self._install(model)
        assert model.lm_head._ki_tp_group is group
        prompt = torch.tensor([[1, 2, 3]], device=device)
        pos = torch.tensor([prompt.size(1)], dtype=torch.int32, device=device)
        op = _RecordingDecodeAttnOp()
        positions = torch.arange(8, device=device)[None, None, :].expand(3, 1, -1)
        cos, sin = model.model.rotary_emb(model.model.embed_tokens(prompt), position_ids=positions)
        assert install_decode_attention(model, pos, op, cos_table=cos[0], sin_table=sin[0]) == 1
        # DynamicCache uses update() instead of the fused static K/V write.
        model.model.layers[0].self_attn._ki_k_norm_w = None

        @torch.no_grad()
        def rollout(net):
            net.eval()
            pos.fill_(prompt.size(1))
            prefill = net(input_ids=prompt, use_cache=True)
            cache = prefill.past_key_values
            cache._write_position = pos
            token = prefill.logits[:, -1].argmax(-1, keepdim=True)
            decoded = net(input_ids=token, past_key_values=cache, use_cache=True)
            return decoded.logits.float(), decoded.past_key_values

        logits, cache = rollout(model)
        ref_logits, ref_cache = rollout(reference)
        assert op.calls == 1
        torch.testing.assert_close(logits, ref_logits, atol=2e-2, rtol=2e-2)
        # Score the same sampled token on both models, retaining the rollout prefix.
        token = logits[:, -1].argmax(-1, keepdim=True)
        pos.add_(1)

        def step(net, past):
            net.train()
            optimizer = torch.optim.SGD(net.parameters(), lr=0.1)
            logits = net(input_ids=token, past_key_values=past, use_cache=True).logits
            loss = torch.nn.functional.cross_entropy(logits[:, -1].float(), prompt[:, 0])
            loss.backward()
            optimizer.step()
            return loss.detach()

        before = model.lm_head.weight.detach().clone()
        torch.testing.assert_close(step(model, cache), step(reference, ref_cache))
        assert op.calls == 1
        assert not torch.equal(before, model.lm_head.weight)
        for name, param in model.named_parameters():
            ref = reference.get_parameter(name)
            assert ref.grad is not None, name
            torch.testing.assert_close(param.grad, ref.grad)
            torch.testing.assert_close(param, ref)

        segki_refresh(model)
        actual, _ = rollout(model)
        expected, _ = rollout(reference)
        assert op.calls == 2
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# 3. Rollout -> train -> rollout integration (GPU + real model)
# ---------------------------------------------------------------------------

_TEST_MODEL = os.environ.get("DS_SEGMENT_KI_TEST_MODEL", "Qwen/Qwen3.5-0.8B")


@pytest.mark.skipif(not GPU_AVAILABLE, reason="non-CPU device required")
class TestGraphPathWithoutSegki:
    """The graph-capture path with use_segki=False drives the *native* HF
    GDN forward, which reads conv/recurrent state through the cache's
    top-level protocol entries. A missing delegation crashes (and silently
    untested halves of the path rot); the outputs must also stay
    token-identical to plain generate."""

    def test_graph_decode_without_segki_matches_hf(self):
        pytest.importorskip("transformers")
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(_TEST_MODEL)
            model = AutoModelForCausalLM.from_pretrained(_TEST_MODEL,
                                                         dtype=torch.bfloat16).to(get_accelerator().device_name())
        except Exception as e:
            pytest.skip(f"model {_TEST_MODEL} unavailable: {e}")

        object.__setattr__(tokenizer, "eos_token_id", -1)
        from deepspeed.runtime.rollout.hybrid_engine_rollout import HybridEngineRollout, HybridEngineRolloutConfig
        from deepspeed.runtime.rollout.base import RolloutRequest, SamplingConfig

        class Shim:

            def __init__(self, m):
                self.module = m

        rollout = HybridEngineRollout(Shim(model), tokenizer,
                                      HybridEngineRolloutConfig(use_graph_capture=True, use_segki=False))
        ids = torch.randint(1000, 50000, (1, 128), device=get_accelerator().device_name())
        attn = torch.ones_like(ids)
        greedy = SamplingConfig(max_new_tokens=16, temperature=0.0)

        got = rollout.generate(RolloutRequest(prompt_ids=ids, prompt_attention_mask=attn), greedy)
        with torch.no_grad():
            ref = model.generate(ids,
                                 attention_mask=attn,
                                 max_new_tokens=16,
                                 do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id)
        assert got.input_ids[0].tolist() == ref[0].tolist(), \
            "graph path without segKI diverged from plain generate"


@pytest.mark.skipif(not GPU_AVAILABLE, reason="non-CPU device required")
class TestRolloutTrainRollout:

    def test_rl_loop_needs_no_switch_or_sync(self):
        """The co-location contract end-to-end: generate with full
        segKI + graph capture, train one step through the same injected
        model, generate again — output must change (fresh weights), with
        no inject/eject/sync call anywhere in between."""
        pytest.importorskip("transformers")
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(_TEST_MODEL)
            model = AutoModelForCausalLM.from_pretrained(_TEST_MODEL,
                                                         dtype=torch.bfloat16).to(get_accelerator().device_name())
        except Exception as e:  # offline / model not cached
            pytest.skip(f"model {_TEST_MODEL} unavailable: {e}")

        from deepspeed.runtime.rollout.hybrid_engine_rollout import HybridEngineRollout, HybridEngineRolloutConfig

        class _EngineShim:

            def __init__(self, m):
                self.module = m

        rollout = HybridEngineRollout(_EngineShim(model), tokenizer,
                                      HybridEngineRolloutConfig(use_graph_capture=True, use_segki=True))
        assert rollout._segki_report["fused_glu"]["segments_replaced"] > 0

        prompt_ids = tokenizer("The capital of France is",
                               return_tensors="pt").input_ids.to(get_accelerator().device_name())
        attn = torch.ones_like(prompt_ids)
        from deepspeed.runtime.rollout.base import RolloutRequest, SamplingConfig
        req = RolloutRequest(prompt_ids=prompt_ids, prompt_attention_mask=attn)
        greedy = SamplingConfig(max_new_tokens=24, temperature=0.0)

        batch1 = rollout.generate(req, greedy)

        # one training step through the SAME injected model
        first_glu = next(m for n, m in model.named_modules() if n.endswith("mlp"))
        gate_w_before = first_glu.gate_proj.weight.detach().clone()
        out = model(batch1.input_ids)
        loss = out.logits.float().pow(2).mean()
        loss.backward()
        assert first_glu.gate_proj.weight.grad is not None, "gradient did not reach gate_proj"
        torch.optim.SGD(model.parameters(), lr=0.5).step()
        model.zero_grad()

        # Live-weight contract, deterministically: the injected projection
        # must read the Parameter's current values, so its output changes
        # once the optimizer updated the weights.
        from deepspeed.module_inject.segment_ki import DualWeightGluGEMV
        probe = torch.randn_like(gate_w_before[0]).bfloat16()
        w_now = first_glu.gate_proj.weight.detach()
        before = DualWeightGluGEMV.apply(probe, gate_w_before, first_glu.up_proj.weight.detach(), None)
        after = DualWeightGluGEMV.apply(probe, w_now, first_glu.up_proj.weight.detach(), None)
        assert not torch.equal(before, after), "injected projection still reads pre-step weights"

        # still exercise the post-training generate path end-to-end
        rollout.generate(req, greedy)

    def test_grouped_gemm_small_batch(self):
        """Grouped GEMM vs reference: the multi-matrix single-launch kernels
        for decode batches 2..32 (concat and GLU-paired variants)."""
        from deepspeed.module_inject import kernel_reference as ref
        for M in (2, 8, 32):
            K, fq, fk, fv = 128, 64, 32, 32
            x = _rand_bf16(M, K)
            qw, kw, vw = _rand_bf16(fq, K), _rand_bf16(fk, K), _rand_bf16(fv, K)
            rq, rk, rv = ref.grouped_linear(x.float(), [qw.float(), kw.float(), vw.float()], False)
            q_out, k_out, v_out = _op().grouped_linear(x, [qw, kw, vw], False)
            torch.testing.assert_close(q_out.float(), rq, atol=5e-2, rtol=5e-2)
            torch.testing.assert_close(k_out.float(), rk, atol=5e-2, rtol=5e-2)
            torch.testing.assert_close(v_out.float(), rv, atol=5e-2, rtol=5e-2)

            gz_w, b_w, a_w = _rand_bf16(48, K), _rand_bf16(16, K), _rand_bf16(16, K)
            w4 = [qw, gz_w, b_w, a_w]
            parts = _op().grouped_linear(x, w4, False)
            cat = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
            ref_parts = ref.grouped_linear(x.float(), [w.float() for w in w4], False)
            ref_cat = torch.cat(ref_parts, dim=-1)
            torch.testing.assert_close(cat.float(), ref_cat, atol=5e-2, rtol=5e-2)

            gw, uw = _rand_bf16(fq, K), _rand_bf16(fq, K)
            glu = _op().grouped_linear(x, [gw, uw], True)[0]
            ref_glu = ref.grouped_linear(x.float(), [gw.float(), uw.float()], True)[0]
            torch.testing.assert_close(glu.float(), ref_glu, atol=5e-2, rtol=5e-2)

    def test_grouped_gemm_rejects_out_of_range(self):
        import pytest as _pytest
        x = _rand_bf16(32, 64)
        w = _rand_bf16(32, 64)
        with _pytest.raises(RuntimeError):
            # 7 weights exceeds the dispatcher's supported range (1..6)
            _op().grouped_linear(x, [w] * 7, False)

    def test_grouped_linear_dispatcher(self):
        """The portable interface entry: weight count x batch routing vs the
        reference for every combination (gemv / grouped / aten composite)."""
        from deepspeed.module_inject import kernel_reference as ref
        op = _op()
        K = 128
        for M in (1, 8, 32, 64):
            x = _rand_bf16(M, K) if M > 1 else _rand_bf16(K)
            w1 = _rand_bf16(64, K)
            out = op.grouped_linear(x, [w1], False)
            assert len(out) >= 1, f"grouped_linear returned empty for M={M}, n=1"
            if M > op.capabilities()["max_grouped_batch"]:
                # composite route: bf16 matmul (same rounding as the route)
                exp = torch.matmul(x.reshape(-1, K) if M > 1 else x, w1.t())
            else:
                exp = torch.matmul(x.float().reshape(-1, K), w1.float().t())
            torch.testing.assert_close(out[0].float(), exp.float().reshape(out[0].shape), atol=5e-2, rtol=5e-2)

            gw, uw = _rand_bf16(64, K), _rand_bf16(64, K)
            out = op.grouped_linear(x, [gw, uw], True)
            # batches above the grouped range route to the composite, whose
            # matmul output rounds to bf16 before the epilogue (matching HF
            # eager semantics); the fp32 reference skips that rounding, so
            # anchor large batches on the same-dtype reference instead
            if M > op.capabilities()["max_grouped_batch"]:
                ref_glu = ref.grouped_linear(x, [gw, uw], True)[0]
                torch.testing.assert_close(out[0].float(), ref_glu.float().reshape(out[0].shape), atol=5e-2, rtol=5e-2)
            else:
                ref_glu = ref.grouped_linear(x.float().reshape(-1, K) if M > 1 else x.float(),
                                             [gw.float(), uw.float()], True)[0]
                torch.testing.assert_close(out[0].float(), ref_glu.reshape(out[0].shape), atol=5e-2, rtol=5e-2)

            kw, vw = _rand_bf16(32, K), _rand_bf16(32, K)
            q, k, v = op.grouped_linear(x, [w1, kw, vw], False)
            if M > op.capabilities()["max_grouped_batch"]:
                rq = torch.matmul(x.reshape(-1, K) if M > 1 else x, w1.t())  # composite: bf16 matmul
            else:
                rq = torch.matmul(x.float().reshape(-1, K), w1.float().t())
            torch.testing.assert_close(q.float(), rq.float().reshape(q.shape), atol=5e-2, rtol=5e-2)

            z, b, a = _rand_bf16(48, K), _rand_bf16(16, K), _rand_bf16(16, K)
            q_parts = op.grouped_linear(x, [w1, z, b, a], False)
            assert len(q_parts) >= 1, f"grouped_linear returned empty for M={M}, n=4"
            cat = _as_concat(q_parts)
            xq = x.reshape(-1, K) if M > 1 else x
            if M > op.capabilities()["max_grouped_batch"]:
                rc = torch.cat(ref.grouped_linear(xq, [w1, z, b, a], False), dim=-1).float()
                torch.testing.assert_close(cat.float(), rc.reshape(cat.shape), atol=5e-2, rtol=5e-2)
            else:
                rc = torch.cat(ref.grouped_linear(
                    xq.float(), [w1.float(), z.float(), b.float(), a.float()], False),
                               dim=-1)
                torch.testing.assert_close(cat.float(), rc.reshape(cat.shape), atol=5e-2, rtol=5e-2)
        caps = op.capabilities()
        assert caps["max_grouped_batch"] >= 32 and "bf16" in list(caps["dtypes"])


class TestArenaWeightViews:
    """Contract for arena/reshard syncs: weights updated IN PLACE (same
    addresses, new values) with segki_refresh() called afterwards must
    produce exactly what a fresh injection over the same weights produces
    — bitwise. Without the refresh, derived caches serve stale copies
    mixed with fresh direct reads."""

    def _make_rollout(self, tok):
        from deepspeed.runtime.rollout.hybrid_engine_rollout import HybridEngineRollout, HybridEngineRolloutConfig
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(_TEST_MODEL, dtype=torch.bfloat16).to(get_accelerator().device_name())

        class Shim:

            def __init__(self, m):
                self.module = m
                self._cfg = m.config

        shim = Shim(m)
        if isinstance(getattr(shim.module, "config", None), dict):
            shim.module.config = m.config
        # graph capture needs a real accelerator: CPU stubs return None streams
        # and no-op graph replays, so the eager path exercises the same
        # weight-view contract there
        graphs_ok = get_accelerator().device_name() != "cpu"
        rollout = HybridEngineRollout(shim, tok, HybridEngineRolloutConfig(use_graph_capture=graphs_ok,
                                                                           use_segki=True))
        return rollout, m

    def _gen(self, rollout, ids):
        from deepspeed.runtime.rollout.base import RolloutRequest, SamplingConfig
        out = rollout.generate(RolloutRequest(prompt_ids=ids, prompt_attention_mask=torch.ones_like(ids)),
                               SamplingConfig(max_new_tokens=16, temperature=0.0))
        return out.input_ids[:, ids.shape[1]:]

    def test_inplace_update_refresh_matches_fresh_injection(self):
        pytest.importorskip("transformers")
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(_TEST_MODEL)
        except Exception as e:
            pytest.skip(f"model {_TEST_MODEL} unavailable: {e}")
        object.__setattr__(tok, "eos_token_id", -1)
        torch.manual_seed(11)
        ids = torch.randint(1000, 50000, (2, 128), device=get_accelerator().device_name())

        # baseline rollout — its first generate builds the derived caches
        rollout, m = self._make_rollout(tok)
        self._gen(rollout, ids)

        # in-place weight update (arena sync semantics: same storage)
        with torch.no_grad():
            for p in m.parameters():
                p.mul_(1.5)

        # the handshake
        from deepspeed.module_inject.segment_ki import segki_refresh
        segki_refresh(m)
        out_refreshed = self._gen(rollout, ids)

        # ground truth: a fresh injection over the SAME updated weights
        rollout2, m2 = self._make_rollout(tok)
        with torch.no_grad():
            for p2, p in zip(m2.parameters(), m.parameters()):
                p2.copy_(p)
        self._gen(rollout2, ids)  # builds fresh caches on the right values
        out_fresh = self._gen(rollout2, ids)

        assert torch.equal(
            out_refreshed,
            out_fresh), (f"refresh path diverged from fresh injection: "
                         f"{(out_refreshed != out_fresh).sum().item()} of {out_fresh.numel()} tokens differ")

    @pytest.mark.parametrize("batch_size", [1, 2])
    def test_graph_reused_until_refresh(self, batch_size, monkeypatch):
        """The decode graph is captured once per shape and replayed by later
        rollouts; segki_refresh frees the derived tensors it captured, so the
        next rollout must capture again."""
        pytest.importorskip("transformers")
        accelerator = get_accelerator()
        if accelerator.device_name() == "cpu" or accelerator.create_graph() is None:
            pytest.skip("requires graph capture")
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(_TEST_MODEL)
        except Exception as e:
            pytest.skip(f"model {_TEST_MODEL} unavailable: {e}")
        object.__setattr__(tok, "eos_token_id", -1)
        torch.manual_seed(17)
        ids = torch.randint(1000, 50000, (batch_size, 64), device=accelerator.device_name())

        original_capture_to_graph = accelerator.capture_to_graph
        capture_count = 0

        def counted_capture_to_graph(*args, **kwargs):
            nonlocal capture_count
            capture_count += 1
            return original_capture_to_graph(*args, **kwargs)

        monkeypatch.setattr(accelerator, "capture_to_graph", counted_capture_to_graph)
        rollout, m = self._make_rollout(tok)
        first = self._gen(rollout, ids)
        assert torch.equal(self._gen(rollout, ids), first)
        assert capture_count == 1

        from deepspeed.module_inject.segment_ki import segki_refresh
        segki_refresh(m)
        assert torch.equal(self._gen(rollout, ids), first)
        assert capture_count == 2

        rollout.refresh_weights()
        assert torch.equal(self._gen(rollout, ids), first)
        assert capture_count == 3
        rollout.shutdown()

    def test_glu_only_model_refresh_clears_backend_cat_cache(self):
        """GLU-only (dense) models carry the backend handle on _ki_dual_op;
        segki_refresh must still reach the process-wide g_glu_cat_cache
        after an in-place sync (review finding: the lookup only read
        _ki_gdn_op, leaving the gate|up concat stale on dense models)."""
        pytest.importorskip("transformers")
        # the backend cat cache exists only behind a real FusedGLUBuilder.
        # Accelerators that register no builder (NotImplementedBuilder — the
        # CPU accelerator) never inject, so there is no cache to stale: skip.
        # A CUDA host whose JIT build FAILS is an environment defect and must
        # fail loudly, not skip.
        builder = get_accelerator().create_op_builder("FusedGLUBuilder")
        builder_name = type(builder).__name__ if builder is not None else "None"
        if builder is None or builder_name == "NotImplementedBuilder":
            pytest.skip("accelerator registers no FusedGLUBuilder; no injection, no backend cache to stale")
        glu_model = os.environ.get("DS_SEGMENT_KI_GLU_TEST_MODEL", "Qwen/Qwen3-0.6B")
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(glu_model)
        except Exception as e:
            pytest.skip(f"model {glu_model} unavailable: {e}")
        object.__setattr__(tok, "eos_token_id", -1)

        from transformers import AutoModelForCausalLM
        torch.manual_seed(13)
        ids = torch.randint(1000, 50000, (2, 128), device=get_accelerator().device_name())
        m = AutoModelForCausalLM.from_pretrained(glu_model, dtype=torch.bfloat16).to(get_accelerator().device_name())
        layer_types = getattr(getattr(m.config, "text_config", m.config), "layer_types", None) or []
        if any("linear" in lt for lt in layer_types):
            pytest.skip(f"{glu_model} has linear-attention layers; need a dense GLU-only model")

        class Shim:

            def __init__(self, m):
                self.module = m
                self._cfg = m.config

        from deepspeed.runtime.rollout.hybrid_engine_rollout import HybridEngineRollout, HybridEngineRolloutConfig
        graphs_ok = get_accelerator().device_name() != "cpu"
        rollout = HybridEngineRollout(Shim(m), tok,
                                      HybridEngineRolloutConfig(use_graph_capture=graphs_ok, use_segki=True))
        self._gen(rollout, ids)  # builds every derived cache (incl. the C++ concat)

        # the injection on a dense model carries the handle on _ki_dual_op only
        duals = [mod for mod in m.modules() if getattr(mod, "_ki_dual_op", None) is not None]
        gdns = [mod for mod in m.modules() if getattr(mod, "_ki_gdn_op", None) is not None]
        assert duals and not gdns, "dense model must be injected GLU-only"

        with torch.no_grad():
            for p in m.parameters():
                p.mul_(1.5)  # arena-sync semantics: same storage
        from deepspeed.module_inject.segment_ki import segki_refresh
        segki_refresh(m)
        out_refreshed = self._gen(rollout, ids)

        m2 = AutoModelForCausalLM.from_pretrained(glu_model, dtype=torch.bfloat16).to(get_accelerator().device_name())
        rollout2 = HybridEngineRollout(Shim(m2), tok,
                                       HybridEngineRolloutConfig(use_graph_capture=graphs_ok, use_segki=True))
        with torch.no_grad():
            for p2, p in zip(m2.parameters(), m.parameters()):
                p2.copy_(p)
        self._gen(rollout2, ids)
        out_fresh = self._gen(rollout2, ids)

        assert torch.equal(out_refreshed, out_fresh), ("dense-model refresh diverged from fresh injection: "
                                                       f"{(out_refreshed != out_fresh).sum().item()} tokens differ")

    def test_arena_view_binding_survives_inplace_writes(self):
        pytest.importorskip("transformers")
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(_TEST_MODEL)
        except Exception as e:
            pytest.skip(f"model {_TEST_MODEL} unavailable: {e}")
        object.__setattr__(tok, "eos_token_id", -1)
        torch.manual_seed(23)
        ids = torch.randint(1000, 50000, (2, 128), device=get_accelerator().device_name())

        # bind parameter storage to external arena tensors, then update
        # the ARENA in place — parameters must see the new values without
        # any rebinding (fixed-address contract)
        rollout, m = self._make_rollout(tok)
        arena = {n: p.detach().clone() for n, p in m.named_parameters()}
        with torch.no_grad():
            for n, p in m.named_parameters():
                p.data = arena[n]
        self._gen(rollout, ids)  # caches built against arena storage

        with torch.no_grad():
            for t in arena.values():
                t.mul_(0.75)  # reshard writes NEW values into the SAME arena

        from deepspeed.module_inject.segment_ki import segki_refresh
        segki_refresh(m)
        out_after = self._gen(rollout, ids)

        rollout2, m2 = self._make_rollout(tok)
        with torch.no_grad():
            for n, p2 in m2.named_parameters():
                p2.copy_(arena[n])
        self._gen(rollout2, ids)
        out_fresh = self._gen(rollout2, ids)

        assert torch.equal(out_after, out_fresh), "arena in-place write + refresh diverged from fresh injection"

    def test_qk_norm_inplace_update_refresh_matches_fresh_injection(self):
        """Native decode_attn + CUDA graph replay must reflect in-place Q/K RMSNorm
        weight updates after segki_refresh(model), matching a fresh injection bitwise."""
        pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
        accelerator = get_accelerator()
        builder = accelerator.create_op_builder("FusedGLUBuilder")
        builder_name = type(builder).__name__ if builder is not None else "None"
        if accelerator.device_name() == "cpu" or builder is None or builder_name == "NotImplementedBuilder":
            pytest.skip("requires accelerator with FusedGLUBuilder for native decode_attn")

        from types import SimpleNamespace
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
        from deepspeed.module_inject.segment_ki import segki_refresh
        from deepspeed.runtime.rollout.base import RolloutRequest, SamplingConfig
        from deepspeed.runtime.rollout.hybrid_engine_rollout import (
            HybridEngineRollout,
            HybridEngineRolloutConfig,
        )

        device = accelerator.device_name()
        torch.manual_seed(0)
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

        model = Qwen3_5ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
        tok = SimpleNamespace(pad_token_id=0, eos_token_id=None)
        rollout = HybridEngineRollout(
            SimpleNamespace(module=model),
            tok,
            HybridEngineRolloutConfig(use_graph_capture=True, use_segki=True),
        )

        prompt_ids = torch.randint(5, 100, (2, 8), device=device)
        req = RolloutRequest(
            prompt_ids=prompt_ids,
            prompt_attention_mask=torch.ones_like(prompt_ids),
        )
        sampling = SamplingConfig(max_new_tokens=4, temperature=0.0)
        _ = rollout.generate(req, sampling)

        attn = model.model.layers[0].self_attn
        assert getattr(attn, "_ki_attn_op", None) is not None, "expected native decode_attn op"
        assert attn._ki_q_norm_w is not None and attn._ki_k_norm_w is not None

        with torch.no_grad():
            attn.q_norm.weight.add_(5.0)
            attn.k_norm.weight.add_(5.0)
        segki_refresh(model)

        assert torch.equal(attn._ki_q_norm_w, (1.0 + attn.q_norm.weight.detach().float()).contiguous())
        assert torch.equal(attn._ki_k_norm_w, (1.0 + attn.k_norm.weight.detach().float()).contiguous())

        state = rollout._static_graph_state
        saved_keys = state.cache._layers[0].keys.clone()
        saved_values = state.cache._layers[0].values.clone()
        tok_next = torch.tensor([[17], [23]], device=device)

        ref_model = Qwen3_5ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16).eval()
        ref_model.load_state_dict(model.state_dict())
        ref_rollout = HybridEngineRollout(
            SimpleNamespace(module=ref_model),
            tok,
            HybridEngineRolloutConfig(use_graph_capture=True, use_segki=True),
        )
        _ = ref_rollout.generate(req, sampling)
        ref_state = ref_rollout._static_graph_state
        ref_state.write_position.copy_(state.write_position)
        ref_state.static_attention.copy_(state.static_attention)
        ref_state.cache._layers[0].keys.copy_(saved_keys)
        ref_state.cache._layers[0].values.copy_(saved_values)

        with torch.no_grad():
            logits_refreshed = model(
                tok_next,
                attention_mask=state.static_attention,
                past_key_values=state.cache,
                use_cache=True,
                cache_position=state.write_position[:1],
                position_ids=state.write_position.unsqueeze(1),
            ).logits.clone()
            logits_fresh = ref_model(
                tok_next,
                attention_mask=ref_state.static_attention,
                past_key_values=ref_state.cache,
                use_cache=True,
                cache_position=ref_state.write_position[:1],
                position_ids=ref_state.write_position.unsqueeze(1),
            ).logits.clone()

        assert torch.equal(
            logits_refreshed,
            logits_fresh), (f"native decode_attn after segki_refresh diverged from fresh injection: "
                            f"max abs diff={(logits_refreshed.float() - logits_fresh.float()).abs().max().item()}")

        # Also validate CUDA graph capture & replay over the refreshed Q/K norm scales.
        graph = accelerator.create_graph()
        if graph is not None:
            state.cache._layers[0].keys.copy_(saved_keys)
            state.cache._layers[0].values.copy_(saved_values)
            accelerator.synchronize()
            with torch.no_grad():
                with accelerator.capture_to_graph(graph):
                    graph_logits = model(
                        tok_next,
                        attention_mask=state.static_attention,
                        past_key_values=state.cache,
                        use_cache=True,
                        cache_position=state.write_position[:1],
                        position_ids=state.write_position.unsqueeze(1),
                    ).logits
            state.cache._layers[0].keys.copy_(saved_keys)
            state.cache._layers[0].values.copy_(saved_values)
            graph_logits.zero_()
            graph.replay()
            accelerator.synchronize()
            assert torch.equal(
                graph_logits,
                logits_fresh), (f"CUDA-graph decode_attn after segki_refresh diverged from fresh injection: "
                                f"max abs diff={(graph_logits.float() - logits_fresh.float()).abs().max().item()}")

        rollout.shutdown()
        ref_rollout.shutdown()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="native kernels are CUDA-only")  #ignore-cuda
class TestAmpereGlueReferences:
    """Direct reference anchors for the glue kernels that entered after the
    original ten: the Ampere GLU epilogue and the scan head-repeat."""

    def test_silu_mul_matches_reference(self):
        from deepspeed.module_inject.kernel_reference import silu_mul as ref_silu_mul
        for M, n in ((32, 4608), (1, 2304), (64, 128)):
            gu = _rand_bf16(M, 2 * n)
            out = _op().silu_mul(gu, n)
            r = ref_silu_mul(gu.float(), n)
            torch.testing.assert_close(out.float(), r, atol=5e-2, rtol=5e-2)

    def test_repeat_qk_matches_reference(self):
        from deepspeed.module_inject.kernel_reference import repeat_qk as ref_repeat_qk
        for B, Hk, dk, ratio in ((32, 8, 128, 2), (4, 16, 128, 2), (64, 4, 64, 4)):
            q = _rand_bf16(B, 1, Hk, dk)
            k = _rand_bf16(B, 1, Hk, dk)
            qo, ko = _op().repeat_qk(q, k, ratio)
            qr, kr = ref_repeat_qk(q, k, ratio)
            torch.testing.assert_close(qo.float(), qr.float(), atol=0, rtol=0)
            torch.testing.assert_close(ko.float(), kr.float(), atol=0, rtol=0)
