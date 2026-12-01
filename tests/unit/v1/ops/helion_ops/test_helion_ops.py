# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Correctness tests for deepspeed.ops.helion_ops (skip without Helion)."""

import pytest
import torch

import deepspeed
from deepspeed.accelerator import get_accelerator
from deepspeed.ops.helion_ops import is_helion_available

pytestmark = pytest.mark.skipif(not is_helion_available(), reason="helion not installed")

requires_accelerator = pytest.mark.skipif(not get_accelerator().is_available(), reason="requires GPU")


def _eager_rmsnorm(x, w, eps=1e-6):
    """Hugging Face LlamaRMSNorm order: FP32 stats, cast back, then gamma."""
    dtype = x.dtype
    x32 = x.to(torch.float32)
    variance = x32.pow(2).mean(-1, keepdim=True)
    return w * (x32 * torch.rsqrt(variance + eps)).to(dtype)


@requires_accelerator
@pytest.mark.parametrize("tokens,hidden", [(512, 1024), (2048, 4096)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rmsnorm_fwd_bwd(tokens, hidden, dtype):
    from deepspeed.ops.helion_ops import rmsnorm

    torch.manual_seed(0)
    gout = torch.randn(tokens, hidden, device="cuda", dtype=dtype)

    x = torch.randn(tokens, hidden, device="cuda", dtype=dtype, requires_grad=True)
    w = torch.randn(hidden, device="cuda", dtype=dtype, requires_grad=True)
    out = rmsnorm(x, w)
    out.backward(gout)

    xr = x.detach().clone().requires_grad_(True)
    wr = w.detach().clone().requires_grad_(True)
    ref = _eager_rmsnorm(xr, wr)
    ref.backward(gout)

    torch.testing.assert_close(out.detach().float(), ref.detach().float(), rtol=2e-2, atol=0.05)
    torch.testing.assert_close(x.grad.float(), xr.grad.float(), rtol=5e-2, atol=0.5)
    torch.testing.assert_close(w.grad.float(), wr.grad.float(), rtol=5e-2, atol=0.5)


@requires_accelerator
def test_swiglu_matches_triton_or_eager():
    from deepspeed.ops.helion_ops import swiglu

    torch.manual_seed(0)
    x1 = torch.randn(4096, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x2 = torch.randn_like(x1).requires_grad_(True)
    gout = torch.randn_like(x1)

    out = swiglu(x1, x2)
    out.backward(gout)

    import torch.nn.functional as F
    r1 = x1.detach().clone().requires_grad_(True)
    r2 = x2.detach().clone().requires_grad_(True)
    ref = F.silu(r1) * r2
    ref.backward(gout)

    torch.testing.assert_close(out.detach().float(), ref.detach().float(), rtol=1e-2, atol=0.1)
    torch.testing.assert_close(x1.grad.float(), r1.grad.float(), rtol=5e-2, atol=0.5)
    torch.testing.assert_close(x2.grad.float(), r2.grad.float(), rtol=5e-2, atol=0.5)


@requires_accelerator
def test_swiglu_bwd_stable_for_large_inputs():
    """Naive exp() backward NaNs for x1 > ~88; stable sigmoid must not (found in Phase-0 review)."""
    from deepspeed.ops.helion_ops import swiglu

    x1 = torch.full((1024, ), 200.0, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    x2 = torch.ones_like(x1).requires_grad_(True)
    out = swiglu(x1, x2)
    out.backward(torch.ones_like(out))
    assert not torch.isnan(x1.grad).any(), "swiglu backward NaNs at large x1"
    assert not torch.isnan(x2.grad).any()


def _gg_reference(a, w, offs, trans_b):
    outs_dx, dws = [], []
    start = 0
    for e in range(offs.numel()):
        end = int(offs[e])
        ae, we = a[start:end].float(), w[e].float()
        outs_dx.append(ae @ (we.transpose(-2, -1) if trans_b else we))
        start = end
    return torch.cat(outs_dx, 0)


@requires_accelerator
@pytest.mark.parametrize("e_n,avg", [(16, 64), (32, 64), (8, 8)])
def test_grouped_gemm_fwd_bwd(e_n, avg):
    from deepspeed.ops.helion_ops import grouped_gemm

    torch.manual_seed(0)
    dim, hidden = 512, 384
    counts = (torch.randint(int(avg * 0.2), int(avg * 1.9) + 1, (e_n, ), device="cuda") // 8) * 8
    counts[0] = 0  # empty group must work
    offs = torch.cumsum(counts, 0).to(torch.int32)
    m = int(offs[-1])
    a = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(e_n, hidden, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gout = torch.randn(m, hidden, device="cuda", dtype=torch.bfloat16)

    out = grouped_gemm(a, w, offs, trans_b=True)
    ref_a = a.detach().clone().requires_grad_(True)
    ref_w = w.detach().clone().requires_grad_(True)
    ref = _gg_reference(ref_a, ref_w, offs, True).detach()
    out.backward(gout)

    # forward vs fp32 reference (bf16 GEMM tolerance)
    (out.float() - ref).abs().max().item() < 2.0 or pytest.fail("fwd error too large")

    # grads vs fp32 loop reference
    da_ref = torch.cat(
        [gout[int(offs[i - 1] if i else 0):int(offs[i])].float() @ w[i].detach().float() for i in range(e_n)])
    dw_ref = torch.stack([
        gout[int(offs[i - 1] if i else 0):int(offs[i])].float().T
        @ a.detach().float()[int(offs[i - 1] if i else 0):int(offs[i])] for i in range(e_n)
    ])
    (a.grad.float() - da_ref).abs().max().item() < 2.0 or pytest.fail("dx error too large")
    (w.grad.float() - dw_ref).abs().max().item() < 2.0 or pytest.fail("dw error too large")


@requires_accelerator
def test_grouped_gemm_rejects_count_over_cap():
    """count>cap would silently drop rows - the wrapper must raise instead."""
    from deepspeed.ops.helion_ops import grouped_gemm

    counts = torch.tensor([16, 80], device="cuda")  # second group exceeds cap=64
    offs = torch.cumsum(counts, 0).to(torch.int32)
    a = torch.randn(int(offs[-1]), 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(2, 128, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="cap"):
        grouped_gemm(a, w, offs, trans_b=True, cap=64)


@requires_accelerator
def test_grouped_gemm_validate_false_needs_derived_cap():
    """The unchecked fast path must not accept a raw int cap (found by adversarial
    review: a lying cap + validate=False returned uninitialized memory, not an error)."""
    from deepspeed.ops.helion_ops import grouped_gemm
    from deepspeed.ops.helion_ops.kernels.grouped_gemm import derive_cap

    counts = torch.tensor([16, 80], device="cuda")
    offs = torch.cumsum(counts, 0).to(torch.int32)
    a = torch.randn(int(offs[-1]), 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(2, 128, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(TypeError, match="derive_cap"):
        grouped_gemm(a, w, offs, trans_b=True, cap=80, validate=False)  # lying-cap path: rejected outright
    out = grouped_gemm(a, w, offs, trans_b=True, cap=derive_cap(offs, counts), validate=False)
    ref = _gg_reference(a, w, offs, True)
    (out.float() - ref).abs().max().item() < 2.0 or pytest.fail("fwd error too large")


@requires_accelerator
def test_grouped_gemm_cap_none_is_safe():
    from deepspeed.ops.helion_ops import grouped_gemm

    torch.manual_seed(0)
    counts = torch.tensor([0, 100, 7], device="cuda")
    offs = torch.cumsum(counts, 0).to(torch.int32)
    a = torch.randn(int(offs[-1]), 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(3, 128, 128, device="cuda", dtype=torch.bfloat16)
    out = grouped_gemm(a, w, offs, trans_b=True, cap=None)  # derives cap=128
    ref = _gg_reference(a, w, offs, True)
    (out.float() - ref).abs().max().item() < 2.0 or pytest.fail("fwd error too large")


def test_availability_shim_is_import_safe():
    assert isinstance(is_helion_available(), bool)
    assert isinstance(deepspeed.HAS_HELION, bool)


@requires_accelerator
def test_grouped_experts_helion_matches_for_loop():
    """GroupedExperts auto-selects Helion on validated ROCm and matches the for-loop path."""
    from deepspeed.accelerator import get_accelerator
    from deepspeed.moe.ep_experts import GroupedExperts

    if not get_accelerator().prefer_helion("grouped_gemm"):
        pytest.skip("accelerator does not prefer helion grouped_gemm")

    torch.manual_seed(0)
    e_n, dim, hidden, tokens = 8, 512, 384, 512
    counts = (torch.randint(8, 97, (e_n, )) // 8) * 8
    counts[0] = 0  # empty group
    counts = counts.to("cuda")
    m = int(counts.sum())

    ge = GroupedExperts(dim, hidden, e_n).to("cuda", torch.bfloat16)
    assert ge.use_helion_grouped_mm, "expected helion path to be auto-selected here"
    ge_loop = GroupedExperts(dim, hidden, e_n, use_grouped_mm=False).to("cuda", torch.bfloat16)
    with torch.no_grad():
        for p in (ge.w1, ge.w2, ge.w3):  # GroupedExperts leaves weights uninitialized
            p.normal_(0, 0.05)
        for p, r in [(ge.w1, ge_loop.w1), (ge.w2, ge_loop.w2), (ge.w3, ge_loop.w3)]:
            r.copy_(p)

    x = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gout = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)

    out = ge(x, counts)
    out.backward(gout)
    xr = x.detach().clone().requires_grad_(True)
    ref = ge_loop(xr, counts)
    ref.backward(gout)

    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=0.35)
    torch.testing.assert_close(x.grad.float(), xr.grad.float(), rtol=5e-2, atol=1.0)
    for p, r in [(ge.w1, ge_loop.w1), (ge.w2, ge_loop.w2), (ge.w3, ge_loop.w3)]:
        torch.testing.assert_close(p.grad.float(), r.grad.float(), rtol=5e-2, atol=1.0)


@requires_accelerator
def test_grouped_experts_helion_can_be_disabled():
    from deepspeed.moe.ep_experts import GroupedExperts

    ge = GroupedExperts(256, 384, 4, disable_helion_grouped_mm=True)
    assert not ge.use_helion_grouped_mm
    ge_fused = GroupedExperts(256, 384, 4, gate_up_impl="fused")  # fused keeps the native path
    assert not ge_fused.use_helion_grouped_mm
    ge_tiny = GroupedExperts(64, 128, 4)  # too small for the pinned dw BLOCK_N -> native fallback
    assert not ge_tiny.use_helion_grouped_mm


@requires_accelerator
def test_grouped_experts_non_bf16_skips_helion():
    """Deepcopy-the-module-then-change-dtype patterns must not reach the bf16 Helion trace."""
    import copy

    from deepspeed.accelerator import get_accelerator
    from deepspeed.moe.ep_experts import GroupedExperts

    if not get_accelerator().prefer_helion("grouped_gemm"):
        pytest.skip("accelerator does not prefer helion grouped_gemm")

    torch.manual_seed(0)
    counts = torch.tensor([16, 8, 24], device="cuda")
    ge = GroupedExperts(256, 384, 3).to("cuda", torch.bfloat16)
    assert ge.use_helion_grouped_mm
    with torch.no_grad():
        for p in (ge.w1, ge.w2, ge.w3):
            p.normal_(0, 0.05)
    ref = copy.deepcopy(ge)
    ref.use_grouped_mm = False  # the test idiom that regressed: flag survives the deepcopy
    ref = ref.to(torch.float64)
    x = torch.randn(int(counts.sum()), 256, device="cuda", dtype=torch.float64)
    out = ref(x, counts)  # must run the for-loop path, not the bf16 Helion kernel
    assert out.dtype == torch.float64


@requires_accelerator
def test_replace_rms_norm_runs_helion_on_rocm(monkeypatch):
    """The Triton injector's install path runs Helion kernels where Triton raises."""
    from deepspeed.accelerator import get_accelerator
    import deepspeed.ops.triton_ops.fused_rms_norm as frn

    if not get_accelerator().prefer_helion("rmsnorm"):
        pytest.skip("accelerator does not prefer helion rmsnorm")

    class _FakeRMSNorm(torch.nn.Module):

        def __init__(self, n):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(n))
            self.variance_epsilon = 1e-6

        def forward(self, hidden_states):  # HF LlamaRMSNorm expression
            dtype = hidden_states.dtype
            x = hidden_states.to(torch.float32)
            variance = x.pow(2).mean(-1, keepdim=True)
            return self.weight * (x * torch.rsqrt(variance + self.variance_epsilon)).to(dtype)

    fake_name = f"{_FakeRMSNorm.__module__}.{_FakeRMSNorm.__qualname__}"
    monkeypatch.setattr(frn, "SUPPORTED_RMS_NORM_CLASSES", (fake_name, ))
    monkeypatch.setattr(frn, "_HELION_RMSNORM_RESOLVED", False)
    monkeypatch.setattr(frn, "_HELION_RMSNORM", None)  # force re-resolution in this test

    width = 4096  # beyond the Triton kernels' 2048 cap: only installs when Helion backs it
    fused = _FakeRMSNorm(width).to("cuda", torch.bfloat16)
    eager_ref = _FakeRMSNorm(width).to("cuda", torch.bfloat16)
    with torch.no_grad():
        eager_ref.weight.copy_(fused.weight)
    assert frn.replace_rms_norm(fused) == 1
    assert frn._helion_rmsnorm() is not None

    x = torch.randn(256, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gout = torch.randn_like(x)
    fused.weight.requires_grad_(True)
    eager_ref.weight.requires_grad_(True)
    xr = x.detach().clone().requires_grad_(True)
    out = fused(x)
    out.backward(gout)
    ref = eager_ref(xr)
    ref.backward(gout)

    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-2, atol=0.05)
    torch.testing.assert_close(x.grad.float(), xr.grad.float(), rtol=5e-2, atol=0.5)
    torch.testing.assert_close(fused.weight.grad.float(), eager_ref.weight.grad.float(), rtol=5e-2, atol=0.5)


@requires_accelerator
def test_bound_call_fast_path_used_and_faithful():
    """The bound-kernel fast path must engage, return identical results to the
    official dispatch, and be safe to invalidate (it is a cache, not a contract)."""
    from deepspeed.ops.helion_ops import _dispatch, grouped_gemm

    torch.manual_seed(0)
    counts = torch.tensor([8, 0, 24], device="cuda")
    offs = torch.cumsum(counts, 0).to(torch.int32)
    m = int(offs[-1])
    a = torch.randn(m, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(3, 128, 128, device="cuda", dtype=torch.bfloat16)

    _dispatch._CACHE.clear()
    official = grouped_gemm(a, w, offs, trans_b=True)
    assert len(_dispatch._CACHE) >= 1, "fast-path entry was not published"
    fast = grouped_gemm(a, w, offs, trans_b=True)  # served by BoundKernel._run
    assert torch.equal(official, fast)

    # an emptied cache must fall back transparently
    _dispatch._CACHE.clear()
    assert torch.equal(grouped_gemm(a, w, offs, trans_b=True), official)

    # different metadata must not alias the cached runner
    wT = w.transpose(1, 2).contiguous()
    out_nt = grouped_gemm(a, wT, offs, trans_b=False)
    ref = torch.cat([a[int(offs[i - 1] if i else 0):int(offs[i])].float() @ wT[i].float() for i in range(3)])
    (out_nt.float() - ref).abs().max().item() < 2.0 or pytest.fail("trans_b=False fast path wrong")
