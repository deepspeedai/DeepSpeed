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


# ---------------------------------------------------------------------------
# ragged per-group tiling backend (DS_HELION_RAGGED=1)
# ---------------------------------------------------------------------------


@requires_accelerator
def test_ragged_tables_fused_matches_torch():
    """The fused single-kernel table builder must agree with the reference
    builder exactly (a rotated store in this kernel once timed fast WITH NaN
    grads - the timing proves nothing unless the tables are checked)."""
    from deepspeed.ops.helion_ops.kernels.grouped_gemm_ragged import _tables, _tables_torch

    torch.manual_seed(0)
    for e_n, hi in ((1, 300), (2, 300), (16, 300), (64, 300), (128, 40)):
        # (128, 40): keep t_max small enough that E=128 still takes the FUSED
        # branch (product budget); larger counts would land on the fallback.
        for trial in range(3):
            counts = torch.randint(0, hi, (e_n, ), device="cuda", dtype=torch.int32)
            if trial == 1:
                counts[0] = 0  # empty group
            offs = torch.cumsum(counts, 0).to(torch.int32)
            oe = torch.cat([offs.new_zeros(1), offs])
            total_M = int(offs[-1])
            fused = _tables(oe, total_M)
            ref = _tables_torch(oe, total_M, e_n, total_M // 128 + e_n)
            for name, f_, r_ in zip(("owner", "row0", "rowend"), fused, ref):
                assert torch.equal(f_.int(), r_.int()), f"table {name} mismatch (E={e_n}, trial={trial})"


def _ragged_fwb_check(a, w, offs, trans_b, tol=2.0):
    """fwd/dx/dw vs the fp32 loop reference; returns the fwd output."""
    from deepspeed.ops.helion_ops import grouped_gemm

    e_n = offs.numel()
    a = a.detach().clone().requires_grad_(True)
    w = w.detach().clone().requires_grad_(True)
    m = int(offs[-1])
    gout = torch.randn(m, w.size(1) if trans_b else w.size(2), device="cuda", dtype=torch.bfloat16)
    out = grouped_gemm(a, w, offs, trans_b=trans_b)
    out.backward(gout)

    starts = [0] + [int(offs[i]) for i in range(e_n)]
    if not m:  # empty batch: shape checks only (max() over empty tensors is NaN)
        assert out.detach().shape == (0, w.size(1) if trans_b else w.size(2))
        assert a.grad.shape == (0, a.size(1))
        return out.detach()
    ref = torch.cat([
        a.detach()[starts[i]:starts[i + 1]].float()
        @ (w[i].detach().float().transpose(-2, -1) if trans_b else w[i].detach().float()) for i in range(e_n)
    ])
    (out.detach().float() - ref).abs().max().item() < tol or pytest.fail("ragged fwd error too large")
    da_ref = torch.cat([
        gout[starts[i]:starts[i + 1]].float()
        @ (w[i].detach().float() if trans_b else w[i].detach().float().transpose(-2, -1)) for i in range(e_n)
    ])
    (a.grad.float() - da_ref).abs().max().item() < tol or pytest.fail("ragged dx error too large")
    dw_ref = torch.stack(
        [gout[starts[i]:starts[i + 1]].float().T @ a.detach()[starts[i]:starts[i + 1]].float() for i in range(e_n)])
    if not trans_b:
        dw_ref = dw_ref.transpose(1, 2)  # [E,N,K] -> [E,K,N]
    (w.grad.float() - dw_ref).abs().max().item() < tol or pytest.fail("ragged dw error too large")
    return out.detach()


@requires_accelerator
@pytest.mark.parametrize("trans_b", [True, False])
def test_grouped_gemm_ragged_matches_reference(monkeypatch, trans_b):
    """Public API through the ragged backend: fwd/dx/dw vs fp32 reference."""
    from deepspeed.ops.helion_ops import grouped_gemm

    monkeypatch.setenv("DS_HELION_RAGGED", "1")
    torch.manual_seed(0)
    e_n, dim, hidden = 16, 512, 384
    counts = (torch.randint(0, 160, (e_n, ), device="cuda") // 8) * 8
    counts[0] = 0  # empty group
    counts[1] = 1  # count=1
    offs = torch.cumsum(counts, 0).to(torch.int32)
    m = int(offs[-1])
    a = torch.randn(m, dim, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(e_n, hidden, dim, device="cuda", dtype=torch.bfloat16)
    if not trans_b:
        w = w.transpose(1, 2).contiguous()  # [E, K, N]

    out = _ragged_fwb_check(a, w, offs, trans_b)
    # and the padded backend on identical inputs must agree with ragged
    monkeypatch.delenv("DS_HELION_RAGGED")
    padded = grouped_gemm(a, w, offs, trans_b=trans_b)
    torch.testing.assert_close(out.float(), padded.float(), rtol=2e-2, atol=0.35)


@requires_accelerator
def test_grouped_gemm_ragged_edge_cases(monkeypatch):
    """all-empty (total_M=0), E=1, many experts (torch table-fallback path)."""
    monkeypatch.setenv("DS_HELION_RAGGED", "1")
    torch.manual_seed(0)

    # E=1 with a fractional (non-multiple-of-8) count
    counts = torch.tensor([77], device="cuda", dtype=torch.int32)
    offs = torch.cumsum(counts, 0).to(torch.int32)
    a = torch.randn(77, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(1, 128, 128, device="cuda", dtype=torch.bfloat16)
    _ragged_fwb_check(a, w, offs, True)

    # all groups empty
    counts = torch.zeros(4, device="cuda", dtype=torch.int32)
    offs = torch.cumsum(counts, 0).to(torch.int32)
    a = torch.randn(0, 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(4, 128, 128, device="cuda", dtype=torch.bfloat16)
    out = _ragged_fwb_check(a, w, offs, True)
    assert out.shape == (0, 128)

    # E=40 > fused-builder bound: exercises the torch table fallback
    counts = torch.randint(1, 96, (40, ), device="cuda").to(torch.int32)
    offs = torch.cumsum(counts, 0).to(torch.int32)
    a = torch.randn(int(offs[-1]), 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(40, 128, 128, device="cuda", dtype=torch.bfloat16)
    _ragged_fwb_check(a, w, offs, True)


@requires_accelerator
def test_grouped_gemm_ragged_switch_semantics(monkeypatch):
    """env off -> padded Function; env on -> ragged Function; autotune -> padded."""
    from deepspeed.ops.helion_ops import _configs
    from deepspeed.ops.helion_ops.kernels import grouped_gemm as gg
    from deepspeed.ops.helion_ops.kernels import grouped_gemm_ragged as ragged

    monkeypatch.delenv("DS_HELION_RAGGED", raising=False)
    assert not gg._ragged_requested()
    monkeypatch.setenv("DS_HELION_RAGGED", "1")
    assert gg._ragged_requested()

    seen = []

    class _Spy:

        @staticmethod
        def apply(*args):
            seen.append("ragged")
            return gg.GroupedGemmFunction.apply(*args)

    monkeypatch.setattr(ragged, "RaggedGroupedGemmFunction", _Spy)
    torch.manual_seed(0)
    counts = torch.tensor([16, 8, 0, 24], device="cuda", dtype=torch.int32)
    offs = torch.cumsum(counts, 0).to(torch.int32)
    a = torch.randn(int(offs[-1]), 128, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(4, 128, 128, device="cuda", dtype=torch.bfloat16)
    gg.grouped_gemm(a, w, offs, trans_b=True)
    assert seen == ["ragged"]

    # pinned-config-only: under online autotune the ragged route must not run
    seen.clear()
    monkeypatch.setattr(_configs, "_AUTOTUNE", True)
    gg.grouped_gemm(a, w, offs, trans_b=True)
    assert seen == []

    # the shape-class config guard must reject table/BLOCK_M inconsistency
    monkeypatch.setattr(_configs, "_AUTOTUNE", False)
    monkeypatch.setattr(_configs, "_resolve_cache", {})
    monkeypatch.setattr(_configs, "arch", lambda: "gfx950")
    monkeypatch.setattr(_configs, "_RAGGED_PINNED",
                        {("gfx950", True, 130, 130): dict(block_sizes=[2, 64, 64, 64], num_warps=8, num_stages=1)})
    with pytest.raises(ValueError, match="ragged grouped_gemm config"):
        ragged._ragged_kernel(True, 130, 130)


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
