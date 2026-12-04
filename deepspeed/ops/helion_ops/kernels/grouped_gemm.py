# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Helion grouped GEMM (MoE), same contract as
``deepspeed.ops.triton_ops.group_gemm_triton.group_gemm_triton``:

per group e: ``out[start:end] = A[start:end] @ B[e].mT`` where ``offs`` holds
exclusive END offsets. Uses the flat padded-capacity formulation ("v4"): one
top-level 2-D tile over a padded row space, group id = ``tile.begin // cap``,
single k reduction loop. Measured on MI350X (eager, bf16, E=16 dim=2048
hidden=768): single-op fwd+bwd 1.27x faster than the Triton op with exact
grad parity; the dw kernel (count-bound reduction, "v4b") also beats the
Triton dw on GPU time; module-level (3-GEMM MLP) 0.59 ms vs 0.66 ms for
``group_gemm_triton``. The module-level number REQUIRES the
``_dispatch.bound_call`` fast path: Helion's stock per-call dispatch burns
~0.1-0.25 ms of CPU per call whenever a kernel object is hit from
multiple call sites per step (see ``_dispatch.py`` docstring and
``configs/README.md``).

SAFETY (enforced below; all were found by adversarial testing):
* every group count must be <= cap, or rows are silently dropped. When
  ``cap=None`` we DERIVE cap from the actual max count, making the violation
  structurally impossible; an explicit ``cap`` (capacity-dispatcher fast
  path) is validated with one small sync unless DS_HELION_VALIDATE=0.
* BLOCK_M must divide cap and BLOCK_N must divide N, or the scalar group
  mapping breaks (garbage). Checked against the pinned config.
"""

from __future__ import annotations

import os

import torch

from deepspeed.accelerator import get_accelerator

from .._dispatch import bound_call

import helion
import helion.language as hl

from deepspeed.accelerator import get_accelerator

from .._configs import autotune_requested, get_config

_VALIDATE = os.environ.get("DS_HELION_VALIDATE", "1") != "0"


def _ragged_requested() -> bool:
    """Opt-in ragged per-group tiling backend (DS_HELION_RAGGED=1).

    Read per call so deployments can flip it without re-import; see
    ``grouped_gemm_ragged.py`` for the measured trade-offs (GPU win under
    CUDA graphs / skewed loads, ~0.1 ms extra eager CPU per call).
    """
    return os.environ.get("DS_HELION_RAGGED", "0") == "1"


def _offs_ext(offs: torch.Tensor) -> torch.Tensor:
    return torch.cat([offs.new_zeros(1), offs.to(torch.int32)])


def _max_count(offs: torch.Tensor) -> int:
    """Largest per-group token count from exclusive-end offs (one sync).

    NOTE: counts need the zero-prefixed cumsum - ``offs[1:] - offs[:-1]``
    silently misses group 0 (count = offs[0]) and under E=1 returns an
    empty reduction (found via the ragged E=1 edge test).
    """
    oe = _offs_ext(offs)
    return int((oe[1:] - oe[:-1]).max())


@helion.kernel(static_shapes=False, autotune_effort="none")
def _gg_fwd(A: torch.Tensor, B: torch.Tensor, offs_ext: torch.Tensor, cap: int, trans_b: bool) -> torch.Tensor:
    total_M, K = A.shape
    E = offs_ext.size(0) - 1
    N = B.size(1) if trans_b else B.size(2)
    out = torch.empty([total_M, N], dtype=torch.promote_types(A.dtype, B.dtype), device=A.device)
    for tile_m, tile_n in hl.tile([E * cap, N]):
        g = tile_m.begin // cap
        start = offs_ext[g]
        end = offs_ext[g + 1]
        rows = start + tile_m.index - g * cap
        m_ok = rows < end
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(K):
            a_blk = hl.load(A, [rows, tile_k], extra_mask=m_ok[:, None])
            if trans_b:
                b_blk = hl.load(B, [g, tile_n, tile_k]).transpose(-2, -1)
            else:
                b_blk = hl.load(B, [g, tile_k, tile_n])
            acc = torch.addmm(acc, a_blk, b_blk)
        hl.store(out, [rows, tile_n], acc.to(out.dtype), extra_mask=m_ok[:, None])
    return out


@helion.kernel(static_shapes=False, autotune_effort="none")
def _gg_dw(GOUT: torch.Tensor, A: torch.Tensor, offs_ext: torch.Tensor, cap: int) -> torch.Tensor:
    total_M, N = GOUT.shape
    K = A.size(1)
    E = offs_ext.size(0) - 1
    dW = torch.empty([E, N, K], dtype=torch.promote_types(GOUT.dtype, A.dtype), device=A.device)
    for tile_n, tile_k in hl.tile([E * N, K]):
        g = tile_n.begin // N
        n = tile_n.index - tile_n.begin + (tile_n.begin % N)
        start = offs_ext[g]
        count = offs_ext[g + 1] - start
        acc = hl.zeros([tile_n, tile_k], dtype=torch.float32)
        # branchless count-bound reduction; clamp(min=1) keeps >=1 iteration so
        # empty groups store exact zeros (hl.zeros + 0-iter loop + store would
        # store uninitialized memory).
        for tile_m in hl.tile(torch.clamp(count, min=1)):
            rows = start + tile_m.index
            m_ok = tile_m.index < count
            g_blk = hl.load(GOUT, [rows, n], extra_mask=m_ok[:, None]).transpose(-2, -1)
            a_blk = hl.load(A, [rows, tile_k], extra_mask=m_ok[:, None])
            acc = torch.addmm(acc, g_blk, a_blk)
        hl.store(dW, [g, n, tile_k], acc.to(dW.dtype))
    return dW


_kernels: dict = {}


def supports_matrix_sizes(*matrix_n_sizes: int) -> bool:
    """True if the pinned configs can serve GEMMs with these output-column counts.

    The only *static* precondition of the flat padded formulation is that the
    dw kernel's BLOCK_N divides each group's N (the matrix column count, i.e.
    ``mat_b.size(1)`` with ``trans_b=True``); the cap/BLOCK_M condition is
    enforced at call time because cap is rounded up to it. Callers use this to
    fall back to another backend for small matrices instead of failing.
    """
    try:
        cfg = get_config("grouped_gemm_dw")
        bn = int(cfg["block_sizes"][0]) if cfg else 128  # conservative in autotune mode
    except Exception:
        return False
    return all(int(n) % bn == 0 for n in matrix_n_sizes)


def _kernel(base, name: str):
    if autotune_requested():
        key = (name, "autotune")
        if key not in _kernels:
            _kernels[key] = helion.kernel(autotune_effort="quick", static_shapes=False)(base.__wrapped__)
        return _kernels[key]
    cfg = get_config(name)
    key = (name, id(cfg))
    if key not in _kernels:
        _kernels[key] = helion.kernel(config=cfg, static_shapes=False)(base.__wrapped__)
    return _kernels[key]


def _resolve_cap(offs: torch.Tensor, cap, fwd_cfg, *, dw_block_n=None, N=None, validate=None):
    """Return a safe cap (multiple of BLOCK_M, >= every group count)."""
    bm = int(fwd_cfg["block_sizes"][0])
    check = _VALIDATE if validate is None else bool(validate)
    if cap is None:
        # derive from data: one device sync, but count>cap becomes impossible
        cap = _max_count(offs)
    else:
        cap = int(cap)
        if check:  # one sync; skipped when the caller just derived cap from offs
            max_count = _max_count(offs)
            if max_count > cap:
                raise ValueError(f"grouped_gemm: a group has more tokens ({max_count}) than cap ({cap}); "
                                 "the flat padded formulation would silently drop rows. "
                                 "Raise cap or pass cap=None to derive it.")
    # group = tile.begin // cap requires cap aligned to BLOCK_M; rounding UP is
    # always safe (only adds masked-out padding rows).
    cap = ((cap + bm - 1) // bm) * bm or bm
    if dw_block_n is not None and N % dw_block_n != 0:
        raise ValueError(f"grouped_gemm: N ({N}) must be divisible by dw BLOCK_N "
                         f"({dw_block_n}) for the pinned dw config")
    return cap


class GroupedGemmFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, a, w, offs, trans_b, cap):
        ctx.save_for_backward(a, w, offs)
        ctx.trans_b = trans_b
        ctx.cap = cap
        oe = _offs_ext(offs)
        return bound_call(_kernel(_gg_fwd, "grouped_gemm_fwd"), (a, w, oe, cap, trans_b))

    @staticmethod
    def backward(ctx, gout):
        a, w, offs = ctx.saved_tensors
        oe = _offs_ext(offs)
        gout = gout.contiguous()
        dx = bound_call(_kernel(_gg_fwd, "grouped_gemm_dx"), (gout, w, oe, ctx.cap, not ctx.trans_b))
        dw = bound_call(_kernel(_gg_dw, "grouped_gemm_dw"), (gout, a, oe, ctx.cap))
        if not ctx.trans_b:
            # _gg_dw always returns dW in [E, N, K] layout (gout^T @ A); the
            # weight-grad for a [E, K, N] weight is its transpose, A^T @ gout.
            dw = dw.transpose(1, 2)
        return dx, dw, None, None, None


class _DerivedCap(int):
    """A cap produced by :func:`derive_cap` - proof it came from the real counts."""


def derive_cap(offs: torch.Tensor, counts: torch.Tensor | None = None) -> int:
    """Compute a safe capacity from the actual data (one device sync).

    ``counts`` (per-group token counts, e.g. ``num_tokens_per_expert``) may be
    given instead of re-deriving from ``offs`` - only when it is the same data
    ``offs`` was built from. The result is accepted by
    ``grouped_gemm(..., cap=c, validate=False)``; a raw int there is rejected,
    so the unchecked path cannot be fed a lying cap.
    """
    if counts is None:
        oe = _offs_ext(offs)
        counts = oe[1:] - oe[:-1]
    return _DerivedCap(int(counts.max()))


def grouped_gemm(mat_a: torch.Tensor,
                 mat_b: torch.Tensor,
                 offs: torch.Tensor,
                 trans_b: bool = True,
                 cap=None,
                 validate: bool | None = None) -> torch.Tensor:
    """Per-group matmul with autograd.

    Args:
        mat_a: [total_M, K] token rows, groups contiguous in offs order.
        mat_b: [E, N, K] if trans_b else [E, K, N].
        offs: int32 [E] exclusive end offsets per group (DeepSpeed convention).
        cap: per-group capacity (host int). Pass None (default) to derive it
            from the data with one sync (safe). A capacity-dispatched MoE may
            pass a cap from :func:`derive_cap` with validate=False to pay the
            sync once for a whole MLP instead of once per GEMM.
        validate: override DS_HELION_VALIDATE for this call. False is only
            accepted with cap=None or a :func:`derive_cap` result: an unchecked
            caller-provided cap re-opens the silent row-drop failure mode
            (dropped rows come back as uninitialized memory), so a raw int is
            rejected with TypeError. DS_HELION_VALIDATE=0 remains the explicit
            deployment-level opt-out.
    """
    if validate is False and cap is not None and not isinstance(cap, _DerivedCap):
        raise TypeError("grouped_gemm: validate=False requires a cap from derive_cap() (or cap=None). "
                        "An unchecked plain-int cap can silently drop rows whose outputs would be "
                        "uninitialized memory.")
    N = mat_b.size(1) if trans_b else mat_b.size(2)
    if not get_accelerator().on_accelerator(mat_a) or offs.device != mat_a.device:
        raise ValueError("grouped_gemm: mat_a and offs must be accelerator (CUDA/ROCm) tensors "
                         f"on the same device (got mat_a.device={mat_a.device}, offs.device={offs.device})")
    fwd_cfg = get_config("grouped_gemm_fwd") or {"block_sizes": [64, 128, 64]}
    dw_cfg = get_config("grouped_gemm_dw") or {"block_sizes": [128, 256, 64]}
    safe_cap = _resolve_cap(offs, cap, fwd_cfg, dw_block_n=dw_cfg["block_sizes"][0], N=N, validate=validate)
    if _ragged_requested():
        if not autotune_requested():  # ragged is pinned-config-only -> padded under autotune
            from .grouped_gemm_ragged import RaggedGroupedGemmFunction
            return RaggedGroupedGemmFunction.apply(mat_a, mat_b, offs, trans_b, safe_cap)
    return GroupedGemmFunction.apply(mat_a, mat_b, offs, trans_b, safe_cap)
