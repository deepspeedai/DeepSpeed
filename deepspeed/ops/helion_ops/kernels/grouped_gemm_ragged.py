# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Ragged per-group tiling for the Helion grouped GEMM (opt-in backend).

Same contract as ``grouped_gemm`` (padded "v4" formulation); selected via
``DS_HELION_RAGGED=1``. Instead of padding every group to ``cap`` and
mapping tile -> group by ``tile.begin // cap``, a tiny device-side table
maps each *real* m-tile to its (owner, row0, rowend); the launch grid is
sized to ``total_M // BLOCK_M + E`` programs, i.e. real work plus one
spare tile per group. Shape: scalar table loads + one dynamic-bound row
tile + one pipelined k loop (two nested dynamic loops).

Measured on MI350X (bf16, E=16 dim=2048 hidden=768, harness
``c_module_graph.py`` / ``c_ragged_edge.py``, CUDA-graph replay, paired
trials): module fwd+bwd 1.17x faster than the padded kernels (6/6 trials)
and faster than ``group_gemm_triton`` on skewed/empty-expert token
distributions. Honest limits: on UNIFORM load Triton's per-group tiling
stays ~15% ahead per GEMM (their structure is better when every expert
is busy; ours when experts are empty or tiny), and in EAGER mode the
per-call table prep costs ~0.1 ms of extra CPU, which is why this backend
is opt-in, not the default. The padded formulation's ``BLOCK_M | cap``
divisibility precondition is gone (no ``// cap`` arithmetic); the weight
grad still reuses the production ``_gg_dw`` kernel and its constraints
(cap >= max count, dw BLOCK_N | N) - enforced by the shared wrapper in
``grouped_gemm.py``.

Kernel-side invariants (see ``_ragged_kernel``): the pinned config must
use BLOCK_M == the table builder's tile size and one table slot per
program. Grid sufficiency is arithmetic, not a checked precondition:
``sum(ceil(count/BLOCK_M)) <= total_M // BLOCK_M + E`` always holds, and
table slots past the real tile count point at ``row0 = rowend = total_M``
(zero-trip rows).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

import helion
import helion.language as hl

from .._configs import get_ragged_config
from .._dispatch import bound_call
from .grouped_gemm import _gg_dw, _kernel, _offs_ext

# m-tile size baked into the table builder; pinned configs must match it.
_RAGGED_BM = 128

# Register budget of the single-program fused table kernel (BT * BE <= 32768).
# Beyond these bounds the torch fallback builder runs: more eager CPU work,
# identical tables (asserted against the fused builder in the unit tests).
_FUSED_MAX_E = 32
_FUSED_MAX_T = 1024


@triton.jit
def _tables_kernel(offs_ext_ptr, tab_ptr, e, total_M, T, BM: tl.constexpr, BT: tl.constexpr, BE: tl.constexpr,
                   STRIDE: tl.constexpr):
    """One-launch tile-table builder: tab[3, T] = owner / row0 / rowend.

    Register-side math only: per-group tile counts -> inclusive cumsum ->
    owner by broadcast-compare -> row window via offs_ext gathers. Empty
    tail slots get row0=rowend=total_M (zero-trip in the GEMM).
    """
    t = tl.arange(0, BT)
    tm = t < T
    ee = tl.arange(0, BE)
    em = ee < e
    start = tl.load(offs_ext_ptr + ee, mask=em, other=0)
    end = tl.load(offs_ext_ptr + ee + 1, mask=em, other=0)
    tiles = tl.where(em, (end - start + BM - 1) // BM, 0).to(tl.int32)
    cum_incl = tl.cumsum(tiles, axis=0)
    total_tiles = tl.sum(tiles, axis=0)
    owner = tl.sum(((cum_incl[None, :] <= t[:, None]) & em[None, :]).to(tl.int32), axis=1)
    owner = tl.minimum(owner, e - 1)
    cum_excl = cum_incl - tiles
    base = tl.sum(tl.where(ee[None, :] == owner[:, None], cum_excl[None, :], 0), axis=1)
    rstart = tl.load(offs_ext_ptr + owner, mask=tm, other=0).to(tl.int32)
    rend = tl.load(offs_ext_ptr + owner + 1, mask=tm, other=0).to(tl.int32)
    row0 = rstart + (t - base) * BM
    empty = t >= total_tiles
    tail = tl.full([BT], 0, tl.int32) + total_M
    row0 = tl.where(empty, tail, row0)
    rend = tl.where(empty, tail, rend)
    stride = STRIDE
    tl.store(tab_ptr + 0 * stride + t, owner, mask=tm)
    tl.store(tab_ptr + 1 * stride + t, row0, mask=tm)
    tl.store(tab_ptr + 2 * stride + t, rend, mask=tm)


def _tables_torch(offs_ext: torch.Tensor, total_M: int, e: int, t_max: int):
    """Sync-free reference builder (broadcast compare, no searchsorted)."""
    counts = offs_ext[1:] - offs_ext[:-1]
    tiles = (counts + _RAGGED_BM - 1) // _RAGGED_BM
    cum = torch.cumsum(tiles, 0)
    cum_ext = torch.cat([tiles.new_zeros(1), cum])
    tt = torch.arange(t_max, device=offs_ext.device, dtype=cum.dtype)
    owner = (cum[None, :] <= tt[:, None]).to(torch.int32).sum(1).clamp(max=e - 1)
    row0 = offs_ext[owner.long()] + (tt - cum_ext[owner.long()]) * _RAGGED_BM
    rowend = offs_ext[(owner + 1).long()]
    empty = tt >= cum_ext[e]
    tail = torch.full_like(row0, total_M)
    return (owner.contiguous(), torch.where(empty, tail, row0).contiguous(), torch.where(empty, tail,
                                                                                         rowend).contiguous())


def _tables(offs_ext: torch.Tensor, total_M: int):
    """(owner, row0, rowend) int32 tables over T = total_M//BM + E slots."""
    e = offs_ext.numel() - 1
    t_max = total_M // _RAGGED_BM + e
    if e <= _FUSED_MAX_E and t_max <= _FUSED_MAX_T:
        # rows padded to a 16-byte stride so all three table rows stay
        # 16-byte aligned: _dispatch.bound_call refuses to cache anything
        # unaligned, and these tensors are args on every fwd/dx call.
        stride = ((t_max + 3) // 4) * 4
        buf = torch.empty((3, stride), dtype=torch.int32, device=offs_ext.device)
        _tables_kernel[(1, )](offs_ext,
                              buf,
                              e,
                              total_M,
                              t_max,
                              BM=_RAGGED_BM,
                              BT=max(256, triton.next_power_of_2(t_max)),
                              BE=max(32, triton.next_power_of_2(e)),
                              STRIDE=stride,
                              num_warps=4)
        return buf[0][:t_max], buf[1][:t_max], buf[2][:t_max]
    return _tables_torch(offs_ext, total_M, e, t_max)


@helion.kernel(static_shapes=False, autotune_effort="none")
def _gg_ragged(A: torch.Tensor, Bf: torch.Tensor, tile_owner: torch.Tensor, tile_row0: torch.Tensor,
               tile_rowend: torch.Tensor, N: int, trans_b: bool) -> torch.Tensor:
    total_M, K = A.shape
    out = torch.empty([total_M, N], dtype=torch.promote_types(A.dtype, Bf.dtype), device=A.device)
    T = tile_owner.size(0)
    for tile_t, tile_n in hl.tile([T, N]):
        owner = tile_owner[tile_t.begin]
        row0 = tile_row0[tile_t.begin]
        rowend = tile_rowend[tile_t.begin]
        for tile_m in hl.tile(row0, rowend):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(K):
                a = hl.load(A, [tile_m, tile_k])
                if trans_b:
                    b = hl.load(Bf, [owner * (N * K) + tile_n.index[:, None] * K + tile_k.index[None, :]]).transpose(
                        -2, -1)
                else:
                    b = hl.load(Bf, [owner * (N * K) + tile_k.index[:, None] * N + tile_n.index[None, :]])
                acc = torch.addmm(acc, a, b)
            hl.store(out, [tile_m, tile_n], acc.to(out.dtype))
    return out


_ragged_kernels: dict = {}


def _ragged_kernel(trans_b: bool, K: int, N: int):
    """Compiled ragged kernel for one (trans_b, K, N) shape class."""
    cfg = get_ragged_config(trans_b, K, N)
    if cfg is None:  # autotune mode; callers must not route here
        raise RuntimeError("ragged grouped_gemm requires pinned configs (unset DS_HELION_AUTOTUNE)")
    bs = cfg["block_sizes"]
    # table/BLOCK_M consistency + one slot per program: a mismatch here would
    # silently mis-map tiles to groups, so fail loudly at first call instead.
    if int(bs[2]) != _RAGGED_BM or int(bs[0]) != 1:
        raise ValueError(f"ragged grouped_gemm config must be [1, BN, {_RAGGED_BM}, BK], got {bs}")
    key = (bool(trans_b), int(K), int(N))
    if key not in _ragged_kernels:
        _ragged_kernels[key] = helion.kernel(config=cfg, static_shapes=False,
                                             autotune_effort="none")(_gg_ragged.__wrapped__)
    return _ragged_kernels[key]


class RaggedGroupedGemmFunction(torch.autograd.Function):
    """autograd wrapper: ragged fwd/dx + production count-bound dw."""

    @staticmethod
    def forward(ctx, a, w, offs, trans_b, cap):
        oe = _offs_ext(offs)
        tab = _tables(oe, a.shape[0])
        N = w.size(1) if trans_b else w.size(2)
        out = bound_call(_ragged_kernel(trans_b, a.size(1), N), (a, w.contiguous().reshape(-1), *tab, N, trans_b))
        ctx.save_for_backward(a, w, oe)
        ctx.trans_b = trans_b
        ctx.cap = cap
        ctx.tab = tab
        return out

    @staticmethod
    def backward(ctx, gout):
        a, w, oe = ctx.saved_tensors
        gout = gout.contiguous()
        # dx is the same ragged GEMM with the opposite trans_b (same
        # convention as the padded path): for a [E, N, K] weight, dx is
        # gout @ W with the kernel reading B as [E, K_dx=gout cols, N_dx=K].
        dx_n = w.size(2) if ctx.trans_b else w.size(1)
        dx = bound_call(_ragged_kernel(not ctx.trans_b, gout.size(1), dx_n),
                        (gout, w.contiguous().reshape(-1), *ctx.tab, dx_n, not ctx.trans_b))
        dw = bound_call(_kernel(_gg_dw, "grouped_gemm_dw"), (gout, a, oe, ctx.cap))
        if not ctx.trans_b:
            # _gg_dw returns dW in [E, N, K] layout (gout^T @ A); the
            # weight-grad for a [E, K, N] weight is its transpose.
            dw = dw.transpose(1, 2)
        return dx, dw, None, None, None
