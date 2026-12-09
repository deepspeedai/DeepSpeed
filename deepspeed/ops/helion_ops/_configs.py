# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
Pinned per-architecture ``helion.Config`` registry.

Phase-0 finding: Helion's runtime autotuner picks configs 1.4-1.9x off the
verified best AND (on affected Triton/ROCm builds) can time numerically-wrong
configs. Production therefore runs with ``autotune_effort="none"`` plus a
config checked in here, selected by (arch, kernel, shape-bucket).

We keep configs as plain dicts (import-safe, diff-friendly) and construct
``helion.Config`` lazily; ``Config.save()`` JSON remains an option for
tuning-harness exports (see configs/README.md).
"""

from __future__ import annotations

import os

from ._helion import helion

# Online autotune opt-in (tuning boxes only). Accuracy verification is NOT
# optional when this is on: helion >= 1.6 checks against a baseline by
# default (autotune_accuracy_check=True); do not disable it on ROCm.
_AUTOTUNE = os.environ.get("DS_HELION_AUTOTUNE", "0") == "1"

_ARCH: str | None = None


def arch() -> str:
    """Coarse device architecture key, e.g. 'gfx942', 'gfx950', 'sm90', 'cpu'.

    Memoized after first call (per process); get_device_properties on every
    kernel launch costs microseconds we don't want on the dispatch hot path.
    """
    global _ARCH
    if _ARCH is not None:
        return _ARCH
    try:
        import torch

        # Device properties (gcnArchName / SM version) have no accelerator-API
        # equivalent; the marker is DeepSpeed's sanctioned escape for it.
        if not torch.cuda.is_available():  #ignore-cuda
            return "cpu"
        props = torch.cuda.get_device_properties(  #ignore-cuda
            torch.cuda.current_device())  #ignore-cuda
        gcn = getattr(props, "gcnArchName", None)  # ROCm
        result = gcn.split(":")[0] if gcn else f"sm{props.major}{props.minor}"
    except Exception:  # pragma: no cover
        return "cpu"
    _ARCH = result
    return result


# (arch, kernel) -> helion.Config kwargs. Entries added here were tuned on a
# quiet MI350X and numerically verified (see SPIKE_RESULTS.md); kernels fall
# back to DEFAULTS when the (arch, kernel) pair is unknown, or run online
# autotune if DS_HELION_AUTOTUNE=1.
_PINNED: dict[tuple[str, str], dict] = {
    # rmsnorm forward (elementwise-reduction over hidden; HF cast-before-gamma
    # formula; bucketed by hidden width and token count). Re-tuned 2026-11-30
    # for the cast-before-gamma kernels: 4096x4096 -> 10.6 us (6.3 TB/s),
    # 8192x8192 -> 46.4 us (5.8 TB/s).
    ("gfx950", "rmsnorm_fwd_wide"):
    dict(block_sizes=[1], num_warps=8, num_stages=1, store_cache_modifiers=[".wt", ".wt", ""]),
    ("gfx950", "rmsnorm_fwd_narrow"):
    dict(block_sizes=[2], num_warps=4, num_stages=1, store_cache_modifiers=[".wt", ".wt", ""]),
    ("gfx950", "rmsnorm_fwd_xwide"):
    dict(block_sizes=[1], num_warps=8, num_stages=1, store_cache_modifiers=[".cs", ".cs", ""]),
    # swiglu fwd/bwd (flat elementwise)
    ("gfx950", "swiglu"):
    dict(block_sizes=[2048], num_warps=8),
    # grouped GEMM v4 (flat padded-M). NOTE block constraints: BLOCK_M must
    # divide cap (fwd/dx) and BLOCK_N must divide N (dw); enforced in the
    # kernel wrapper, not here.
    ("gfx950", "grouped_gemm_fwd"):
    dict(block_sizes=[64, 128, 64], num_warps=8, num_stages=3, indexing=["pointer"] * 6),
    ("gfx950", "grouped_gemm_dx"):
    dict(block_sizes=[64, 128, 64], num_warps=8, num_stages=1, indexing=["pointer"] * 6),
    ("gfx950", "grouped_gemm_dw"):
    dict(block_sizes=[128, 256, 64], num_warps=8, num_stages=1, indexing=["pointer"] * 6),
}

# Ragged per-group tiling (kernels/grouped_gemm_ragged.py) fwd/dx configs,
# keyed (arch, trans_b, K, N) on the GEMM's activation-column / output-column
# counts. Swept on a quiet MI350X with CUDA-graph timing
# (harness/c_ragged_sweep2.log, c_ragged_sweep3.log): per-shape winners,
# BM=128 dominant. block_sizes layout: [tile_t, BLOCK_N, BLOCK_M, BLOCK_K];
# index 0 MUST stay 1 (one table slot per program) and index 2 MUST equal the
# table builder's tile size - both enforced in the kernel module.
_RAGGED_PINNED: dict[tuple[str, bool, int, int], dict] = {
    ("gfx950", True, 768, 2048): dict(block_sizes=[1, 128, 128, 64], num_warps=8, num_stages=2),
    ("gfx950", True, 2048, 768): dict(block_sizes=[1, 64, 128, 128], num_warps=8, num_stages=3),
    ("gfx950", False, 2048, 768): dict(block_sizes=[1, 64, 128, 128], num_warps=8, num_stages=2),
    ("gfx950", False, 768, 2048): dict(block_sizes=[1, 64, 128, 64], num_warps=8, num_stages=2),
}

# Effort-free fallbacks: conservative (single-stage, medium blocks). Correct
# everywhere we tested, just not fast; better than silently tuning at
# training-start or guessing an untuned config.
_DEFAULTS: dict[str, dict] = {
    "rmsnorm_fwd": dict(block_sizes=[1], num_warps=4, num_stages=1),
    "rmsnorm_bwd": dict(block_sizes=[1], num_warps=4, num_stages=1),
    "rmsnorm_dw": dict(block_sizes=[16, 256], num_warps=4, num_stages=1),
    "swiglu": dict(block_sizes=[1024], num_warps=4),
    "grouped_gemm_fwd": dict(block_sizes=[64, 128, 64], num_warps=8, num_stages=1, indexing=["pointer"] * 6),
    "grouped_gemm_dx": dict(block_sizes=[64, 128, 64], num_warps=8, num_stages=1, indexing=["pointer"] * 6),
    "grouped_gemm_dw": dict(block_sizes=[128, 256, 64], num_warps=8, num_stages=1, indexing=["pointer"] * 6),
    "grouped_gemm_ragged": dict(block_sizes=[1, 64, 128, 64], num_warps=8, num_stages=3),
}

_config_cache: dict = {}
_resolve_cache: dict = {}


def bucket_rmsnorm_fwd(hidden: int, tokens: int = 0) -> str:
    # Tuned points (SPIKE_RESULTS pin sweep, gfx950): 4096x4096 -> narrow
    # (bs=4,w4,.wt), 8192x4096 -> wide (bs=1,w8,.wt), 8192x8192 -> xwide
    # (bs=1,w4,.cs). At hidden=4096 the winner depends on token count, so the
    # bucket keys on both.
    if hidden >= 8192:
        return "rmsnorm_fwd_xwide"
    if hidden >= 2048:
        return "rmsnorm_fwd_narrow" if 0 < tokens <= 4096 else "rmsnorm_fwd_wide"
    return "rmsnorm_fwd"  # default key


def get_config(kernel: str, **bucket_kwargs):
    """Resolve the pinned Config for ``kernel`` on the current arch.

    Returns ``None`` when online autotune (DS_HELION_AUTOTUNE=1) is requested,
    signalling callers to pass ``autotune_effort="quick"`` instead.
    """
    if _AUTOTUNE:
        return None
    ck = (kernel, tuple(sorted(bucket_kwargs.items())))
    hit = _resolve_cache.get(ck)  # hot path: one dict lookup per launch
    if hit is not None:
        return hit
    key = (arch(), kernel)
    if kernel == "rmsnorm_fwd":  # shape-bucketed key lives inside the pinned table
        alt = (arch(), bucket_rmsnorm_fwd(bucket_kwargs.get("hidden", 0), bucket_kwargs.get("tokens", 0)))
        key = alt if alt in _PINNED else key
    kwargs = _PINNED.get(key) or _DEFAULTS.get(_base_kernel(kernel))
    if kwargs is None:
        raise KeyError(f"no helion config for {key}")
    fk = (kernel, _freeze(kwargs))
    if fk not in _config_cache:
        _config_cache[fk] = helion.Config(**kwargs)
    cfg = _config_cache[fk]
    _resolve_cache[ck] = cfg
    return cfg


def _freeze(obj):
    """Hashable snapshot of a config dict (lists -> tuples)."""
    if isinstance(obj, dict):
        return tuple((k, _freeze(v)) for k, v in sorted(obj.items()))
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze(v) for v in obj)
    return obj


def _base_kernel(kernel: str) -> str:
    for base in ("rmsnorm_fwd", "rmsnorm_bwd", "rmsnorm_dw", "swiglu", "grouped_gemm_fwd", "grouped_gemm_dx",
                 "grouped_gemm_dw"):
        if kernel == base or kernel.startswith(base):
            return base
    return kernel


def autotune_requested() -> bool:
    return _AUTOTUNE


def get_ragged_config(trans_b: bool, K: int, N: int):
    """Pinned ragged fwd/dx ``Config`` for one GEMM shape class.

    Falls back to the conservative ``grouped_gemm_ragged`` default when the
    (arch, trans_b, K, N) class was never tuned. Returns ``None`` under
    DS_HELION_AUTOTUNE=1: the ragged kernels are pinned-config-only (the
    tile-table builder is built for exactly BLOCK_M=_RAGGED_BM, which online
    autotune could invalidate), and callers must fall back to the padded
    formulation in that mode.
    """
    if _AUTOTUNE:
        return None
    ck = ("ragged", bool(trans_b), int(K), int(N))
    hit = _resolve_cache.get(ck)
    if hit is not None:
        return hit
    kwargs = _RAGGED_PINNED.get((arch(), bool(trans_b), int(K), int(N))) or _DEFAULTS["grouped_gemm_ragged"]
    fk = ("grouped_gemm_ragged", _freeze(kwargs))
    if fk not in _config_cache:
        _config_cache[fk] = helion.Config(**kwargs)
    cfg = _config_cache[fk]
    _resolve_cache[ck] = cfg
    return cfg
