# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
Optional Helion kernel backend (AMD-first).

Additive and inert by default: importing this package never imports helion,
and no existing DeepSpeed code path changes behavior. Ops gain a
``backend="helion"`` option (Phase 1) via the accelerator hook, with
``auto`` resolving to Helion only where Phase-0/1 evidence exists (ROCm).

Exports (lazy, mirroring triton_ops):
    is_helion_available()  - availability shim
    rmsnorm(x, weight, eps)
    swiglu(x1, x2)
    grouped_gemm(mat_a, mat_b, offs, trans_b=True, cap=None)
"""

from __future__ import annotations

from ._helion import HELION_MIN_VERSION, helion_version, is_helion_available

__all__ = [
    "is_helion_available",
    "helion_version",
    "HELION_MIN_VERSION",
    "rmsnorm",
    "swiglu",
    "grouped_gemm",
]

_LAZY = {
    "rmsnorm": (".kernels.rmsnorm", "rmsnorm"),
    "swiglu": (".kernels.swiglu", "swiglu"),
    "grouped_gemm": (".kernels.grouped_gemm", "grouped_gemm"),
}


def __getattr__(name):
    if name in _LAZY:
        if not is_helion_available():
            raise ImportError(f"deepspeed.ops.helion_ops.{name} requires helion>="
                              f"{'.'.join(map(str, HELION_MIN_VERSION))} (pip install helion)")
        from importlib import import_module

        module, attr = _LAZY[name]
        value = getattr(import_module(module, __name__), attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
