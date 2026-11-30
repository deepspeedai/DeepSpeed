# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
Shared Helion availability check for the ``helion_ops`` package.

Mirrors ``triton_ops/_triton.py``. Works on ROCm: Helion generates Triton, so
availability is "helion imports AND the Triton backend for the current device
is active". We deliberately do not reuse ``is_triton_supported()``, which is
CUDA-gated.
"""

from __future__ import annotations

HELION_MIN_VERSION = (1, 6)  # first release our pinned configs/kernels rely on

try:
    import helion

    def _parse_version(v: str) -> tuple:
        parts = []
        for chunk in str(v).split("+")[0].split(".")[:3]:
            digits = "".join(c for c in chunk if c.isdigit())
            parts.append(int(digits) if digits else 0)
        return tuple(parts)

    def _detect_version() -> tuple:
        v = getattr(helion, "__version__", None)
        if v is None:
            try:
                from importlib.metadata import version

                v = version("helion")
            except Exception:
                v = "0"
        return _parse_version(v)

    _HELION_VERSION = _detect_version()
    _HELION_IMPORTABLE = _HELION_VERSION >= HELION_MIN_VERSION
except Exception:  # pragma: no cover - absence is the normal case
    helion = None
    _HELION_VERSION = (0, )
    _HELION_IMPORTABLE = False


def is_helion_available() -> bool:
    """True if Helion is importable at a supported version.

    Does not initialize a GPU context (safe at ``import deepspeed`` time and
    in fork()-ed children). Callers that actually launch kernels will fail
    loudly with a normal Triton driver error if the device backend is dead.
    """
    return _HELION_IMPORTABLE


def helion_version() -> tuple:
    return _HELION_VERSION
