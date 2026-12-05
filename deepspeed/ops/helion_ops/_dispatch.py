# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Bound-kernel fast path around Helion's per-call dispatch.

Why this exists (measured on MI350X with helion 1.6.0, see the project
harness ``h2h_probe*.py`` and ``ADV_VERDICT_FASTPATH.md``):
``helion.Kernel.__call__`` caches ONE "prepared call" guard slot per
kernel object, pinned to the exact argument metadata of its last publisher
(a miss republishes a replacement guard by generating and ``eval()``-ing a
check function, ~0.16 ms of Python per rebuild). The slot therefore only
helps call patterns where one kernel object keeps seeing the SAME argument
metadata; an autograd op like grouped GEMM calls the same kernel object
with different shapes every step (the shared fwd kernel serves gate/up
``[M,2048]x[E,768,2048]`` and down-proj ``[M,768]x[E,2048,768]``; the dx
specialization differs from fwd again), so each miss evicts the only spec
the other sites need and rebuilds - measured 6 rebuilds per MLP iteration
(~1.1 ms CPU) at shapes where all kernels sum to 0.30 ms of GPU work. A
single-op steady loop has one metadata combination and always hits the
slot, which is why single-op benchmarks hide this entirely.

``bound_call`` caches the compiled runner (the same ``BoundKernel._run``
Helion's own fast path invokes on a slot hit) keyed by exactly the
argument metadata the runner is specialized on - shapes, strides, dtype,
device and scalar args (unaligned tensors are excluded outright, never
cached). Per call: one dict lookup plus
two generation-counter reads; any mismatch, missing runner or exception
falls back to the official ``kernel(*args)`` dispatch, which also (re-)
publishes the entry. Correctness therefore never depends on our cache:
it can only be slower, never different.
"""

from __future__ import annotations

import torch

_CACHE: dict = {}


def _arg_sig(kernel, args) -> tuple:
    # The kernel OBJECT is the first key element, not id(): the cache entry
    # then holds the kernel alive, so no recycled id can ever alias a stale
    # runner (an object dropped by every other referent cannot be collected
    # while its entry lives, hence no successor can reuse its identity).
    sig = [kernel]
    for a in args:
        if isinstance(a, torch.Tensor):
            # the compiled runner is specialized on exactly this metadata
            # (helion's fast-dispatch key uses the same four fields).
            # 16-byte pointer alignment is an EXCLUSION gate, not a key
            # field: Triton codegens divisibility assumptions against it, so
            # an unaligned tensor never enters the cache at all - always the
            # official dispatch, which specializes on it. Slow but correct.
            if a.data_ptr() % 16:
                return None
            sig.append((a.shape, a.stride(), a.dtype, a.device))
        else:
            try:
                hash(a)
            except TypeError:
                return None
            sig.append(a)
    return tuple(sig)


def bound_call(kernel, args: tuple):
    """Call ``kernel(*args)`` through a cached compiled runner when possible."""
    key = _arg_sig(kernel, args)
    if key is not None:
        ent = _CACHE.get(key)
        if ent is not None:
            run, reset_gen, spec_gen = ent
            if (kernel._reset_generation == reset_gen and kernel._specialization_generation == spec_gen):
                try:
                    return run(*args)
                except Exception:  # stale/broken entry: evict and re-dispatch
                    _CACHE.pop(key, None)
    result = kernel(*args)  # official path: compiles, validates, falls back
    if key is not None:
        try:
            bound = kernel.bind(args)
            run = getattr(bound, "_run", None)
            if run is not None and not bound.env.requires_fresh_binding:
                _CACHE[key] = (run, kernel._reset_generation, kernel._specialization_generation)
        except Exception:
            pass  # caching is an optimization only
    return result
