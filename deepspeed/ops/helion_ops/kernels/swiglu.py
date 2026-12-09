# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Helion SwiGLU (fwd + bwd), same contract as
``deepspeed.ops.triton_ops.swiglu_triton.swiglu``.

Phase-0: exact perf parity (±1%) with the Triton kernel on MI350X with the
pinned config. Backward uses the numerically stable sigmoid form — the naive
``exp(x)/(1+exp(x))`` spelling NaNs for x > ~88 (found by adversarial
review); ``torch.sigmoid`` and the derived ``sig*(1 + x*(1-sig))`` gradient
are overflow-free over the full fp32 range.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

from .._configs import autotune_requested, get_config
from .._dispatch import bound_call


@helion.kernel(autotune_effort="none")
def _swiglu_fwd(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x1, dtype=torch.promote_types(x1.dtype, x2.dtype))
    a_flat = x1.view(-1)
    b_flat = x2.view(-1)
    out_flat = out.view(-1)
    for tile in hl.tile(x1.numel()):
        a_vals = a_flat[tile].to(torch.float32)
        b_vals = b_flat[tile]
        silu = a_vals * torch.sigmoid(a_vals)
        out_flat[tile] = (silu.to(b_vals.dtype) * b_vals).to(out.dtype)
    return out


@helion.kernel(autotune_effort="none")
def _swiglu_bwd(gout: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dx1 = torch.empty_like(x1)
    dx2 = torch.empty_like(x2)
    gout_flat = gout.view(-1)
    x1_flat = x1.view(-1)
    x2_flat = x2.view(-1)
    dx1_flat = dx1.view(-1)
    dx2_flat = dx2.view(-1)
    for tile in hl.tile(x1.numel()):
        x1v = x1_flat[tile].to(torch.float32)
        gv = gout_flat[tile].to(torch.float32)
        sig = torch.sigmoid(x1v)  # stable for all x1
        dx2_flat[tile] = (x1v * sig * gv).to(dx2.dtype)
        x2v = x2_flat[tile].to(torch.float32)
        d_silu = sig * (1.0 + x1v * (1.0 - sig))  # stable d/dx[x*sigmoid(x)]
        dx1_flat[tile] = (gv * x2v * d_silu).to(dx1.dtype)
    return dx1, dx2


_kernels: dict = {}


def _kernel(base, name: str):
    # cache key must be per base function: fwd and bwd share one config entry
    if autotune_requested():
        key = (base.__name__, "autotune")
        if key not in _kernels:
            _kernels[key] = helion.kernel(autotune_effort="quick")(base.__wrapped__)
        return _kernels[key]
    cfg = get_config(name)
    key = (base.__name__, id(cfg))
    if key not in _kernels:
        _kernels[key] = helion.kernel(config=cfg)(base.__wrapped__)
    return _kernels[key]


class SwiGLUFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x1, x2):
        # Match the triton_ops.swiglu contract (gate/up .contiguous()): the
        # kernels flatten with .view(-1), which raises on non-contiguous
        # inputs such as transposed projection views. contiguous() is a
        # no-op for tensors that are already contiguous.
        x1 = x1.contiguous()
        x2 = x2.contiguous()
        ctx.save_for_backward(x1, x2)
        return bound_call(_kernel(_swiglu_fwd, "swiglu"), (x1, x2))

    @staticmethod
    def backward(ctx, gout):
        x1, x2 = ctx.saved_tensors
        dx1, dx2 = bound_call(_kernel(_swiglu_bwd, "swiglu"), (gout.contiguous(), x1, x2))
        return dx1, dx2


def swiglu(x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    """``silu(x1) * x2`` elementwise, with fused-bwd Helion kernels."""
    return SwiGLUFunction.apply(x1, x2)
