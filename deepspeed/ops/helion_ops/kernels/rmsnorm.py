# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Helion RMSNorm (fwd + bwd) with the Hugging Face cast-before-gamma order
(weight * normalized.to(input_dtype)), matching what
``triton_ops.fused_rms_norm`` reproduces and the injected HF modules compute.

Primary AMD motivation: DeepSpeed's Triton ``fused_rms_norm`` raises
"not yet supported on ROCm"; this path fills that gap (MI350X: 5.8-6.3 TB/s
pinned, ~2x over eager at 4096-wide). Unlike the Triton kernels there is no
width cap: wide norms (8192) are exactly where the pinned configs are fastest.
Kernels numerically verified against eager.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

from .._configs import autotune_requested, get_config
from .._dispatch import bound_call


@helion.kernel(static_shapes=True, autotune_effort="none")
def _rms_fwd(x: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    out = torch.empty_like(x)
    rstd = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        wt = w[...]  # NOTE: full-row loads must sit inside the tile loop
        acc = x[tile_m, :].to(torch.float32)
        scale = (acc.pow(2).mean(dim=-1) + eps).rsqrt()
        rstd[tile_m] = scale
        # HF cast-before-gamma order (LlamaRMSNorm et al.): round the normalized
        # value to the input dtype FIRST, then multiply the weight in that dtype.
        out[tile_m, :] = (acc * scale[:, None]).to(x.dtype) * wt
    return out, rstd


@helion.kernel(static_shapes=True, autotune_effort="none")
def _rms_bwd(g: torch.Tensor, x: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    dx = torch.empty_like(x)
    for tile_m in hl.tile(m):
        wt = w[...]
        g32 = g[tile_m, :].to(torch.float32)
        x32 = x[tile_m, :].to(torch.float32)
        r = rstd[tile_m]
        # Mirror the eager autograd graph step by step (as DS's Triton dx kernel
        # does): grad_norm = (g*w) rounds to the input dtype before the fp32
        # reduction; dx = g_scaled + (grad_var/n) * 2x.
        gw = (g32 * wt.to(torch.float32)[None, :]).to(x.dtype).to(torch.float32)
        grad_rstd = (gw * x32).sum(dim=-1)
        grad_var = (-0.5 * grad_rstd) * (r * r * r)
        dx[tile_m, :] = (gw * r[:, None] + (grad_var / n)[:, None] * (2.0 * x32)).to(x.dtype)
    return dx


@helion.kernel(static_shapes=True, autotune_effort="none")
def _rms_dw_products(g: torch.Tensor, x: torch.Tensor, rstd: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    prod = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        g32 = g[tile_m, tile_n].to(torch.float32)
        x32 = x[tile_m, tile_n].to(torch.float32)
        rs = rstd[tile_m]
        # Mirror the eager/Triton rounding points (DS's _rms_norm_dweight_partial):
        # the normalized value is the ROUNDED one forward actually fed to gamma,
        # and eager computes the gamma-gradient product in the input dtype
        # before the fp32 reduction.
        xn = (x32 * rs[:, None]).to(x.dtype).to(torch.float32)
        prod[tile_m, tile_n] = (g32 * xn).to(x.dtype).to(torch.float32)
    return prod


_kernels: dict = {}


def _kernel(base, name: str, **bucket):
    """Instantiate (and cache) the kernel for the pinned config of `name`."""
    if autotune_requested():
        key = (name, "autotune")
        if key not in _kernels:
            _kernels[key] = helion.kernel(autotune_effort="quick", static_shapes=True)(base.__wrapped__)
        return _kernels[key]
    cfg = get_config(name, **bucket)
    key = (name, id(cfg))
    if key not in _kernels:
        _kernels[key] = helion.kernel(config=cfg, static_shapes=True)(base.__wrapped__)
    return _kernels[key]


class RMSNormFunction(torch.autograd.Function):
    """autograd over the three Helion kernels (fwd saves rstd only)."""

    @staticmethod
    def forward(ctx, x, w, eps):
        x2 = x.reshape(-1, x.shape[-1])
        out, rstd = bound_call(_kernel(_rms_fwd, "rmsnorm_fwd", hidden=x.shape[-1], tokens=x2.shape[0]), (x2, w, eps))
        ctx.save_for_backward(x2, w, rstd)
        return out.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        x2, w, rstd = ctx.saved_tensors
        g2 = grad_output.reshape(-1, grad_output.shape[-1])
        dx = bound_call(_kernel(_rms_bwd, "rmsnorm_bwd"), (g2, x2, w, rstd))
        # Determinism: the fp32 products are materialized by the map kernel and
        # reduced with torch.sum, whose reduction order is fixed per layout.
        # (An earlier single-kernel variant accumulated across m-tiles with
        # hl.atomic_add and produced dW that was NOT bit-identical between two
        # identical runs - the contract DS's Triton path tests for explicitly.)
        dw = bound_call(_kernel(_rms_dw_products, "rmsnorm_dw"), (g2, x2, rstd)).sum(dim=0).to(w.dtype)
        return dx.view_as(grad_output), dw, None


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """``weight * (x * rsqrt(mean(x^2)+eps)).to(x.dtype)`` with Helion kernels."""
    return RMSNormFunction.apply(x, weight, eps)


def assert_supported(x: torch.Tensor, weight: torch.Tensor, eps: float) -> None:
    """Reject inputs the Helion RMSNorm kernels do not cover. RuntimeError, like
    ``triton_ops.fused_rms_norm.assert_supported`` (its caller falls back to eager)."""
    for name, t in (("hidden", x), ("weight", weight)):
        if t.dtype not in (torch.bfloat16, torch.float16):
            raise RuntimeError(f"Helion RMSNorm supports bfloat16 and float16 tensors, "
                               f"but {name} has dtype {t.dtype}.")
        if t.device.type != "cuda":
            raise RuntimeError(f'Helion RMSNorm runs GPU kernels but {name} is on device "{t.device.type}".')
    if x.device != weight.device:
        raise RuntimeError("Helion RMSNorm needs hidden and weight on the same device.")
    if x.dtype != weight.dtype:
        raise RuntimeError(f"Helion RMSNorm needs hidden and weight to have the same dtype, "
                           f"got {x.dtype} and {weight.dtype}.")
    if x.dim() == 0 or x.shape[-1] < 1:
        raise RuntimeError("Helion RMSNorm needs at least one non-empty normalized dimension.")
    if weight.dim() != 1:
        raise RuntimeError(f"Helion RMSNorm needs a 1-D weight Parameter, got shape {tuple(weight.shape)}.")
    if x.shape[-1] != weight.numel():
        raise RuntimeError(f"Helion RMSNorm expected hidden last dimension {weight.numel()}, got {x.shape[-1]}.")
    if not isinstance(eps, float):
        raise RuntimeError(f"Helion RMSNorm needs a float epsilon, got {type(eps).__name__}.")
