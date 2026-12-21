# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Numerics of one FusedLAMB step against a pure-torch reference.

No reference-value test for fused LAMB exists in the suite, and
``test_lamb_gradnorm`` only checks cross-rank agreement of the all-gathered
norm, so neither would notice a mis-reduced L2 norm. These tests run one
FusedLAMB step on a tiny parameter and compare against a pure-torch mirror of
the kernel's update.

Hardware scope, stated plainly: the tests can only FAIL on hardware with
``warpSize != 32`` (AMD CDNA 64-lane wavefronts), where
``csrc/lamb/fused_lamb_cuda_kernel.cu``'s final warp reduction previously
doubled the reduced sums. On CUDA they pass both before and after that fix
and only prove the CUDA path is intact. ROCm execution was not performed for
this change (no AMD hardware locally); the AMD lane runs them under
nightly/workflow_dispatch.
"""

import math

import pytest
import torch

import deepspeed
from deepspeed.accelerator import get_accelerator
from deepspeed.ops.lamb.fused_lamb import FusedLamb
from deepspeed.ops.op_builder import FusedLambBuilder
from deepspeed.ops.op_builder.builder import MissingCUDAException

if not deepspeed.ops.__compatible_ops__[FusedLambBuilder.NAME]:
    pytest.skip('FusedLambBuilder has not been implemented on this system.', allow_module_level=True)


def _reference_lamb_step(params, grads, lr, betas, eps, weight_decay, step):
    """Pure-torch mirror of the fused LAMB update (eps outside sqrt, bias correction on).

    Mirrors ``lamb_cuda_kernel_part1/part3`` element math and the trust ratio
    of ``part3``: per-parameter moments, ``update = m / (sqrt(v) + eps) +
    decay * p`` (``eps_mode`` 1, FusedLamb's default), coefficient
    ``clamp(||p|| / ||update||, min_coeff, max_coeff)`` when both norms are
    nonzero else 1, and ``p -= lr * sqrt(1 - b2**step) / (1 - b1**step) *
    coeff * update``.
    """
    beta1, beta2 = betas
    updated = []
    for p, g in zip(params, grads):
        scaled_grad = g / 1.0
        m = beta1 * 0.0 + (1 - beta1) * scaled_grad  # first step: moments start at zero
        v = beta2 * 0.0 + (1 - beta2) * scaled_grad * scaled_grad
        denom = v.sqrt() + eps  # eps_mode 1: eps outside the square root
        update = m / denom + weight_decay * p
        w_norm = p.norm()
        u_norm = update.norm()
        if w_norm > 0 and u_norm > 0:
            coeff = torch.clamp(w_norm / u_norm, 0.01, 10.0)
        else:
            coeff = torch.tensor(1.0, device=p.device)
        step_size = lr * math.sqrt(1 - beta2**step) / (1 - beta1**step)
        updated.append(p - step_size * coeff * update)
    return updated


def _skip_without_device():
    if get_accelerator().device_name() == 'cpu':
        pytest.skip('FusedLAMB is GPU-only; the CPU accelerator has no fused kernel to run')


def _fused_lamb(params, **kwargs):
    """Build the optimizer, skipping where its kernel cannot be JIT-built (no nvcc / CUDA_HOME)."""
    try:
        return FusedLamb(params, **kwargs)
    except MissingCUDAException:
        pytest.skip('the fused_lamb CUDA op cannot be JIT-built here (CUDA_HOME is not set)')


class TestFusedLambNumerics:

    def test_single_step_matches_reference(self):
        """One FusedLAMB step lands where the pure-torch mirror of the kernel lands."""
        _skip_without_device()
        torch.manual_seed(7)
        params = [torch.randn(64, device=get_accelerator().device_name()) for _ in range(2)]
        grads = [torch.randn(64, device=p.device) for p in params]
        reference = _reference_lamb_step(params,
                                         grads,
                                         lr=1e-3,
                                         betas=(0.9, 0.999),
                                         eps=1e-8,
                                         weight_decay=0.1,
                                         step=1)

        optimizer = _fused_lamb(params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.1)
        optimizer.step(grads=grads)

        for updated, want in zip(params, reference):
            assert torch.allclose(updated, want, atol=1e-5, rtol=1e-4), (updated - want).abs().max()

    def test_l2_norm_reduction_survives_overflow_scale(self):
        """Trust-ratio norms near the fp32 reduction's headroom must not overflow to NaN updates.

        With ``weight_decay = 1`` and zero gradients the update equals the parameter, so the
        squared L2 norms of weights and updates coincide at ~1.2e38: finite in fp32, but past
        ``FLT_MAX`` once the reduction doubles them. On hardware where the reduction doubled
        (64-lane wavefronts, ``offset = warpSize / 2``), both norms overflowed to ``inf`` and the
        coefficient became ``inf / inf = NaN``, poisoning every parameter. On a correct reduction
        the coefficient is exactly 1 and the step is finite. This test cannot fail on CUDA
        (warpSize 32) either way; it exists for hardware with ``warpSize != 32``.
        """
        _skip_without_device()
        device = get_accelerator().device_name()
        # 30 elements of ~2e18: squared sum ~1.2e38 fits fp32, 4x of it does not.
        params = [torch.full((30, ), 2e18, device=device)]
        grads = [torch.zeros(30, device=device)]

        optimizer = _fused_lamb(params, lr=1e-3, weight_decay=1.0)
        optimizer.step(grads=grads)

        coeff = optimizer.get_lamb_coeffs()[0]
        assert torch.isfinite(coeff), 'trust ratio overflowed; the L2-norm reduction doubled the sums'
        assert torch.isfinite(params[0]).all(), 'parameters were poisoned by an overflowed trust ratio'
