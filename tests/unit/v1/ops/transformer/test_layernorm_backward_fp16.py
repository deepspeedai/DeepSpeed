# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import os
from pathlib import Path
import shutil

import pytest
import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load

from deepspeed.accelerator import get_accelerator
from unit.common import is_rocm_pytorch

if is_rocm_pytorch() or get_accelerator().device_name() != "cuda":
    pytest.skip("FP16 CUDA LayerNorm backward kernels require CUDA.", allow_module_level=True)

if shutil.which("nvcc") is None:
    pytest.skip("nvcc is required to compile csrc/transformer/normalize_kernels.cu.", allow_module_level=True)

_REPO_ROOT = Path(__file__).resolve().parents[5]
_INCLUDE_DIR = _REPO_ROOT / "csrc" / "includes"
_KERNEL_FILE = _REPO_ROOT / "csrc" / "transformer" / "normalize_kernels.cu"

_CPP_SRC = r"""
#include <cuda_fp16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "custom_cuda_layers.h"

namespace {

inline void check_inputs(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.device().type() == torch::kCUDA, name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == torch::kFloat16, name, " must be float16");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

}  // namespace

torch::Tensor ln_bwd_xhat(torch::Tensor out_grad,
                          torch::Tensor vals_hat,
                          torch::Tensor vars,
                          torch::Tensor gamma,
                          torch::Tensor betta,
                          bool invertible) {
    check_inputs(out_grad, "out_grad");
    check_inputs(vals_hat, "vals_hat");
    check_inputs(vars, "vars");
    check_inputs(gamma, "gamma");
    check_inputs(betta, "betta");
    const int batch = static_cast<int>(out_grad.size(0));
    const int hidden = static_cast<int>(out_grad.size(1));
    auto gamma_grad = torch::empty_like(gamma);
    auto betta_grad = torch::empty_like(betta);
    auto inp_grad = torch::empty_like(out_grad);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaStream_t streams[2] = {stream, stream};
    launch_layerNorm_backward<__half>(reinterpret_cast<const __half*>(out_grad.data_ptr<at::Half>()),
                                      reinterpret_cast<const __half*>(vals_hat.data_ptr<at::Half>()),
                                      reinterpret_cast<const __half*>(vars.data_ptr<at::Half>()),
                                      reinterpret_cast<const __half*>(gamma.data_ptr<at::Half>()),
                                      reinterpret_cast<__half*>(gamma_grad.data_ptr<at::Half>()),
                                      reinterpret_cast<__half*>(betta_grad.data_ptr<at::Half>()),
                                      reinterpret_cast<__half*>(inp_grad.data_ptr<at::Half>()),
                                      batch,
                                      hidden,
                                      streams,
                                      invertible,
                                      reinterpret_cast<const __half*>(betta.data_ptr<at::Half>()));
    return inp_grad;
}

torch::Tensor ln_bwd_x(torch::Tensor out_grad,
                       torch::Tensor x_data,
                       torch::Tensor vars,
                       torch::Tensor means,
                       torch::Tensor gamma) {
    check_inputs(out_grad, "out_grad");
    check_inputs(x_data, "x_data");
    check_inputs(vars, "vars");
    check_inputs(means, "means");
    check_inputs(gamma, "gamma");
    const int batch = static_cast<int>(out_grad.size(0));
    const int hidden = static_cast<int>(out_grad.size(1));
    auto gamma_grad = torch::empty_like(gamma);
    auto betta_grad = torch::empty_like(gamma);
    auto inp_grad = torch::empty_like(out_grad);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaStream_t streams[2] = {stream, stream};
    launch_layerNorm_backward<__half>(reinterpret_cast<const __half*>(out_grad.data_ptr<at::Half>()),
                                      reinterpret_cast<const __half*>(x_data.data_ptr<at::Half>()),
                                      reinterpret_cast<const __half*>(vars.data_ptr<at::Half>()),
                                      reinterpret_cast<const __half*>(means.data_ptr<at::Half>()),
                                      reinterpret_cast<const __half*>(gamma.data_ptr<at::Half>()),
                                      reinterpret_cast<__half*>(gamma_grad.data_ptr<at::Half>()),
                                      reinterpret_cast<__half*>(betta_grad.data_ptr<at::Half>()),
                                      reinterpret_cast<__half*>(inp_grad.data_ptr<at::Half>()),
                                      batch,
                                      hidden,
                                      streams);
    return inp_grad;
}

torch::Tensor ln_bwd_fused_add_xhat(torch::Tensor out_grad1,
                                    torch::Tensor out_grad2,
                                    torch::Tensor vals_hat,
                                    torch::Tensor vars,
                                    torch::Tensor gamma,
                                    torch::Tensor betta,
                                    bool invertible) {
    check_inputs(out_grad1, "out_grad1");
    check_inputs(out_grad2, "out_grad2");
    check_inputs(vals_hat, "vals_hat");
    check_inputs(vars, "vars");
    check_inputs(gamma, "gamma");
    check_inputs(betta, "betta");
    const int batch = static_cast<int>(out_grad1.size(0));
    const int hidden = static_cast<int>(out_grad1.size(1));
    auto gamma_grad = torch::empty_like(gamma);
    auto betta_grad = torch::empty_like(betta);
    auto inp_grad = torch::empty_like(out_grad1);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaStream_t streams[2] = {stream, stream};
    launch_layerNorm_backward_fused_add<__half>(reinterpret_cast<const __half*>(out_grad1.data_ptr<at::Half>()),
                                                reinterpret_cast<const __half*>(out_grad2.data_ptr<at::Half>()),
                                                reinterpret_cast<const __half*>(vals_hat.data_ptr<at::Half>()),
                                                reinterpret_cast<const __half*>(vars.data_ptr<at::Half>()),
                                                reinterpret_cast<const __half*>(gamma.data_ptr<at::Half>()),
                                                reinterpret_cast<__half*>(gamma_grad.data_ptr<at::Half>()),
                                                reinterpret_cast<__half*>(betta_grad.data_ptr<at::Half>()),
                                                reinterpret_cast<__half*>(inp_grad.data_ptr<at::Half>()),
                                                batch,
                                                hidden,
                                                streams,
                                                invertible,
                                                reinterpret_cast<const __half*>(betta.data_ptr<at::Half>()));
    return inp_grad;
}

torch::Tensor ln_bwd_fused_add_x(torch::Tensor out_grad1,
                                 torch::Tensor out_grad2,
                                 torch::Tensor x_data,
                                 torch::Tensor vars,
                                 torch::Tensor means,
                                 torch::Tensor gamma) {
    check_inputs(out_grad1, "out_grad1");
    check_inputs(out_grad2, "out_grad2");
    check_inputs(x_data, "x_data");
    check_inputs(vars, "vars");
    check_inputs(means, "means");
    check_inputs(gamma, "gamma");
    const int batch = static_cast<int>(out_grad1.size(0));
    const int hidden = static_cast<int>(out_grad1.size(1));
    auto gamma_grad = torch::empty_like(gamma);
    auto betta_grad = torch::empty_like(gamma);
    auto inp_grad = torch::empty_like(out_grad1);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaStream_t streams[2] = {stream, stream};
    launch_layerNorm_backward_fused_add<__half>(reinterpret_cast<const __half*>(out_grad1.data_ptr<at::Half>()),
                                                reinterpret_cast<const __half*>(out_grad2.data_ptr<at::Half>()),
                                                reinterpret_cast<const __half*>(x_data.data_ptr<at::Half>()),
                                                reinterpret_cast<const __half*>(vars.data_ptr<at::Half>()),
                                                reinterpret_cast<const __half*>(means.data_ptr<at::Half>()),
                                                reinterpret_cast<const __half*>(gamma.data_ptr<at::Half>()),
                                                reinterpret_cast<__half*>(gamma_grad.data_ptr<at::Half>()),
                                                reinterpret_cast<__half*>(betta_grad.data_ptr<at::Half>()),
                                                reinterpret_cast<__half*>(inp_grad.data_ptr<at::Half>()),
                                                batch,
                                                hidden,
                                                streams);
    return inp_grad;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ln_bwd_xhat", &ln_bwd_xhat);
    m.def("ln_bwd_x", &ln_bwd_x);
    m.def("ln_bwd_fused_add_xhat", &ln_bwd_fused_add_xhat);
    m.def("ln_bwd_fused_add_x", &ln_bwd_fused_add_x);
}
"""


@pytest.fixture(scope="module")
def ln_bwd_ext(tmp_path_factory):
    if not get_accelerator().is_fp16_supported():
        pytest.skip("FP16 CUDA LayerNorm backward kernels require CUDA with FP16 support.")
    build_dir = tmp_path_factory.mktemp("ln_bwd_fp16_ext")
    cpp_path = build_dir / "bindings.cpp"
    cpp_path.write_text(_CPP_SRC)
    return load(
        name=f"ds_ln_bwd_fp16_9377_{os.getpid()}",
        sources=[str(cpp_path), str(_KERNEL_FILE)],
        extra_include_paths=[str(_INCLUDE_DIR)],
        extra_cflags=["-O3", "-Wno-reorder"],
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
        ],
        build_directory=str(build_dir),
        verbose=False,
    )


def _ref_ln_bwd_from_x_f32(x_h, dy_h, gamma_h, means_h, vars_h, dy2_h=None):
    x = x_h.float()
    dy = dy_h.float()
    gamma = gamma_h.float()
    mean = means_h.float().unsqueeze(1)
    var = vars_h.float().unsqueeze(1)
    inv_std = torch.rsqrt(var)
    xhat = (x - mean) * inv_std
    g = dy * gamma.unsqueeze(0)
    c1 = (g * xhat).mean(dim=1, keepdim=True)
    c2 = g.mean(dim=1, keepdim=True)
    dx = inv_std * (g - c2 - xhat * c1)
    if dy2_h is not None:
        dx = dx + dy2_h.float()
    return dx


def _ref_ln_bwd_from_xhat_f32(xhat_h, dy_h, gamma_h, vars_h, dy2_h=None):
    xhat = xhat_h.float()
    dy = dy_h.float()
    gamma = gamma_h.float()
    inv_std = torch.rsqrt(vars_h.float().unsqueeze(1))
    g = dy * gamma.unsqueeze(0)
    c1 = (g * xhat).mean(dim=1, keepdim=True)
    c2 = g.mean(dim=1, keepdim=True)
    dx = inv_std * (g - c2 - xhat * c1)
    if dy2_h is not None:
        dx = dx + dy2_h.float()
    return dx


@pytest.mark.parametrize("fused_add", [False, True])
def test_fp16_layernorm_backward_overflow_xhat(ln_bwd_ext, fused_add):
    device = torch.device(get_accelerator().current_device_name())
    hidden = 8192
    xhat = torch.zeros((1, hidden), dtype=torch.float16, device=device)
    dy = torch.zeros((1, hidden), dtype=torch.float16, device=device)
    dy2 = torch.full((1, hidden), 0.5, dtype=torch.float16, device=device)
    gamma = torch.ones(hidden, dtype=torch.float16, device=device)
    betta = torch.zeros(hidden, dtype=torch.float16, device=device)
    vars_t = torch.tensor([0.01], dtype=torch.float16, device=device)
    # |xhat * dy| = 90000 > FP16 max (65504), while exact xhat * dy * sqrt(var) = 9000 is finite in FP16.
    xhat[0, 0], xhat[0, 1] = 300.0, -300.0
    dy[0, 0], dy[0, 1] = 300.0, -299.5

    if fused_add:
        out = ln_bwd_ext.ln_bwd_fused_add_xhat(dy, dy2, xhat, vars_t, gamma, betta, False)
        ref = _ref_ln_bwd_from_xhat_f32(xhat, dy, gamma, vars_t, dy2)
    else:
        out = ln_bwd_ext.ln_bwd_xhat(dy, xhat, vars_t, gamma, betta, False)
        ref = _ref_ln_bwd_from_xhat_f32(xhat, dy, gamma, vars_t)

    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), ref, rtol=1e-3, atol=1e-2)


@pytest.mark.parametrize("fused_add", [False, True])
def test_fp16_layernorm_backward_overflow_xhat_invertible(ln_bwd_ext, fused_add):
    device = torch.device(get_accelerator().current_device_name())
    hidden = 4096
    x = torch.zeros((1, hidden), dtype=torch.float32, device=device)
    dy = torch.zeros((1, hidden), dtype=torch.float16, device=device)
    dy2 = torch.full((1, hidden), 0.5, dtype=torch.float16, device=device)
    gamma = torch.ones(hidden, dtype=torch.float16, device=device)
    betta = torch.zeros(hidden, dtype=torch.float16, device=device)
    x[0, 0], x[0, 1] = 300.0, -300.0
    dy[0, 0], dy[0, 1] = 1500.0, -1400.0
    var = x.var(dim=1, unbiased=False)
    xhat = (x * torch.rsqrt(var.unsqueeze(1))).half()
    vars_t = var.half()

    if fused_add:
        out = ln_bwd_ext.ln_bwd_fused_add_xhat(dy, dy2, xhat, vars_t, gamma, betta, True)
        ref = _ref_ln_bwd_from_xhat_f32(xhat, dy, gamma, vars_t, dy2)
    else:
        out = ln_bwd_ext.ln_bwd_xhat(dy, xhat, vars_t, gamma, betta, True)
        ref = _ref_ln_bwd_from_xhat_f32(xhat, dy, gamma, vars_t)

    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), ref, rtol=1e-3, atol=1e-2)


@pytest.mark.parametrize("fused_add", [False, True])
def test_fp16_layernorm_backward_overflow_x(ln_bwd_ext, fused_add):
    device = torch.device(get_accelerator().current_device_name())
    hidden = 1024
    x = torch.zeros((1, hidden), dtype=torch.float16, device=device)
    dy = torch.zeros((1, hidden), dtype=torch.float16, device=device)
    dy2 = torch.full((1, hidden), 0.5, dtype=torch.float16, device=device)
    gamma = torch.ones(hidden, dtype=torch.float16, device=device)
    # |xu * dy| = 90000 > FP16 max (65504) on a consistent LayerNorm input.
    x[0, 0], x[0, 1] = 300.0, -300.0
    dy[0, 0], dy[0, 1] = 300.0, -250.0
    means_t = x.float().mean(dim=1).half()
    vars_t = x.float().var(dim=1, unbiased=False).half()

    if fused_add:
        out = ln_bwd_ext.ln_bwd_fused_add_x(dy, dy2, x, vars_t, means_t, gamma)
        ref = _ref_ln_bwd_from_x_f32(x, dy, gamma, means_t, vars_t, dy2)
    else:
        out = ln_bwd_ext.ln_bwd_x(dy, x, vars_t, means_t, gamma)
        ref = _ref_ln_bwd_from_x_f32(x, dy, gamma, means_t, vars_t)

    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), ref, rtol=1e-3, atol=1e-2)


@pytest.mark.parametrize("fused_add", [False, True])
def test_fp16_layernorm_backward_underflow_x(ln_bwd_ext, fused_add):
    device = torch.device(get_accelerator().current_device_name())
    hidden = 512
    signs = torch.where(torch.arange(hidden, device=device) % 2 == 0, 1.0, -1.0)
    x = (0.01 * signs).unsqueeze(0).half()
    dy = (2e-4 * signs).unsqueeze(0).half()
    dy2 = torch.zeros_like(dy)
    gamma = torch.ones(hidden, dtype=torch.float16, device=device)
    means_t = torch.tensor([0.0], dtype=torch.float16, device=device)
    vars_t = torch.tensor([1e-4], dtype=torch.float16, device=device)

    # Without FP32 intermediates, -sum_h * xu underflows to 0.0 and dx errs by ~0.02001.
    if fused_add:
        out = ln_bwd_ext.ln_bwd_fused_add_x(dy, dy2, x, vars_t, means_t, gamma)
        ref = _ref_ln_bwd_from_x_f32(x, dy, gamma, means_t, vars_t, dy2)
    else:
        out = ln_bwd_ext.ln_bwd_x(dy, x, vars_t, means_t, gamma)
        ref = _ref_ln_bwd_from_x_f32(x, dy, gamma, means_t, vars_t)

    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=1e-4)


@pytest.mark.parametrize("fused_add", [False, True])
def test_fp16_layernorm_backward_underflow_xhat(ln_bwd_ext, fused_add):
    device = torch.device(get_accelerator().current_device_name())
    hidden = 512
    signs = torch.where(torch.arange(hidden, device=device) % 2 == 0, 1.0, -1.0)
    xhat = signs.unsqueeze(0).half()
    dy = (2e-6 * signs).unsqueeze(0).half()
    dy2 = torch.zeros_like(dy)
    gamma = torch.ones(hidden, dtype=torch.float16, device=device)
    betta = torch.zeros(hidden, dtype=torch.float16, device=device)
    vars_t = torch.tensor([1e-4], dtype=torch.float16, device=device)

    # Without FP32 intermediates, -sum_h * xhat underflows to 0.0 and dx errs by ~0.000203.
    if fused_add:
        out = ln_bwd_ext.ln_bwd_fused_add_xhat(dy, dy2, xhat, vars_t, gamma, betta, False)
        ref = _ref_ln_bwd_from_xhat_f32(xhat, dy, gamma, vars_t, dy2)
    else:
        out = ln_bwd_ext.ln_bwd_xhat(dy, xhat, vars_t, gamma, betta, False)
        ref = _ref_ln_bwd_from_xhat_f32(xhat, dy, gamma, vars_t)

    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=1e-5)


@pytest.mark.parametrize("batch,hidden", [(2, 256), (3, 384), (4, 768), (2, 1536)])
@pytest.mark.parametrize("fused_add", [False, True])
def test_fp16_layernorm_backward_random_matches_torch_ref(ln_bwd_ext, batch, hidden, fused_add):
    torch.manual_seed(42)
    device = torch.device(get_accelerator().current_device_name())
    x = torch.randn((batch, hidden), dtype=torch.float16, device=device)
    dy = torch.randn((batch, hidden), dtype=torch.float16, device=device)
    dy2 = torch.randn((batch, hidden), dtype=torch.float16, device=device)
    gamma = (torch.rand(hidden, dtype=torch.float16, device=device) + 0.5).half()
    betta = (torch.randn(hidden, dtype=torch.float16, device=device) * 0.1).half()

    eps = 1e-3
    x_f = x.float().detach().requires_grad_(True)
    y_f = F.layer_norm(x_f, (hidden, ), weight=gamma.float(), bias=betta.float(), eps=eps)
    y_f.backward(dy.float())
    ref = x_f.grad + dy2.float() if fused_add else x_f.grad

    means_t = x.float().mean(dim=1).half()
    vars_t = (x.float().var(dim=1, unbiased=False) + eps).half()
    xhat = ((x.float() - means_t.float().unsqueeze(1)) * torch.rsqrt(vars_t.float().unsqueeze(1))).half()

    if fused_add:
        out_x = ln_bwd_ext.ln_bwd_fused_add_x(dy, dy2, x, vars_t, means_t, gamma)
        out_xhat = ln_bwd_ext.ln_bwd_fused_add_xhat(dy, dy2, xhat, vars_t, gamma, betta, False)
    else:
        out_x = ln_bwd_ext.ln_bwd_x(dy, x, vars_t, means_t, gamma)
        out_xhat = ln_bwd_ext.ln_bwd_xhat(dy, xhat, vars_t, gamma, betta, False)

    assert torch.isfinite(out_x).all()
    assert torch.isfinite(out_xhat).all()
    torch.testing.assert_close(out_x.float(), ref, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(out_xhat.float(), ref, rtol=1e-2, atol=2e-2)


@pytest.mark.parametrize("kernel", ["xhat", "xhat_invertible", "x"])
@pytest.mark.parametrize("fused_add", [False, True])
def test_fp16_layernorm_backward_overflow_out_grad_times_gamma(ln_bwd_ext, kernel, fused_add):
    device = torch.device(get_accelerator().current_device_name())
    # row_stride = hidden // 2 = 320 with blockDim.x = 128 hits both main loop (0..255) and high_index tail (256..319).
    hidden = 640
    signs = torch.where(torch.arange(hidden, device=device) % 2 == 0, 1.0, -1.0)
    x = signs.unsqueeze(0).half()
    # Both out_grad and gamma are finite in FP16, while out_grad * gamma = 90000 > FP16 max (65504).
    # Because out_grad * gamma is constant across the row, the exact input gradient is 0 (or dy2).
    dy = torch.full((1, hidden), 300.0, dtype=torch.float16, device=device)
    dy2 = torch.full((1, hidden), 0.5, dtype=torch.float16, device=device)
    gamma = torch.full((hidden, ), 300.0, dtype=torch.float16, device=device)
    betta = torch.zeros(hidden, dtype=torch.float16, device=device)
    means_t = torch.tensor([0.0], dtype=torch.float16, device=device)
    vars_t = torch.tensor([1.0], dtype=torch.float16, device=device)

    if kernel == "x":
        if fused_add:
            out = ln_bwd_ext.ln_bwd_fused_add_x(dy, dy2, x, vars_t, means_t, gamma)
            ref = _ref_ln_bwd_from_x_f32(x, dy, gamma, means_t, vars_t, dy2)
        else:
            out = ln_bwd_ext.ln_bwd_x(dy, x, vars_t, means_t, gamma)
            ref = _ref_ln_bwd_from_x_f32(x, dy, gamma, means_t, vars_t)
    elif kernel == "xhat_invertible":
        vals_hat = (x.float() * gamma.float().unsqueeze(0) + betta.float().unsqueeze(0)).half()
        if fused_add:
            out = ln_bwd_ext.ln_bwd_fused_add_xhat(dy, dy2, vals_hat, vars_t, gamma, betta, True)
            ref = _ref_ln_bwd_from_xhat_f32(x, dy, gamma, vars_t, dy2)
        else:
            out = ln_bwd_ext.ln_bwd_xhat(dy, vals_hat, vars_t, gamma, betta, True)
            ref = _ref_ln_bwd_from_xhat_f32(x, dy, gamma, vars_t)
    else:
        if fused_add:
            out = ln_bwd_ext.ln_bwd_fused_add_xhat(dy, dy2, x, vars_t, gamma, betta, False)
            ref = _ref_ln_bwd_from_xhat_f32(x, dy, gamma, vars_t, dy2)
        else:
            out = ln_bwd_ext.ln_bwd_xhat(dy, x, vars_t, gamma, betta, False)
            ref = _ref_ln_bwd_from_xhat_f32(x, dy, gamma, vars_t)

    assert torch.isfinite(out).all(), (f"non-finite outputs detected (nan={torch.isnan(out).sum().item()}, "
                                       f"inf={torch.isinf(out).sum().item()})")
    torch.testing.assert_close(out.float(), ref, rtol=1e-3, atol=1e-2)


@pytest.mark.parametrize("fused_add", [False, True])
def test_fp16_layernorm_backward_overflow_invertible_sub(ln_bwd_ext, fused_add):
    device = torch.device(get_accelerator().current_device_name())
    # row_stride = hidden // 2 = 320 with blockDim.x = 128 hits both main loop and high_index tail.
    hidden = 640
    # vals_hat - betta = 65536 overflows FP16, while (vals_hat - betta) / gamma = ±3.2768 is finite.
    signs = torch.where(torch.arange(hidden, device=device) % 2 == 0, 1.0, -1.0)
    vals_hat = (32768.0 * signs).unsqueeze(0).half()
    betta = (-32768.0 * signs).half()
    gamma = (20000.0 * signs).half()
    dy = torch.full((1, hidden), 1e-3, dtype=torch.float16, device=device)
    dy2 = torch.full((1, hidden), 0.5, dtype=torch.float16, device=device)
    vars_t = torch.tensor([1.0], dtype=torch.float16, device=device)
    xhat = ((vals_hat.float() - betta.float().unsqueeze(0)) / gamma.float().unsqueeze(0)).half()

    if fused_add:
        out = ln_bwd_ext.ln_bwd_fused_add_xhat(dy, dy2, vals_hat, vars_t, gamma, betta, True)
        ref = _ref_ln_bwd_from_xhat_f32(xhat, dy, gamma, vars_t, dy2)
    else:
        out = ln_bwd_ext.ln_bwd_xhat(dy, vals_hat, vars_t, gamma, betta, True)
        ref = _ref_ln_bwd_from_xhat_f32(xhat, dy, gamma, vars_t)

    assert torch.isfinite(out).all(), (f"non-finite outputs detected (nan={torch.isnan(out).sum().item()}, "
                                       f"inf={torch.isinf(out).sum().item()})")
    torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=2e-2)


@pytest.mark.parametrize("kernel", ["xhat", "x"])
@pytest.mark.parametrize("idx", [0, 512])
def test_fp16_layernorm_backward_overflow_fused_add_cancel(ln_bwd_ext, kernel, idx):
    device = torch.device(get_accelerator().current_device_name())
    # row_stride = hidden // 2 = 320 with blockDim.x = 128; idx=0 hits main loop and idx=512 hits high_index tail.
    hidden = 640
    signs = torch.where(torch.arange(hidden, device=device) % 2 == 0, 1.0, -1.0)
    x = signs.unsqueeze(0).half()
    dy = torch.zeros((1, hidden), dtype=torch.float16, device=device)
    dy[0, idx] = 300.0
    dy2 = torch.zeros((1, hidden), dtype=torch.float16, device=device)
    # Exact dx[0, idx] = 89718.75 > FP16 max (65504), while dx[0, idx] + dy2[0, idx] = 49718.75 is finite.
    dy2[0, idx] = -40000.0
    gamma = torch.full((hidden, ), 300.0, dtype=torch.float16, device=device)
    betta = torch.zeros(hidden, dtype=torch.float16, device=device)
    means_t = torch.tensor([0.0], dtype=torch.float16, device=device)
    vars_t = torch.tensor([1.0], dtype=torch.float16, device=device)

    if kernel == "x":
        out = ln_bwd_ext.ln_bwd_fused_add_x(dy, dy2, x, vars_t, means_t, gamma)
        ref = _ref_ln_bwd_from_x_f32(x, dy, gamma, means_t, vars_t, dy2)
    else:
        out = ln_bwd_ext.ln_bwd_fused_add_xhat(dy, dy2, x, vars_t, gamma, betta, False)
        ref = _ref_ln_bwd_from_xhat_f32(x, dy, gamma, vars_t, dy2)

    assert torch.isfinite(out).all(), (f"non-finite outputs detected (nan={torch.isnan(out).sum().item()}, "
                                       f"inf={torch.isinf(out).sum().item()})")
    torch.testing.assert_close(out.float(), ref, rtol=1e-3, atol=1e-1)
