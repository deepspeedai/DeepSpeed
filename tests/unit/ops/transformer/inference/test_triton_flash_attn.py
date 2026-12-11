# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import pytest
import torch
import deepspeed
from .inference_test_utils import allclose


def ref_torch_attention(q, k, v, sm_scale):
    p = torch.matmul(q.float(), k.float().transpose(-2, -1)) * sm_scale
    p = torch.softmax(p, dim=-1)
    return torch.matmul(p, v.float()).to(dtype=q.dtype)


@pytest.mark.inference_ops
@pytest.mark.parametrize("block_128,N_CTX", [(False, 16), (True, 100), (True, 129)])
def test_triton_flash_attn_non_aligned_seq(block_128, N_CTX, dtype=torch.float16):
    if not deepspeed.get_accelerator().is_triton_supported():
        pytest.skip("triton is not supported on this system")
    if not deepspeed.HAS_TRITON:
        pytest.skip("triton is not installed")

    from deepspeed.ops.transformer.inference.triton_ops import triton_flash_attn

    torch.manual_seed(20)
    batch, heads, d_head = 1, 2, 64
    sm_scale = d_head**-0.5
    dev = deepspeed.accelerator.get_accelerator().device_name()
    q = torch.empty((batch, heads, N_CTX, d_head), dtype=dtype, device=dev).normal_(mean=0, std=.5)
    k = torch.empty((batch, heads, N_CTX, d_head), dtype=dtype, device=dev).normal_(mean=0, std=.5)
    v = torch.empty((batch, heads, N_CTX, d_head), dtype=dtype, device=dev).normal_(mean=0, std=.5)

    ref_out = ref_torch_attention(q, k, v, sm_scale)
    tri_out = triton_flash_attn()(q, k, v, sm_scale, block_128=block_128)
    assert allclose(ref_out, tri_out)
