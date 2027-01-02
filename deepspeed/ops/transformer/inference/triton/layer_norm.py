# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import torch
import triton
import triton.language as tl
'''
layer-normalization
modified the triton kernel in
https://github.com/openai/triton/blob/34817ecc954a6f4ca7b4dfb352fdde1f8bd49ca5/python/tutorials/05-layer-norm.py
'''

_LN_SHORT_MAX_N = 512
_LN_SHORT_MIN_M = 1024
_LN_PACK_TARGET_ELEMS = 2048


@triton.jit
def layer_norm_kernel(
    Out,
    A,
    Weight,
    Bias,
    stride,
    N,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    # position of elements processed by this program
    row = tl.program_id(0).to(tl.int64)
    Out += row * stride
    A += row * stride
    if N <= BLOCK_SIZE:
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        a = tl.load(A + cols, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(a, axis=0) / N
        diff = tl.where(mask, a - mean, 0.0)
        var = tl.sum(diff * diff, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        weight = tl.load(Weight + cols, mask=mask, other=0.0)
        bias = tl.load(Bias + cols, mask=mask, other=0.0)
        out = diff * rstd * weight + bias
        tl.store(Out + cols, out, mask=mask)
    else:
        # compute mean
        _mean = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        for off in range(0, N, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            a = tl.load(A + cols, mask=cols < N, other=0.0).to(tl.float32)
            _mean += a
        mean = tl.sum(_mean, axis=0) / N
        # compute variance
        _var = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
        for off in range(0, N, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            a = tl.load(A + cols, mask=cols < N, other=0.0).to(tl.float32)
            a = tl.where(cols < N, a - mean, 0.0)
            _var += a * a
        var = tl.sum(_var, axis=0) / N
        rstd = tl.rsqrt(var + eps)
        # multiply by weight and add bias
        for off in range(0, N, BLOCK_SIZE):
            cols = off + tl.arange(0, BLOCK_SIZE)
            mask = cols < N
            weight = tl.load(Weight + cols, mask=mask, other=0.0)
            bias = tl.load(Bias + cols, mask=mask, other=0.0)
            a = tl.load(A + cols, mask=mask, other=0.0).to(tl.float32)
            a_hat = (a - mean) * rstd
            out = a_hat * weight + bias
            # write-back
            tl.store(Out + cols, out, mask=mask)


@triton.jit(do_not_specialize=("M", ))
def _layer_norm_short_rows_kernel(
    Out,
    A,
    Weight,
    Bias,
    stride,
    M,
    N: tl.constexpr,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    row_mask = rows < M
    col_mask = cols < N
    mask = row_mask[:, None] & col_mask[None, :]
    offs = rows[:, None] * stride + cols[None, :]

    a = tl.load(A + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(a, axis=1) / N
    diff = tl.where(mask, a - mean[:, None], 0.0)
    var = tl.sum(diff * diff, axis=1) / N
    rstd = tl.rsqrt(var + eps)

    weight = tl.load(Weight + cols, mask=col_mask, other=0.0)
    bias = tl.load(Bias + cols, mask=col_mask, other=0.0)
    out = diff * rstd[:, None] * weight[None, :] + bias[None, :]
    tl.store(Out + offs, out, mask=mask)


def layer_norm(a, weight, bias, eps):
    assert a.is_contiguous()
    assert weight.is_contiguous()
    assert bias.is_contiguous()

    # allocate output
    out = torch.empty_like(a)
    # reshape input data into 2D tensor
    a_arg = a.view(-1, a.shape[-1])
    M, N = a_arg.shape
    if M == 0:
        return out
    if N <= _LN_SHORT_MAX_N and M >= _LN_SHORT_MIN_M:
        block_n = max(16, triton.next_power_of_2(N))
        block_m = max(1, _LN_PACK_TARGET_ELEMS // block_n)
        _layer_norm_short_rows_kernel[(triton.cdiv(M, block_m), )](
            out,
            a_arg,
            weight,
            bias,
            a_arg.stride(0),
            M,
            N,
            eps,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
        )
        return out
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = 65536 // a.element_size()
    BLOCK_SIZE = min(MAX_FUSED_SIZE, triton.next_power_of_2(N))
    BLOCK_SIZE = max(BLOCK_SIZE, 128)
    BLOCK_SIZE = min(BLOCK_SIZE, 4096)
    BLOCK_SIZE = BLOCK_SIZE if N <= 4096 else 8192
    # heuristics for number of warps
    num_warps = min(max(BLOCK_SIZE // 256, 1), 8)
    layer_norm_kernel[(M, )](
        out,
        a_arg,
        weight,
        bias,
        a_arg.stride(0),
        N,
        eps,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    return out
