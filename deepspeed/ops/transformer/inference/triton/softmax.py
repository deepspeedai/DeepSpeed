# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import torch
import triton
import triton.language as tl
'''
softmax
modified the triton kernel in
https://github.com/openai/triton/blob/34817ecc954a6f4ca7b4dfb352fdde1f8bd49ca5/python/tutorials/02-fused-softmax.py
'''

_SOFTMAX_SHORT_MAX_N = 512
_SOFTMAX_SHORT_MIN_M = 1024
_SOFTMAX_PACK_TARGET_ELEMS = 2048


@triton.jit
def softmax_kernel(output_ptr, input_ptr, stride, n_cols, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0).to(tl.int64)
    row_start_ptr = input_ptr + row_idx * stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    input_ptrs = row_start_ptr + col_offsets
    row = tl.load(input_ptrs, mask=col_offsets < n_cols, other=-float('inf')).to(tl.float32)
    row_minus_max = row - tl.max(row, axis=0)
    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis=0)
    softmax_output = numerator / denominator
    output_row_start_ptr = output_ptr + row_idx * stride
    output_ptrs = output_row_start_ptr + col_offsets
    tl.store(output_ptrs, softmax_output, mask=col_offsets < n_cols)


@triton.jit(do_not_specialize=("n_rows", ))
def _softmax_short_rows_kernel(
    output_ptr,
    input_ptr,
    stride,
    n_rows,
    n_cols: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < n_rows) & (cols[None, :] < n_cols)
    offs = rows[:, None] * stride + cols[None, :]

    x = tl.load(input_ptr + offs, mask=mask, other=-float('inf')).to(tl.float32)
    x_max = tl.max(x, axis=1)
    num = tl.exp(x - x_max[:, None])
    den = tl.sum(num, axis=1)
    out = num / den[:, None]
    tl.store(output_ptr + offs, out, mask=mask)


@triton.jit
def masked_softmax_kernel(output_ptr, input_ptr, stride, mask_ptr, mask_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0).to(tl.int64)
    row_start_ptr = input_ptr + row_idx * stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    input_ptrs = row_start_ptr + col_offsets
    mask_ptrs = mask_ptr + col_offsets + row_idx * mask_stride  # mask_stride is 0 for 1d mask
    row = tl.load(input_ptrs, mask=col_offsets < n_cols, other=-float('inf')).to(tl.float32)
    mask = tl.load(mask_ptrs, mask=col_offsets < n_cols, other=0).to(tl.float32)
    row_masked = row + mask
    row_minus_max = row_masked - tl.max(row_masked, axis=0)
    numerator = tl.exp(row_minus_max)
    denominator = tl.sum(numerator, axis=0)
    softmax_output = numerator / denominator
    output_row_start_ptr = output_ptr + row_idx * stride
    output_ptrs = output_row_start_ptr + col_offsets
    tl.store(output_ptrs, softmax_output, mask=col_offsets < n_cols)


@triton.jit(do_not_specialize=("n_rows", ))
def _masked_softmax_short_rows_kernel(
    output_ptr,
    input_ptr,
    stride,
    mask_ptr,
    mask_stride,
    n_rows,
    n_cols: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MASK_1D: tl.constexpr,
):
    pid_m = tl.program_id(0).to(tl.int64)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    row_mask = rows < n_rows
    col_mask = cols < n_cols
    mask = row_mask[:, None] & col_mask[None, :]
    offs = rows[:, None] * stride + cols[None, :]

    x = tl.load(input_ptr + offs, mask=mask, other=-float('inf')).to(tl.float32)
    if MASK_1D:
        m = tl.load(mask_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        x_masked = x + m[None, :]
    else:
        m_offs = rows[:, None] * mask_stride + cols[None, :]
        m = tl.load(mask_ptr + m_offs, mask=mask, other=0.0).to(tl.float32)
        x_masked = x + m
    x_max = tl.max(x_masked, axis=1)
    num = tl.exp(x_masked - x_max[:, None])
    den = tl.sum(num, axis=1)
    out = num / den[:, None]
    tl.store(output_ptr + offs, out, mask=mask)


def softmax(input: torch.Tensor, mask: torch.Tensor = None, dim=-1) -> torch.Tensor:
    assert input.is_contiguous()
    assert (dim == -1) or (dim == len(input.shape) - 1), "Only dim=-1 is supported"

    use_mask = False if mask is None else True
    input_arg = input.view(-1, input.shape[-1])
    n_rows, n_cols = input_arg.shape
    # Allocate output
    output = torch.empty_like(input)
    if n_rows == 0:
        return output
    if n_cols <= _SOFTMAX_SHORT_MAX_N and n_rows >= _SOFTMAX_SHORT_MIN_M:
        block_n = max(16, triton.next_power_of_2(n_cols))
        block_m = max(1, _SOFTMAX_PACK_TARGET_ELEMS // block_n)
        grid = (triton.cdiv(n_rows, block_m), )
        if use_mask:
            assert mask.is_contiguous()
            mask = mask.view(-1, mask.shape[-1])
            mask_stride = mask.shape[-1] if mask.shape[-2] > 1 else 0
            _masked_softmax_short_rows_kernel[grid](
                output,
                input,
                input_arg.stride(0),
                mask,
                mask_stride,
                n_rows,
                n_cols,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                MASK_1D=(mask_stride == 0),
                num_warps=4,
            )
        else:
            _softmax_short_rows_kernel[grid](
                output,
                input,
                input_arg.stride(0),
                n_rows,
                n_cols,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                num_warps=4,
            )
        return output
    BLOCK_SIZE = max(triton.next_power_of_2(n_cols), 2)
    num_warps = 4
    if BLOCK_SIZE >= 2048:
        num_warps = 8
    if BLOCK_SIZE >= 4096:
        num_warps = 16
    if use_mask:
        assert mask.is_contiguous()
        mask = mask.view(-1, mask.shape[-1])
        mask_stride = mask.shape[-1] if mask.shape[-2] > 1 else 0
        masked_softmax_kernel[(n_rows, )](
            output,
            input,
            input_arg.stride(0),
            mask,
            mask_stride,
            n_cols,
            num_warps=num_warps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
    else:
        softmax_kernel[(n_rows, )](
            output,
            input,
            input_arg.stride(0),
            n_cols,
            num_warps=num_warps,
            BLOCK_SIZE=BLOCK_SIZE,
        )
    return output
