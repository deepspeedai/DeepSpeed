# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

import deepspeed.comm as dist


class _AllGatherSequence(torch.autograd.Function):

    @staticmethod
    def forward(ctx, local_tensor, process_group, lengths, start):
        ctx.process_group = process_group
        ctx.start = start
        ctx.local_len = local_tensor.shape[1]

        pad_len = max(lengths) - ctx.local_len
        if pad_len:
            local_tensor = F.pad(local_tensor, (0, 0, 0, pad_len))
        local_tensor = local_tensor.contiguous()
        parts = [torch.zeros_like(local_tensor) for _ in lengths]
        dist.all_gather(parts, local_tensor, group=process_group)
        return torch.cat([part[:, :length, :] for part, length in zip(parts, lengths)], dim=1)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        # Each rank's loss can depend on every shard. Sum those contributions
        # before selecting this rank's slice, without modifying the incoming gradient.
        grad_full = grad_output.clone(memory_format=torch.contiguous_format)
        dist.all_reduce(grad_full, op=dist.ReduceOp.SUM, group=ctx.process_group)
        grad_local = grad_full[:, ctx.start:ctx.start + ctx.local_len, :]
        return grad_local.contiguous(), None, None, None


def _gather_sequence(local_tensor, process_group, lengths, start):
    """Gather dim-1 shards given their unpadded lengths and this rank's offset."""
    if len(lengths) == 1:
        return local_tensor.clone(memory_format=torch.contiguous_format)
    return _AllGatherSequence.apply(local_tensor, process_group, lengths, start)
