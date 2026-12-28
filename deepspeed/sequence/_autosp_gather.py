# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable

import deepspeed.comm as dist


def _all_gather_sequence(local_tensor, process_group, world_size, dim=1):
    """Concatenate uniform sequence shards along ``dim`` across ``process_group``."""
    local_tensor = local_tensor.contiguous()
    shards = [torch.empty_like(local_tensor) for _ in range(world_size)]
    dist.all_gather(shards, local_tensor, group=process_group)
    return torch.cat(shards, dim=dim)


def _reduce_scatter_sequence(grad_output, process_group, world_size, dim=1):
    """Sum ``grad_output`` across ``process_group`` and keep this rank's uniform shard along ``dim``."""
    dim = dim % grad_output.dim()
    moved = grad_output.movedim(dim, 0).contiguous()
    output = moved.new_empty((moved.shape[0] // world_size, ) + tuple(moved.shape[1:]))
    dist.reduce_scatter_tensor(output, moved, op=dist.ReduceOp.SUM, group=process_group)
    return output.movedim(0, dim).contiguous()


class _AllGatherSequence(torch.autograd.Function):

    @staticmethod
    def forward(ctx, local_tensor, process_group, lengths, start):
        ctx.process_group = process_group
        ctx.world_size = len(lengths)
        ctx.start = start
        ctx.local_len = local_tensor.shape[1]
        ctx.uniform = all(length == ctx.local_len for length in lengths)

        if ctx.uniform:
            return _all_gather_sequence(local_tensor, process_group, ctx.world_size, dim=1)

        pad_len = max(lengths) - ctx.local_len
        if pad_len:
            local_tensor = F.pad(local_tensor, (0, 0, 0, pad_len))
        local_tensor = local_tensor.contiguous()
        parts = [torch.empty_like(local_tensor) for _ in lengths]
        dist.all_gather(parts, local_tensor, group=process_group)
        return torch.cat([part[:, :length, :] for part, length in zip(parts, lengths)], dim=1)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        # Each rank's loss can depend on every shard; sum those contributions
        # across the SP group without modifying the incoming gradient tensor.
        if ctx.uniform:
            grad_local = _reduce_scatter_sequence(grad_output, ctx.process_group, ctx.world_size, dim=1)
            return grad_local, None, None, None

        grad_full = grad_output.clone(memory_format=torch.contiguous_format)
        dist.all_reduce(grad_full, op=dist.ReduceOp.SUM, group=ctx.process_group)
        grad_local = grad_full[:, ctx.start:ctx.start + ctx.local_len, :]
        # Clone even when already contiguous (e.g. batch size 1) so grad_full storage is released.
        return grad_local.clone(memory_format=torch.contiguous_format), None, None, None


def _gather_sequence(local_tensor, process_group, lengths, start):
    """Gather dim-1 shards given their unpadded lengths and this rank's offset."""
    if len(lengths) == 1:
        return local_tensor.clone(memory_format=torch.contiguous_format)
    return _AllGatherSequence.apply(local_tensor, process_group, lengths, start)
