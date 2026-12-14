# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""Masked per-token scoring from a resident vocabulary-parallel LM head."""

import math
import numbers
import operator
import struct

import torch
from torch.autograd.function import once_differentiable

import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.comm import pg_utils
from deepspeed.sequence.cross_entropy import _resolve_vocab_metadata
from deepspeed.sequence.linear_cross_entropy import _accumulate_matmul, _autocast_dtype, _fp32_logits, _projection_bias


def _divide_by_temperature(values, temperature):
    # Split extreme divisors into representable powers of two and a residual. This keeps
    # FP32 tiles on device even when the Python scalar would round to zero or infinity.
    while temperature < 2.0**-126:
        values.mul_(2.0**126)
        temperature *= 2.0**126
    while temperature > 2.0**126:
        values.mul_(2.0**-126)
        temperature *= 2.0**-126
    return values if temperature == 1.0 else values.div_(temperature)


class _VocabParallelLinearLogProbs(torch.autograd.Function):

    @staticmethod
    def forward(ctx, hidden, weight, bias, target, tp_group, vocab_start, temperature, chunk_size, vocab_chunk_size,
                compute_dtype, return_entropy):
        ctx.set_materialize_grads(False)
        num_tokens = hidden.shape[0]
        m = hidden.new_full((num_tokens, ), -float("inf"), dtype=torch.float32)
        s = torch.zeros_like(m)
        w = torch.zeros_like(m) if return_entropy else None
        selected = torch.zeros_like(m)
        ids = target - vocab_start

        # For cold distributions subtract the maximum before scaling to avoid overflowing
        # a common offset. For hot ones shrink the logits first so their difference fits.
        projection_temperature = max(temperature, 1.0)
        centered_temperature = min(temperature, 1.0)
        # Vocabulary tiles outermost, so each weight tile is converted to the compute dtype once rather
        # than once per token chunk; the running statistics are per token and small.
        for col in range(0, weight.shape[0], vocab_chunk_size):
            end = min(col + vocab_chunk_size, weight.shape[0])
            weight_block = weight[col:end].to(compute_dtype)
            b = None if bias is None else _projection_bias(bias[col:end], compute_dtype)
            for row in range(0, num_tokens, chunk_size):
                rows = slice(row, row + chunk_size)
                z = _fp32_logits(hidden[rows].to(compute_dtype), weight_block, b)
                _divide_by_temperature(z, projection_temperature)
                m_rows = m[rows]
                new_m = torch.maximum(m_rows, z.amax(-1))
                seen = m_rows != -float("inf")
                shift = _divide_by_temperature(torch.where(seen, m_rows - new_m, 0.0), centered_temperature)
                scale = torch.where(seen, shift.exp(), 0.0)
                centered = torch.where(new_m.unsqueeze(-1) != -float("inf"), z - new_m.unsqueeze(-1), -float("inf"))
                _divide_by_temperature(centered, centered_temperature)
                p = centered.exp()
                if return_entropy:
                    terms = torch.where(p > 0, p * centered, 0.0)
                    w[rows] = torch.where(scale > 0, scale * (w[rows] + shift * s[rows]), 0.0) + terms.sum(-1)
                s[rows] = s[rows] * scale + p.sum(-1)
                m[rows] = new_m
                block_ids = ids[rows]
                in_block = (block_ids >= col) & (block_ids < end)
                values = z.gather(1, (block_ids - col).clamp(0, end - col - 1).unsqueeze(-1)).squeeze(-1)
                selected[rows] = torch.where(in_block, values, selected[rows])

        # One reduction per call, outside the rank-local vocabulary loop: an empty shard runs no tile and
        # still joins it. Peers agreed on the token count, so they skip it together.
        parallel = pg_utils.is_parallel(tp_group) and num_tokens > 0
        global_m = m.clone()
        if parallel:
            dist.all_reduce(global_m, op=dist.ReduceOp.MAX, group=tp_group)
        seen = m != -float("inf")
        shift = _divide_by_temperature(torch.where(seen, m - global_m, 0.0), centered_temperature)
        scale = torch.where(seen, shift.exp(), 0.0)
        in_shard = (ids >= 0) & (ids < weight.shape[0])
        selected = torch.where(in_shard, selected - global_m, 0.0)
        stats = [s * scale, _divide_by_temperature(selected, centered_temperature)]
        if return_entropy:
            stats.append(torch.where(scale > 0, scale * (w + shift * s), 0.0))
        stats = torch.stack(stats)
        if parallel:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=tp_group)
        normalizers = stats[0].log()
        logprobs = stats[1] - normalizers
        entropy = normalizers - stats[2] / stats[0] if return_entropy else None

        ctx.save_for_backward(hidden, weight, bias, target, global_m, normalizers, entropy)
        ctx.tp_group = tp_group
        ctx.vocab_start = vocab_start
        ctx.projection_temperature = projection_temperature
        ctx.centered_temperature = centered_temperature
        ctx.chunk_size = chunk_size
        ctx.vocab_chunk_size = vocab_chunk_size
        ctx.compute_dtype = compute_dtype
        return logprobs, entropy

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_logprobs, grad_entropy):
        hidden, weight, bias, target, maxima, normalizers, entropy = ctx.saved_tensors
        # Recompute the tiles exactly as forward did, whatever autocast context backward runs in: the saved
        # maxima and normalizers belong to forward's projection.
        with torch.autocast(hidden.device.type, enabled=False):
            return _VocabParallelLinearLogProbs._backward(ctx, hidden, weight, bias, target, maxima, normalizers,
                                                          entropy, grad_logprobs, grad_entropy)

    @staticmethod
    def _backward(ctx, hidden, weight, bias, target, maxima, normalizers, entropy, grad_logprobs, grad_entropy):
        need_hidden, need_weight, need_bias = ctx.needs_input_grad[:3]
        compute_dtype = ctx.compute_dtype
        # A scaled fp16 logit gradient can exceed fp16 range before the products sum it back down; bf16 has
        # fp32's range.
        grad_dtype = torch.float32 if compute_dtype == torch.float16 else compute_dtype
        grad_hidden = torch.zeros_like(hidden, dtype=torch.float32) if need_hidden else None
        grad_weight = torch.zeros_like(weight) if need_weight else None
        grad_bias = torch.zeros_like(bias, dtype=torch.float32) if need_bias else None
        # The weight gradient is summed in fp32 one vocabulary tile at a time, never for the whole shard.
        tile_grad = None
        if need_weight and weight.dtype != torch.float32:
            tile_grad = weight.new_empty((min(ctx.vocab_chunk_size, weight.shape[0]), weight.shape[1]),
                                         dtype=torch.float32)
        ids = target - ctx.vocab_start
        undefined = (maxima == -float("inf")).unsqueeze(-1)

        for col in range(0, weight.shape[0], ctx.vocab_chunk_size):
            end = min(col + ctx.vocab_chunk_size, weight.shape[0])
            weight_block = weight[col:end].to(compute_dtype)
            weight_operand = weight_block.to(grad_dtype)
            b = None if bias is None else _projection_bias(bias[col:end], compute_dtype)
            if need_weight:
                accumulator = grad_weight[col:end] if tile_grad is None else tile_grad[:end - col].zero_()
            for row in range(0, hidden.shape[0], ctx.chunk_size):
                rows = slice(row, row + ctx.chunk_size)
                h = hidden[rows].to(compute_dtype)
                log_p = _fp32_logits(h, weight_block, b)
                _divide_by_temperature(log_p, ctx.projection_temperature)
                log_p.sub_(maxima[rows].unsqueeze(-1))
                _divide_by_temperature(log_p, ctx.centered_temperature)
                log_p.sub_(normalizers[rows].unsqueeze(-1))
                p = log_p.exp()
                grad = torch.zeros_like(log_p)
                if grad_logprobs is not None:
                    g = grad_logprobs[rows].float()
                    grad.sub_(p * g.unsqueeze(-1))
                    # Fixed-shape scatter: clamped columns with zero updates keep rows whose target lies
                    # in another vocabulary block out of this tile without a data-dependent index, so the
                    # block never synchronizes with the host.
                    block_ids = ids[rows]
                    in_block = (block_ids >= col) & (block_ids < end)
                    columns = (block_ids - col).clamp(0, end - col - 1).unsqueeze(-1)
                    grad.scatter_add_(1, columns, torch.where(in_block, g, 0.0).unsqueeze(-1))
                if grad_entropy is not None:
                    terms = torch.where(p > 0, p * (log_p + entropy[rows].unsqueeze(-1)), 0.0)
                    grad.sub_(terms * grad_entropy[rows].float().unsqueeze(-1))
                grad.masked_fill_(undefined[rows], 0.0)
                # Defer amplification until after accumulation: individual terms can
                # overflow before cancelling across vocabulary tiles or TP ranks.
                _divide_by_temperature(grad, ctx.projection_temperature)
                if need_bias:
                    grad_bias[col:end].add_(grad.sum(0))
                grad = grad.to(grad_dtype)
                if need_weight:
                    _accumulate_matmul(accumulator, grad.t(), h.to(grad_dtype))
                if need_hidden:
                    _accumulate_matmul(grad_hidden[rows], grad, weight_operand)
            if need_weight:
                _divide_by_temperature(accumulator, ctx.centered_temperature)
                if tile_grad is not None:
                    grad_weight[col:end].copy_(accumulator)

        if need_hidden:
            # This call replaces the column-parallel head, including its input-gradient reduction.
            if hidden.numel() and pg_utils.is_parallel(ctx.tp_group):
                dist.all_reduce(grad_hidden, group=ctx.tp_group)
            grad_hidden = _divide_by_temperature(grad_hidden, ctx.centered_temperature).to(hidden.dtype)
        if need_bias:
            grad_bias = _divide_by_temperature(grad_bias, ctx.centered_temperature).to(bias.dtype)
        return grad_hidden, grad_weight, grad_bias, None, None, None, None, None, None, None, None


def _is_int64_index(value):
    if isinstance(value, bool):
        return False
    try:
        return -(2**63) <= operator.index(value) < 2**63
    except (TypeError, ValueError, OverflowError, RuntimeError):
        return False


def _group_device(tp_group):
    """The device a tensor must be on for ``tp_group``'s collectives, or None if any device works."""
    if dist.get_backend(tp_group) == "gloo":
        return None
    return torch.device(get_accelerator().current_device_name())


def _rank_local_scoring_error(hidden,
                              weight,
                              bias,
                              target,
                              position_mask,
                              vocab_start_index,
                              vocab_end_index,
                              temperature,
                              chunk_size,
                              vocab_chunk_size,
                              comm_device=None):
    """Return ``(error class, message)`` for checks that one process settles alone.

    None of these failures can be fixed by a tensor-parallel peer, so in a parallel group the
    caller must reduce the failure flag before any rank raises: a peer that passed would
    otherwise enter the first collective and wait for the process-group timeout instead of
    failing with a clear error.
    """
    if hidden.ndim < 2 or hidden.shape[:-1] != target.shape:
        return ValueError, "hidden and target must have matching non-hidden dimensions"
    if weight.ndim != 2 or weight.shape[1] != hidden.shape[-1]:
        return ValueError, "weight must have shape [local_vocab, hidden]"
    if bias is not None and bias.shape != weight.shape[:1]:
        return ValueError, "bias must have shape [local_vocab]"
    if (vocab_start_index is None) != (vocab_end_index is None):
        return ValueError, "vocab_start_index and vocab_end_index must be provided together"
    bounds = (vocab_start_index, vocab_end_index)
    if vocab_start_index is not None and not all(_is_int64_index(bound) for bound in bounds):
        return TypeError, "vocab_start_index and vocab_end_index must be int64 integers"
    if isinstance(temperature, torch.Tensor):
        # A scoring option, not a parameter: the scorer returns no gradient for it.
        if temperature.requires_grad:
            return ValueError, "temperature must not require grad"
        if temperature.is_complex() or temperature.dtype == torch.bool:
            return TypeError, "temperature must be a real number"
        if temperature.numel() != 1:
            return ValueError, "temperature must be a scalar"
    elif isinstance(temperature, bool) or not isinstance(temperature, numbers.Real):
        return TypeError, "temperature must be a real number"
    try:
        temperature = float(temperature)
    except (TypeError, ValueError, OverflowError, RuntimeError):
        return ValueError, "temperature must be a finite real scalar"
    if not math.isfinite(temperature) or temperature <= 0:
        return ValueError, "temperature must be finite and positive"
    if any(not isinstance(size, int) or isinstance(size, bool) or not 0 < size < 2**63
           for size in (chunk_size, vocab_chunk_size)):
        return ValueError, "chunk_size and vocab_chunk_size must be positive int64 integers"
    if target.dtype not in (torch.int32, torch.int64):
        return TypeError, "target must contain integer vocabulary IDs"
    if position_mask is not None and (position_mask.shape != target.shape or position_mask.dtype != torch.bool):
        return ValueError, "position_mask must be boolean and have the same shape as target"
    tensors = [hidden, weight, target]
    tensors.extend(tensor for tensor in (bias, position_mask) if tensor is not None)
    if any(tensor.device != hidden.device for tensor in tensors):
        return ValueError, "all scoring inputs must be on the same device"
    if comm_device is not None and hidden.device.type != comm_device.type:
        return ValueError, f"scoring inputs must be on {comm_device.type} for this tensor-parallel group"
    if any(not tensor.is_floating_point() for tensor in (hidden, weight) + (() if bias is None else (bias, ))):
        return TypeError, "hidden, weight and bias must be floating point"
    if any(hasattr(tensor, "ds_id") for tensor in (weight, bias) if tensor is not None):
        return ValueError, "streamed scoring requires resident head parameters; ZeRO-3 is not supported"
    return None


def vocab_parallel_linear_logprobs(hidden,
                                   weight,
                                   target,
                                   bias=None,
                                   position_mask=None,
                                   tp_group=None,
                                   vocab_start_index=None,
                                   vocab_end_index=None,
                                   temperature=1.0,
                                   return_entropy=False,
                                   ignore_index=-100,
                                   chunk_size=256,
                                   vocab_chunk_size=8192):
    """Return ``(logprobs, entropy_or_None)`` without materializing full local logits.

    ``hidden`` is ``[..., H]``, ``weight`` is ``[local_vocab, H]`` and ``target`` contains global
    vocabulary IDs with shape ``hidden.shape[:-1]``. Optional boolean ``position_mask`` has that
    same shape. Masked and ``ignore_index`` positions are skipped before projection and have zero
    outputs and zero scoring gradients. Outputs are FP32, shaped like ``target``, with no reduction.
    Entropy is computed only when ``return_entropy=True``. The caller aligns hidden states, targets
    and masks for causal prediction; the function does not shift them.

    The distribution is ``softmax(linear(hidden, weight, bias) / temperature)`` across the full
    vocabulary, not a top-k/top-p or repetition-penalized sampling distribution. Only plain resident
    linear heads are supported (no ZeRO-3 parameters or implicit model-specific logit transforms).
    Projection dtype follows autocast, or the promoted hidden/weight dtype otherwise. FP16
    projections add bias in FP32. Temperature must be a finite, positive real scalar.

    ``tp_group=None`` means no TP, even in a distributed job. TP peers must provide identical
    hidden states, targets, masks, scoring options and hidden-gradient requirements, and backpropagate
    the same loss. Vocabulary shards may be uneven or empty when explicit contiguous bounds are
    supplied. Hidden gradients are summed over TP inside this primitive: pass the head's original
    input, not a tensor already wrapped in the head's TP backward-reduction mapping.

    ``chunk_size`` bounds projected token rows, ``vocab_chunk_size`` bounds local vocabulary
    columns, and backward recomputes these tiles. Only first-order derivatives are supported.
    """
    tp_parallel = pg_utils.is_parallel(tp_group)
    comm_device = _group_device(tp_group) if tp_parallel else None
    local_error = _rank_local_scoring_error(hidden, weight, bias, target, position_mask, vocab_start_index,
                                            vocab_end_index, temperature, chunk_size, vocab_chunk_size, comm_device)
    if tp_parallel:
        # Reduce rank-local validation errors and bounds mode together before entering
        # _resolve_vocab_metadata: if one peer supplies explicit bounds and another omits them,
        # the helper would dispatch an all-gather on one rank and an all-reduce on the other.
        has_explicit_bounds = vocab_start_index is not None
        status = torch.tensor([int(local_error is not None),
                               int(has_explicit_bounds),
                               int(not has_explicit_bounds)],
                              dtype=torch.long,
                              device=comm_device or hidden.device)
        dist.all_reduce(status, op=dist.ReduceOp.MAX, group=tp_group)
        has_error, any_explicit, any_inferred = status.tolist()
        if has_error:
            # The failing rank raises its own specific error; peers name the failure only
            # generically, as their inputs passed every local check.
            error = local_error or (ValueError, "a tensor-parallel peer provided invalid scoring inputs")
            raise error[0](error[1])
        if any_explicit and any_inferred:
            raise ValueError("TP peers must either all provide explicit vocabulary shard bounds or all omit them")
    elif local_error is not None:
        raise local_error[0](local_error[1])
    temperature = float(temperature)
    if vocab_start_index is not None:
        vocab_start_index, vocab_end_index = operator.index(vocab_start_index), operator.index(vocab_end_index)

    start, _, vocab_size = _resolve_vocab_metadata(weight.shape[0],
                                                   vocab_start_index,
                                                   vocab_end_index,
                                                   tp_group,
                                                   hidden.device,
                                                   allow_empty_shards=True)
    if vocab_size == 0:
        raise ValueError("the global vocabulary must be nonempty")
    shape = target.shape
    target = target.reshape(-1).long()
    valid = target != ignore_index
    if position_mask is not None:
        valid = valid & position_mask.reshape(-1)
    valid = valid.reshape(-1)
    if tp_parallel:
        # Check lengths before comparing per-position IDs, so a mismatched mask fails on every
        # peer rather than leaving one rank waiting in a projection-chunk collective.
        # Temperature enters the collective as its float64 bits so peers compare it exactly: a
        # disagreeing temperature still matches every collective but silently changes the
        # distribution each rank computes. Bias presence is checked for the same reason -- a
        # rank with bias and a rank without it produce different logits while collectives match --
        # and the hidden width because the hidden-gradient reduction is shaped by it.
        n = torch.tensor([
            target.numel(), hidden.shape[-1], chunk_size, vocab_chunk_size,
            int(return_entropy),
            int(hidden.requires_grad),
            int.from_bytes(struct.pack(">d", temperature), byteorder="big", signed=True),
            int(bias is not None)
        ],
                         dtype=torch.long,
                         device=hidden.device)
        metadata = torch.empty(dist.get_world_size(tp_group) * n.numel(), dtype=n.dtype, device=n.device)
        dist.all_gather_into_tensor(metadata, n, group=tp_group)
        if not (metadata.view(-1, n.numel()) == n).all().item():
            raise ValueError(
                "TP peers must provide identical token counts, hidden widths, chunk options, temperature, bias "
                "presence and hidden-gradient requirements")
        invalid = (valid & ((target < 0) | (target >= vocab_size))).any().long()
        dist.all_reduce(invalid, op=dist.ReduceOp.MAX, group=tp_group)
        if invalid.item():
            raise ValueError(f"target is out of range for vocabulary size {vocab_size}")
        ids = torch.where(valid, target, -1)
        lower, upper = ids.clone(), ids.clone()
        dist.all_reduce(lower, op=dist.ReduceOp.MIN, group=tp_group)
        dist.all_reduce(upper, op=dist.ReduceOp.MAX, group=tp_group)
        if not torch.equal(lower, upper):
            raise ValueError("TP peers must provide identical targets and position masks")
    else:
        if (valid & ((target < 0) | (target >= vocab_size))).any().item():
            raise ValueError(f"target is out of range for vocabulary size {vocab_size}")

    indices = valid.nonzero().squeeze(-1)
    # Select along the original leading dimensions: flattening and indexing first would copy every hidden
    # state, including the masked positions, before the selection.
    hidden = hidden[valid.view(shape)]
    target = target[valid]
    compute_dtype = _autocast_dtype(hidden.device.type) or torch.promote_types(hidden.dtype, weight.dtype)
    with torch.autocast(hidden.device.type, enabled=False):
        logprobs, entropy = _VocabParallelLinearLogProbs.apply(hidden, weight, bias, target, tp_group, start,
                                                               temperature, chunk_size, vocab_chunk_size,
                                                               compute_dtype, return_entropy)
    logprobs = logprobs.new_zeros(shape.numel()).index_copy(0, indices, logprobs).view(shape)
    if entropy is not None:
        entropy = entropy.new_zeros(shape.numel()).index_copy(0, indices, entropy).view(shape)
    return logprobs, entropy
