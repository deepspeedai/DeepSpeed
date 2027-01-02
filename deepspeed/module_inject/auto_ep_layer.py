# Copyright (c) DeepSpeed Team.
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
#
# Portions of this file are derived from TorchTitan.
# See THIRD_PARTY_NOTICES.md for the BSD-3-Clause notice.

# DeepSpeed Team
"""AutoEP MoE Layer: drop-in replacement for HF MoE blocks with EP support.

Contains AutoEPMoELayer, compute_split_plan, _AllToAllV, and helper functions.
"""

from __future__ import annotations

import math
import weakref
from functools import lru_cache, partial
from typing import Literal, NamedTuple

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint as torch_checkpoint
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.checkpoint.autoep_affine import (autoep_experts_for_rank, autoep_placement_to_affine_map,
                                                autoep_placements_equal, autoep_storage_affine_map,
                                                legacy_uniform_autoep_placement_descriptor,
                                                plan_autoep_placement_transfer)
from deepspeed.checkpoint.affine import ParamAffineMap, nest_affine_maps
from deepspeed.checkpoint.affine_transfer import PlanBudget, TransferPlan
from deepspeed.checkpoint.constants import (AFFINE_MAP, AUTOEP_EXPERT_PLACEMENT, AUTOEP_PARAM_EP_RANK,
                                            AUTOEP_PARAM_LOCAL_EXPERTS, AUTOEP_PARAM_LOGICAL_SHAPE, DS_AUTOEP_UC_META)
from deepspeed.module_inject.auto_ep_config import AutoEPConfig, MoELayerSpec, resolve_autoep_config_defaults
from deepspeed.module_inject.auto_ep_folding import mark_autoep_folding_router_parameter
from deepspeed.ops.triton_ops import autoep_fused_token_ops as fused_token_ops
from deepspeed.utils import logger
from deepspeed.module_inject.auto_ep_comm import (COMM_BACKEND, DEEPEP_BACKEND, DeepEPCheckpointReplay, _in_backward,
                                                  assert_dtype_supported, deepep_combine, deepep_dispatch,
                                                  deepep_record_combine, new_exchange_scope, shared_exchange)
from deepspeed.moe.ep_router import TokenChoiceTopKRouter
from deepspeed.moe.ep_count import count_tokens_per_expert
from deepspeed.moe.ep_experts import ExpertWeightGradSlot, GroupedExperts, MoeDeferredDwStaging
from deepspeed.moe.ep_repack import (_gather_source_zero_params, repack_expert_requires_grad_flags,
                                     repack_expert_source_params, repack_expert_weights)

# ---------------------------------------------------------------------------
# Named tuples
# ---------------------------------------------------------------------------


class RouterOutput(NamedTuple):
    top_scores: torch.Tensor  # [T, K]
    selected_experts: torch.Tensor  # [T, K]
    num_tokens_per_expert: torch.Tensor  # [E_global]


class SplitPlan(NamedTuple):
    input_splits: list[int]  # len=ep_size
    output_splits: list[int]  # len=ep_size
    local_counts_by_source: torch.Tensor  # [ep_size, E_local]


class _PendingSplitPlan:
    """Split metadata whose device-to-host transfer is still in flight."""

    def __init__(
        self,
        host_splits: torch.Tensor,
        local_counts_by_source: torch.Tensor,
        ready_event,
        keepalive: tuple[torch.Tensor, ...],
    ) -> None:
        self._host_splits = host_splits
        self._local_counts_by_source = local_counts_by_source
        self._ready_event = ready_event
        self._keepalive = keepalive
        self._plan = None

    def wait(self) -> SplitPlan:
        if self._plan is None:
            self._ready_event.synchronize()
            input_splits, output_splits = self._host_splits.tolist()
            self._plan = SplitPlan(
                input_splits=input_splits,
                output_splits=output_splits,
                local_counts_by_source=self._local_counts_by_source,
            )
            self._keepalive = ()
        return self._plan


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def resolve_score_apply_mode(
    spec: MoELayerSpec,
    config_override: Literal["auto", "pre", "post"],
) -> Literal["pre", "post"]:
    """Resolve score-application mode from config override or preset default."""
    if config_override != "auto":
        return config_override
    return spec.score_apply


def resolve_combine_impl(
    config_override: Literal["auto", "weighted_sum", "fused_weighted_sum", "legacy_bmm"],
) -> Literal["weighted_sum", "fused_weighted_sum", "legacy_bmm"]:
    """Resolve combine implementation from config override or default."""
    if config_override != "auto":
        return config_override
    return "weighted_sum"


def resolve_row_weighting_impl(
        config_override: Literal["auto", "eager", "fused", "activation"]) -> Literal["eager", "fused", "activation"]:
    """Resolve DeepEP row weighting implementation from config override."""
    if config_override != "auto":
        return config_override
    return "eager"


def _copy_parameter_data(target: nn.Parameter, source: torch.Tensor) -> None:
    full_shape = torch.Size(getattr(source, "ds_shape", source.shape))
    with torch.no_grad():
        source_data = source.data
        if torch.Size(source_data.shape) != full_shape:
            raise RuntimeError("AutoEP source parameter must be gathered before copying: "
                               f"expected full shape {tuple(full_shape)}, got {tuple(source_data.shape)}")
        if (torch.Size(target.data.shape) != full_shape or target.data.dtype != source_data.dtype
                or target.data.device != source_data.device):
            target.data = torch.empty(full_shape, dtype=source_data.dtype, device=source_data.device)
        target.data.copy_(source_data)


def _copy_e_score_correction_bias(
    target_router: nn.Module,
    source_owner: nn.Module,
    source_bias,
    source_path: str,
) -> None:
    if isinstance(source_bias, nn.Parameter):
        target_router.e_score_correction_bias = nn.Parameter(source_bias.data.clone(),
                                                             requires_grad=source_bias.requires_grad)
    elif (torch.is_tensor(source_bias) and source_owner._buffers.get("e_score_correction_bias") is source_bias):
        copied_bias = source_bias.detach().clone()
        copied_bias.requires_grad_(source_bias.requires_grad)
        if hasattr(target_router, "e_score_correction_bias"):
            delattr(target_router, "e_score_correction_bias")
        persistent = "e_score_correction_bias" not in source_owner._non_persistent_buffers_set
        target_router.register_buffer("e_score_correction_bias", copied_bias, persistent=persistent)
    else:
        logger.warning(
            "AutoEP: cannot copy e_score_correction_bias from source module path '%s': expected "
            "an nn.Parameter or registered buffer, got %s.", source_path or "<root>",
            type(source_bias).__name__)
        return

    logger.info("AutoEP: copied e_score_correction_bias from source module path '%s' (shape=%s)", source_path
                or "<root>", source_bias.shape)


def apply_scores_before_experts_if_enabled(
    routed_input: torch.Tensor,
    top_scores: torch.Tensor,
    score_apply: Literal["pre", "post"],
) -> torch.Tensor:
    """Pre-multiply token representations by router scores before expert compute."""
    if score_apply == "pre":
        return (routed_input.to(torch.float32) * top_scores.reshape(-1, 1)).to(routed_input.dtype)
    return routed_input


def apply_deepep_row_weights(
    rows: torch.Tensor,
    weights: torch.Tensor,
    row_weighting_impl: Literal["eager", "fused"],
) -> torch.Tensor:
    """Apply DeepEP's per-arrival routing weights at the configured boundary."""
    if row_weighting_impl == "fused":
        return fused_token_ops.fused_row_weighting(rows, weights)
    return (rows.float() * weights).to(rows.dtype)


class _RecordedEagerRowWeighting(torch.autograd.Function):
    """The backward of the eager row weighting, recorded without computing its product."""

    @staticmethod
    def forward(ctx, rows, weights):
        ctx.save_for_backward(rows, weights)
        return torch.empty_like(rows)

    @staticmethod
    def backward(ctx, grad_output):
        rows, weights = ctx.saved_tensors
        # The steps autograd takes through (rows.float() * weights).to(rows.dtype), so the gradients match it.
        grad = grad_output.float()
        grad_rows = (grad * weights).to(rows.dtype)
        grad_weights = (grad * rows.float()).sum_to_size(weights.shape)
        return grad_rows, grad_weights


def record_deepep_row_weights(
    rows: torch.Tensor,
    weights: torch.Tensor,
    row_weighting_impl: Literal["eager", "fused"],
) -> torch.Tensor:
    """apply_deepep_row_weights for a result nobody reads: the same backward, an uninitialized result."""
    if row_weighting_impl == "fused":
        return fused_token_ops.recorded_fused_row_weighting(rows, weights)
    return _RecordedEagerRowWeighting.apply(rows, weights)


# skip_recompute_combine is limited to presets whose Hugging Face decoder layer adds the MoE output to the residual
# and returns the sum, checked against their modeling code. Inside that decoder layer's checkpoint, nothing reads
# the recomputed MoE output.
SKIP_RECOMPUTE_COMBINE_PRESETS = frozenset(
    ("deepseek_v2", "deepseek_v3", "minimax_m3", "mixtral", "qwen3_5_moe", "qwen3_moe"))


def _split_plan_from_expert_counts(
    num_tokens_per_expert: torch.Tensor,  # [E_global], int32
    ep_size: int,
    num_local_experts: int,
    ep_group: dist.ProcessGroup | None,
) -> SplitPlan:
    """Build a SplitPlan from a global per-expert token histogram (ep_size > 1).

    A single all-to-all exchanges the whole ``[ep_size, E_local]`` count matrix.
    Row ``s`` of the received matrix holds the per-local-expert counts sent by
    source rank ``s``, so summing it over experts recovers exactly the per-rank
    totals that a separate rank-count exchange would have produced.
    """
    count_matrix = num_tokens_per_expert.view(ep_size, num_local_experts)

    send_counts = count_matrix.reshape(-1).contiguous()  # [ep_size * E_local]
    received_counts_flat = torch.empty_like(send_counts)
    dist.all_to_all_single(
        received_counts_flat,
        send_counts,
        group=ep_group,
    )
    received_counts = received_counts_flat.view(ep_size, num_local_experts)

    # input_splits: tokens THIS rank sends to each destination rank.
    # output_splits: tokens THIS rank receives from each source rank.
    # Stacked so both split lists share a single device-to-host sync.
    input_splits, output_splits = torch.stack((
        count_matrix.sum(dim=1),
        received_counts.sum(dim=1),
    )).cpu().tolist()

    return SplitPlan(
        input_splits=input_splits,
        output_splits=output_splits,
        local_counts_by_source=received_counts,
    )


@lru_cache(maxsize=None)
def _get_async_split_plan_stream(device_index: int):
    return get_accelerator().Stream(device=device_index)


def _start_async_split_plan_from_expert_counts(
    num_tokens_per_expert: torch.Tensor,
    ep_size: int,
    num_local_experts: int,
    ep_group: dist.ProcessGroup | None,
    host_splits: torch.Tensor,
    ready_event,
    dependency_event,
) -> _PendingSplitPlan:
    """Prepare counts on the caller stream, then start a pinned-memory D2H copy."""
    if num_tokens_per_expert.device.type != "cuda":
        raise RuntimeError("expert_parallel.async_split_plan requires CUDA tensors")

    # Keep count communication and reductions ahead of packing so they do not
    # compete with the packing kernels. Only the metadata copy overlaps them.
    count_matrix = num_tokens_per_expert.view(ep_size, num_local_experts)
    send_counts = count_matrix.reshape(-1).contiguous()
    received_counts_flat = torch.empty_like(send_counts)
    dist.all_to_all_single(
        received_counts_flat,
        send_counts,
        group=ep_group,
    )
    received_counts = received_counts_flat.view(ep_size, num_local_experts)
    device_splits = torch.stack((
        count_matrix.sum(dim=1),
        received_counts.sum(dim=1),
    ))

    device_index = num_tokens_per_expert.device.index
    if device_index is None:
        device_index = get_accelerator().current_device()
    copy_stream = _get_async_split_plan_stream(device_index)
    current_stream = get_accelerator().current_stream(num_tokens_per_expert.device)
    # Reuse the layer event instead of allocating one through wait_stream.
    dependency_event.record(current_stream)
    copy_stream.wait_event(dependency_event)
    device_splits.record_stream(copy_stream)

    with get_accelerator().stream(copy_stream):
        host_splits.copy_(device_splits, non_blocking=True)
        ready_event.record(copy_stream)

    return _PendingSplitPlan(
        host_splits=host_splits,
        local_counts_by_source=received_counts,
        ready_event=ready_event,
        keepalive=(device_splits, ),
    )


def compute_split_plan(
        selected_experts: torch.Tensor,  # [T, K]
        num_experts: int,
        ep_size: int,
        num_local_experts: int,
        ep_group: dist.ProcessGroup | None,
        num_tokens_per_expert: torch.Tensor | None = None,  # [E_global], int32
) -> SplitPlan:
    """Compute AllToAllV split sizes for token dispatch/combine.

    ``num_tokens_per_expert`` may be supplied by the caller to reuse the
    histogram already computed by the router; when omitted it is derived from
    ``selected_experts``.

    Returns SplitPlan with input_splits, output_splits, and local_counts_by_source.
    """
    if num_tokens_per_expert is None:
        num_tokens_per_expert = count_tokens_per_expert(selected_experts, num_experts)

    if ep_size == 1:
        # No dispatch needed - all tokens stay local
        T_K = selected_experts.numel()
        return SplitPlan(
            input_splits=[T_K],
            output_splits=[T_K],
            local_counts_by_source=num_tokens_per_expert.view(1, num_local_experts),
        )

    return _split_plan_from_expert_counts(num_tokens_per_expert, ep_size, num_local_experts, ep_group)


def compute_split_plan_from_expert_indices(
    expert_indices: torch.Tensor,
    num_experts: int,
    ep_size: int,
    num_local_experts: int,
    ep_group: dist.ProcessGroup | None,
) -> SplitPlan:
    """Compute EP AllToAllV splits for an already partitioned assignment list."""
    counts = count_tokens_per_expert(expert_indices, num_experts)
    if ep_size == 1:
        return SplitPlan([int(expert_indices.numel())], [int(expert_indices.numel())],
                         counts.view(1, num_local_experts))

    return _split_plan_from_expert_counts(counts, ep_size, num_local_experts, ep_group)


class _AllToAllV(torch.autograd.Function):
    """Autograd-compatible all-to-all with variable split sizes."""

    @staticmethod
    def forward(ctx, group, x, input_splits, output_splits):
        ctx.group = group
        ctx.input_splits = input_splits
        ctx.output_splits = output_splits

        output_size = sum(output_splits)
        output = torch.empty(
            (output_size, x.shape[1]),
            dtype=x.dtype,
            device=x.device,
        )

        dist.all_to_all_single(
            output,
            x.contiguous(),
            output_split_sizes=output_splits,
            input_split_sizes=input_splits,
            group=group,
        )
        return output

    @staticmethod
    def backward(ctx, grad_out):
        # Reverse the splits for backward
        grad_out = grad_out.contiguous()
        input_size = sum(ctx.input_splits)
        grad_input = torch.empty(
            (input_size, grad_out.shape[1]),
            dtype=grad_out.dtype,
            device=grad_out.device,
        )

        dist.all_to_all_single(
            grad_input,
            grad_out,
            output_split_sizes=ctx.input_splits,
            input_split_sizes=ctx.output_splits,
            group=ctx.group,
        )
        return None, grad_input, None, None


def permute_by_local_expert(
    tokens: torch.Tensor,
    local_counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Reorder tokens so they are grouped contiguously by local expert ID.

    Uses TorchTitan's Triton kernel for permutation index generation.
    ``local_counts`` must account for every row of ``tokens`` exactly once,
    i.e. sum to ``tokens.shape[0]``. On CUDA the reorder and its inverse are
    gathers that rely on this; see :func:`deepspeed.moe.ep_kernels.permute_rows`.

    Returns:
        tokens_permuted: [N_padded, H] (alignment-padded)
        permuted_indices: [N_padded] (maps padded positions -> original positions)
        aligned_counts: [E_local] aligned token counts per expert (for expert computation)
        n_tokens: original token count before padding (for unpermute)
    """
    from deepspeed.moe.ep_kernels import (generate_permute_indices, permute_rows, permute_rows_supported,
                                          permutation_indices_supported, TOKEN_GROUP_ALIGN_SIZE_M)

    if local_counts.ndim == 1:
        # [E_local]: already aggregated over sources (ep_degree=1)
        ep_degree = 1
        num_local_experts = local_counts.shape[0]
        local_counts_flat = local_counts
    elif local_counts.ndim == 2:
        # [ep_size, E_local]: preserve per-source layout for correct regrouping
        ep_degree, num_local_experts = local_counts.shape
        local_counts_flat = local_counts.reshape(-1)
    else:
        raise ValueError(
            f"local_counts must have shape [E_local] or [ep_degree, E_local], got {tuple(local_counts.shape)}")

    n_tokens = tokens.shape[0]
    alignment = TOKEN_GROUP_ALIGN_SIZE_M

    # Compute padded max length
    x_padded_per_expert = n_tokens + num_local_experts * alignment
    padded_max_len = ((x_padded_per_expert + alignment - 1) // alignment) * alignment

    use_cpu = local_counts_flat.device.type == "cpu" or not permutation_indices_supported(tokens.device.type)
    counts_for_permute = local_counts_flat.cpu() if use_cpu else local_counts_flat
    with torch.no_grad():
        permuted_indices, m_sizes, _offsets = generate_permute_indices(
            counts_for_permute,
            num_local_experts,
            ep_degree,
            padded_max_len,
            alignment,
            use_cpu=use_cpu,
        )
    if tokens.device.type != "cpu":
        permuted_indices = permuted_indices.to(tokens.device)
        m_sizes = m_sizes.to(tokens.device)

    if permute_rows_supported(tokens):
        # One gather that writes zero rows at padding slots, and a gather again in the backward.
        tokens_permuted = permute_rows(tokens, permuted_indices)
    else:
        # Add padding row for out-of-bounds indices (index n_tokens -> zero row)
        tokens_padded = torch.vstack((tokens, tokens.new_zeros((tokens.shape[-1], ))))
        tokens_permuted = tokens_padded[permuted_indices, :]

    return tokens_permuted, permuted_indices, m_sizes, n_tokens


def unpermute_by_local_expert(
    expert_output: torch.Tensor,
    permuted_indices: torch.Tensor,
    n_tokens: int,
) -> torch.Tensor:
    """Reverse permute_by_local_expert: restore original token order and strip padding.

    Args:
        expert_output: [N_padded, H] from expert computation
        permuted_indices: [N_padded] index mapping from permute_by_local_expert
        n_tokens: original token count before alignment padding
    """
    from deepspeed.moe.ep_kernels import permute_rows_supported, unpermute_rows

    if permute_rows_supported(expert_output):
        # A gather through the inverse permutation instead of zero-filling and scattering.
        return unpermute_rows(expert_output, permuted_indices, n_tokens)
    # Scatter expert outputs back to original positions.
    # permuted_indices values range 0..n_tokens, where n_tokens is the zero-padding row.
    out_unpermuted = expert_output.new_zeros((n_tokens + 1, expert_output.shape[-1]))
    out_unpermuted[permuted_indices, :] = expert_output
    # Strip the zero-padding row to get [n_tokens, H]
    return out_unpermuted[:-1]


def combine_from_routed(
        expert_output: torch.Tensor,  # [N, H]
        top_scores: torch.Tensor,  # [T, K]
        token_indices_sorted: torch.Tensor,  # [N]
        top_k: int,
        score_apply: Literal["pre", "post"],
        combine_impl: Literal["weighted_sum", "legacy_bmm"],
        shape: tuple[int, int, int],  # (B, S, H)
) -> torch.Tensor:
    """Scatter-add expert outputs back to original token positions."""
    bsz, seqlen, hdim = shape
    T = bsz * seqlen

    # Create output tensor
    output = torch.zeros(T * top_k, hdim, dtype=expert_output.dtype, device=expert_output.device)

    # Place expert outputs back in unsorted order
    output[token_indices_sorted] = expert_output

    # Reshape to [T, K, H]
    output = output.reshape(T, top_k, hdim)

    if score_apply == "post":
        if combine_impl == "legacy_bmm":
            # Legacy reduction path retained as a debug option for model-family
            # verification. The weighted-sum path is the default.
            output = torch.bmm(
                top_scores.reshape(-1, 1, top_k).float(),
                output.float(),
            ).to(expert_output.dtype).squeeze(1)
        else:
            # Match the runtime HF grouped-mm path: apply routing weights per
            # token-slot sample, then reduce over top-k.
            output = (output * top_scores.reshape(T, top_k, 1).float()).sum(dim=1).to(expert_output.dtype)
    else:
        # Scores already applied pre-experts, just sum over top_k
        output = output.sum(dim=1)

    return output.reshape(bsz, seqlen, hdim)


# ---------------------------------------------------------------------------
# AutoEPMoELayer
# ---------------------------------------------------------------------------


class AutoEPMoELayer(nn.Module):
    """Drop-in replacement for HF MoE blocks with Expert Parallelism support."""

    _is_autoep_layer = True  # Marker for AutoTP skip handshake

    def __init__(
        self,
        spec: MoELayerSpec,
        source_module: nn.Module,
        ep_size: int,
        ep_rank: int,
        config: AutoEPConfig,
        deepep_scope: int | None = None,
    ) -> None:
        super().__init__()

        # Layers converted together share a DeepEP buffer; a layer built on
        # its own shares with nothing, which is what it did before sharing
        # existed.
        self.deepep_scope = new_exchange_scope() if deepep_scope is None else deepep_scope

        self.model_family = spec.model_family
        self.return_router_logits = spec.return_router_logits
        self.router_logits_capture_target = spec.router_logits_capture_target
        self.router_logits_capture_index = spec.router_logits_capture_index
        self.router_logits_capture_mode = spec.router_logits_capture_mode
        self.moe_output_shape = spec.moe_output_shape
        self.top_k = spec.top_k
        self.score_apply = resolve_score_apply_mode(spec, config.score_apply)
        self.combine_impl = resolve_combine_impl(config.combine_impl)
        self.row_weighting_impl = resolve_row_weighting_impl(config.row_weighting_impl)
        self.skip_recompute_combine = config.skip_recompute_combine
        if self.skip_recompute_combine and spec.model_family not in SKIP_RECOMPUTE_COMBINE_PRESETS:
            raise ValueError(f"skip_recompute_combine is not supported for preset '{spec.model_family}'. It relies "
                             "on the decoder layer only adding the MoE output to the residual, which has been "
                             f"checked for {sorted(SKIP_RECOMPUTE_COMBINE_PRESETS)}. Leave it unset for this model.")
        # The decoder layer holding this layer, set by attach_decoder_layer; held weakly, as the decoder layer
        # owns this module.
        self._decoder_layer = None
        if self.row_weighting_impl == "activation" and self.score_apply != "post":
            raise ValueError('row_weighting_impl="activation" applies the routing weights inside the expert '
                             'activation, after the experts\' first projections, so it requires score_apply to '
                             f'resolve to "post"; preset \'{spec.model_family}\' resolves it to '
                             f'"{self.score_apply}". Use "eager" or "fused" for this model.')
        self._fused_combine_checked = False
        self._fused_row_weighting_checked = False
        route_norm = spec.route_norm if config.route_norm is None else config.route_norm
        self.ep_size = ep_size
        self.ep_rank = ep_rank
        self.num_experts = spec.num_experts
        self.num_local_experts = spec.num_experts // ep_size
        self.expert_placement_descriptor = legacy_uniform_autoep_placement_descriptor(
            self.num_experts, self.num_local_experts, self.ep_size)
        self.hidden_size = spec.hidden_size
        self.ep_group_name = f"ep_size_{ep_size}"
        self.ep_group = None  # Set by set_deepspeed_parallelism()
        self.folding_group_handles = None
        self.tp_group = None
        resolved_config = resolve_autoep_config_defaults(config, spec.model_family)
        self.validate_folding_routing = bool(resolved_config.validate_folding_routing)
        self.async_split_plan = resolved_config.async_split_plan
        self._async_split_plan_host_splits = None
        self._async_split_plan_ready_event = None
        self._async_split_plan_dependency_event = None
        self._async_split_plan_device_index = None
        self._async_split_plan_pending = None

        # Router: copy gate weights from source
        source_gate = getattr(source_module, spec.router_name)
        source_gate_bias = getattr(source_gate, 'bias', None)
        source_ecb_path = spec.e_score_correction_bias_path
        if source_ecb_path is None:
            source_ecb_owner = source_gate
            source_ecb_path = spec.router_name
        else:
            source_ecb_owner = (source_module
                                if source_ecb_path == "" else source_module.get_submodule(source_ecb_path))
        source_ecb = getattr(source_ecb_owner, "e_score_correction_bias", None)
        unsupported_router_biases = [
            getattr(source_gate, bias_name, None) for bias_name in spec.unsupported_router_bias_names
        ]
        if not spec.supports_expert_bias and resolved_config.load_balance_coeff is not None:
            raise ValueError(f"AutoEP preset '{spec.model_family}' does not support load_balance_coeff/expert_bias "
                             "yet. Set load_balance_coeff=None.")
        with _gather_source_zero_params([source_gate.weight, source_gate_bias, source_ecb,
                                         *unsupported_router_biases]):
            for bias_name, router_bias in zip(spec.unsupported_router_bias_names, unsupported_router_biases):
                if router_bias is None:
                    continue
                if torch.is_tensor(router_bias) and torch.count_nonzero(router_bias.detach()).item() == 0:
                    continue
                raise ValueError(f"AutoEP preset '{spec.model_family}' does not support nonzero router bias "
                                 f"'{bias_name}' yet.")
            self.router = TokenChoiceTopKRouter(
                dim=spec.hidden_size,
                num_experts=spec.num_experts,
                num_expert_groups=spec.num_expert_groups,
                num_limited_groups=spec.num_limited_groups,
                top_k=spec.top_k,
                score_func=spec.score_func,
                route_norm=route_norm,
                route_scale=spec.route_scale,
                gate_bias=spec.gate_bias,
                group_score_func=spec.group_score_func,
                topk_sorted=spec.router_topk_sorted,
                scores_in_gate_dtype=spec.router_scores_in_gate_dtype,
            )
            # Copy gate weights
            _copy_parameter_data(self.router.gate.weight, source_gate.weight)
            self.router.gate.weight.requires_grad_(source_gate.weight.requires_grad)
            if spec.gate_bias and source_gate_bias is not None:
                _copy_parameter_data(self.router.gate.bias, source_gate_bias)
                self.router.gate.bias.requires_grad_(source_gate_bias.requires_grad)

            # Copy pre-trained score correction bias (DeepSeek-V3/Moonlight noaux_tc routing)
            if source_ecb is not None:
                _copy_e_score_correction_bias(self.router, source_ecb_owner, source_ecb, source_ecb_path)

        # Alias router under the name OutputRecorder expects (layer_name if provided),
        # but only when OutputRecorder captures from the router child and the alias is safe.
        alias_target = spec.router_logits_capture_layer_name or spec.router_name
        if spec.router_logits_capture_target == "router" and alias_target != "router":
            if "." in alias_target or alias_target in ("experts", "shared_experts") or hasattr(self, alias_target):
                logger.warning(f"Skipping router alias '{alias_target}' to avoid name collision.")
            else:
                setattr(self, alias_target, self.router)

        # Experts: extract local expert weights
        w1, w2, w3 = repack_expert_weights(
            experts_source=getattr(source_module, spec.experts_name),
            spec=spec,
            ep_rank=ep_rank,
            ep_size=ep_size,
        )
        w1_requires_grad, w2_requires_grad, w3_requires_grad = repack_expert_requires_grad_flags(
            experts_source=getattr(source_module, spec.experts_name),
            spec=spec,
            ep_rank=ep_rank,
            ep_size=ep_size,
        )
        self.experts = GroupedExperts(
            dim=spec.hidden_size,
            hidden_dim=spec.ffn_hidden_size,
            num_experts=self.num_local_experts,
            use_grouped_mm=config.use_grouped_mm,
            disable_triton_grouped_mm=config.disable_triton_grouped_mm,
            activation=spec.expert_activation,
            activation_alpha=spec.expert_activation_alpha,
            activation_limit=spec.expert_activation_limit,
            gate_up_impl=config.gate_up_impl,
        )
        _copy_parameter_data(self.experts.w1, w1)
        _copy_parameter_data(self.experts.w2, w2)
        _copy_parameter_data(self.experts.w3, w3)
        self.experts.w1.requires_grad_(w1_requires_grad)
        self.experts.w2.requires_grad_(w2_requires_grad)
        self.experts.w3.requires_grad_(w3_requires_grad)
        local_experts = autoep_experts_for_rank(self.expert_placement_descriptor, self.ep_rank)
        for param in (self.experts.w1, self.experts.w2, self.experts.w3):
            logical_shape = self._expert_logical_shape(param)
            affine_map = autoep_placement_to_affine_map(self.expert_placement_descriptor, logical_shape)
            setattr(
                param,
                DS_AUTOEP_UC_META,
                {
                    AUTOEP_EXPERT_PLACEMENT: self.expert_placement_descriptor,
                    AFFINE_MAP: affine_map.to_dict(),
                    AUTOEP_PARAM_LOGICAL_SHAPE: logical_shape,
                    AUTOEP_PARAM_EP_RANK: self.ep_rank,
                    AUTOEP_PARAM_LOCAL_EXPERTS: list(local_experts),
                },
            )

        self.shared_experts = getattr(source_module, spec.shared_experts_name,
                                      None) if spec.has_shared_experts else None
        self.shared_experts_gate = getattr(source_module, spec.shared_experts_gate_name,
                                           None) if spec.shared_experts_gate_name else None

        # Mark expert params for EDP gradient reduction
        for param in self.experts.parameters():
            param.allreduce = False
            param.group_name = self.ep_group_name
            param.ds_zero_placement_family = "autoep_expert"
            param.ds_zero_partition_group_name = self.ep_group_name

        # Mark shared expert and router params for global DP reduction.
        # The router runs redundantly on every TP peer and its gradient is
        # rebuilt into a replicated full view by the restore all-gather, so it
        # is tagged as the replicated family (AVERAGE TP reduction); a SUM would
        # double it under tp_size=2. See mark_autoep_folding_router_parameter.
        for param in self.router.parameters():
            param.allreduce = True
            mark_autoep_folding_router_parameter(param)
            param.ds_zero_placement_family = "replicated"
        if self.shared_experts is not None:
            for param in self.shared_experts.parameters():
                param.allreduce = True
                param.ds_zero_placement_family = "replicated"
        if self.shared_experts_gate is not None:
            for param in self.shared_experts_gate.parameters():
                param.allreduce = True
                param.ds_zero_placement_family = "replicated"

        # Load balancing buffers
        self.load_balance_coeff = resolved_config.load_balance_coeff
        buf_device = source_gate.weight.device
        if self.load_balance_coeff is not None:
            self.register_buffer(
                "expert_bias",
                torch.zeros(spec.num_experts, dtype=torch.float32, device=buf_device),
                persistent=True,
            )
        else:
            self.expert_bias = None
        self.register_buffer(
            "tokens_per_expert",
            torch.zeros(spec.num_experts, dtype=torch.float32, device=buf_device),
            persistent=False,
        )

        # Resolved once per layer: a DeepEP exchange sizes its buffer at
        # construction, so it is built on first use and kept.
        self.comm_backend = config.comm_backend
        self.comm_num_sm = config.comm_num_sm
        self.comm_qp_margin = config.comm_qp_margin
        self._deepep_exchange = None
        # Per layer, unlike the shared exchange: a checkpoint recompute must find this layer's forward handle.
        self._deepep_replay = DeepEPCheckpointReplay()
        self.comm_max_tokens_per_rank = config.comm_max_tokens_per_rank
        self.overlap_weight_grad = config.overlap_weight_grad
        if self.overlap_weight_grad and (self.experts.use_triton_grouped_mm or not self.experts.use_grouped_mm):
            raise ValueError("overlap_weight_grad defers the experts' torch._grouped_mm weight gradients, but this "
                             "device selects the Triton grouped GEMM. Set disable_triton_grouped_mm=true, or leave "
                             "overlap_weight_grad unset.")
        self.dw_staging = None
        if config.deferred_dw_flush_period > 1:
            if self.row_weighting_impl == "activation":
                raise ValueError("row_weighting_impl=\"activation\" has not been validated with "
                                 "deferred_dw_flush_period > 1")
            if self.experts.use_triton_grouped_mm or not self.experts.use_grouped_mm:
                raise ValueError("deferred_dw_flush_period stages the experts' torch._grouped_mm weight gradients, "
                                 "but this device selects the Triton grouped GEMM. Set "
                                 "disable_triton_grouped_mm=true, or leave deferred_dw_flush_period unset.")
            self.dw_staging = MoeDeferredDwStaging(self.num_local_experts, config.deferred_dw_flush_period,
                                                   config.deferred_dw_rows_per_expert)

    def _run_experts(self, rows: torch.Tensor, counts: torch.Tensor, valid_counts: torch.Tensor | None = None):
        """Run the expert MLP; ``valid_counts`` are the rows per expert before alignment padding, when it differs."""
        if self.dw_staging is None:
            return self.experts(rows, counts)
        return self.experts(rows, counts, dw_staging=self.dw_staging, num_valid_tokens_per_expert=valid_counts)

    def _start_async_split_plan(self, num_tokens_per_expert: torch.Tensor) -> _PendingSplitPlan:
        if self._async_split_plan_pending is not None:
            raise RuntimeError("An AutoEP async split plan is already pending")
        device_index = num_tokens_per_expert.device.index
        if device_index is None:
            device_index = get_accelerator().current_device()
        if self._async_split_plan_device_index != device_index:
            self._async_split_plan_ready_event = get_accelerator().Event()
            self._async_split_plan_dependency_event = get_accelerator().Event()
            self._async_split_plan_device_index = device_index
        if self._async_split_plan_host_splits is None:
            # Integer reductions produce int64 splits; matching that dtype
            # avoids a conversion kernel before the metadata transfer.
            # The cached buffer must remain writable after inference-mode warmup.
            with torch.inference_mode(False):
                self._async_split_plan_host_splits = get_accelerator().pin_memory(
                    torch.empty((2, self.ep_size), dtype=torch.int64, device="cpu"))

        pending = _start_async_split_plan_from_expert_counts(
            num_tokens_per_expert=num_tokens_per_expert,
            ep_size=self.ep_size,
            num_local_experts=self.num_local_experts,
            ep_group=self.ep_group,
            host_splits=self._async_split_plan_host_splits,
            ready_event=self._async_split_plan_ready_event,
            dependency_event=self._async_split_plan_dependency_event,
        )
        self._async_split_plan_pending = pending
        return pending

    def _wait_async_split_plan(self, pending: _PendingSplitPlan) -> SplitPlan:
        if pending is not self._async_split_plan_pending:
            raise RuntimeError("Attempted to wait on a stale AutoEP async split plan")
        plan = pending.wait()
        self._async_split_plan_pending = None
        return plan

    def _expert_logical_shape(self, param: nn.Parameter) -> list[int]:
        # ZeRO-3 partitions the packed local tensor in place; ds_shape keeps its unpartitioned shape.
        physical_shape = getattr(param, 'ds_shape', param.shape)
        return [self.num_experts, *physical_shape[1:]]

    def _live_expert_placement(self) -> dict:
        # repack_expert_weights packs each rank's experts as one contiguous, uniform range. A
        # descriptor that says otherwise would address shards the weights do not have.
        packed_placement = legacy_uniform_autoep_placement_descriptor(self.num_experts, self.num_local_experts,
                                                                      self.ep_size)
        if not autoep_placements_equal(self.expert_placement_descriptor, packed_placement):
            raise NotImplementedError("AutoEP expert weights are packed with the contiguous uniform placement; "
                                      "the layer's expert placement descriptor does not describe them.")
        return self.expert_placement_descriptor

    def _live_expert_affine_map(self, name: str, placement: dict) -> ParamAffineMap:
        param = getattr(self.experts, name)
        affine_map = autoep_placement_to_affine_map(placement, self._expert_logical_shape(param))
        # Checkpoints publish this map; planning from a different one would move other elements.
        published = getattr(param, DS_AUTOEP_UC_META, None)
        if published is not None:
            if not autoep_placements_equal(published[AUTOEP_EXPERT_PLACEMENT], placement):
                raise ValueError(f"AutoEP expert parameter '{name}' publishes a placement that differs from the "
                                 "layer's expert placement descriptor.")
            if published[AFFINE_MAP] != affine_map.to_dict():
                raise ValueError(f"AutoEP expert parameter '{name}' publishes an affine map that differs from its "
                                 "expert placement descriptor.")
        return affine_map

    def expert_affine_maps(self) -> dict[str, ParamAffineMap]:
        """Return the affine map of each live expert parameter (``w1``, ``w2``, ``w3``).

        Map ranks are EP-local ranks; translate them with ``dist.get_global_rank(self.ep_group, rank)``.
        Each rank's shard is the unpartitioned packed ``[local_experts, ...]`` tensor; use
        :meth:`expert_storage_affine_maps` for the expert-data-parallel and ZeRO-3 storage.
        """
        placement = self._live_expert_placement()
        return {name: self._live_expert_affine_map(name, placement) for name in ("w1", "w2", "w3")}

    def _expert_storage_group(self, params: dict[str, nn.Parameter]):
        partitioned = [hasattr(param, "ds_id") for param in params.values()]
        if all(partitioned):
            storage_groups = {id(param.ds_process_group): param.ds_process_group for param in params.values()}
            if len(storage_groups) != 1:
                raise ValueError("AutoEP expert parameters are ZeRO-3 partitioned over different process groups.")
            return next(iter(storage_groups.values()))
        if any(partitioned):
            raise ValueError("Only some AutoEP expert parameters are ZeRO-3 partitioned.")
        if self.folding_group_handles is not None:
            return self.folding_group_handles.edp_group
        from deepspeed.utils import groups
        return groups._get_expert_data_parallel_group(self.ep_group_name)

    def expert_storage_affine_maps(self) -> dict[str, ParamAffineMap]:
        """Return the affine map of the storage each global rank holds for ``w1``, ``w2`` and ``w3``.

        This is computed locally from the expert data parallel group table and the placement, so it
        involves no communication and any rank may call it on its own.

        Map ranks are global ranks and the logical shape is the parameter's own shape. Each shard is
        a rank's flat storage: the packed ``[local_experts, ...]`` tensor under ZeRO-0/1/2, where all
        expert-data-parallel replicas are listed as holders, or the rank's ZeRO-3 partition
        ``ds_tensor`` without its trailing padding. Quantized and NVMe-offloaded ZeRO-3 storage is not
        supported. :meth:`expert_optimizer_storage_affine_maps` describes the optimizer's storage.
        """
        if self.folding_group_handles is not None and self.folding_group_handles.spec.etp_size > 1:
            raise NotImplementedError("Expert storage maps do not describe expert tensor-parallel shards yet.")
        placement = self._live_expert_placement()
        params = {name: getattr(self.experts, name) for name in ("w1", "w2", "w3")}
        for name in params:
            self._live_expert_affine_map(name, placement)
        storage_group = self._expert_storage_group(params)
        partitioned = hasattr(params["w1"], "ds_id")
        if partitioned:
            from deepspeed.checkpoint.zero_affine import _check_zero3_param_storage
            for param in params.values():
                _check_zero3_param_storage(param)

        # The EDP group of each EP rank's global rank holds that EP rank's packed tensor. Every rank
        # built all EDP groups, so the table answers this without assuming a rank layout.
        from deepspeed.utils import groups
        group_of_rank = {}
        for group_ranks in groups._get_expert_data_parallel_group_table(self.ep_group_name):
            for global_rank in group_ranks:
                group_of_rank[global_rank] = list(group_ranks)
        own_storage_ranks = dist.get_all_ranks_from_group(storage_group)
        if group_of_rank.get(dist.get_rank()) != own_storage_ranks:
            raise RuntimeError(f"Expert storage group ranks {own_storage_ranks} do not match the expert data "
                               f"parallel group table for {self.ep_group_name}.")
        holders_by_ep_rank = {}
        for ep_rank, global_rank in enumerate(dist.get_all_ranks_from_group(self.ep_group)):
            holders_by_ep_rank[ep_rank] = group_of_rank[global_rank]

        storage_maps = {}
        for name, param in params.items():
            logical_shape = self._expert_logical_shape(param)
            partition_numel_by_ep_rank = None
            if partitioned:
                # ZeRO-3 pads each packed tensor to a multiple of the group size and splits it evenly.
                expert_numel = math.prod(logical_shape[1:])
                partition_numel_by_ep_rank = {}
                for ep_rank, holders in holders_by_ep_rank.items():
                    packed_numel = len(autoep_experts_for_rank(placement, ep_rank)) * expert_numel
                    partition_numel_by_ep_rank[ep_rank] = -(-packed_numel // len(holders))
                expected = partition_numel_by_ep_rank[self.ep_rank]
                if param.ds_tensor.ds_numel != expected:
                    raise RuntimeError(f"Expert parameter {name} has a ZeRO-3 partition of {param.ds_tensor.ds_numel} "
                                       f"elements, but even partitioning gives {expected}.")
            storage_maps[name] = autoep_storage_affine_map(placement, logical_shape, holders_by_ep_rank,
                                                           partition_numel_by_ep_rank)
        return storage_maps

    def expert_optimizer_storage_affine_maps(self) -> dict[str, ParamAffineMap | None]:
        """Return the affine map of the fp32 master copy and optimizer states of ``w1``, ``w2`` and ``w3``.

        The master copy and every optimizer state of a weight share its map, and a weight without them,
        such as a frozen one, maps to ``None``. Map ranks are global ranks, the logical shape is the
        parameter's own shape, and each shard is the one ``zero_optimizer_storage_shard`` returns: the
        range of the packed ``[local_experts, ...]`` tensor that ZeRO gave the rank.

        Collective: under ZeRO-1/2 the expert-data-parallel ranks exchange their ranges, and the
        expert-parallel ranks then exchange the maps of their packed tensors, so every rank must call this
        for the same layers in the same order. NVMe-offloaded optimizer states are not supported. SuperOffload
        keeps the optimizer states in a worker process, so only the master copy's shard can be read there.
        """
        if self.folding_group_handles is not None and self.folding_group_handles.spec.etp_size > 1:
            raise NotImplementedError("Expert storage maps do not describe expert tensor-parallel shards yet.")
        from deepspeed.checkpoint.zero_affine import zero_optimizer_storage_affine_maps

        names = ("w1", "w2", "w3")
        # Each EP rank holds different experts, so one may refuse its storage while the others accept theirs. The
        # refusal travels with the exchange, so that every EP rank raises instead of waiting in it.
        error = None
        try:
            local_maps = zero_optimizer_storage_affine_maps([getattr(self.experts, name) for name in names])
            layouts = self.expert_affine_maps()
            local = [None if local_map is None else local_map.to_dict() for local_map in local_maps]
        except (NotImplementedError, ValueError) as refused:
            error = refused
            local = f"{type(refused).__name__}: {refused}"
        gathered = [None] * dist.get_world_size(group=self.ep_group)
        dist.all_gather_object(gathered, local, group=self.ep_group)
        if error is not None:
            raise error
        for ep_rank, rank_maps in enumerate(gathered):
            if isinstance(rank_maps, str):
                raise RuntimeError(f"EP rank {ep_rank} cannot describe its expert optimizer storage: {rank_maps}")

        storage_maps = {}
        for position, name in enumerate(names):
            by_ep_rank = [rank_maps[position] for rank_maps in gathered]
            if all(storage is None for storage in by_ep_rank):
                storage_maps[name] = None
                continue
            if any(storage is None for storage in by_ep_rank):
                raise ValueError(f"Expert parameter {name} has optimizer storage on some EP ranks but not on others.")
            packed_storage = {ep_rank: ParamAffineMap.from_dict(storage) for ep_rank, storage in enumerate(by_ep_rank)}
            storage_maps[name] = nest_affine_maps(layouts[name], packed_storage)
        return storage_maps

    def plan_expert_transfer(self,
                             target_placement: dict,
                             limits: PlanBudget | None = None,
                             *,
                             replica_selector=None) -> dict[str, TransferPlan]:
        """Plan the copies that move the live expert parameters to ``target_placement``.

        ``target_placement`` is an AutoEP placement descriptor in the target's EP-local ranks. This
        only plans: it moves no data and does not check that this layer can run with the target.
        """
        placement = self._live_expert_placement()
        plans = {}
        for name in ("w1", "w2", "w3"):
            param = getattr(self.experts, name)
            self._live_expert_affine_map(name, placement)
            plans[name] = plan_autoep_placement_transfer(placement,
                                                         target_placement,
                                                         self._expert_logical_shape(param),
                                                         limits,
                                                         replica_selector=replica_selector)
        return plans

    def set_deepspeed_parallelism(
        self,
        use_data_before_expert_parallel_: bool = False,
        folding_group_handles=None,
    ) -> None:
        """Bind EP group handle to this module."""
        from deepspeed.utils import groups
        from deepspeed.utils.bwc import bwc_pipeline_parallel_world_size

        if folding_group_handles is not None:
            self.folding_group_handles = folding_group_handles
            self.ep_group_name = folding_group_handles.ep_group_name
            self.ep_group = folding_group_handles.ep_group
            self.tp_group = folding_group_handles.tp_group
            self.ep_rank = dist.get_rank(group=self.ep_group)
            return

        if self.ep_group_name not in groups._get_expert_parallel_group_dict():
            mp_size = max(
                getattr(groups, '_get_model_parallel_world_size', lambda: 1)(),
                getattr(groups, '_get_sequence_parallel_world_size', lambda: 1)(),
            )
            mp_mode = "tp" if getattr(groups, '_get_model_parallel_world_size', lambda: 1)() > 1 else "sp"
            pp_size = 1 if groups.mpu is None else bwc_pipeline_parallel_world_size(groups.mpu)
            groups._create_expert_and_data_parallel(
                expert_parallel_size_=self.ep_size,
                mp_size=mp_size,
                pp_size=pp_size,
                mp_mode=mp_mode,
                use_data_before_expert_parallel_=use_data_before_expert_parallel_,
            )
        self.ep_group = groups._get_expert_parallel_group(self.ep_group_name)

    def attach_decoder_layer(self, decoder_layer: nn.Module) -> None:
        """Record the decoder layer whose checkpoint skip_recompute_combine requires."""
        self._decoder_layer = weakref.ref(decoder_layer)

    def _assert_recompute_skip_contract(self) -> None:
        """Fail unless this recompute is the reentrant checkpoint of this layer's own decoder layer.

        Only then is the recomputed output unread: the checkpoint only backpropagates through it, and the decoder
        layer only adds it to the residual. A checkpoint spanning several layers would feed it to the next one.
        """
        decoder_layer = None if self._decoder_layer is None else self._decoder_layer()
        checkpoint_func = getattr(decoder_layer, "_gradient_checkpointing_func", None)
        reentrant = (isinstance(checkpoint_func, partial) and checkpoint_func.func is torch_checkpoint
                     and checkpoint_func.keywords.get("use_reentrant") is True)
        checkpointing = (getattr(decoder_layer, "gradient_checkpointing", False)
                         and getattr(decoder_layer, "training", False))
        if not checkpointing or not reentrant:
            raise RuntimeError(
                "skip_recompute_combine found a recompute that is not the reentrant checkpoint of this MoE "
                "layer's own decoder layer. It requires training mode and Hugging Face per-layer gradient checkpointing with "
                "use_reentrant=True, e.g. model.gradient_checkpointing_enable("
                "gradient_checkpointing_kwargs={'use_reentrant': True}), so that nothing reads the skipped output. "
                "Leave skip_recompute_combine unset for other checkpointing.")

    def _partition_assignments_over_tp(self, token_indices_sorted: torch.Tensor, top_scores_sorted: torch.Tensor,
                                       expert_indices_sorted: torch.Tensor, *, num_tokens: int):
        """Split the expert-sorted assignments across the TP folding group.

        Returns this peer's share of the assignments and the context that restores the full output.
        """
        from deepspeed.moe.ep_tp_dispatch import (
            RoutedAssignmentPayload,
            assignment_ordinals_by_expert,
            assert_tp_payload_consistent,
            partition_assignments,
        )
        payload = RoutedAssignmentPayload(
            token_indices=(token_indices_sorted // self.top_k).to(torch.long),
            expert_indices=expert_indices_sorted.to(torch.long),
            assignment_indices=assignment_ordinals_by_expert(expert_indices_sorted.to(torch.long)),
            capacity_slots=(token_indices_sorted % self.top_k).to(torch.long),
            combine_weights=top_scores_sorted if self.score_apply == "post" else torch.ones_like(top_scores_sorted),
            drop_mask=torch.zeros_like(top_scores_sorted, dtype=torch.bool),
            pad_mask=torch.zeros_like(top_scores_sorted, dtype=torch.bool),
            input_splits=[0 for _ in range(self.ep_size)],
            output_splits=[0 for _ in range(self.ep_size)],
            extra={
                "destination_ranks": (expert_indices_sorted // self.num_local_experts).to(torch.long),
                "top_scores": top_scores_sorted,
                "num_tokens": torch.tensor(num_tokens, device=token_indices_sorted.device, dtype=torch.long),
            },
        )
        if self.validate_folding_routing:
            assert_tp_payload_consistent(payload,
                                         tp_group=self.tp_group,
                                         tp_size=self.folding_group_handles.spec.tp_size)
        tp_rank = dist.get_rank(group=self.tp_group)
        return partition_assignments(payload,
                                     tp_group=self.tp_group,
                                     tp_rank=tp_rank,
                                     tp_size=self.folding_group_handles.spec.tp_size)

    def _partition_routing_over_tp(self, ro: "RouterOutput", *, num_tokens: int):
        """The router output with the assignments other TP peers keep masked out, for DeepEP.

        DeepEP takes the routing token-major and reads an expert index of -1 as "no selection", so a
        peer sends only its share of the assignments by masking the others, instead of building the
        partitioned row list the collective path dispatches. The same ``partition_assignments`` rule
        decides the share, so the two backends split the work identically.
        """
        from deepspeed.moe.ep_tp_dispatch import tp_keep_mask
        token_indices_sorted = torch.argsort(ro.selected_experts.view(-1), stable=True)
        top_scores_sorted = ro.top_scores.view(-1)[token_indices_sorted]
        expert_indices_sorted = ro.selected_experts.reshape(-1).index_select(0, token_indices_sorted)
        _, restore_ctx = self._partition_assignments_over_tp(token_indices_sorted,
                                                             top_scores_sorted,
                                                             expert_indices_sorted,
                                                             num_tokens=num_tokens)
        keep = tp_keep_mask(token_indices_sorted, restore_ctx, num_tokens, self.top_k)
        selected_experts = ro.selected_experts.masked_fill(~keep, -1)
        # torch.where passes the routing-weight gradient to the kept slots only, whatever DeepEP returns
        # for the masked ones.
        top_scores = torch.where(keep, ro.top_scores, torch.zeros_like(ro.top_scores))
        return RouterOutput(top_scores, selected_experts, ro.num_tokens_per_expert), restore_ctx

    def _restore_folded_deepep(self, partial: torch.Tensor, restore_ctx, *, record_only: bool) -> torch.Tensor:
        """Sum the TP peers' partial outputs: DeepEP's combine already reduced each peer's kept assignments."""
        from deepspeed.moe.ep_tp_dispatch import dispatch_counters, sum_partial_rows_over_tp
        tp_size = self.folding_group_handles.spec.tp_size
        if self.validate_folding_routing and not record_only:
            kept = torch.tensor([restore_ctx.counters["assignments_local"]], device=partial.device, dtype=torch.long)
            dist.all_reduce(kept, group=self.tp_group)
            if int(kept.item()) != restore_ctx.counters["assignments_total"]:
                raise RuntimeError("AutoEP+AutoTP DeepEP coverage mismatch: the tensor-parallel peers dispatched "
                                   f"{int(kept.item())} assignments for {restore_ctx.counters['assignments_total']}")
        output = sum_partial_rows_over_tp(partial, self.tp_group, tp_size, record_only=record_only)
        self._last_folding_dispatch_counters = dispatch_counters(restore_ctx)
        return output

    def _deepep_route(self, tokens: torch.Tensor, ro: "RouterOutput", restore_ctx=None) -> torch.Tensor:
        """Dispatch, run the experts, and combine through DeepEP.

        ``tokens`` is [T, H] before top-k expansion. DeepEP replicates each
        token to the ranks that need it rather than being handed one row per
        selected expert, groups arrivals by expert for the grouped GEMM, and
        sums them back. It therefore replaces the expansion and the reduction
        around the collectives, not just the collectives, and returns [T, H]
        ready for the shared tail of forward.

        Under AutoEP+AutoTP folding ``ro`` carries only this peer's share of the
        assignments and ``restore_ctx`` describes the split; the peers' partial
        outputs are then summed over the TP group.
        """
        assert_dtype_supported(tokens.dtype)

        # The configured worst-case capacity is identical across ranks, so
        # buffer construction needs no rank-local resize decision.
        if self._deepep_exchange is None:
            # An externally initialized process group may still have a lazy
            # NCCL communicator. DeepEP needs it before constructing its team;
            # the removed split-count collective used to initialize it for us.
            dist.barrier(group=self.ep_group, device_ids=[tokens.device.index])
            self._deepep_exchange = shared_exchange(
                scope=self.deepep_scope,
                ep_group=self.ep_group,
                num_experts=self.num_experts,
                top_k=self.top_k,
                hidden_size=self.hidden_size,
                num_max_tokens_per_rank=self.comm_max_tokens_per_rank,
                num_sms=self.comm_num_sm,
                qp_margin=self.comm_qp_margin,
            )

        if tokens.shape[0] > self._deepep_exchange.num_max_tokens_per_rank:
            raise RuntimeError(
                f"this rank routed {tokens.shape[0]} tokens, more than the "
                f"{self._deepep_exchange.num_max_tokens_per_rank} configured for the DeepEP buffer. Set "
                "comm_max_tokens_per_rank in the expert_parallel config to the largest per-rank token count this "
                "job will produce, normally train_micro_batch_size_per_gpu * maximum padded sequence length, or "
                'set comm_backend="comm".')

        # With overlap, the experts' backward leaves their weight gradients in the slot, and the dispatch backward
        # computes them while it sends the experts' input gradient back.
        weight_grad_slot = ExpertWeightGradSlot() if self.overlap_weight_grad else None
        expert_weights = (self.experts.w1, self.experts.w2, self.experts.w3) if self.overlap_weight_grad else ()

        # In the decoder layer's reentrant recompute nothing reads this layer's output; the checkpoint only
        # backpropagates through it. The post-expert row weighting and the combine then record their backward
        # without running.
        record_only = self.skip_recompute_combine and torch.is_grad_enabled() and _in_backward()
        if record_only:
            self._assert_recompute_skip_contract()

        received, recv_weights, exchange = deepep_dispatch(self._deepep_exchange,
                                                           tokens,
                                                           ro.selected_experts,
                                                           ro.top_scores,
                                                           replay=self._deepep_replay,
                                                           weight_grad_slot=weight_grad_slot,
                                                           expert_weights=expert_weights)
        handle = exchange.last_handle

        # combine reads exactly the rows the handle says arrived, taken from
        # the handle as a Python int rather than off the device prefix sum to
        # avoid a device-to-host sync in front of every layer's expert GEMM.
        arrived = handle.num_expanded_tokens
        # A fresh dispatch syncs for exact counts, so its buffers usually hold
        # exactly the rows that arrived. Slicing them anyway changes nothing
        # forward, but its backward zero-fills a gradient the size of the whole
        # buffer and copies the real one into it, in every layer.
        if received.shape[0] != arrived:
            received = received[:arrived]
        if recv_weights is not None and recv_weights.shape[0] != arrived:
            recv_weights = recv_weights[:arrived]

        # Applied here, not handed to combine: DeepEP's combine transports and
        # reduces topk_weights but doesn't multiply rows by them. Which side of
        # the experts it lands on must match the collective path, since SwiGLU
        # doesn't commute with the weight.
        weights = None if recv_weights is None else recv_weights.reshape(-1, 1)
        if weights is not None and self.score_apply == "pre":
            received = apply_deepep_row_weights(received, weights, self.row_weighting_impl)
            weights = None

        # The grouped GEMM needs per-expert row counts, which arrive as a
        # prefix sum over the experts this rank owns. Differencing it recovers
        # the counts.
        prefix = handle.psum_num_recv_tokens_per_expert
        counts = torch.diff(prefix, prepend=prefix.new_zeros(1)).to(torch.int32)
        if counts.numel() != self.num_local_experts:
            raise RuntimeError(f"DeepEP returned {counts.numel()} expert counts, but this rank owns "
                               f"{self.num_local_experts} experts")

        if weights is not None and self.row_weighting_impl == "activation":
            # The down projection is linear and has no bias, so scaling its input rows by the routing weights
            # scales its output rows the same way, without a separate pass over the expert output.
            expert_output = self.experts(received,
                                         counts,
                                         weight_grad_slot=weight_grad_slot,
                                         row_weights=weights.reshape(-1))
        elif weight_grad_slot is None:
            expert_output = self._run_experts(received, counts)
        else:
            expert_output = self.experts(received, counts, weight_grad_slot=weight_grad_slot)

        if weights is not None and self.row_weighting_impl != "activation":
            if record_only:
                expert_output = record_deepep_row_weights(expert_output, weights, self.row_weighting_impl)
            else:
                expert_output = apply_deepep_row_weights(expert_output, weights, self.row_weighting_impl)

        if record_only:
            combined = deepep_record_combine(exchange, expert_output, handle)
        else:
            combined = deepep_combine(exchange, expert_output, handle)
        if restore_ctx is None:
            return combined
        return self._restore_folded_deepep(combined, restore_ctx, record_only=record_only)

    def _finalize_output(self, output: torch.Tensor, x: torch.Tensor, hidden_states: torch.Tensor,
                         hdim: int) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Apply the model-specific output tail shared by every communication backend."""
        if self.moe_output_shape == "flat":
            output = output.reshape(-1, hdim)
            shared_expert_input = x
        elif self.shared_experts_gate is not None:
            shared_expert_input = x
        else:
            shared_expert_input = hidden_states

        if self.shared_experts is not None:
            shared_expert_output = self.shared_experts(shared_expert_input)
            if self.shared_experts_gate is not None:
                gate_input = shared_expert_input
                gate_weight = getattr(self.shared_experts_gate, "weight", None)
                if torch.is_tensor(gate_weight) and gate_weight.is_floating_point():
                    gate_input = gate_input.to(gate_weight.dtype)
                shared_expert_gate = torch.sigmoid(self.shared_experts_gate(gate_input))
                # Multiply before casting so a lower-precision gate cannot overflow the expert output.
                shared_expert_output = (shared_expert_gate * shared_expert_output).to(shared_expert_output.dtype)
            if shared_expert_output.shape != output.shape:
                shared_expert_output = shared_expert_output.reshape_as(output)
            output = output + shared_expert_output

        if self.return_router_logits:
            logits = None
            if self.router_logits_capture_target == "router":
                # Keep logits local so checkpoint early-stop cannot leave a graph owned by the layer.
                logits = self.router.gate(x.to(self.router.gate.weight.dtype))
                if self.router_logits_capture_mode == "post_score":
                    if self.router.score_func == "softmax":
                        logits = torch.softmax(logits.float(), dim=-1).to(logits.dtype)
                    elif self.router.score_func == "sigmoid":
                        logits = torch.sigmoid(logits.float()).to(logits.dtype)
            return output, logits

        return output

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            hidden_states: [B, S, H]

        Returns:
            [B, S, H] or ([B, S, H], [T, E]) if return_router_logits.
            Some HF MoE contracts return ([T, H], [T, E]) instead.
        """
        pending_on_entry = self._async_split_plan_pending
        try:
            return self._forward(hidden_states)
        except BaseException:
            pending = self._async_split_plan_pending
            if pending is not None and pending is not pending_on_entry:
                # Packing can fail after D2H has started. Drain it before the
                # next invocation can reuse the layer's pinned metadata buffer.
                try:
                    self._wait_async_split_plan(pending)
                except Exception:
                    # Keep the pending tensors alive if the device also failed,
                    # and preserve the error that interrupted the forward.
                    logger.warning("Failed to drain AutoEP async split plan after forward failed", exc_info=True)
            raise

    def _forward(self, hidden_states: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen, hdim = hidden_states.shape
        folded_tp = self.folding_group_handles is not None and self.folding_group_handles.spec.tp_size > 1
        if folded_tp:
            # Tensor-parallel layers before this one need the same input gradient on every TP peer;
            # see average_gradient_over_tp.
            from deepspeed.moe.ep_tp_dispatch import average_gradient_over_tp
            hidden_states = average_gradient_over_tp(hidden_states, self.tp_group,
                                                     self.folding_group_handles.spec.tp_size)
        x = hidden_states.reshape(-1, hdim)  # [T, H]

        # Fail all ranks before any collective can stall.
        if self.combine_impl == "fused_weighted_sum" and not self._fused_combine_checked:
            fused_token_ops.assert_supported(x, score_apply=self.score_apply)
            self._fused_combine_checked = True
        if self.row_weighting_impl == "fused" and not self._fused_row_weighting_checked:
            weights = x.new_empty((x.shape[0], 1), dtype=torch.float32)
            fused_token_ops.assert_row_weighting_supported(x, weights)
            self._fused_row_weighting_checked = True

        # Router
        ro: RouterOutput = RouterOutput(*self.router(x, self.expert_bias))

        pending_plan = None
        if self.async_split_plan and self.ep_size > 1 and self.comm_backend == COMM_BACKEND:
            if folded_tp:
                raise RuntimeError("expert_parallel.async_split_plan does not support AutoEP+AutoTP folding yet")
            pending_plan = self._start_async_split_plan(ro.num_tokens_per_expert)

        # Accumulate expert utilization
        with torch.no_grad():
            self.tokens_per_expert.add_(ro.num_tokens_per_expert)

        if self.ep_size > 1 and self.comm_backend == DEEPEP_BACKEND:
            if folded_tp:
                ro, restore_ctx = self._partition_routing_over_tp(ro, num_tokens=bsz * seqlen)
                output = self._deepep_route(x, ro, restore_ctx=restore_ctx)
            else:
                output = self._deepep_route(x, ro)
            return self._finalize_output(output.reshape(bsz, seqlen, hdim), x, hidden_states, hdim)

        # Reorder tokens into expert-contiguous order.
        token_indices_sorted = torch.argsort(ro.selected_experts.view(-1), stable=True)
        top_scores_sorted = ro.top_scores.view(-1)[token_indices_sorted]
        expert_indices_sorted = ro.selected_experts.reshape(-1).index_select(0, token_indices_sorted)

        restore_ctx = None
        if folded_tp:
            from deepspeed.moe.ep_tp_dispatch import dispatch_counters, restore_combined, restore_combined_fused
            local_payload, restore_ctx = self._partition_assignments_over_tp(token_indices_sorted,
                                                                             top_scores_sorted,
                                                                             expert_indices_sorted,
                                                                             num_tokens=bsz * seqlen)
            token_indices_for_compute = token_indices_sorted.index_select(0, restore_ctx.local_indices)
            top_scores_for_compute = top_scores_sorted.index_select(0, restore_ctx.local_indices)
            expert_indices_for_plan = local_payload.expert_indices
        else:
            token_indices_for_compute = token_indices_sorted
            top_scores_for_compute = top_scores_sorted
            expert_indices_for_plan = expert_indices_sorted

        routed_input = x[token_indices_for_compute // self.top_k]  # [N, H]
        routed_input = apply_scores_before_experts_if_enabled(routed_input,
                                                              top_scores_for_compute,
                                                              score_apply=self.score_apply)

        if self.ep_size == 1:
            # No AllToAll needed - local computation only
            local_counts = ro.num_tokens_per_expert

            routed_input_permuted, perm_indices, aligned_counts, n_tokens = permute_by_local_expert(
                routed_input, local_counts)
            expert_output = self._run_experts(routed_input_permuted, aligned_counts, local_counts)
            expert_output = unpermute_by_local_expert(expert_output, perm_indices, n_tokens)
        else:
            # EP dispatch/compute/combine
            if pending_plan is not None:
                plan = self._wait_async_split_plan(pending_plan)
            elif folded_tp:
                plan = compute_split_plan_from_expert_indices(
                    expert_indices=expert_indices_for_plan,
                    num_experts=self.num_experts,
                    ep_size=self.ep_size,
                    num_local_experts=self.num_local_experts,
                    ep_group=self.ep_group,
                )
            else:
                plan = compute_split_plan(
                    selected_experts=ro.selected_experts,
                    num_experts=self.num_experts,
                    ep_size=self.ep_size,
                    num_local_experts=self.num_local_experts,
                    ep_group=self.ep_group,
                    num_tokens_per_expert=ro.num_tokens_per_expert,
                )

            routed_input = _AllToAllV.apply(self.ep_group, routed_input, plan.input_splits, plan.output_splits)

            routed_input, perm_indices, aligned_counts, n_tokens = permute_by_local_expert(
                routed_input, plan.local_counts_by_source)
            expert_output = self._run_experts(routed_input, aligned_counts, plan.local_counts_by_source.sum(dim=0))
            expert_output = unpermute_by_local_expert(expert_output, perm_indices, n_tokens)

            expert_output = _AllToAllV.apply(self.ep_group, expert_output, plan.output_splits, plan.input_splits)

        if folded_tp:
            if self.combine_impl == "fused_weighted_sum":
                output = restore_combined_fused(expert_output,
                                                restore_ctx,
                                                tp_group=self.tp_group,
                                                top_k=self.top_k,
                                                validate_coverage=self.validate_folding_routing)
            else:
                output = restore_combined(expert_output,
                                          restore_ctx,
                                          tp_group=self.tp_group,
                                          validate_coverage=self.validate_folding_routing)
            output = output.reshape(bsz, seqlen, hdim)
            self._last_folding_dispatch_counters = dispatch_counters(restore_ctx)
        elif self.combine_impl == "fused_weighted_sum":
            output = fused_token_ops.fused_weighted_restore(
                expert_output,
                top_scores=ro.top_scores,
                token_indices_sorted=token_indices_sorted,
                top_k=self.top_k,
                shape=(bsz, seqlen, hdim),
            )
        else:
            output = combine_from_routed(
                expert_output,
                top_scores=ro.top_scores,
                token_indices_sorted=token_indices_sorted,
                top_k=self.top_k,
                score_apply=self.score_apply,
                combine_impl=self.combine_impl,
                shape=(bsz, seqlen, hdim),
            )

        return self._finalize_output(output, x, hidden_states, hdim)


class ReplacementSourceMap:
    """What a module replacement did, in the terms the client-optimizer remap needs.

    ``sources`` maps each replacement parameter to the source parameters it was built from, keyed
    by ``id()``, so a replacement can rejoin the param group its sources were in.

    ``discarded`` holds the ``id()`` of every parameter the replacement detached from the module
    tree, including the experts belonging to other ranks, which ``sources`` never names. It is what
    lets the remap remove exactly the parameters the replacement invalidated instead of everything
    it cannot find in the model, which would also remove a caller's unrelated external parameters.

    Storing identities rather than the parameters themselves is safe here: any discarded parameter
    the optimizer still holds is kept alive by that optimizer, so its identity cannot be reused
    while the remap is looking at it.
    """

    def __init__(self):
        self.sources: dict[int, list[nn.Parameter]] = {}
        self.discarded: set[int] = set()

    def update(self, other: "ReplacementSourceMap") -> None:
        self.sources.update(other.sources)
        self.discarded.update(other.discarded)

    def __bool__(self) -> bool:
        return bool(self.sources)


def collect_replacement_sources(source_module, replacement, spec, ep_size, ep_rank):
    """Return the ``ReplacementSourceMap`` describing what this replacement did.

    A caller-supplied optimizer has already sorted the sources into param groups, so this is what
    lets the engine put each replacement back into the group its sources came from, and remove
    exactly the parameters the replacement invalidated.

    Built by the caller rather than stashed on the layer: the values are the discarded pre-shard
    expert weights, and an attribute on a long-lived module would keep them alive for the whole
    run, defeating the sharding AutoEP exists to do.
    """
    source_gate = getattr(source_module, spec.router_name)
    w1_sources, w2_sources, w3_sources = repack_expert_source_params(
        experts_source=getattr(source_module, spec.experts_name),
        spec=spec,
        ep_rank=ep_rank,
        ep_size=ep_size,
    )
    collected = ReplacementSourceMap()
    # Every parameter the source module owned is about to leave the tree. The ones the replacement
    # keeps (shared experts) are still reachable from the model, and the remap filters on that.
    collected.discarded = {id(param) for param in source_module.parameters()}
    sources = collected.sources
    sources.update({
        id(replacement.experts.w1): list(w1_sources),
        id(replacement.experts.w2): list(w2_sources),
        id(replacement.experts.w3): list(w3_sources),
        id(replacement.router.gate.weight): [source_gate.weight],
    })
    source_gate_bias = getattr(source_gate, 'bias', None)
    if spec.gate_bias and source_gate_bias is not None:
        sources[id(replacement.router.gate.bias)] = [source_gate_bias]
    source_ecb = getattr(source_gate, 'e_score_correction_bias', None)
    if isinstance(source_ecb, nn.Parameter):
        sources[id(replacement.router.e_score_correction_bias)] = [source_ecb]
    # Anything else the router or the grouped experts allocated has no counterpart in the source
    # module, so tie it to this block's gate weight: it carries no pretrained value of its own,
    # but it still belongs with the rest of this block's parameters.
    for fresh_module in (replacement.router, replacement.experts):
        for param in fresh_module.parameters():
            sources.setdefault(id(param), [source_gate.weight])
    return collected
