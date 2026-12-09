# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Rollout/training mismatch correction.

A rollout engine (vLLM) and the training forward compute slightly different
token probabilities for the same weights: other kernels, other reduction
orders, sometimes another precision. Policy-gradient losses that treat the
rollout as on-policy are then biased. Truncated importance sampling (TIS)
reweights each token by ``min(pi_train / pi_rollout, cap)``; masked importance
sampling (MIS) drops the tokens or sequences whose ratio leaves ``[lower, upper]``.

The weights are detached: multiply them into the per-token policy loss.
"""

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn.functional as F

from deepspeed.runtime.rollout.base import RolloutBatch

_LEVELS = ("token", "sequence", "geometric")
_MODES = ("truncate", "mask")
# exp() of a larger log-ratio overflows float32 long before it means anything.
_MAX_LOG_RATIO = 20.0


def shifted_rollout_log_probs(rollout: RolloutBatch) -> torch.Tensor:
    """Rollout log-probabilities aligned with ``ResponseTokenBatch.target_ids``.

    ``RolloutBatch.rollout_log_probs[:, t]`` scores ``input_ids[:, t]``, which
    the logits at position ``t - 1`` predict; dropping the first column lines
    it up with ``logits[:, :-1]`` and ``ResponseTokenBatch.response_mask``.
    """
    if rollout.rollout_log_probs is None:
        raise ValueError("the rollout batch carries no rollout_log_probs")
    return rollout.rollout_log_probs[:, 1:]


def token_log_probs(logits: torch.Tensor, target_ids: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Log-probability of ``target_ids`` under ``logits / temperature`` (float32)."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if logits.shape[:-1] != target_ids.shape:
        raise ValueError("logits and target_ids must agree on every dimension but the vocabulary")
    log_probs = F.log_softmax(logits.float() / temperature, dim=-1)
    return log_probs.gather(-1, target_ids.unsqueeze(-1).long()).squeeze(-1)


@dataclass(frozen=True)
class ImportanceWeights:
    """Detached per-token weights, the tokens they keep, and summary statistics."""

    weights: torch.Tensor  # [B, T], 0 on dropped and masked-out tokens
    mask: torch.Tensor  # [B, T] bool, response tokens kept
    stats: Dict[str, torch.Tensor]


def rollout_importance_weights(train_log_probs: torch.Tensor,
                               rollout_log_probs: torch.Tensor,
                               response_mask: torch.Tensor,
                               level: str = "token",
                               mode: str = "truncate",
                               upper: float = 2.0,
                               lower: Optional[float] = None) -> ImportanceWeights:
    """Importance weights correcting for the rollout/training mismatch.

    Args:
        train_log_probs: ``[B, T]`` log-probabilities from the training forward
            (only their values are used).
        rollout_log_probs: ``[B, T]`` log-probabilities the rollout engine reported.
        response_mask: ``[B, T]`` valid response tokens.
        level: ``"token"`` uses each token's ratio; ``"sequence"`` the product
            over the sequence; ``"geometric"`` its geometric mean. Sequence
            levels give every token of a sequence the same weight.
        mode: ``"truncate"`` (TIS) caps the ratio at ``upper`` (and floors it at
            ``lower`` when given); ``"mask"`` (MIS) keeps the ratio and drops
            tokens or sequences whose ratio is outside ``[lower, upper]``.
        upper: Upper bound, > 0.
        lower: Lower bound for ``"mask"`` (defaults to ``1 / upper``) or an
            optional floor for ``"truncate"``.
    """
    if level not in _LEVELS:
        raise ValueError(f"level must be one of {_LEVELS}")
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {_MODES}")
    if train_log_probs.shape != rollout_log_probs.shape or train_log_probs.shape != response_mask.shape:
        raise ValueError("train_log_probs, rollout_log_probs and response_mask must have the same shape")
    if train_log_probs.dim() != 2:
        raise ValueError("inputs must be 2-D [batch, tokens]")
    if upper <= 0.0:
        raise ValueError("upper must be positive")
    if lower is not None and not 0.0 <= lower <= upper:
        raise ValueError("lower must be in [0, upper]")
    if mode == "mask" and lower is None:
        lower = 1.0 / upper

    mask = response_mask.bool()
    maskf = mask.to(torch.float32)
    log_ratio = (train_log_probs.detach().float() - rollout_log_probs.detach().float()) * maskf

    if level == "token":
        log_w = log_ratio
    else:
        seq_log_ratio = log_ratio.sum(dim=-1, keepdim=True)
        if level == "geometric":
            seq_log_ratio = seq_log_ratio / maskf.sum(dim=-1, keepdim=True).clamp_min(1.0)
        log_w = seq_log_ratio.expand_as(log_ratio)
    ratio = torch.exp(log_w.clamp(-_MAX_LOG_RATIO, _MAX_LOG_RATIO))

    if mode == "truncate":
        weights = ratio.clamp(max=upper)
        if lower is not None:
            weights = weights.clamp(min=lower)
        outside = (ratio > upper) | ((ratio < lower) if lower is not None else torch.zeros_like(mask))
        kept = mask
    else:
        outside = (ratio > upper) | (ratio < lower)
        kept = mask & ~outside
        weights = ratio
    weights = weights * kept.to(weights.dtype)

    count = maskf.sum().clamp_min(1.0)
    stats = {
        "ratio_mean": (ratio * maskf).sum() / count,
        "log_ratio_abs_mean": (log_ratio.abs()).sum() / count,
        "outside_fraction": (outside & mask).to(torch.float32).sum() / count,
        "kept_fraction": kept.to(torch.float32).sum() / count,
    }
    return ImportanceWeights(weights=weights.detach(), mask=kept, stats=stats)
