# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Rollout engine interface.

The trainer talks to its rollout engine through three small dataclasses
(``RolloutRequest`` in / ``RolloutBatch`` out / ``SamplingConfig``) and one
ABC. This keeps engine-specific concerns out of the trainer loop.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum
from typing import List, Optional, Union

import torch


@dataclass
class RolloutConfig:
    """Configuration for the rollout engine.

    Each backend's config subclasses this with its own settings, as
    :class:`~deepspeed.runtime.rollout.hybrid_engine_rollout.HybridEngineRolloutConfig` does.
    """
    engine: str = "hybrid_engine"


@dataclass
class SamplingConfig:
    """Sampling knobs that the trainer passes to ``generate`` each step.

    ``top_k <= 0`` disables top-k filtering. ``max_new_tokens`` is one limit for
    every row, or a list with one limit per prompt row of the request; every
    sample of a prompt gets its row's limit.
    """

    max_new_tokens: Union[int, List[int]]
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    n_samples_per_prompt: int = 1
    continuous_batch_size: Optional[int] = None

    def __post_init__(self) -> None:
        if self.continuous_batch_size is not None and (isinstance(self.continuous_batch_size, bool)
                                                       or not isinstance(self.continuous_batch_size, int)
                                                       or self.continuous_batch_size <= 0):
            raise ValueError("continuous_batch_size must be a positive integer or None")
        if isinstance(self.max_new_tokens, (list, tuple)):
            if not self.max_new_tokens:
                raise ValueError("max_new_tokens must not be an empty list")
            if not all(
                    isinstance(limit, int) and not isinstance(limit, bool) and limit > 0
                    for limit in self.max_new_tokens):
                raise ValueError("every max_new_tokens entry must be a positive integer")
            self.max_new_tokens = list(self.max_new_tokens)


@dataclass
class RolloutRequest:
    """Input to ``RolloutEngine.generate``.

    Prompts arrive *left-padded* (i.e. real tokens at the right edge) so that
    causal generation appends naturally after them.
    """

    prompt_ids: torch.Tensor  # [B, T_p] left-padded with pad_token_id
    prompt_attention_mask: torch.Tensor  # [B, T_p], 1 on real prompt tokens

    def __post_init__(self) -> None:
        if self.prompt_ids.dim() != 2:
            raise ValueError(f"prompt_ids must be 2-D [B, T_p]; got {tuple(self.prompt_ids.shape)}")
        if self.prompt_attention_mask.shape != self.prompt_ids.shape:
            raise ValueError(f"prompt_attention_mask shape {tuple(self.prompt_attention_mask.shape)} "
                             f"does not match prompt_ids {tuple(self.prompt_ids.shape)}")


class FinishState(IntEnum):
    """Why a response ended, as held in ``RolloutBatch.finish_reasons``."""

    EXIT = 0  # finished with EOS
    TRUNCATED = 1  # reached max_new_tokens


@dataclass
class RolloutBatch:
    """Output of ``RolloutEngine.generate``.

    ``input_ids`` holds the *concatenation* of (left-padded) prompt and
    response, right-padded to the longest sequence in the batch.
    ``rollout_log_probs``, filled when the engine records log-probs, holds the
    log-probability of each response token, aligned with
    ``input_ids[:, T_p:]`` and 0 at padding. ``response_lengths`` counts each
    row's generated tokens, which are the first ``response_lengths[i]``
    positions of its response, including a generated token equal to the pad
    id; ``finish_reasons`` holds each row's :class:`FinishState`.
    """

    input_ids: torch.Tensor  # [B', T_p + T_r]; B' = B * n_samples_per_prompt
    attention_mask: torch.Tensor  # [B', T_p + T_r]
    response_start_idx: torch.Tensor  # [B'] int
    rollout_log_probs: Optional[torch.Tensor] = None  # [B', T_r] float
    response_lengths: Optional[torch.Tensor] = None  # [B'] int
    finish_reasons: Optional[torch.Tensor] = None  # [B'] int, FinishState values

    def __post_init__(self) -> None:
        if self.input_ids.dim() != 2:
            raise ValueError(f"input_ids must be 2-D; got {tuple(self.input_ids.shape)}")
        if self.attention_mask.shape != self.input_ids.shape:
            raise ValueError(f"attention_mask shape {tuple(self.attention_mask.shape)} does not "
                             f"match input_ids {tuple(self.input_ids.shape)}")
        B = self.input_ids.shape[0]
        if self.response_start_idx.shape != (B, ):
            raise ValueError(f"response_start_idx must be 1-D of length {B}; got "
                             f"{tuple(self.response_start_idx.shape)}")
        if self.rollout_log_probs is not None and (self.rollout_log_probs.dim() != 2
                                                   or self.rollout_log_probs.shape[0] != B):
            raise ValueError(f"rollout_log_probs must be 2-D with {B} rows; got "
                             f"{tuple(self.rollout_log_probs.shape)}")
        for name in ("response_lengths", "finish_reasons"):
            value = getattr(self, name)
            if value is not None and value.shape != (B, ):
                raise ValueError(f"{name} must be 1-D of length {B}; got {tuple(value.shape)}")

    @property
    def batch_size(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.input_ids.shape[1])


class RolloutEngine(ABC):
    """Abstract base for rollout engines."""

    name: str = "base"

    @abstractmethod
    def generate(self, request: RolloutRequest, sampling: SamplingConfig) -> RolloutBatch:
        """Return a rollout batch with prompt and response tokens in one tensor.

        If a decode graph is invalidated during generation, HybridEngineRollout
        raises ``deepspeed.runtime.rollout.RolloutInvalidatedError``. Retry the
        request from its prompts after the update completes.
        """

    @abstractmethod
    def sync_weights(self, step: int) -> None:
        """Push updated weights into the rollout backend.

        Call between rollouts. Engines sharing weights with training
        may still need to invalidate cached projections and decode graphs
        after an in-place write.
        """

    def shutdown(self) -> None:
        """Release any backend resources. Default no-op."""
        return None
