# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Rollout engine interface.

The trainer talks to its rollout engine through three small dataclasses
(``RolloutRequest`` in / ``RolloutBatch`` out / ``SamplingConfig``) and one
ABC. This keeps engine-specific concerns out of the trainer loop.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

import torch


@dataclass
class RolloutConfig:
    """Configuration for the rollout engine."""
    engine: str = "hybrid_engine"

    # Use CUDA graph capture for decode acceleration.
    use_graph_capture: bool = False


@dataclass
class SamplingConfig:
    """Sampling knobs that the trainer passes to ``generate`` each step.

    ``top_k <= 0`` disables top-k filtering.
    """

    max_new_tokens: int
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    n_samples_per_prompt: int = 1
    continuous_batch_size: Optional[int] = None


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


@dataclass
class RolloutBatch:
    """Output of ``RolloutEngine.generate``.

    ``input_ids`` holds the *concatenation* of (left-padded) prompt and
    response, right-padded to the longest sequence in the batch.
    """

    input_ids: torch.Tensor  # [B', T_p + T_r]; B' = B * n_samples_per_prompt
    attention_mask: torch.Tensor  # [B', T_p + T_r]
    response_start_idx: torch.Tensor  # [B'] int

    # Optional per-token outputs of engines that report them. Both are aligned
    # with ``input_ids``: ``rollout_log_probs[b, t]`` is the behavior policy's
    # log-probability of ``input_ids[b, t]`` for sampled response tokens and 0
    # elsewhere (prompt, padding).
    rollout_log_probs: Optional[torch.Tensor] = None  # [B', T_p + T_r] float32
    # Per-sample routed experts, ``[num_real_tokens - 1, num_moe_layers, top_k]``
    # over the sample's real (unpadded) prompt + response tokens, in the
    # engine's layer order. ``None`` when the engine did not record them.
    routed_experts: Optional[List[torch.Tensor]] = None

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
        if self.rollout_log_probs is not None and self.rollout_log_probs.shape != self.input_ids.shape:
            raise ValueError(f"rollout_log_probs shape {tuple(self.rollout_log_probs.shape)} does not "
                             f"match input_ids {tuple(self.input_ids.shape)}")
        if self.routed_experts is not None and len(self.routed_experts) != B:
            raise ValueError(f"routed_experts must hold one entry per sample ({B}); got "
                             f"{len(self.routed_experts)}")

    @property
    def batch_size(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.input_ids.shape[1])


def response_eos_token_ids(tokenizer, module) -> List[int]:
    """Every id that ends a response: the tokenizer's EOS id, then those in the model's generation config.

    A negative id is no token, and HF generate() would stop on none of the ids if the list held one.
    """
    generation_config = getattr(module, "generation_config", None)
    eos_token_ids = []
    for eos in (tokenizer.eos_token_id, getattr(generation_config, "eos_token_id", None)):
        for token in eos if isinstance(eos, (list, tuple)) else [eos]:
            if isinstance(token, int) and token >= 0 and token not in eos_token_ids:
                eos_token_ids.append(token)
    return eos_token_ids


class RolloutEngine(ABC):
    """Abstract base for rollout engines."""

    name: str = "base"

    @abstractmethod
    def generate(self, request: RolloutRequest, sampling: SamplingConfig) -> RolloutBatch:
        """Run generation, return prompt+response in one tensor."""

    @abstractmethod
    def sync_weights(self, step: int) -> None:
        """Push updated weights into the rollout backend.

        No-op when the rollout engine is co-located with the training engine
        (e.g. hybrid engine shares weights directly).
        """

    def shutdown(self) -> None:
        """Release any backend resources. Default no-op."""
        return None
