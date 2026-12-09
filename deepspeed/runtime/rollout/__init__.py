# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Rollout engines for on-policy generation during RL/distillation training.

Provides:
  - :class:`RolloutEngine` — abstract base class
  - :class:`RolloutRequest`, :class:`RolloutBatch`, :class:`SamplingConfig` — dataclasses
  - :class:`ResponseTokenBatch` — response-only causal training targets
  - :class:`HybridEngineRollout` — concrete implementation using DeepSpeed hybrid engine
  - :class:`VLLMRollout` — colocated vLLM worker per rank (vLLM is imported when it is built)
  - :func:`rollout_importance_weights` — TIS / MIS correction for rollout logprobs
  - :func:`build_rollout` — factory that selects the engine from config
"""

from deepspeed.runtime.rollout.base import (
    RolloutBatch,
    RolloutConfig,
    RolloutEngine,
    RolloutRequest,
    SamplingConfig,
)
from deepspeed.runtime.rollout.hybrid_engine_rollout import HybridEngineRollout
from deepspeed.runtime.rollout.importance import (ImportanceWeights, rollout_importance_weights,
                                                  shifted_rollout_log_probs, token_log_probs)
from deepspeed.runtime.rollout.opsd import JSDLossOutput, ResponseTokenBatch, generalized_jsd_loss
from deepspeed.runtime.rollout.vllm_rollout import VLLMRollout, VLLMRolloutConfig

__all__ = [
    "HybridEngineRollout",
    "ImportanceWeights",
    "JSDLossOutput",
    "RolloutBatch",
    "RolloutConfig",
    "RolloutEngine",
    "RolloutRequest",
    "ResponseTokenBatch",
    "SamplingConfig",
    "VLLMRollout",
    "VLLMRolloutConfig",
    "build_rollout",
    "generalized_jsd_loss",
    "rollout_importance_weights",
    "shifted_rollout_log_probs",
    "token_log_probs",
]


def build_rollout(rollout_cfg, student_engine=None, tokenizer=None, **kwargs):
    """Factory: construct the rollout engine specified by ``rollout_cfg.engine``.

    Args:
        rollout_cfg: :class:`RolloutConfig` (or any object with an ``engine``
            attribute set to ``"hybrid_engine"``), or :class:`VLLMRolloutConfig`
            (``engine="vllm"``).
        student_engine: DeepSpeed engine wrapping the student model.
        tokenizer: HuggingFace tokenizer.
    """
    engine_name = rollout_cfg.engine
    if engine_name == "hybrid_engine":
        if student_engine is None or tokenizer is None:
            raise ValueError("hybrid_engine rollout needs both student_engine and tokenizer")
        return HybridEngineRollout(engine=student_engine, tokenizer=tokenizer, cfg=rollout_cfg)
    if engine_name == "vllm":
        if student_engine is None or tokenizer is None:
            raise ValueError("vllm rollout needs both student_engine and tokenizer")
        return VLLMRollout(engine=student_engine, tokenizer=tokenizer, cfg=rollout_cfg, **kwargs)

    raise ValueError(f"Unknown rollout engine {engine_name!r}; choose from 'hybrid_engine', 'vllm'")
