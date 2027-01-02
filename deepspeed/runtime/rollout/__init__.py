# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Rollout engines for on-policy generation during RL/distillation training.

Provides:
  - :class:`RolloutEngine` — abstract base class
  - :class:`RolloutRequest`, :class:`RolloutBatch`, :class:`SamplingConfig` — dataclasses
  - :class:`FinishState` — why each response ended
  - :class:`ResponseTokenBatch` — response-only causal training targets
  - :class:`HybridEngineRollout`, :class:`HybridEngineRolloutConfig` — concrete implementation using DeepSpeed hybrid engine
  - :func:`build_rollout` — factory that selects the engine from config
"""

import warnings

from deepspeed.module_inject.segment_ki import RolloutInvalidatedError
from deepspeed.runtime.rollout.base import (
    FinishState,
    RolloutBatch,
    RolloutConfig,
    RolloutEngine,
    RolloutRequest,
    SamplingConfig,
)
from deepspeed.runtime.rollout.hybrid_engine_rollout import HybridEngineRollout, HybridEngineRolloutConfig
from deepspeed.runtime.rollout.opsd import JSDLossOutput, ResponseTokenBatch, generalized_jsd_loss

__all__ = [
    "FinishState",
    "HybridEngineRollout",
    "HybridEngineRolloutConfig",
    "JSDLossOutput",
    "RolloutBatch",
    "RolloutConfig",
    "RolloutEngine",
    "RolloutInvalidatedError",
    "RolloutRequest",
    "ResponseTokenBatch",
    "SamplingConfig",
    "build_rollout",
    "generalized_jsd_loss",
]


def build_rollout(rollout_cfg, generation_engine=None, tokenizer=None, train_engine=None, **kwargs):
    """Factory: construct the rollout engine specified by ``rollout_cfg.engine``.

    Args:
        rollout_cfg: :class:`RolloutConfig`, a backend's subclass of it such as
            :class:`HybridEngineRolloutConfig`, or any object with an ``engine``
            attribute set to ``"hybrid_engine"``.
        generation_engine: DeepSpeed engine wrapping the model that generates.
        tokenizer: HuggingFace tokenizer.
        train_engine: The trainer's engine, when ``generation_engine`` holds a copy of the model in a layout of its
            own. Then ``sync_weights`` copies the trainer's weights into it.
        student_engine: Deprecated alias of ``generation_engine``.
    """
    if "student_engine" in kwargs:
        if generation_engine is not None:
            raise TypeError("build_rollout got both generation_engine and its deprecated alias student_engine")
        warnings.warn("build_rollout(student_engine=...) is deprecated; use generation_engine",
                      DeprecationWarning,
                      stacklevel=2)
        generation_engine = kwargs.pop("student_engine")
    engine_name = rollout_cfg.engine
    if engine_name == "hybrid_engine":
        if generation_engine is None or tokenizer is None:
            raise ValueError("hybrid_engine rollout needs both generation_engine and tokenizer")
        return HybridEngineRollout(engine=generation_engine,
                                   tokenizer=tokenizer,
                                   cfg=rollout_cfg,
                                   train_engine=train_engine)

    raise ValueError(f"Unknown rollout engine {engine_name!r}; choose from 'hybrid_engine'")
