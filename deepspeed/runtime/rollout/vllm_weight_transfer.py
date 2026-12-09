# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""In-process weight hand-off from a DeepSpeed engine to a colocated vLLM worker.

With ``distributed_executor_backend="external_launcher"`` every DeepSpeed rank
hosts its own vLLM worker in the same Python process, so a weight update needs
no CUDA IPC, NCCL broadcast or serialization: the trainer parks a list of
``(name, tensor)`` pairs under a token, and the worker-side weight transfer
engine (``DeepSpeedLocalWeightTransferEngine``, registered with vLLM's
``WeightTransferEngineFactory`` under :data:`LOCAL_BACKEND`) takes them by that
token and loads them through ``model.load_weights``. vLLM's own
``start_weight_update`` / ``finish_weight_update`` handshake drives the
layerwise reload around it, so quantized and fused vLLM layers are re-derived
exactly as for its IPC and NCCL backends.

This module imports nothing from vLLM at import time, so it is safe to import
where vLLM is not installed.
"""

import itertools
import threading
from typing import Dict, List, Tuple

import torch

LOCAL_BACKEND = "deepspeed_local"

_ENGINE_MODULE = "deepspeed.runtime.rollout.vllm_local_engine"
_ENGINE_CLASS = "DeepSpeedLocalWeightTransferEngine"

WeightList = List[Tuple[str, torch.Tensor]]


class WeightMailbox:
    """Process-local slots that carry one chunk of weights from trainer to worker.

    The trainer and the worker are the same process, so a slot holds the
    tensors themselves; the worker pops a slot exactly once.
    """

    def __init__(self):
        self._slots: Dict[str, WeightList] = {}
        self._lock = threading.Lock()
        self._counter = itertools.count()

    def put(self, weights: WeightList) -> str:
        token = f"ds-weights-{next(self._counter)}"
        with self._lock:
            self._slots[token] = list(weights)
        return token

    def take(self, token: str) -> WeightList:
        with self._lock:
            if token not in self._slots:
                raise KeyError(f"No pending weights under token {token!r}; the vLLM worker must run in the "
                               "trainer's process (distributed_executor_backend='external_launcher')")
            return self._slots.pop(token)

    def discard(self, token: str) -> None:
        with self._lock:
            self._slots.pop(token, None)

    def clear(self) -> None:
        with self._lock:
            self._slots.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._slots)


MAILBOX = WeightMailbox()


def load_from_mailbox(model, token: str, mailbox: WeightMailbox = MAILBOX) -> int:
    """Load the weights parked under ``token`` into a vLLM model; return the tensor count."""
    weights = mailbox.take(token)
    if weights:
        model.load_weights(weights)
    return len(weights)


def register_local_weight_transfer() -> str:
    """Register the in-process backend with vLLM's weight transfer factory (idempotent)."""
    from vllm.distributed.weight_transfer import WeightTransferEngineFactory

    if LOCAL_BACKEND not in WeightTransferEngineFactory._registry:
        WeightTransferEngineFactory.register_engine(LOCAL_BACKEND, _ENGINE_MODULE, _ENGINE_CLASS)
    return LOCAL_BACKEND
