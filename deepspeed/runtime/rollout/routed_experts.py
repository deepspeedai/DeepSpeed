# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Replay the rollout engine's MoE routing in the training forward (R3).

vLLM reports, per sample, the experts each MoE layer chose for every real token
but the last (``[num_real_tokens - 1, num_layers, top_k]``). The training
forward runs the padded ``[B, T]`` batch, so its routers see ``B * T`` tokens
in row-major order. :func:`replay_routes_from_rollout` lays the rollout's routes
out in that order and registers them with a :class:`RoutingReplay`; positions
the rollout has no route for (padding and each sample's last token) get a
fixed filler route, which only affects tokens no loss reads.
"""

from typing import List, Optional, Sequence

import torch

from deepspeed.runtime.rollout.base import RolloutBatch


def padded_routes(rollout: RolloutBatch, num_layers: int, top_k: int) -> torch.Tensor:
    """Routes in the training batch layout: ``[num_layers, B * T, top_k]`` (int64)."""
    if rollout.routed_experts is None:
        raise ValueError("the rollout batch carries no routed_experts")
    B, T = rollout.input_ids.shape
    filler = torch.arange(top_k, dtype=torch.long)
    routes = filler.expand(num_layers, B, T, top_k).clone()
    mask = rollout.attention_mask.bool().cpu()
    for b, sample_routes in enumerate(rollout.routed_experts):
        if sample_routes is None:
            raise ValueError(f"sample {b} has no routed experts")
        positions = mask[b].nonzero(as_tuple=True)[0]
        sample_routes = torch.as_tensor(sample_routes).long()
        if sample_routes.dim() != 3 or tuple(sample_routes.shape[1:]) != (num_layers, top_k):
            raise ValueError(f"sample {b}: routed experts shape {tuple(sample_routes.shape)}, expected "
                             f"[tokens, {num_layers}, {top_k}]")
        count = min(sample_routes.shape[0], positions.numel())
        if sample_routes.shape[0] > positions.numel():
            raise ValueError(f"sample {b}: {sample_routes.shape[0]} routes for {positions.numel()} real tokens")
        routes[:, b, positions[:count]] = sample_routes[:count].transpose(0, 1)
    return routes.reshape(num_layers, B * T, top_k)


def replay_routes_from_rollout(replay,
                               rollout: RolloutBatch,
                               layer_names: Sequence[str],
                               top_k: int,
                               layer_indices: Optional[List[int]] = None) -> None:
    """Register the rollout's routes with ``replay`` for one training forward.

    Args:
        replay: :class:`deepspeed.moe.routing_replay.RoutingReplay` attached to
            the training model.
        rollout: Batch from an engine that returned ``routed_experts``.
        layer_names: Router names as ``attach_routing_replay`` registered them,
            in model order.
        top_k: Experts per token.
        layer_indices: Which of the rollout's MoE layers feeds each name;
            defaults to ``range(len(layer_names))``.
    """
    if layer_indices is None:
        layer_indices = list(range(len(layer_names)))
    if len(layer_indices) != len(layer_names):
        raise ValueError("layer_indices and layer_names must have the same length")
    samples = [r for r in (rollout.routed_experts or []) if r is not None]
    if not samples:
        raise ValueError("the rollout batch carries no routed_experts")
    num_layers = int(torch.as_tensor(samples[0]).shape[1])
    routes = padded_routes(rollout, num_layers, top_k)
    for name, index in zip(layer_names, layer_indices):
        replay.set_replay_data(name, routes[index])
