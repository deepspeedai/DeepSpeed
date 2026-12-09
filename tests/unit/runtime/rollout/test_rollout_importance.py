# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Tests for the rollout/training mismatch corrections and route replay layout."""

import math

import pytest
import torch

from deepspeed.moe.routing_replay import RoutingReplay
from deepspeed.runtime.rollout import RolloutBatch, rollout_importance_weights, token_log_probs
from deepspeed.runtime.rollout.routed_experts import padded_routes, replay_routes_from_rollout


def _inputs():
    rollout = torch.log(torch.tensor([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]]))
    train = torch.log(torch.tensor([[0.5, 1.0, 0.25], [2.0 / 3, 0.5, 0.5]]))
    mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
    return train, rollout, mask


def test_token_truncate():
    train, rollout, mask = _inputs()
    out = rollout_importance_weights(train, rollout, mask, upper=1.5)
    expected = torch.tensor([[1.0, 1.5, 0.5], [4.0 / 3, 1.0, 0.0]])
    assert torch.allclose(out.weights, expected)
    assert out.mask.tolist() == mask.bool().tolist()
    assert out.stats["outside_fraction"].item() == pytest.approx(1 / 5)


def test_token_mask_drops_outliers():
    train, rollout, mask = _inputs()
    out = rollout_importance_weights(train, rollout, mask, mode="mask", upper=1.5)
    # lower defaults to 1 / 1.5; ratios 2.0 and 0.5 are dropped.
    assert out.mask.tolist() == [[True, False, False], [True, True, False]]
    assert torch.allclose(out.weights, torch.tensor([[1.0, 0.0, 0.0], [4.0 / 3, 1.0, 0.0]]))


def test_sequence_and_geometric_levels():
    train, rollout, mask = _inputs()
    seq = rollout_importance_weights(train, rollout, mask, level="sequence", upper=10.0)
    # Row 0: 1 * 2 * 0.5 = 1; row 1: 4/3 * 1 = 4/3 (masked third token ignored).
    assert torch.allclose(seq.weights[0], torch.ones(3))
    assert torch.allclose(seq.weights[1, :2], torch.full((2, ), 4.0 / 3))
    assert seq.weights[1, 2] == 0
    geo = rollout_importance_weights(train, rollout, mask, level="geometric", upper=10.0)
    assert geo.weights[1, 0].item() == pytest.approx(math.sqrt(4.0 / 3))


def test_weights_are_detached():
    train, rollout, mask = _inputs()
    train = train.clone().requires_grad_(True)
    out = rollout_importance_weights(train, rollout, mask)
    assert not out.weights.requires_grad


def test_rejects_bad_arguments():
    train, rollout, mask = _inputs()
    with pytest.raises(ValueError, match="level"):
        rollout_importance_weights(train, rollout, mask, level="nope")
    with pytest.raises(ValueError, match="same shape"):
        rollout_importance_weights(train[:, :2], rollout, mask)
    with pytest.raises(ValueError, match="lower"):
        rollout_importance_weights(train, rollout, mask, upper=2.0, lower=3.0)


def test_token_log_probs_matches_log_softmax():
    logits = torch.randn(2, 3, 5)
    targets = torch.randint(0, 5, (2, 3))
    out = token_log_probs(logits, targets, temperature=0.5)
    ref = torch.log_softmax(logits / 0.5, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(out, ref)


def _routed_batch():
    input_ids = torch.tensor([[0, 5, 6, 7], [3, 4, 8, 0]])
    attention_mask = torch.tensor([[0, 1, 1, 1], [1, 1, 1, 0]])
    # 3 real tokens each -> 2 routes per sample; 2 layers, top_k 2.
    routes = [
        torch.tensor([[[4, 5], [6, 7]], [[1, 3], [2, 5]]]),
        torch.tensor([[[7, 6], [5, 4]], [[3, 1], [5, 2]]]),
    ]
    return RolloutBatch(input_ids=input_ids,
                        attention_mask=attention_mask,
                        response_start_idx=torch.tensor([2, 2]),
                        routed_experts=routes)


def test_padded_routes_layout():
    routes = padded_routes(_routed_batch(), num_layers=2, top_k=2)
    assert routes.shape == (2, 8, 2)
    layer0 = routes[0].tolist()
    # Row 0: pad (filler), route, route, last real token (filler).
    assert layer0[:4] == [[0, 1], [4, 5], [1, 3], [0, 1]]
    assert layer0[4:] == [[7, 6], [3, 1], [0, 1], [0, 1]]


def test_replay_routes_from_rollout():
    replay = RoutingReplay()
    replay_routes_from_rollout(replay, _routed_batch(), ["layers.0.moe", "layers.1.moe"], top_k=2)
    with replay.replaying():
        got = replay.next_routes("layers.1.moe", tokens=8, top_k=2, device=torch.device("cpu"), num_experts=8)
    assert got[1].tolist() == [6, 7]
