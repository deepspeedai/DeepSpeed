# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Every packed-plan call enters the tile-count collective, so a rank with a cached plan cannot skip it."""

import pytest
import torch

from deepspeed.runtime.activation_checkpointing import tiled_rematerialization as tr


@pytest.fixture(autouse=True)
def fresh_cache():
    tr._packed_plan_cache.clear()
    yield
    tr._packed_plan_cache.clear()


def _plan(cu):
    return tr.get_packed_tile_plan(cu, torch.device("cpu"), token_budget=4)


def test_every_call_enters_the_tile_count_collective(monkeypatch):
    calls = []

    def agree(tiles, device):
        calls.append(tiles)
        return tiles

    monkeypatch.setattr(tr, "_agree_packed_tile_count", agree)
    cu = torch.tensor([0, 4, 8], dtype=torch.int32)
    first = _plan(cu)
    second = _plan(cu)
    assert second is first
    assert len(calls) == 2


def test_cached_plan_follows_the_peers_agreed_tiles(monkeypatch):
    peer = [(0, 2, 0, 8)]
    calls = []

    def agree(tiles, device):
        calls.append(tiles)
        return tiles if len(calls) == 1 else peer

    monkeypatch.setattr(tr, "_agree_packed_tile_count", agree)
    cu = torch.tensor([0, 4, 8], dtype=torch.int32)
    _plan(cu)
    rebuilt = _plan(cu)
    assert rebuilt.tiles == peer
    assert rebuilt.local_tiles != peer
    assert len(calls) == 2  # the rebuild reuses the agreed tiles and adds no collective
