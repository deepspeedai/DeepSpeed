# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Prepared packed-tile plans: one agreement per batch, none inside layers, and a clear error for an unprepared batch."""

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from deepspeed.runtime.activation_checkpointing import tiled_rematerialization as tr


@pytest.fixture(autouse=True)
def fresh_state():
    tr._packed_plan_cache.clear()
    tr.enable_precomputed_packed_plans(False)
    yield
    tr._packed_plan_cache.clear()
    tr.enable_precomputed_packed_plans(False)


def _recording_agree(monkeypatch):
    calls = []

    def agree(tiles, device):
        calls.append(tiles)
        return tiles

    monkeypatch.setattr(tr, "_agree_packed_tile_count", agree)
    return calls


def test_one_agreement_per_distinct_tile_key(monkeypatch):
    calls = _recording_agree(monkeypatch)
    cu = torch.tensor([0, 4, 8, 12], dtype=torch.int32)
    options = [
        dict(token_budget=4),
        dict(token_budget=4, chain_tile_fn=object(), chain_token_budget=2),
        dict(token_budget=4, tile_forward=True),
    ]
    tr.prepare_packed_tile_plans(cu, torch.device("cpu"), options)
    assert len(calls) == 1  # three option sets share one tile list

    tr.prepare_packed_tile_plans(cu, torch.device("cpu"), options + [dict(token_budget=8)])
    assert len(calls) == 3  # the second call agrees once per tile key it has: budget 4 and budget 8


def test_precomputed_layers_run_no_agreement(monkeypatch):
    calls = _recording_agree(monkeypatch)
    cu = torch.tensor([0, 4, 8], dtype=torch.int32)
    tr.prepare_packed_tile_plans(cu, torch.device("cpu"), [dict(token_budget=4)])
    prepared = len(calls)
    tr.enable_precomputed_packed_plans(True)
    for _ in range(5):  # every layer and pass of the step
        tr.get_packed_tile_plan(cu, torch.device("cpu"), token_budget=4)
    assert len(calls) == prepared


def test_unprepared_batch_raises_instead_of_agreeing(monkeypatch):
    calls = _recording_agree(monkeypatch)
    tr.enable_precomputed_packed_plans(True)
    with pytest.raises(RuntimeError, match="was not prepared"):
        tr.get_packed_tile_plan(torch.tensor([0, 4, 8], dtype=torch.int32), torch.device("cpu"), token_budget=4)
    assert calls == []


def test_a_new_cu_tensor_needs_its_own_preparation(monkeypatch):
    _recording_agree(monkeypatch)
    cu = torch.tensor([0, 4, 8], dtype=torch.int32)
    tr.prepare_packed_tile_plans(cu, torch.device("cpu"), [dict(token_budget=4)])
    tr.enable_precomputed_packed_plans(True)
    with pytest.raises(RuntimeError, match="was not prepared"):
        tr.get_packed_tile_plan(cu.clone(), torch.device("cpu"), token_budget=4)


def test_unknown_option_is_rejected():
    with pytest.raises(TypeError, match="unknown packed-plan options"):
        tr.prepare_packed_tile_plans(torch.tensor([0, 4], dtype=torch.int32), torch.device("cpu"),
                                     [dict(token_budget=4, bogus=1)])


WORLD_SIZE = 2


def _rank_main(rank, init_file, results):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD_SIZE)
    try:
        device = torch.device("cpu")
        cu = torch.tensor([0, 4, 8, 12], dtype=torch.int32)
        # Rank 0 prepares one option set; rank 1 prepares two, with the same tile key. Both ranks must still run exactly
        # one agreement, or the collective sequence diverges and one rank blocks.
        options = [dict(token_budget=4)] if rank == 0 else [dict(token_budget=4), dict(token_budget=4, tile_forward=True)]
        tr.prepare_packed_tile_plans(cu, device, options)
        tr.enable_precomputed_packed_plans(True)
        plan = tr.get_packed_tile_plan(cu, device, token_budget=4)
        results[rank] = plan.tiles
    finally:
        tr.enable_precomputed_packed_plans(False)
        dist.destroy_process_group()


@pytest.mark.timeout(240)
def test_two_ranks_prepare_once_per_batch_and_finish(tmp_path):
    manager = mp.Manager()
    try:
        results = manager.dict()
        mp.spawn(_rank_main, args=(str(tmp_path / "rendezvous"), results), nprocs=WORLD_SIZE, join=True)
        assert set(results.keys()) == {0, 1}
        assert results[0] == results[1]
    finally:
        manager.shutdown()
