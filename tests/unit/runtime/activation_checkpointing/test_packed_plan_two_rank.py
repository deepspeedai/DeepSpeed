# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Two real ranks with different plan-cache state enter the same tile-count collectives and both finish.

Before the fix, a rank that hit the cache skipped the MIN all_reduce while a rank that missed entered it, so the two
ranks no longer matched and one blocked forever. The test is a hang detector: it passes only if both ranks return.
"""

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from deepspeed.runtime.activation_checkpointing import tiled_rematerialization as tr

WORLD_SIZE = 2


def _rank_main(rank, init_file, results):
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD_SIZE)
    try:
        device = torch.device("cpu")
        cu = torch.tensor([0, 4, 8, 12], dtype=torch.int32)
        first = tr.get_packed_tile_plan(cu, device, token_budget=4)
        # Rank 0 reuses the same tensor (a cache hit); rank 1 passes a new tensor object (a cache miss).
        second_cu = cu if rank == 0 else cu.clone()
        second = tr.get_packed_tile_plan(second_cu, device, token_budget=4)
        results[rank] = (first.tiles, second.tiles)
    finally:
        dist.destroy_process_group()


@pytest.mark.timeout(240)
def test_two_ranks_with_different_cache_state_both_finish(tmp_path):
    manager = mp.Manager()
    try:
        results = manager.dict()
        mp.spawn(_rank_main, args=(str(tmp_path / "rendezvous"), results), nprocs=WORLD_SIZE, join=True)
        assert set(results.keys()) == {0, 1}
        assert results[0] == results[1]
    finally:
        manager.shutdown()
