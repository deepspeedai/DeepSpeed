# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from types import SimpleNamespace

import torch

from deepspeed.checkpoint.constants import OPTIMIZER_STATE_DICT
from deepspeed.checkpoint.zero_checkpoint import ZeROCheckpoint
from deepspeed.runtime import bf16_optimizer as bf16_mod
from deepspeed.runtime.bf16_optimizer import BF16_Optimizer


def test_bf16_optimizer_computes_per_rank_group_paddings(monkeypatch):
    paddings = []
    stripped_lens = []

    for rank in range(4):
        monkeypatch.setattr(bf16_mod.dist, "get_world_size", lambda group=None: 4)
        monkeypatch.setattr(bf16_mod.dist, "get_rank", lambda group=None, _r=rank: _r)

        p = torch.nn.Parameter(torch.ones(10, dtype=torch.bfloat16))
        base_opt = torch.optim.Adam([p], lr=1e-3)
        bf16_opt = BF16_Optimizer(
            base_opt,
            {p: "p"},
            SimpleNamespace(enabled=True, immediate_grad_update=False),
            allgather_bucket_size=1024,
            dp_process_group="dp",
            grad_acc_dtype=torch.float32,
        )
        paddings.append(bf16_opt.group_paddings[0])

        # Populate Adam exp_avg/exp_avg_sq on the partitioned fp32 param.
        part = bf16_opt.fp32_groups_flat_partition[0]
        part.grad = torch.ones_like(part)
        bf16_opt.optimizer.step()

        sd = {OPTIMIZER_STATE_DICT: bf16_opt.state_dict()}
        ZeROCheckpoint._strip_tensor_paddings(object.__new__(ZeROCheckpoint), sd)
        opt_sd = sd[OPTIMIZER_STATE_DICT]
        base_sd = opt_sd.get("base_optimizer_state") or opt_sd["optimizer_state_dict"]
        exp_avg = base_sd["state"][0]["exp_avg"]
        stripped_lens.append(exp_avg.numel())

    assert paddings == [0, 0, 2, 4]
    assert stripped_lens == [4, 4, 2, 0]
    assert sum(stripped_lens) == 10
