# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""The fp16 unfused optimizer's clip norm has to include the expert gradients.

`step` left the expert gradients out and `step_fused_lamb` used them for the overflow check only, so the
norm the clip coefficient is computed from was built from the shared parameters alone.
"""

import itertools

import pytest
import torch

import deepspeed
from deepspeed import comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.fp16.unfused_optimizer import FP16_UnfusedOptimizer
from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology, PipelineParallelGrid
from deepspeed.utils import groups
from unit.common import DistributedTest
from unit.simple_model import SimpleMoEModel


class LegacyStepOptimizer(torch.optim.SGD):
    """SGD that also accepts the legacy fused step signature used by step_fused_lamb."""

    def step(self, closure=None, grads=None, output_params=None, scale=None, grad_norms=None):
        return super().step(closure)


def _check_norm(expected, experts=(), mpu=None):
    """Four shared gradients of 3.0 plus ``experts``, (ep_size, gradient) pairs of four elements, give ``expected``."""
    grads = [3.0] + [grad for _, grad in experts]
    for fused_lamb_legacy, split_groups in itertools.product([False, True], repeat=2):
        params = [torch.nn.Parameter(torch.zeros(4, dtype=torch.float16)) for _ in grads]
        for param, (ep_size, _) in zip(params[1:], experts):
            param.allreduce = False  # what is_moe_param reads
            param.group_name = f"ep_size_{ep_size}"
        # The engine gives each expert group its own param group, a client's model.parameters() is a single one.
        param_groups = [{'params': [param]} for param in params] if split_groups else params
        optimizer = FP16_UnfusedOptimizer(LegacyStepOptimizer(param_groups, lr=0.0),
                                          static_loss_scale=1.0,
                                          mpu=mpu,
                                          fused_lamb_legacy=fused_lamb_legacy,
                                          verbose=False)
        for param, grad in zip(params, grads):
            param.grad = None if grad is None else torch.full_like(param, grad)
        optimizer.step()
        norm = optimizer._global_grad_norm
        assert norm == pytest.approx(expected, rel=1e-6), f"{fused_lamb_legacy=} {split_groups=}"


class TestUnfusedMoEClipNorm(DistributedTest):
    world_size = 1

    def test_expert_gradients_reach_the_clip_norm(self):
        groups._create_expert_and_data_parallel(1)
        _check_norm(10.0, experts=[(1, 4.0)])
        _check_norm(6.0)

    def test_expert_overflow_skips_the_step(self):
        """An infinite expert norm comes back as -1, which must not enter the sum as 1."""
        groups._create_expert_and_data_parallel(1)
        _check_norm(float("inf"), experts=[(1, float("inf"))])

    @pytest.mark.skipif(not get_accelerator().is_bf16_supported(), reason="bf16 is not supported on this accelerator")
    def test_engine_step_with_client_optimizer(self):
        hidden_dim = 16
        model = SimpleMoEModel(hidden_dim, num_experts=1)
        config = {"train_micro_batch_size_per_gpu": 8, "gradient_clipping": 1.0, "bf16": {"enabled": True}}
        engine, _, _, _ = deepspeed.initialize(config=config,
                                               model=model,
                                               optimizer=torch.optim.AdamW(model.parameters()),
                                               dist_init_required=False)
        x = torch.randn(8, 4, hidden_dim, dtype=torch.bfloat16, device=engine.device)
        y = torch.randint(hidden_dim, (8, ), device=engine.device)
        engine.backward(engine(x, y))
        expected = torch.stack([p.grad.float().norm() for p in engine.module.parameters()
                                if p.grad is not None]).norm().item()
        engine.step()
        assert engine.get_global_grad_norm() == pytest.approx(expected, rel=1e-3)


class TestUnfusedMoEClipNormTensorParallel(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize("expert_tensor_parallel", [False, True])
    def test_each_expert_counts_once(self, expert_tensor_parallel):
        grid = PipelineParallelGrid(topology=PipeModelDataParallelTopology(num_pp=1, num_mp=2, num_dp=1))
        if expert_tensor_parallel:
            groups._create_expert_data_and_model_parallel(1, mpu=grid)
            _check_norm((36 + 2 * 64)**0.5, experts=[(1, 4.0)], mpu=grid)  # each rank holds its own shard
        else:
            groups._create_expert_and_data_parallel(1)
            _check_norm(10.0, experts=[(1, 4.0)], mpu=grid)  # both ranks hold the same expert


class TestUnfusedMoEClipNormPipeline(DistributedTest):
    world_size = [2, 4]

    @pytest.mark.parametrize("first_stage_has_expert", [False, True])
    def test_stages_with_different_experts(self, first_stage_has_expert):
        """A stage knows only the expert groups of its own MoE layers, and may have no such layer."""
        num_dp = dist.get_world_size() // 2
        grid = PipelineParallelGrid(topology=PipeModelDataParallelTopology(num_pp=2, num_mp=1, num_dp=num_dp))
        last_stage = grid.get_pipe_parallel_rank() == 1
        for size in sorted({1, num_dp}):  # collective, so on every rank
            groups._create_expert_and_data_parallel(size, pp_size=2)
        ep_size = num_dp if last_stage else 1
        has_expert = last_stage or first_stage_has_expert
        for name in list(groups._EXPERT_PARALLEL_GROUP):
            if not has_expert or name != f"ep_size_{ep_size}":
                del groups._EXPERT_PARALLEL_GROUP[name]

        others = 2 * 36 + first_stage_has_expert * 64
        _check_norm((others + num_dp * 64)**0.5, experts=[(ep_size, 4.0)] * has_expert, mpu=grid)
        # The last rank's expert gets no gradient.
        grad = None if dist.get_rank() == dist.get_world_size() - 1 else 4.0
        _check_norm((others + (num_dp - 1) * 64)**0.5, experts=[(ep_size, grad)] * has_expert, mpu=grid)


class TestUnfusedMoEClipNormExpertGroups(DistributedTest):
    world_size = 4

    @pytest.mark.parametrize("rank_0_ep_sizes", [[4, 2], [2]], ids=["other_order", "one_expert_frozen"])
    def test_ranks_with_different_experts(self, rank_0_ep_sizes):
        for ep_size in (2, 4):
            groups._create_expert_and_data_parallel(ep_size)
        ep_sizes = rank_0_ep_sizes if dist.get_rank() == 0 else [2, 4]
        others = 36 + 2 * 64 + 3 * 64
        _check_norm((others + (4 in rank_0_ep_sizes) * 64)**0.5, experts=[(ep_size, 4.0) for ep_size in ep_sizes])
