# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""The fp16 unfused optimizer's clip norm has to include the expert gradients.

`step` left the expert gradients out and `step_fused_lamb` used them for the overflow check only, so the
norm the clip coefficient is computed from was built from the shared parameters alone. `FP16_Optimizer`
folds them in through `get_norm_with_moe_layers`.
"""

import pytest
import torch

import deepspeed
from deepspeed import comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.fp16 import unfused_optimizer
from deepspeed.runtime.fp16.unfused_optimizer import FP16_UnfusedOptimizer
from deepspeed.runtime.pipe.topology import PipeDataParallelTopology, PipelineParallelGrid
from deepspeed.utils import groups
from unit.common import DistributedTest
from unit.simple_model import SimpleMoEModel


class LegacyStepOptimizer(torch.optim.SGD):
    """SGD that also accepts the legacy fused step signature used by step_fused_lamb."""

    def step(self, closure=None, grads=None, output_params=None, scale=None, grad_norms=None):
        return super().step(closure)


def _expert_group_name():
    name = "ep_size_1"
    if name not in groups._get_expert_parallel_group_dict():
        groups._create_expert_and_data_parallel(1)
    return name


def _expert(group_name):
    expert = torch.nn.Parameter(torch.zeros(4, dtype=torch.float16))
    expert.allreduce = False  # what is_moe_param reads
    expert.group_name = group_name
    return expert


def _optimizer(named_groups, fused_lamb_legacy, has_expert=True, mpu=None):
    shared = torch.nn.Parameter(torch.zeros(4, dtype=torch.float16))
    group_name = _expert_group_name()  # collective, so also on a rank without an expert
    experts = [_expert(group_name)] if has_expert else []
    if named_groups:
        # What the engine builds for its own optimizer: a split, named expert group.
        param_groups = [{'params': [shared]}] + [{'params': [e], 'moe': True, 'name': e.group_name} for e in experts]
    else:
        # A client optimizer over model.parameters(): one unnamed group mixing both kinds.
        param_groups = [shared] + experts
    optimizer = FP16_UnfusedOptimizer(LegacyStepOptimizer(param_groups, lr=0.0),
                                      static_loss_scale=1.0,
                                      mpu=mpu,
                                      fused_lamb_legacy=fused_lamb_legacy,
                                      verbose=False)
    shared.grad = torch.full_like(shared, 3.0)
    for expert in experts:
        expert.grad = torch.full_like(expert, 4.0)
    return optimizer


class TestUnfusedMoEClipNorm(DistributedTest):
    world_size = 1

    @pytest.mark.parametrize("fused_lamb_legacy", [False, True])
    @pytest.mark.parametrize("named_groups", [False, True])
    def test_expert_gradients_reach_the_clip_norm(self, named_groups, fused_lamb_legacy):
        # Four elements of 3.0 and four of 4.0: 6.0 shared alone, 10.0 with the experts.
        optimizer = _optimizer(named_groups, fused_lamb_legacy=fused_lamb_legacy)
        optimizer.step()
        assert optimizer._global_grad_norm == pytest.approx(10.0, rel=1e-6)

    @pytest.mark.parametrize("fused_lamb_legacy", [False, True])
    def test_a_model_without_experts_is_unchanged(self, fused_lamb_legacy):
        optimizer = _optimizer(named_groups=True, fused_lamb_legacy=fused_lamb_legacy, has_expert=False)
        optimizer.step()
        assert optimizer._global_grad_norm == pytest.approx(6.0, rel=1e-6)

    def test_expert_groups_are_reduced_in_name_order(self, monkeypatch):
        """Each group is one collective, and the ranks can list their expert groups in different orders."""
        reduced = []
        monkeypatch.setattr(unfused_optimizer, "get_norm_with_moe_layers",
                            lambda norm, expert_tensors, **kwargs: reduced.extend(expert_tensors))
        optimizer = _optimizer(named_groups=True, fused_lamb_legacy=False)
        optimizer.fp16_groups.append([_expert("ep_size_0")])
        optimizer._grad_norm()
        assert reduced == ["ep_size_0", "ep_size_1"]

    @pytest.mark.skipif(not get_accelerator().is_fp16_supported(), reason="fp16 is not supported on this accelerator")
    def test_engine_step_with_client_optimizer(self):
        hidden_dim = 16
        model = SimpleMoEModel(hidden_dim, num_experts=1)
        config = {
            "train_micro_batch_size_per_gpu": 8,
            "gradient_clipping": 1.0,
            "fp16": {
                "enabled": True,
                "loss_scale": 1.0
            }
        }
        engine, _, _, _ = deepspeed.initialize(config=config,
                                               model=model,
                                               optimizer=torch.optim.AdamW(model.parameters()),
                                               dist_init_required=False)
        x = torch.randn(8, 4, hidden_dim, dtype=torch.float16, device=engine.device)
        y = torch.randint(hidden_dim, (8, ), device=engine.device)
        engine.backward(engine(x, y))
        expected = torch.stack([p.grad.float().norm() for p in engine.module.parameters()
                                if p.grad is not None]).norm().item()
        engine.step()
        assert engine.get_global_grad_norm() == pytest.approx(expected, rel=1e-3)


class TestUnfusedMoEClipNormPipeline(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize("fused_lamb_legacy", [False, True])
    @pytest.mark.parametrize("named_groups", [False, True])
    @pytest.mark.parametrize("first_stage_has_expert", [False, True])
    def test_every_stage_joins_the_expert_reduction(self, first_stage_has_expert, named_groups, fused_lamb_legacy):
        """The expert norm is reduced over the pipeline, so a stage without experts or without an expert gradient has
        to join: otherwise its next reduction is matched with the expert one of the other stage."""
        grid = PipelineParallelGrid(topology=PipeDataParallelTopology(num_pp=2, num_dp=1))
        last_stage = grid.get_pipe_parallel_rank() == 1
        optimizer = _optimizer(named_groups,
                               fused_lamb_legacy,
                               has_expert=last_stage or first_stage_has_expert,
                               mpu=grid)
        # Each stage has four shared elements of 3.0, and four expert elements of 4.0 when it holds the expert.
        optimizer.step()
        assert optimizer._global_grad_norm == pytest.approx((2 * 36 + (1 + first_stage_has_expert) * 64)**0.5,
                                                            rel=1e-6)

        if last_stage:
            optimizer.fp16_groups[-1][-1].grad = None
        optimizer.step()
        assert optimizer._global_grad_norm == pytest.approx((2 * 36 + first_stage_has_expert * 64)**0.5, rel=1e-6)

        stages = torch.ones(1, device=get_accelerator().current_device_name())
        dist.all_reduce(stages, group=grid.get_pipe_parallel_group())
        assert stages.item() == 2
