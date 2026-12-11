# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import glob
import os
import re

import deepspeed
import deepspeed.comm as dist
from deepspeed.moe.layer import MoE
from deepspeed.moe.utils import split_params_into_different_moe_groups_for_optimizer
from deepspeed.utils.torch import required_torch_version

from unit.common import DistributedTest
from unit.simple_model import *
from deepspeed.accelerator import get_accelerator

from unit.checkpoint.common import checkpoint_correctness_verification

import pytest


@pytest.mark.skipif(not get_accelerator().is_fp16_supported(), reason="fp16 is not supported on this accelerator")
class TestMoECheckpoint(DistributedTest):
    world_size = 4

    @pytest.mark.parametrize("ep_size", [4])
    def test_checkpoint_moe(self, tmpdir, ep_size):
        if not required_torch_version(min_version=1.8):
            pytest.skip("DeepSpeed MoE tests need torch 1.8 or higher to run correctly")

        config_dict = {"train_batch_size": 8, "steps_per_print": 1, "fp16": {"enabled": True}}
        hidden_dim = 16

        models = [SimpleMoEModel(hidden_dim=hidden_dim, num_experts=ep_size, ep_size=ep_size) for _ in range(2)]
        optimizers = [torch.optim.AdamW(params=model.parameters()) for model in models]
        checkpoint_correctness_verification(config_dict,
                                            models=models,
                                            hidden_dim=hidden_dim,
                                            tmpdir=tmpdir,
                                            load_optimizer_states=True,
                                            load_lr_scheduler_states=False,
                                            empty_tag=True,
                                            base_optimizers=optimizers,
                                            seq_dataloader=True,
                                            dtype=torch.float16)

    @pytest.mark.parametrize("ep_size, load_optim_states", [(4, True), (4, False), (2, True), (2, False)])
    def test_checkpoint_moe_and_zero(self, tmpdir, ep_size, load_optim_states):
        if not required_torch_version(min_version=1.8):
            pytest.skip("DeepSpeed MoE tests need torch 1.8 or higher to run correctly")

        config_dict = {
            "train_batch_size": 8,
            "steps_per_print": 1,
            "optimizer": {
                "type": 'Adam',
                "params": {
                    "lr": 0.00015,
                    "betas": [0.8, 0.999],
                    "eps": 1e-8,
                    "weight_decay": 3e-7
                }
            },
            "fp16": {
                "enabled": True,
                "initial_scale_power": 8
            },
            "zero_optimization": {
                "stage": 2,
            }
        }
        hidden_dim = 16

        models = [SimpleMoEModel(hidden_dim=hidden_dim, num_experts=ep_size, ep_size=ep_size) for _ in range(2)]
        # param group must have a random unique name (for now)
        # TODO: clean-up this requirement, the unique name should not be required here
        param_groups = [{'params': [p for p in model.parameters()], 'name': 'random-unique-name'} for model in models]
        params = [split_params_into_different_moe_groups_for_optimizer(group) for group in param_groups]
        optimizers = [torch.optim.AdamW(params=param) for param in params]
        checkpoint_correctness_verification(config_dict,
                                            models=models,
                                            hidden_dim=hidden_dim,
                                            tmpdir=tmpdir,
                                            load_optimizer_states=load_optim_states,
                                            load_lr_scheduler_states=False,
                                            empty_tag=True,
                                            base_optimizers=optimizers,
                                            seq_dataloader=True,
                                            dtype=torch.float16)


class _TiedExpert(torch.nn.Module):

    def __init__(self, hidden_dim):
        super().__init__()
        self.left = torch.nn.Linear(hidden_dim, hidden_dim)
        self.right = torch.nn.Linear(hidden_dim, hidden_dim)
        self.right.weight = self.left.weight

    def forward(self, x):
        return self.right(self.left(x))


class _BufferedExpert(torch.nn.Linear):

    def __init__(self, hidden_dim):
        super().__init__(hidden_dim, hidden_dim)
        self.register_buffer("scale", torch.ones(hidden_dim))
        self.register_buffer("calls", torch.zeros(1, dtype=torch.long))


class _MoEModel(torch.nn.Module):

    def __init__(self, hidden_dim, num_experts, ep_size, expert):
        super().__init__()
        self.linear = torch.nn.Linear(hidden_dim, hidden_dim)
        self.moe = MoE(hidden_size=hidden_dim, expert=expert, num_experts=num_experts, ep_size=ep_size, k=1)

    def forward(self, x, y):
        output, _, _ = self.moe(self.linear(x))
        return output.float().pow(2).mean()


def _local_expert_id(name):
    m = re.search(r"deepspeed_experts\.(\d+)\.", name)
    return None if m is None else int(m.group(1))


def _train_moe(config_dict, model, hidden_dim):
    param_group = {'params': [p for p in model.parameters() if p.requires_grad], 'name': 'random-unique-name'}
    params = split_params_into_different_moe_groups_for_optimizer(param_group)
    optimizer = torch.optim.AdamW(params=params)
    model, _, _, _ = deepspeed.initialize(config=config_dict, model=model, optimizer=optimizer)
    data_loader = sequence_dataloader(model=model,
                                      total_samples=8,
                                      hidden_dim=hidden_dim,
                                      device=model.device,
                                      dtype=torch.float32)
    for batch in data_loader:
        if isinstance(model.module, MoE):
            output, _, _ = model(batch[0])
            loss = output.float().pow(2).mean()
        else:
            loss = model(batch[0], batch[1])
        model.backward(loss)
        model.step()
    return model


def _moe_config(zero_stage, data_before_expert_parallel=False):
    return {
        "train_batch_size": 8,
        "optimizer": {
            "type": 'Adam',
            "params": {
                "lr": 0.01,
                "torch_adam": True
            }
        },
        "zero_optimization": {
            "stage": zero_stage,
        },
        "use_data_before_expert_parallelism": data_before_expert_parallel,
    }


class TestMoEZeroToFP32(DistributedTest):
    world_size = 4

    # ZeRO-1 checkpoints don't store frozen params at all, so the frozen cases only run with ZeRO-2.
    @pytest.mark.parametrize("zero_stage, variant", [(1, "plain"), (2, "plain"), (2, "frozen_bias"),
                                                     (2, "frozen_experts_excluded"), (2, "tied"), (2, "buffers"),
                                                     (2, "experts_only"), (2, "top_level"), (1, "data_before_expert"),
                                                     (2, "data_before_expert")])
    @pytest.mark.parametrize("ep_size", [2, 4])
    def test_zero_to_fp32_moe(self, tmpdir, zero_stage, variant, ep_size):
        from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

        config_dict = _moe_config(zero_stage, data_before_expert_parallel=variant == "data_before_expert")
        hidden_dim = 16
        num_experts = 8
        if variant == "tied":
            expert = _TiedExpert(hidden_dim)
        elif variant == "buffers":
            expert = _BufferedExpert(hidden_dim)
        else:
            expert = torch.nn.Linear(hidden_dim, hidden_dim)
        if variant == "top_level":
            model = MoE(hidden_size=hidden_dim, expert=expert, num_experts=num_experts, ep_size=ep_size, k=1)
        else:
            model = _MoEModel(hidden_dim, num_experts, ep_size, expert)
        with torch.no_grad():
            for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
                local_id = _local_expert_id(name)
                if local_id is None:
                    continue
                # Make every expert different, so a wrong expert or rank order shows up in the values.
                # The engine broadcasts expert params over their expert data parallel group.
                tensor.add_(dist.get_rank() * 10 + local_id)
        for name, param in model.named_parameters():
            if variant == "frozen_bias" and "deepspeed_experts" in name and name.endswith("bias"):
                param.requires_grad_(False)
            # Only local expert 0 trains on each expert parallel rank, so the others leave no trace in
            # the optimizer state or, with exclude_frozen_parameters, in the model states.
            if variant == "frozen_experts_excluded" and "deepspeed_experts" in name and ".deepspeed_experts.0." not in name:
                param.requires_grad_(False)
            if variant == "experts_only" and "deepspeed_experts" not in name:
                param.requires_grad_(False)
        model = _train_moe(config_dict, model, hidden_dim)

        save_dir = str(tmpdir)
        exclude_frozen = variant == "frozen_experts_excluded"
        model.save_checkpoint(save_dir, tag="step", exclude_frozen_parameters=exclude_frozen)
        dist.barrier()

        # Training is in fp32, so the fp32 master weights match the module weights. The engine saves
        # every expert, under its global index, in its own file; the rest is the same on every rank.
        expected = {name: p for name, p in model.module.state_dict().items() if "deepspeed_experts" not in name}
        for file in glob.glob(os.path.join(save_dir, "step", "layer_*_expert_*_model_states.pt")):
            for name, tensor in torch.load(file, weights_only=False).items():
                expected[name.lstrip(".")] = tensor
        if exclude_frozen:
            # The frozen experts are the ones that aren't local expert 0 on their expert parallel rank.
            num_local_experts = num_experts // ep_size
            for name in list(expected):
                m = re.search(r"\.deepspeed_experts\.(\d+)\.", name)
                if m is not None and int(m.group(1)) % num_local_experts != 0:
                    del expected[name]

        state_dict = get_fp32_state_dict_from_zero_checkpoint(save_dir, tag="step")
        assert sorted(state_dict.keys()) == sorted(expected.keys())
        for name, tensor in expected.items():
            assert torch.equal(state_dict[name], tensor.cpu()), name

    @pytest.mark.parametrize("problem", ["missing_expert_file", "mismatched_experts"])
    def test_zero_to_fp32_moe_rejects(self, tmpdir, problem):
        from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

        hidden_dim = 16
        ep_size = 2
        model = _MoEModel(hidden_dim, 8, ep_size, torch.nn.Linear(hidden_dim, hidden_dim))
        if problem == "mismatched_experts":
            # Each expert parallel rank trains a different local expert, with the same group sizes.
            ep_rank = dist.get_rank() % ep_size
            for name, param in model.named_parameters():
                if "deepspeed_experts" in name and f".deepspeed_experts.{ep_rank}." not in name:
                    param.requires_grad_(False)
        model = _train_moe(_moe_config(2), model, hidden_dim)

        save_dir = str(tmpdir)
        model.save_checkpoint(save_dir, tag="step")
        dist.barrier()
        if problem == "missing_expert_file":
            expected_error = ValueError
            if dist.get_rank() == 0:
                os.remove(os.path.join(save_dir, "step", "layer_0_expert_7_mp_rank_00_model_states.pt"))
            dist.barrier()
        else:
            expected_error = NotImplementedError

        with pytest.raises(expected_error):
            get_fp32_state_dict_from_zero_checkpoint(save_dir, tag="step")
