# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import copy

import pytest
import torch
from torch.utils.checkpoint import checkpoint
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.zenflow.zenflow_stage_1_and_2 import _num_selected_columns
from deepspeed.ops.adam.zenflow_torch_adam import ZenFlowSelectiveAdamW, ZenFlowSelectiveAdamW_stage3

from unit.common import DistributedTest
from unit.simple_model import SimpleFrozenModel, SimpleModel, random_dataloader
import deepspeed


@pytest.mark.parametrize("num_columns,topk_ratio,expected", [
    (0, 0.01, 0),
    (50, 0.01, 1),
    (200, 0.01, 2),
])
def test_num_selected_columns_has_nonzero_floor(num_columns, topk_ratio, expected):
    assert _num_selected_columns(num_columns, topk_ratio) == expected


@pytest.mark.parametrize("dtype,steps", [(torch.bfloat16, 300), (torch.float16, 2100), (torch.float32, 300)])
def test_selective_adamw_step_counter_keeps_advancing(dtype, steps):
    model = torch.nn.Linear(2, 1, bias=False, dtype=dtype)
    optimizer = ZenFlowSelectiveAdamW(model.parameters(), lr=0.01)
    inputs = torch.ones(1, 2, dtype=dtype)
    for _ in range(steps):
        optimizer.zero_grad()
        model(inputs).float().square().sum().backward()
        model.weight.selected_indices = torch.arange(2)
        model.weight.selected_grad = model.weight.grad
        optimizer.step()

    # BF16 cannot represent 257 and FP16 cannot represent 2049. The bias-correction
    # clock must keep advancing even when the model uses either of those dtypes.
    assert optimizer.state_dict()["state"][0]["step"].item() == steps


@pytest.mark.parametrize("optimizer_cls", [ZenFlowSelectiveAdamW, ZenFlowSelectiveAdamW_stage3])
@pytest.mark.parametrize("counter_dtype", [torch.bfloat16, torch.float16, torch.float32, torch.float64])
def test_selective_adamw_loads_counter_without_losing_precision(optimizer_cls, counter_dtype):
    param = torch.nn.Parameter(torch.ones(2))
    original = torch.optim.AdamW([param])
    param.grad = torch.ones_like(param)
    original.step()
    checkpoint = original.state_dict()
    checkpoint["state"][0]["step"] = torch.tensor(256, dtype=counter_dtype)

    optimizer = optimizer_cls([param])
    optimizer.load_state_dict(checkpoint)
    restored_step = optimizer.state_dict()["state"][0]["step"]
    assert restored_step.item() == 256
    expected_dtype = torch.float64 if counter_dtype == torch.float64 else torch.float32
    assert restored_step.dtype == expected_dtype
    assert checkpoint["state"][0]["step"].dtype == counter_dtype


@pytest.mark.parametrize("dtype,boundary", [(torch.bfloat16, 256), (torch.float16, 2048)])
def test_selective_adamw_resumed_counter_advances_past_old_limit(dtype, boundary):
    param = torch.nn.Parameter(torch.ones(2, dtype=dtype))
    optimizer = ZenFlowSelectiveAdamW([param])
    param.selected_grad = torch.ones_like(param)
    optimizer.step()
    checkpoint = optimizer.state_dict()
    checkpoint["state"][0]["step"] = torch.tensor(boundary, dtype=dtype)

    optimizer.load_state_dict(checkpoint)
    param.selected_grad = torch.ones_like(param)
    optimizer.step()
    assert optimizer.state_dict()["state"][0]["step"].item() == boundary + 1


class BaseZenFlowTest:
    hidden_dim = 10
    batch_size = 4
    grad_acc_steps = 1

    def get_config_dict(self,
                        stage,
                        offload_selective_optimizer,
                        select_strategy,
                        select_interval,
                        update_interval,
                        full_warm_up_rounds,
                        topk_ratio=0.2):
        config = {
            "train_batch_size": self.batch_size,
            "gradient_accumulation_steps": self.grad_acc_steps,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-4
                }
            },
            "zero_optimization": {
                "stage": stage,
                "offload_optimizer": {
                    "device": "cpu"
                },
                "overlap_comm": True,
                "zenflow": {
                    "topk_ratio": topk_ratio,
                    "select_strategy": select_strategy,
                    "select_interval": select_interval,
                    "update_interval": update_interval,
                    "overlap_step": False,
                    "offload": offload_selective_optimizer,
                    "auto_ratio": 0.99,
                    "full_warm_up_rounds": full_warm_up_rounds,
                }
            },
            "zero_allow_untested_optimizer": True,
        }

        if get_accelerator().is_bf16_supported():
            config["bf16"] = {"enabled": True}
        return config

    def run_training_distributed(self, config_dict):

        if get_accelerator().device_name() == "cpu":
            return

        model = SimpleModel(self.hidden_dim)
        model, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)
        train_dataloader = random_dataloader(model=model,
                                             total_samples=20,
                                             hidden_dim=self.hidden_dim,
                                             device=model.device)

        dist.barrier()

        for step, batch in enumerate(train_dataloader):
            loss = model(batch[0], batch[1])
            model.backward(loss)
            model.step()
        model.destroy()


@pytest.mark.parametrize("stage", [1, 2, 3])
@pytest.mark.parametrize("full_warm_up_rounds", [0, 3])
@pytest.mark.parametrize("offload_selective_optimizer", [True, False])
@pytest.mark.parametrize("select_strategy,select_interval,update_interval", [
    ("auto", "auto", "auto"),
    ("step", 10, 3),
    ("epoch", 1, 4),
])
class TestZenFlowSingleGPU(DistributedTest, BaseZenFlowTest):
    world_size = 1

    def test_zenflow_single_gpu(self, stage, offload_selective_optimizer, select_strategy, select_interval,
                                update_interval, full_warm_up_rounds):
        tester = BaseZenFlowTest()
        config_dict = tester.get_config_dict(stage, offload_selective_optimizer, select_strategy, select_interval,
                                             update_interval, full_warm_up_rounds)
        tester.run_training_distributed(config_dict)


@pytest.mark.parametrize("stage", [1, 2, 3])
@pytest.mark.parametrize("full_warm_up_rounds", [0, 3])
@pytest.mark.parametrize("offload_selective_optimizer", [True, False])
@pytest.mark.parametrize("select_strategy,select_interval,update_interval", [
    ("auto", "auto", "auto"),
    ("step", 10, 3),
    ("epoch", 1, 4),
])
class TestZenFlowDistributed(DistributedTest, BaseZenFlowTest):
    world_size = 2

    def test_zenflow_distributed(self, stage, offload_selective_optimizer, select_strategy, select_interval,
                                 update_interval, full_warm_up_rounds):
        config_dict = self.get_config_dict(stage, offload_selective_optimizer, select_strategy, select_interval,
                                           update_interval, full_warm_up_rounds)
        self.run_training_distributed(config_dict)


class _ExternalWeightModel(torch.nn.Module):

    def __init__(self, access_mode):
        super().__init__()
        self.projection = torch.nn.Linear(8, 4, bias=False)
        self.metadata = torch.nn.Linear(8, 4, bias=False)
        self.metadata.weight.requires_grad_(False)
        self.access_mode = access_mode

    def forward(self, value):
        if self.access_mode == "dtype_only":
            value = value.to(self.metadata.weight.dtype)
        elif self.access_mode == "nested_owner":
            value = value.to(self.projection.weight.dtype)
        return self.projection(value).square().mean()


class _CheckpointedFrozenWeightModel(torch.nn.Module):

    def __init__(self, use_reentrant, trailing_op):
        super().__init__()
        self.frozen = torch.nn.Linear(8, 4, bias=False)
        self.frozen.requires_grad_(False)
        self.projection = torch.nn.Linear(4, 2, bias=False)
        self.use_reentrant = use_reentrant
        self.trailing_op = trailing_op

    def forward(self, value):
        function = (lambda v: self.frozen(v).tanh()) if self.trailing_op else self.frozen
        value = checkpoint(function, value, use_reentrant=self.use_reentrant)
        return self.projection(value).square().mean()


class TestZenFlowExternalParameter(DistributedTest, BaseZenFlowTest):
    world_size = 1

    @pytest.mark.parametrize("param_persistence_threshold", [0, 32])
    @pytest.mark.parametrize("access_mode", ["none", "dtype_only", "nested_owner"])
    def test_external_weight_preserves_storage_layout(self, param_persistence_threshold, access_mode):
        """External discovery must not unbalance ZenFlow's compute/storage transposes."""
        if get_accelerator().device_name() == "cpu":
            pytest.skip("ZenFlow integration requires an accelerator")

        torch.manual_seed(42)
        reference = _ExternalWeightModel(access_mode).to(get_accelerator().current_device_name())
        model = copy.deepcopy(reference)
        reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-4, weight_decay=0)
        config = self.get_config_dict(3, False, "step", 10, 1, 10)
        config.pop("bf16", None)
        config["zero_optimization"]["stage3_param_persistence_threshold"] = param_persistence_threshold
        config["zero_optimization"]["stage3_prefetch_bucket_size"] = 0
        config["zero_optimization"]["stage3_max_reuse_distance"] = 0
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)

        # Checkpoint restore can leave persistent weights resident before their first external access.
        for parameter in engine.module.parameters():
            if parameter.ds_persist:
                parameter.all_gather()

        for microstep in range(3):
            value = torch.arange(32, device=engine.device, dtype=torch.float32).reshape(4, 8) / 32
            value = value + microstep / 100
            expected_loss = reference(value)
            loss = engine(value)
            torch.testing.assert_close(loss, expected_loss)

            # ZenFlow stores each matrix transposed outside its active compute consumers.
            with deepspeed.zero.GatheredParameters(list(engine.module.parameters())):
                for parameter, expected in zip(engine.module.parameters(), reference.parameters()):
                    torch.testing.assert_close(parameter, expected.t())

            expected_loss.backward()
            engine.backward(loss)
            engine.step()
            reference_optimizer.step()
            reference_optimizer.zero_grad()
            with deepspeed.zero.GatheredParameters(list(engine.module.parameters())):
                for parameter, expected in zip(engine.module.parameters(), reference.parameters()):
                    torch.testing.assert_close(parameter, expected.t())

        assert engine.global_steps == 3
        engine.destroy()

    @pytest.mark.parametrize("param_persistence_threshold", [0, 32])
    @pytest.mark.parametrize("use_reentrant", [False, True])
    @pytest.mark.parametrize("requires_grad_input", [False, True])
    @pytest.mark.parametrize("trailing_op", [True, False])
    def test_checkpointed_frozen_weight_preserves_layout(self, param_persistence_threshold, use_reentrant,
                                                         requires_grad_input, trailing_op):
        """Frozen checkpoint retention must not suppress compute layout or leak it past backward cleanup."""
        if get_accelerator().device_name() == "cpu":
            pytest.skip("ZenFlow integration requires an accelerator")

        torch.manual_seed(42)
        reference = _CheckpointedFrozenWeightModel(use_reentrant,
                                                   trailing_op).to(get_accelerator().current_device_name())
        model = copy.deepcopy(reference)
        reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-4, weight_decay=0)
        config = self.get_config_dict(3, False, "step", 10, 1, 10)
        config.pop("bf16", None)
        config["zero_optimization"]["stage3_param_persistence_threshold"] = param_persistence_threshold
        config["zero_optimization"]["stage3_prefetch_bucket_size"] = 0
        config["zero_optimization"]["stage3_max_reuse_distance"] = 0
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)

        for parameter in engine.module.parameters():
            if parameter.ds_persist:
                parameter.all_gather()

        for microstep in range(3):
            value = torch.arange(32, device=engine.device, dtype=torch.float32).reshape(4, 8) / 32
            value = (value + microstep / 100).requires_grad_(requires_grad_input)
            reference_value = value.detach().clone().requires_grad_(requires_grad_input)
            # The reference uses ordinary PyTorch layers, without checkpointing or ZeRO hooks.
            hidden = reference.frozen(reference_value)
            expected_loss = reference.projection(hidden.tanh() if trailing_op else hidden).square().mean()
            loss = engine(value)
            torch.testing.assert_close(loss, expected_loss)

            expected_loss.backward()
            engine.backward(loss)
            if requires_grad_input:
                torch.testing.assert_close(value.grad, reference_value.grad)
            engine.step()
            reference_optimizer.step()
            reference_optimizer.zero_grad()
            with deepspeed.zero.GatheredParameters(list(engine.module.parameters())):
                for parameter, expected in zip(engine.module.parameters(), reference.parameters()):
                    torch.testing.assert_close(parameter, expected.t())

        assert engine.global_steps == 3
        engine.destroy()


class _OwnRankOnly:
    """An mpu that makes each rank its own data-parallel group."""

    def __init__(self):
        # new_group is collective, so every rank creates every single-rank group.
        groups = [dist.new_group(ranks=[rank]) for rank in range(dist.get_world_size())]
        self.group = groups[dist.get_rank()]

    def get_model_parallel_rank(self):
        return 0

    def get_model_parallel_world_size(self):
        return 1

    def get_model_parallel_group(self):
        return self.group

    def get_data_parallel_rank(self):
        return 0

    def get_data_parallel_world_size(self):
        return 1

    def get_data_parallel_group(self):
        return self.group


@pytest.mark.parametrize("offload", [False, True])
class TestZenFlowStage3Reselection(DistributedTest, BaseZenFlowTest):
    world_size = 2

    def _train(self, offload, mpu=None):
        torch.manual_seed(0)
        model = torch.nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        config = self.get_config_dict(3, offload, "step", 2, 2, 0)
        config["train_batch_size"] = 1 if mpu else dist.get_world_size()
        config["optimizer"]["params"]["lr"] = 1e-2
        engine, _, _, _ = deepspeed.initialize(model=model,
                                               model_parameters=model.parameters(),
                                               config=config,
                                               mpu=mpu)
        assert engine.dp_world_size == config["train_batch_size"]
        half = self.hidden_dim // 2
        for step in range(6):
            # The inputs with the largest values get the largest gradients. They are the first half for two steps,
            # then the second half: rank 0 holds every selected row, then none, then every one again.
            x = torch.full((1, self.hidden_dim), 0.1)
            x[0, :half] += torch.arange(1, half + 1) * (1 - step // 2 % 2)
            x[0, half:] += torch.arange(1, half + 1) * (step // 2 % 2)
            x = x.to(device=engine.device, dtype=next(engine.module.parameters()).dtype)
            engine.backward(engine(x).float().pow(2).mean())
            engine.step()
        with deepspeed.zero.GatheredParameters(list(engine.module.parameters())):
            weight = engine.module.weight.detach().cpu().clone()
        engine.destroy()
        return weight

    def test_two_ranks_train_like_one(self, offload):
        # Both ranks see the same data, so sharing the parameter must not change what it learns. The shared engine
        # goes first: the data-parallel groups are process-wide, and one that has an mpu replaces them.
        trained = self._train(offload)
        torch.testing.assert_close(trained, self._train(offload, mpu=_OwnRankOnly()))


@pytest.mark.parametrize("stage", [1, 2])
class TestZenFlowSmallTopKRatio(DistributedTest, BaseZenFlowTest):
    world_size = 2
    hidden_dim = 50

    def test_small_positive_topk_ratio(self, stage):
        config_dict = self.get_config_dict(stage, False, "step", 1, 1, 0, topk_ratio=0.01)
        self.run_training_distributed(config_dict)


class TestZenFlowFrozenParams(DistributedTest, BaseZenFlowTest):
    world_size = [1, 2]

    def _train(self, trainable_only):
        torch.manual_seed(0)
        model = SimpleFrozenModel(self.hidden_dim)
        params = [param for param in model.parameters() if param.requires_grad or not trainable_only]
        # The update every 2 steps goes over the whole parameter group; the steps between don't.
        config = self.get_config_dict(3, False, "step", 100, 2, 0)
        config["optimizer"]["params"]["lr"] = 1e-2
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=params, config=config)
        for x, y in random_dataloader(model=engine, total_samples=20, hidden_dim=self.hidden_dim,
                                      device=engine.device):
            engine.backward(engine(x, y))
            engine.step()
        with deepspeed.zero.GatheredParameters(list(engine.module.parameters())):
            trained = {name: param.detach().cpu().clone() for name, param in engine.module.named_parameters()}
        engine.destroy()
        return trained

    def test_frozen_params_do_not_change_training(self):
        # model.parameters() hands the frozen parameters over too, which must train the same weights.
        expected = self._train(trainable_only=True)
        trained = self._train(trainable_only=False)
        for name, want in expected.items():
            torch.testing.assert_close(trained[name], want, msg=lambda text: f"{name}: {text}")


@pytest.mark.parametrize(
    "cores,perc,expected_zf,expected_pt",
    [
        # Normal split: ceil(0.25 * 8) = 2 cores reserved for training.
        ([0, 1, 2, 3, 4, 5, 6, 7], 0.25, [2, 3, 4, 5, 6, 7], [0, 1]),
        # Rounds up: ceil(0.1 * 8) = 1.
        ([0, 1, 2, 3, 4, 5, 6, 7], 0.1, [1, 2, 3, 4, 5, 6, 7], [0]),
        # Two cores, half each.
        ([10, 11], 0.5, [11], [10]),
        # Reserve rounds to 0 -> both sides share the full set.
        ([0, 1, 2, 3], 0.0, [0, 1, 2, 3], [0, 1, 2, 3]),
        # Reserve rounds to every core -> both sides share the full set.
        ([0, 1, 2, 3], 1.0, [0, 1, 2, 3], [0, 1, 2, 3]),
    ])
def test_split_affinity(cores, perc, expected_zf, expected_pt):
    from deepspeed.runtime.zenflow.zenflow_utils import _split_affinity
    zf, pt = _split_affinity(cores, perc)
    assert zf == expected_zf
    assert pt == expected_pt
    # When the sides are actually isolated they must partition the cores exactly.
    if zf != pt:
        assert sorted(zf + pt) == sorted(cores)
        assert not (set(zf) & set(pt))


@pytest.mark.parametrize("filter_empty", [False, True, "empty_first", "empty_last", "frozen_first", "dense_only"])
@pytest.mark.parametrize("use_zero_init", [False, True])
class TestZenFlowStage3EmptyParameter(DistributedTest):
    world_size = 1

    def test_selective_update_with_empty_parameter(self, filter_empty, use_zero_init):
        if get_accelerator().device_name() != "cuda":
            pytest.skip("ZenFlow stage 3 requires CUDA")

        class Model(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.dense = torch.nn.Linear(4 if use_zero_init else 8, 4, bias=False)
                self.empty = torch.nn.Linear(4, 0, bias=False)
                if filter_empty == "frozen_first":
                    self.frozen = torch.nn.Parameter(torch.ones(4), requires_grad=False)

            def forward(self, x):
                hidden = self.dense(x)
                return hidden.square().sum() + self.empty(hidden).sum()

        config = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_allow_untested_optimizer": True,
            "zero_optimization": {
                "stage": 3,
                "reduce_bucket_size": 256,
                "stage3_prefetch_bucket_size": 256,
                "overlap_comm": isinstance(filter_empty, str),
                "zenflow": {
                    "offload": isinstance(filter_empty, str),
                    "select_strategy": "step",
                    "select_interval": 1,
                    "update_interval": 1,
                    "full_warm_up_rounds": 0,
                    "topk_ratio": 0.5,
                },
            },
        }
        if use_zero_init:
            with deepspeed.zero.Init(config_dict_or_path=config):
                model = Model()
            with deepspeed.zero.GatheredParameters(model.dense.weight, modifier_rank=0):
                # A square symmetric matrix also works with pre-partitioned initialization.
                model.dense.weight.data.copy_(torch.eye(4, device=model.dense.weight.device))
                initial_weight = model.dense.weight.detach().cpu().clone()
        else:
            model = Model()
            initial_weight = model.dense.weight.detach().clone()
        if isinstance(filter_empty, str):
            dense_group = {"params": [model.dense.weight], "lr": 0.0}
            empty_group = {"params": [model.empty.weight], "lr": 0.0}
            if filter_empty == "empty_first":
                params = [empty_group, dense_group]
            elif filter_empty == "empty_last":
                params = [dense_group, empty_group]
            elif filter_empty == "frozen_first":
                params = [{"params": [model.frozen], "lr": 0.0}, dense_group, empty_group]
            else:
                params = [dense_group]
        elif filter_empty:
            params = [p for p in model.parameters() if getattr(p, "ds_numel", p.numel()) > 0]
        else:
            params = model.parameters()
        optimizer = torch.optim.Adam(params, lr=1e-3)
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config)
        try:
            assert model.empty.weight.shape == (0, 4)
            assert not hasattr(model.empty.weight, "ds_id")
            assert engine.optimizer.num_total_param == 1
            assert [p for group in engine.optimizer.selective_optimizer.param_groups
                    for p in group["params"]] == [model.dense.weight]
            x = torch.ones(1, initial_weight.shape[1], device=engine.device, dtype=model.empty.weight.dtype)
            first_loss = engine(x)
            torch.testing.assert_close(first_loss.detach().cpu(), initial_weight.sum(dim=1).square().sum())
            engine.backward(first_loss)
            assert model.empty.weight.shape == (0, 4)
            assert model.dense.weight.ds_shape == initial_weight.t().shape
            assert model.dense.weight.selected_grad.numel() > 0
            before = model.dense.weight.ds_tensor.detach().clone()
            # Exercise the actual selective update independently of the CPUAdam native extension.
            if isinstance(filter_empty, str):
                dense_group_id = 1 if filter_empty in ("empty_first", "frozen_first") else 0
                engine.optimizer.optimizer.param_groups[dense_group_id]["lr"] = 0.125
                engine.optimizer._sync_selective_optimizer_lr()
            engine.optimizer.selective_optimizer_step()
            assert not torch.equal(model.dense.weight.ds_tensor, before)
            if isinstance(filter_empty, str):
                torch.testing.assert_close((model.dense.weight.ds_tensor - before).abs().max(),
                                           before.new_tensor(0.125))
            assert model.empty.weight not in engine.optimizer.selective_optimizer.state
        finally:
            engine.destroy()
