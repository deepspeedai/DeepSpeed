# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from types import SimpleNamespace

import torch
import pytest
import deepspeed
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.zero.partition_parameters import (MultipleAllGatherHandles, ZeroParamStatus,
                                                         partitioned_param_data_shape)

from unit.common import DistributedTest, preferred_dtype, reduce_boolean_flags
from unit.simple_model import SimpleModel
from utils import setup_serial_env


# Test that no sub-class or super-class is missed
class ConvX(torch.nn.Conv1d):

    def __init__(self, *args):
        super().__init__(*args)
        # This would not be partitioned before bugfix 5ca8167
        self.param_in = torch.nn.Parameter(torch.FloatTensor(5).uniform_())

    def forward(self, x):
        return x


class ConvNet(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.conv1 = ConvX(1, 3, 4)
        self.param = torch.nn.Parameter(torch.FloatTensor(5).uniform_())

    def forward(self, x):
        return x


config = {
    "train_batch_size": 1,
    "steps_per_print": 1,
    "optimizer": {
        "type": "Adam",
        "params": {
            "lr": 0.00015
        }
    },
    "zero_optimization": {
        "stage": 3,
        "stage3_param_persistence_threshold": 1,
    }
}

if get_accelerator().is_bf16_supported():
    config["bf16"] = {"enabled": True}
elif get_accelerator().is_fp16_supported():
    config["fp16"] = {"enabled": True, "loss_scale": 138.}


def test_multiple_all_gather_handles_wait_passes_dependency_by_keyword():

    class PositionalWaitHandle:

        def __init__(self):
            self.handle_dependency = None

        def wait(self, handle_dependency=True):
            self.handle_dependency = handle_dependency

    class KeywordOnlyWaitHandle:

        def __init__(self):
            self.handle_dependency = None

        def wait(self, *, handle_dependency=True):
            self.handle_dependency = handle_dependency

    class KwargsWaitHandle:

        def __init__(self):
            self.kwargs = None

        def wait(self, **kwargs):
            self.kwargs = kwargs

    handles = [PositionalWaitHandle(), KeywordOnlyWaitHandle(), KwargsWaitHandle()]

    MultipleAllGatherHandles(handles).wait(handle_dependency=False)

    assert handles[0].handle_dependency is False
    assert handles[1].handle_dependency is False
    assert handles[2].kwargs == {"handle_dependency": False}


class TestZeroGatheredParametersFree(DistributedTest):
    world_size = 1

    def test(self):
        config_dict = {"train_batch_size": 1, "zero_optimization": {"stage": 3}}
        hidden_dim = 10

        class MyModel(torch.nn.Module):

            def __init__(self, hidden_dim):
                super(MyModel, self).__init__()
                self.l1 = torch.nn.Linear(hidden_dim, hidden_dim)

        with deepspeed.zero.Init(config_dict_or_path=config_dict):
            model = MyModel(hidden_dim)

        with deepspeed.zero.GatheredParameters(list(model.parameters())):
            assert model.l1.weight.numel() != 0, "GatheredParameters should give a non-0-sized tensor"

        # on exit from `GatheredParameters` the gathered params should be freed and not leak memory
        assert model.l1.weight.numel() == 0, "outside of GatheredParameters the param should go back to be 0-sized"


class TestPartitionWithoutFreeingData(DistributedTest):
    world_size = 1

    def test(self):
        with deepspeed.zero.Init():
            l = torch.nn.Linear(6, 3, bias=False)

        full_numel = l.in_features * l.out_features
        l.weight.all_gather()
        assert l.weight.numel() == full_numel

        # The leaf-module fast-sharding path releases the buffer itself once the whole
        # submodule is done, so partition() has to leave param.data alone when asked to.
        l.weight.partition(free_data=False)
        assert l.weight.ds_status == ZeroParamStatus.NOT_AVAILABLE
        assert l.weight.numel() == full_numel, "partition(free_data=False) should not free param.data"

        l.weight.all_gather()
        l.weight.partition()
        assert l.weight.numel() == 0, "partition() should free param.data by default"


class TestNestingInitWithHpZ(DistributedTest):
    world_size = [1, 2]

    @pytest.mark.parametrize("hpz_size", [2, 4])
    def test(self, hpz_size):
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 3,
                "zero_hpz_partition_size": hpz_size,
            },
        }

        with deepspeed.zero.Init(config_dict_or_path=config_dict):
            with deepspeed.zero.Init(config_dict_or_path=config_dict):
                model = torch.nn.Linear(4, 4)

        assert hasattr(model.weight, "ds_id")
        assert model.weight.ds_zero_param_process_group is not None
        assert dist.get_world_size(group=model.weight.ds_zero_param_process_group) == min(
            hpz_size, dist.get_world_size())


class TestNestingInitWithHpZSubgroups(DistributedTest):
    world_size = 4
    non_daemonic_procs = True

    @pytest.mark.parametrize("layout", ["aligned", "crossed", "partial"])
    @pytest.mark.parametrize("group_arg", ["data_parallel_group", "sequence_data_parallel_group"])
    def test_membership(self, layout, group_arg):
        if layout == "aligned":
            rank_groups = [[0, 1], [2, 3]]
        elif layout == "crossed":
            rank_groups = [[0, 2], [1, 3]]
        else:
            # Only rank 2 sees a crossing HPZ group in the first DP group.
            rank_groups = [[0, 1, 2], [3]]

        for ranks in rank_groups:
            group = dist.new_group(ranks)
            if dist.get_rank() in ranks:
                dp_group = group

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 3,
                "zero_hpz_partition_size": 2
            },
        }

        model = torch.nn.Linear(4, 4, bias=False)
        with deepspeed.zero.Init(config_dict_or_path=config_dict):
            if layout != "aligned":
                with pytest.raises(RuntimeError, match="outside.*data parallel group"):
                    with deepspeed.zero.Init(module=model, config_dict_or_path=config_dict, **{group_arg: dp_group}):
                        pass
                return

            with deepspeed.zero.Init(module=model, config_dict_or_path=config_dict, **{group_arg: dp_group}):
                pass

        expected = float(dist.get_global_rank(dp_group, 0) + 1)
        with deepspeed.zero.GatheredParameters(model.weight, modifier_rank=0):
            with torch.no_grad():
                model.weight.fill_(expected)
        with deepspeed.zero.GatheredParameters(model.weight):
            assert torch.all(model.weight == expected)

    def test_incompatible_size(self):
        outer_config = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 3,
                "zero_hpz_partition_size": 2
            },
        }
        inner_config = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 3,
                "zero_hpz_partition_size": 4
            },
        }
        with deepspeed.zero.Init(config_dict_or_path=outer_config):
            with pytest.raises(RuntimeError, match="different size"):
                with deepspeed.zero.Init(config_dict_or_path=inner_config):
                    pass


class TestGatheredParametersAllRanksErrorOnModification(DistributedTest):
    world_size = 2

    def test(self):
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 3,
                "enable_sanity_checks": True
            }
        }
        hidden_dim = 10

        class MyModel(torch.nn.Module):

            def __init__(self, hidden_dim):
                super(MyModel, self).__init__()
                self.l1 = torch.nn.Linear(hidden_dim, hidden_dim)
                self.l2 = torch.nn.Linear(hidden_dim, hidden_dim)

        with deepspeed.zero.Init(config_dict_or_path=config_dict):
            model = MyModel(hidden_dim)

        error_local = False
        try:
            with deepspeed.zero.GatheredParameters([model.l1.weight, model.l2.weight], modifier_rank=None):
                with torch.no_grad():
                    model.l1.weight.add_(0.0)
        except RuntimeError as exc:
            if "in-place modification" in str(exc):
                error_local = True

        error_global = reduce_boolean_flags(error_local, all)
        if not error_global:
            raise AssertionError("Expected in-place modification error on all ranks.")


class TestSerialContext(DistributedTest):
    world_size = 1
    init_distributed = False
    set_dist_env = False

    def test_subclass_param(self):
        setup_serial_env()
        with deepspeed.zero.Init(config=config):
            model = ConvNet()

        assert model.param.ds_status == ZeroParamStatus.NOT_AVAILABLE
        assert model.conv1.param_in.ds_status == ZeroParamStatus.NOT_AVAILABLE

    def test_scattered_init_dist(self):
        setup_serial_env()
        assert not dist.is_initialized()
        with deepspeed.zero.Init():
            assert dist.is_initialized()

    def test_scatter_halftype(self):
        if not get_accelerator().is_fp16_supported():
            pytest.skip("fp16 is not supported")
        setup_serial_env()

        with deepspeed.zero.Init():
            l = torch.nn.Linear(10, 10)
            assert l.weight.ds_tensor.dtype == torch.float16

            y = torch.LongTensor([3, 3])
            assert y.dtype == torch.long

    def test_explicit_tensor_dtype_is_preserved(self):
        if not get_accelerator().is_bf16_supported():
            pytest.skip("bf16 is not supported")
        setup_serial_env()

        with deepspeed.zero.Init(dtype=torch.bfloat16):
            inv_freq = 1.0 / (10_000.0**(torch.arange(0, 8, 2, dtype=torch.float32) / 8))
            explicit_tensor_dtype = torch.Tensor(4, dtype=torch.float32)
            default_tensor_dtype = torch.Tensor(4)
            default_dtype = torch.zeros(4)

        expected = (1.0 / (10_000.0**(torch.arange(0, 8, 2, dtype=torch.float32) / 8))).to(inv_freq.device)
        assert inv_freq.dtype == torch.float32
        assert torch.equal(inv_freq, expected)
        assert explicit_tensor_dtype.dtype == torch.float32
        assert default_tensor_dtype.dtype == torch.bfloat16
        assert default_dtype.dtype == torch.bfloat16

    def test_fp32_ctor_param_trains_under_bf16_config(self):
        if not get_accelerator().is_bf16_supported():
            pytest.skip("bf16 is not supported")
        setup_serial_env()

        class ExplicitFp32Param(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4)
                self.scale = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))

            def forward(self, x):
                return (self.linear(x) * self.scale).pow(2).mean()

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "bf16": {
                "enabled": True
            },
            "zero_optimization": {
                "stage": 3
            },
            "zero_allow_untested_optimizer": True,
            "gradient_clipping": 0,
        }
        with deepspeed.zero.Init(config_dict_or_path=config_dict):
            model = ExplicitFp32Param()

        # The param was created fp32 by the constructor; the context's ZeRO-3 partition
        # flattens it to the Init dtype. Assert the stored partition dtype, not the view.
        assert model.scale.ds_tensor.dtype == torch.bfloat16
        assert model.linear.weight.ds_tensor.dtype == torch.bfloat16

        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        engine, _, _, _ = deepspeed.initialize(config=config_dict, model=model, optimizer=optimizer)
        x = torch.randn(1, 4, device=engine.device, dtype=model.linear.weight.dtype)
        loss = engine(x)
        engine.backward(loss)
        engine.step()
        assert torch.isfinite(loss)

    @pytest.mark.parametrize("bias", [True, False])
    def test_replaced_child_weight_trains(self, bias):
        if not get_accelerator().is_bf16_supported():
            pytest.skip("bf16 is not supported")
        setup_serial_env()

        class Model(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4, bias=bias)
                self.linear.weight = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.float32))

            def forward(self, x):
                adapter = torch.nn.functional.linear(x.to(self.adapter.dtype), self.adapter)
                return (self.linear(x).float() + adapter).mean()

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "bf16": {
                "enabled": True
            },
            "zero_optimization": {
                "stage": 3
            },
            "zero_allow_untested_optimizer": True,
            "gradient_clipping": 0,
        }
        with deepspeed.zero.Init(config_dict_or_path=config_dict):
            model = Model()
        model.adapter = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.float32))

        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        engine, _, _, _ = deepspeed.initialize(config=config_dict, model=model, optimizer=optimizer)
        assert model.adapter.dtype == (torch.float32 if bias else torch.bfloat16)
        loss = engine(torch.ones(1, 4, device=engine.device, dtype=torch.bfloat16))
        engine.backward(loss)
        engine.step()
        with deepspeed.zero.GatheredParameters(model.linear.weight):
            expected = torch.full((4, 4), 0.875, dtype=torch.bfloat16, device=engine.device)
            torch.testing.assert_close(model.linear.weight, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("init_module", [True, False])
    def test_added_child_bias_trains(self, init_module):
        if not get_accelerator().is_bf16_supported():
            pytest.skip("bf16 is not supported")
        setup_serial_env()

        class Model(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4, bias=False)
                self.linear.bias = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))

            def forward(self, x):
                return self.linear(x).float().mean()

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "bf16": {
                "enabled": True
            },
            "zero_optimization": {
                "stage": 3
            },
            "zero_allow_untested_optimizer": True,
            "gradient_clipping": 0,
        }
        with deepspeed.zero.Init(config_dict_or_path=config_dict):
            model = Model()

        if init_module:
            # Convert the already-partitioned model again before initialize. The bias added by the
            # constructor keeps the Init dtype only if this conversion honors the recorded dtype.
            deepspeed.zero.Init(module=model, config_dict_or_path=config_dict)

        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        engine, _, _, _ = deepspeed.initialize(config=config_dict, model=model, optimizer=optimizer)
        loss = engine(torch.ones(1, 4, device=engine.device, dtype=torch.bfloat16))
        engine.backward(loss)
        engine.step()
        # d(mean)/d(bias) is 1/4 for each of the 4 outputs, so one SGD step at lr=0.5 moves 1.0 to 0.875.
        with deepspeed.zero.GatheredParameters(model.linear.bias):
            expected = torch.full((4, ), 0.875, dtype=torch.bfloat16, device=engine.device)
            torch.testing.assert_close(model.linear.bias, expected, rtol=0, atol=0)

    def test_added_child_bias_trains_without_registration_hook(self, monkeypatch):
        if not get_accelerator().is_bf16_supported():
            pytest.skip("bf16 is not supported")
        setup_serial_env()
        monkeypatch.delattr(torch.nn.modules.module, "register_module_parameter_registration_hook", raising=False)
        orig_register_parameter = torch.nn.modules.module.Module.register_parameter

        class Model(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4, bias=False)
                self.linear.bias = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))

            def forward(self, x):
                return self.linear(x).float().mean()

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "bf16": {
                "enabled": True
            },
            "zero_optimization": {
                "stage": 3
            },
            "zero_allow_untested_optimizer": True,
            "gradient_clipping": 0,
        }
        with deepspeed.zero.Init(config_dict_or_path=config_dict):
            model = Model()
        assert torch.nn.modules.module.Module.register_parameter is orig_register_parameter

        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        engine, _, _, _ = deepspeed.initialize(config=config_dict, model=model, optimizer=optimizer)
        loss = engine(torch.ones(1, 4, device=engine.device, dtype=torch.bfloat16))
        engine.backward(loss)
        engine.step()
        with deepspeed.zero.GatheredParameters(model.linear.bias):
            expected = torch.full((4, ), 0.875, dtype=torch.bfloat16, device=engine.device)
            torch.testing.assert_close(model.linear.bias, expected, rtol=0, atol=0)

    def test_replaced_child_weight_in_keep_in_fp32_preserves_fp32_precision(self):
        if not get_accelerator().is_bf16_supported():
            pytest.skip("bf16 is not supported")
        setup_serial_env()
        exact_fp32 = 1.0001234

        class Model(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 4, bias=True)
                self.linear.weight = torch.nn.Parameter(torch.full((4, 4), exact_fp32, dtype=torch.float32))

            def forward(self, x):
                return self.linear(x.float()).mean()

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "bf16": {
                "enabled": True
            },
            "zero_optimization": {
                "stage": 3
            },
            "zero_allow_untested_optimizer": True,
            "gradient_clipping": 0,
            "data_types": {
                "keep_in_fp32_modules": ["linear"]
            },
        }
        with deepspeed.zero.Init(config_dict_or_path=config_dict):
            model = Model()

        optimizer = torch.optim.SGD(model.parameters(), lr=0.5)
        engine, _, _, _ = deepspeed.initialize(config=config_dict, model=model, optimizer=optimizer)
        assert model.linear.weight.ds_tensor.dtype == torch.float32
        with deepspeed.zero.GatheredParameters(model.linear.weight):
            expected = torch.full((4, 4), exact_fp32, dtype=torch.float32, device=engine.device)
            torch.testing.assert_close(model.linear.weight, expected, rtol=0, atol=0)

    def test_throughput_calculation(self):
        setup_serial_env()

        train_micro_batch_size_per_gpu = 7
        gradient_accumulation_steps = 6
        config_dict = {
            "train_micro_batch_size_per_gpu": train_micro_batch_size_per_gpu,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 0.001,
                }
            },
            "zero_optimization": {
                "stage": 0
            },
        }

        args = SimpleNamespace(local_rank=0)
        net = SimpleModel(hidden_dim=4)
        engine, _, _, _ = deepspeed.initialize(args=args,
                                               config=config_dict,
                                               model=net,
                                               model_parameters=net.parameters())
        assert engine.tput_timer.batch_size == train_micro_batch_size_per_gpu * gradient_accumulation_steps

        assert not engine.tput_timer.initialized
        assert not engine.tput_timer.started
        assert engine.tput_timer.start_step == 2
        assert engine.tput_timer.start_time == 0
        assert engine.tput_timer.micro_step_count == 0
        assert engine.tput_timer.global_step_count == 0
        assert engine.tput_timer.total_elapsed_time == 0

        # calling stop() while uninitialized - has no effect
        engine.tput_timer.stop()
        assert not engine.tput_timer.initialized
        assert not engine.tput_timer.started
        assert engine.tput_timer.start_time == 0
        assert engine.tput_timer.micro_step_count == 0
        assert engine.tput_timer.global_step_count == 0
        assert engine.tput_timer.total_elapsed_time == 0

        # any call to start() (from dataloader or not) initializes the timer
        engine.tput_timer.start()
        assert engine.tput_timer.initialized
        assert engine.tput_timer.started
        assert engine.tput_timer.start_time == 0
        assert engine.tput_timer.micro_step_count == 0
        assert engine.tput_timer.global_step_count == 0
        assert engine.tput_timer.total_elapsed_time == 0

        # calling stop() after initialized - increments the local micro step counter
        engine.tput_timer.stop()
        assert engine.tput_timer.initialized
        assert not engine.tput_timer.started
        assert engine.tput_timer.start_time == 0
        assert engine.tput_timer.micro_step_count == 1
        assert engine.tput_timer.global_step_count == 0
        assert engine.tput_timer.total_elapsed_time == 0

        # calling start()/stop() to increment the step counter until start_step
        while engine.tput_timer.micro_step_count < (gradient_accumulation_steps * engine.tput_timer.start_step):
            engine.tput_timer.start()
            global_step = (engine.tput_timer.micro_step_count + 1) % gradient_accumulation_steps == 0
            engine.tput_timer.stop(global_step=global_step)
        assert engine.tput_timer.global_step_count == engine.tput_timer.start_step
        assert engine.tput_timer.total_elapsed_time == 0

        # calling start()/stop() accumulates duration during gradient accumulation
        while engine.tput_timer.global_step_count == engine.tput_timer.start_step:
            engine.tput_timer.start()
            current_duration = engine.tput_timer.step_elapsed_time
            total_duration = engine.tput_timer.total_elapsed_time

            global_step = (engine.tput_timer.micro_step_count + 1) % gradient_accumulation_steps == 0
            engine.tput_timer.stop(global_step=global_step)
            duration = engine.tput_timer.end_time - engine.tput_timer.start_time
            # step elapsed time is reset after gradient accumulation steps
            assert engine.tput_timer.step_elapsed_time == (0 if engine.tput_timer.global_step_count
                                                           != engine.tput_timer.start_step else current_duration +
                                                           duration)
            assert engine.tput_timer.total_elapsed_time == total_duration + duration

    def test_ext_param_getattr(self):
        setup_serial_env()

        class ExtLinear(torch.nn.Module):

            def __init__(self, dim=16):
                super().__init__()
                self.dim = dim
                self.linear1 = torch.nn.Linear(dim, dim)
                self.linear2 = torch.nn.Linear(dim, dim)

            def forward(self, input):
                A = self.linear1(input)
                B = self.linear2(A)

                # external use of self.linear1.weight
                C = torch.nn.functional.linear(B, self.linear1.weight)
                return C.sum()

        net = ExtLinear()

        args = SimpleNamespace(local_rank=0)
        engine, optim, _, _ = deepspeed.initialize(args=args,
                                                   model=net,
                                                   model_parameters=net.parameters(),
                                                   config=config)

        with deepspeed.zero.GatheredParameters(net.linear1.weight):
            assert net.linear1.weight.numel() == net.dim**2

        input = torch.rand(net.dim).to(engine.device).to(preferred_dtype())
        loss = engine(input)
        engine.backward(loss)
        engine.step()


class TestScatterGather(DistributedTest):
    world_size = 2

    def test(self):
        with deepspeed.zero.Init():
            l = torch.nn.Linear(6, 3)
        assert l.weight.ds_status == ZeroParamStatus.NOT_AVAILABLE
        assert l.weight.shape == torch.Size(partitioned_param_data_shape)

        # Ensure there is no impact outside the context
        l2 = torch.nn.Linear(6, 3)
        assert not hasattr(l2.weight, 'ds_status')
        assert l2.weight.numel() == l2.in_features * l2.out_features

        with deepspeed.zero.GatheredParameters(l.weight):
            assert l.weight.ds_status == ZeroParamStatus.AVAILABLE
            assert l.weight.numel() == l.in_features * l.out_features


class TestGatherUpdate(DistributedTest):
    world_size = 2

    def test(self):
        with deepspeed.zero.Init():
            l = torch.nn.Linear(4, 2)
        assert l.weight.ds_status == ZeroParamStatus.NOT_AVAILABLE

        # Gather and make a change
        with deepspeed.zero.GatheredParameters(l.weight, modifier_rank=1):
            assert l.weight.ds_status == ZeroParamStatus.AVAILABLE
            if dist.get_rank() == 1:
                with torch.no_grad():
                    l.weight.zero_()

        # should now be scattered again

        # Now gather again and ensure the change is global
        with deepspeed.zero.GatheredParameters(l.weight):
            # all ranks compare
            assert torch.equal(l.weight, torch.zeros_like(l.weight))
