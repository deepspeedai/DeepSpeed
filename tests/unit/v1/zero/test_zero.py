# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from copy import deepcopy
import gc
from types import SimpleNamespace
import math
import weakref
from collections import namedtuple
from typing import Dict, List, NamedTuple, Set, Tuple
import pytest
import deepspeed.comm as dist
import torch
from torch import Tensor
from torch.nn import Linear, Module
from torch.nn.modules.container import ModuleList
from torch.nn.modules.loss import L1Loss, MSELoss
from torch.nn.parameter import Parameter
from torch.nn.utils import skip_init

from unit.common import DistributedTest, preferred_dtype, allclose_on_all_ranks
from unit.simple_model import SimpleModel, random_dataloader
from unit.util import torch_assert_equal

import deepspeed
from deepspeed.runtime.dataloader import RepeatingLoader
from deepspeed.runtime.engine import DeepSpeedEngine
from deepspeed.runtime.pipe.module import PipelineModule
from deepspeed.runtime.bf16_optimizer import BF16_Optimizer
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer, split_half_float_double
from deepspeed.utils.zero_to_fp32 import load_state_dict_from_zero_checkpoint
from deepspeed.runtime.zero.utils import ZeRORuntimeException, assert_ints_same_as_other_ranks
from deepspeed.accelerator import get_accelerator
from deepspeed.utils import safe_get_full_fp32_param, safe_get_full_grad


class TestSplitHalfFloatDouble:

    def test_device_independent_buckets_exclude_sparse(self):
        # Pins two fixed membership bugs: the legacy accelerator-prefixed type
        # strings matched nothing on CPU, silently dropping every bucket, and
        # dtype-only matching would admit sparse layouts, which cannot be
        # flattened into a dense all-reduce buffer. The CSR sample also pins that
        # the exclusion covers layouts where is_sparse is False.
        dense_grads = [
            torch.zeros(2, dtype=dtype) for dtype in (torch.half, torch.float, torch.double, torch.bfloat16)
        ]
        sparse_grad = torch.sparse_coo_tensor(torch.tensor([[0]]), torch.tensor([1.0]), (1, ))
        csr_grad = torch.sparse_csr_tensor(torch.tensor([0, 1]), torch.tensor([0]), torch.tensor([1.0]), (1, 1))

        buckets = split_half_float_double(dense_grads + [sparse_grad, csr_grad])

        assert len(buckets) == 4
        for bucket, grad in zip(buckets, dense_grads):
            assert len(bucket) == 1
            assert bucket[0] is grad


@pytest.mark.parametrize("postscale_gradients,gradient_predivide_factor", [(False, 1.0), (True, 1.0), (True, 2.0)])
class TestZeroPredivideWithSequenceParallel(DistributedTest):
    world_size = 2

    def test(self, postscale_gradients, gradient_predivide_factor):
        # Both ranks form one sequence-parallel group, so the gradient is averaged over 2 / 2 = 1 rank.
        optimizer = SimpleNamespace(dp_process_group=dist.get_world_group(),
                                    gradient_average=True,
                                    postscale_gradients=postscale_gradients,
                                    gradient_predivide_factor=gradient_predivide_factor,
                                    sequence_parallel_size=2)
        grad = torch.full((4, ), float(dist.get_rank() + 1), device=get_accelerator().current_device_name())
        DeepSpeedZeroOptimizer.gradient_reduction_w_predivide(optimizer, grad, grad.dtype)
        torch.testing.assert_close(grad, torch.full_like(grad, 3.0))


@pytest.mark.parametrize("zero_stage", [0, 1, 2])
@pytest.mark.parametrize("gradient_allreduce_op,expected_scale", [("mean", 1.0), ("sum", 2.0)])
@pytest.mark.parametrize(
    "reduce_scatter,contiguous_gradients,prescale_gradients,gradient_predivide_factor",
    [
        (True, True, False, 1.0),
        (False, True, False, 2.0),
        (False, False, True, 1.0),
    ],
)
class TestGradientAllreduceOp(DistributedTest):
    world_size = 2

    def test(self, zero_stage, gradient_allreduce_op, expected_scale, reduce_scatter, contiguous_gradients,
             prescale_gradients, gradient_predivide_factor):

        class LinearLoss(Module):

            def __init__(self):
                super().__init__()
                self.weight = Parameter(torch.zeros(2))

            def forward(self, inputs):
                return (self.weight * inputs).sum()

        model = LinearLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "gradient_clipping": 0.0,
            "zero_allow_untested_optimizer": True,
            "gradient_allreduce_op": gradient_allreduce_op,
            "prescale_gradients": prescale_gradients,
            "gradient_predivide_factor": gradient_predivide_factor,
            "zero_optimization": {
                "stage": zero_stage,
                "reduce_scatter": reduce_scatter,
                "contiguous_gradients": contiguous_gradients,
            },
        }
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config_dict)

        inputs = torch.tensor([1.0, 2.0], device=engine.device)
        engine.backward(engine(inputs))
        engine.step()

        actual = engine.module.weight.detach().clone()
        expected = -inputs * expected_scale
        torch.testing.assert_close(actual, expected)
        engine.destroy()


@pytest.mark.parametrize("contiguous_gradients", [True, False])
@pytest.mark.parametrize("gradient_predivide_factor", [1.0, 2.0, 4.0])
class TestZero3GradientPredivide(DistributedTest):
    world_size = 2

    def test(self, contiguous_gradients, gradient_predivide_factor):

        class LinearLoss(Module):

            def __init__(self):
                super().__init__()
                self.weight = Parameter(torch.zeros(2))

            def forward(self, inputs):
                return (self.weight * inputs).sum()

        model = LinearLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "gradient_clipping": 0.0,
            "zero_allow_untested_optimizer": True,
            "gradient_predivide_factor": gradient_predivide_factor,
            "zero_optimization": {
                "stage": 3,
                "reduce_scatter": False,
                "contiguous_gradients": contiguous_gradients,
            },
        }
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config_dict)

        inputs = torch.tensor([1.0, 2.0], device=engine.device)
        engine.backward(engine(inputs))
        engine.step()

        # Every rank sees the same inputs, so the averaged gradient is `inputs` whatever the predivide factor.
        actual = safe_get_full_fp32_param(engine.module.weight).detach().cpu()
        torch.testing.assert_close(actual, -inputs.cpu())
        engine.destroy()


@pytest.mark.parametrize(
    "reduce_scatter,contiguous_gradients,reduce_bucket_size",
    [
        (False, True, 500),
        (False, False, 500),
        (True, True, 500),
        (False, True, 16),
    ],
)
class TestZero3SequenceParallelGradientScale(DistributedTest):
    world_size = 2

    def test(self, reduce_scatter, contiguous_gradients, reduce_bucket_size):
        import deepspeed.runtime.sequence_parallel.parallel_state_sp as sp_mpu
        from deepspeed.utils import groups

        class TwoLayerLoss(Module):

            def __init__(self):
                super().__init__()
                self.small = Parameter(torch.zeros(4))
                self.large = Parameter(torch.zeros(64))

            def forward(self, scale):
                return (self.small.sum() + self.large.sum()) * scale

        sp_mpu.initialize_sequence_parallel(sequence_parallel_size=self.world_size)
        try:
            model = TwoLayerLoss()
            optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
            config_dict = {
                "train_micro_batch_size_per_gpu": 1,
                "gradient_clipping": 0.0,
                "zero_allow_untested_optimizer": True,
                "zero_optimization": {
                    "stage": 3,
                    "reduce_scatter": reduce_scatter,
                    "contiguous_gradients": contiguous_gradients,
                    "reduce_bucket_size": reduce_bucket_size,
                },
            }
            engine, _, _, _ = deepspeed.initialize(
                model=model,
                optimizer=optimizer,
                config=config_dict,
                mpu=sp_mpu,
            )

            # Each sequence-parallel rank contributes 1 / sp_size of the full-sequence loss.
            local_loss = engine(torch.tensor(1.0 / self.world_size, device=engine.device))
            engine.backward(local_loss)

            grad_small = safe_get_full_grad(engine.module.small).detach().cpu()
            grad_large = safe_get_full_grad(engine.module.large).detach().cpu()
            torch.testing.assert_close(grad_small, torch.ones_like(grad_small))
            torch.testing.assert_close(grad_large, torch.ones_like(grad_large))

            engine.step()
            param_small = safe_get_full_fp32_param(engine.module.small).detach().cpu()
            param_large = safe_get_full_fp32_param(engine.module.large).detach().cpu()
            torch.testing.assert_close(param_small, -torch.ones_like(param_small))
            torch.testing.assert_close(param_large, -torch.ones_like(param_large))
            engine.destroy()
        finally:
            groups.mpu = None


@pytest.mark.parametrize(
    "optimizer_name,zero_stage",
    [
        pytest.param("AdamW", 0, id="adamw-zero0"),
        pytest.param("AdamW", 1, id="adamw-zero1"),
        pytest.param("AdamW", 2, id="adamw-zero2"),
        pytest.param("Muon", 1, id="muon-zero1"),
        pytest.param("Muon", 2, id="muon-zero2"),
    ],
)
class TestGradientAllreduceOpTraining(DistributedTest):
    world_size = 2

    def test(self, optimizer_name, zero_stage):
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        hidden_dim = 32
        micro_batch_size = 4
        steps = 5
        use_muon = optimizer_name == "Muon"
        if use_muon and torch.half not in get_accelerator().supported_dtypes():
            pytest.skip(f"fp16 not supported, valid dtype: {get_accelerator().supported_dtypes()}")

        dtype = torch.float16 if use_muon else torch.float32
        rtol, atol = ((1e-3, 1e-4) if use_muon else (1e-5, 1e-6))

        optimizer_params = {
            "lr": 0.01 if use_muon else 1e-3,
            "weight_decay": 0.0,
        }
        if use_muon:
            optimizer_params.update({
                "momentum": 0.95,
                "ns_method": "gram",
            })
        else:
            optimizer_params["torch_adam"] = True

        def config(gradient_allreduce_op):
            config_dict = {
                "train_micro_batch_size_per_gpu": micro_batch_size,
                "gradient_clipping": 0.0,
                "steps_per_print": 1000,
                "gradient_allreduce_op": gradient_allreduce_op,
                "optimizer": {
                    "type": optimizer_name,
                    "params": optimizer_params,
                },
                "zero_optimization": {
                    "stage": zero_stage,
                    "contiguous_gradients": True,
                },
            }
            if zero_stage > 0:
                config_dict["zero_optimization"]["reduce_scatter"] = True
            if use_muon:
                # SUM divides the loss by the world size. Without loss scaling that rounds fp16 gradients
                # small enough to be subnormal, and Muon's fp16 Newton-Schulz grows the difference beyond
                # the tolerance. A static scale keeps the gradients in the normal range.
                config_dict["fp16"] = {
                    "enabled": True,
                    "loss_scale": 1024.0,
                }
            return config_dict

        def get_batch(step, device):
            generator = torch.Generator().manual_seed(999 + step)
            global_x = torch.randn(world_size * micro_batch_size, hidden_dim, generator=generator)
            global_y = torch.randint(0, hidden_dim, (world_size * micro_batch_size, ), generator=generator)
            start = rank * micro_batch_size
            x = global_x[start:start + micro_batch_size].to(device, dtype=dtype)
            y = global_y[start:start + micro_batch_size].to(device)
            return x, y

        def clone_full_param(param):
            full_param = safe_get_full_fp32_param(param)
            if full_param is None:
                full_param = param.detach().float()
            return full_param.clone()

        torch.manual_seed(1234)
        base_model = SimpleModel(hidden_dim=hidden_dim, nlayers=2)
        mean_model = deepcopy(base_model)
        mean_engine, _, _, _ = deepspeed.initialize(config=config("mean"),
                                                    model=mean_model,
                                                    model_parameters=mean_model.parameters())
        mean_losses = []
        mean_gradients = []
        mean_parameters = []
        for step in range(steps):
            x, y = get_batch(step, mean_engine.device)
            mean_loss = mean_engine(x, y)
            mean_engine.backward(mean_loss)
            mean_losses.append(mean_loss.detach().clone())
            mean_gradients.append({
                name: safe_get_full_grad(param).detach().clone()
                for name, param in mean_engine.module.named_parameters()
            })
            mean_engine.step()
            mean_parameters.append({
                name: clone_full_param(param)
                for name, param in mean_engine.module.named_parameters()
            })
        mean_engine.destroy()

        sum_model = deepcopy(base_model)
        sum_engine, _, _, _ = deepspeed.initialize(config=config("sum"),
                                                   model=sum_model,
                                                   model_parameters=sum_model.parameters())

        for step in range(steps):
            x, y = get_batch(step, sum_engine.device)
            sum_loss = sum_engine(x, y)
            allclose_on_all_ranks(sum_loss,
                                  mean_losses[step],
                                  assert_message=f"{optimizer_name} ZeRO-{zero_stage} loss differs at step {step}",
                                  rtol=rtol,
                                  atol=atol)
            # SUM scales gradients by world_size. Normalize only the backward loss so
            # adaptive and nonlinear optimizers receive the same gradients as MEAN.
            sum_engine.backward(sum_loss / world_size)

            for sum_name, sum_param in sum_engine.module.named_parameters():
                normalized_sum_grad = safe_get_full_grad(sum_param)
                allclose_on_all_ranks(
                    normalized_sum_grad,
                    mean_gradients[step][sum_name],
                    assert_message=f"{optimizer_name} ZeRO-{zero_stage} gradient {sum_name} differs at step {step}",
                    rtol=rtol,
                    atol=atol)

            sum_engine.step()

            for sum_name, sum_param in sum_engine.module.named_parameters():
                allclose_on_all_ranks(
                    clone_full_param(sum_param),
                    mean_parameters[step][sum_name],
                    assert_message=f"{optimizer_name} ZeRO-{zero_stage} parameter {sum_name} differs at step {step}",
                    rtol=rtol,
                    atol=atol)

        sum_engine.destroy()


def run_unbalanced_gradients(model, data_loader):

    def drop_some_gradients(model, iter):
        odd_iteration = iter % 2
        for i, p in enumerate(model.parameters()):
            p.requires_grad = (i % 2) == odd_iteration

    def enable_grads(model):
        for p in model.parameters():
            p.requires_grad = True

    for i, batch in enumerate(data_loader):
        drop_some_gradients(model, i + 1)
        loss = model(batch[0], batch[1])
        model.backward(loss)
        model.step()
        enable_grads(model)


def dump_state_dict(model):
    if dist.get_rank() == 0:
        print("state_dict:")
        for name, param in model.named_parameters():
            print(f"{name} {param.data}")


class TestBF16OptimizerGradReduction(DistributedTest):
    world_size = 2

    def test_boundary_microbatch_grad_is_reduced(self):
        if not get_accelerator().is_bf16_supported():
            pytest.skip("bfloat16 is not supported on this accelerator")

        class ScaleModel(Module):

            def __init__(self):
                super().__init__()
                self.weight = Parameter(torch.ones(4))

            def forward(self, x):
                return (self.weight * x).sum()

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": 2,
            "zero_optimization": {
                "stage": 1
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3
                }
            },
            "bf16": {
                "enabled": True,
                "immediate_grad_update": False,
            },
            "data_types": {
                "grad_accum_dtype": "fp32"
            }
        }

        model = ScaleModel()
        engine, _, _, _ = deepspeed.initialize(config=config_dict, model=model, model_parameters=model.parameters())
        assert isinstance(engine.optimizer, BF16_Optimizer)

        rank = dist.get_rank()
        rank_offset = 18 * rank
        inputs = [
            torch.tensor([1, 3, 5, 7], dtype=torch.bfloat16, device=engine.device) + rank_offset,
            torch.tensor([11, 13, 15, 17], dtype=torch.bfloat16, device=engine.device) + rank_offset,
        ]
        for i, x in enumerate(inputs):
            engine.set_gradient_accumulation_boundary(i == len(inputs) - 1)
            engine.backward(engine(x))

        grad = engine.optimizer.fp32_groups_gradients_flat[0].detach().clone()
        expected = torch.tensor([15, 17, 19, 21], dtype=grad.dtype, device=grad.device)
        torch.testing.assert_close(grad, expected)

        gathered_grads = [torch.zeros_like(grad) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered_grads, grad)
        torch.testing.assert_close(gathered_grads[0], gathered_grads[1])

        engine.destroy()


class TestSingleRankGradientAllreduce(DistributedTest):
    world_size = 1

    @pytest.mark.parametrize("communication_data_type", ["fp32", "bf16"])
    @pytest.mark.parametrize("gradient_predivide_factor", [1.0, 2.0])
    @pytest.mark.parametrize("gradient_average", [True, False])
    @pytest.mark.parametrize("prescale_gradients", [False, True])
    def test_dense_gradient_reduction_preserves_update(self, communication_data_type, gradient_predivide_factor,
                                                       gradient_average, prescale_gradients, monkeypatch):

        class LinearLoss(Module):

            def __init__(self):
                super().__init__()
                self.weight = Parameter(torch.tensor([1.0, -2.0], dtype=torch.float32))

            def forward(self, inputs):
                return (self.weight * inputs).sum()

        model = LinearLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": 1,
            "gradient_clipping": 0.0,
            "communication_data_type": communication_data_type,
            "gradient_predivide_factor": gradient_predivide_factor,
            "prescale_gradients": prescale_gradients,
            "zero_optimization": {
                "stage": 0
            },
            "zero_allow_untested_optimizer": True,
        }
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config_dict)
        # The gradient_allreduce_op config key was removed upstream; "sum" maps to gradient_average=False.
        engine.gradient_average = gradient_average
        inputs = torch.tensor([3.1234, 4.5678], device=engine.device)
        dense_reduction_calls = []
        original_reduction = engine.allreduce_no_retain

        def track_dense_reduction(*args, **kwargs):
            dense_reduction_calls.append((args, kwargs))
            return original_reduction(*args, **kwargs)

        monkeypatch.setattr(engine, "allreduce_no_retain", track_dense_reduction)
        try:
            engine.backward(engine(inputs))
            engine.step()
            rounded_grad = inputs.to(engine.communication_data_type)
            if gradient_predivide_factor != 1.0:
                rounded_grad.mul_(1.0 / gradient_predivide_factor)
                rounded_grad.mul_(gradient_predivide_factor)
            rounded_grad = rounded_grad.to(torch.float32)
            expected_weight = torch.tensor([1.0, -2.0], device=engine.device) - rounded_grad
            torch.testing.assert_close(engine.module.weight, expected_weight)
            # The reduction is an exact identity only when the dtype round-trip and every scaling
            # step cancel out: bf16 communication always rounds, and a non-identity predivide only
            # scales on the postscale path (prescale and sum leave the gradient unscaled).
            expected_reductions = communication_data_type == "bf16" or (gradient_average and not prescale_gradients
                                                                        and gradient_predivide_factor != 1.0)
            assert len(dense_reduction_calls) == int(expected_reductions)
        finally:
            engine.destroy()


class TestSequenceParallelGradientReductionGroupSize(DistributedTest):
    world_size = 2

    def test_adjusted_dp_world_size_does_not_skip_multirank_group(self, monkeypatch):

        class LinearLoss(Module):

            def __init__(self):
                super().__init__()
                self.weight = Parameter(torch.ones(1))

            def forward(self, inputs):
                return (self.weight * inputs).sum()

        model = LinearLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 0
            },
            "zero_allow_untested_optimizer": True,
        }
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config_dict)
        engine.sequence_parallel_size = 2
        reductions = []

        def record_dense_reduction(grads, dp_group, numel_per_bucket, dp_world_size):
            reductions.append((dp_group, dp_world_size))

        monkeypatch.setattr(engine, "allreduce_no_retain", record_dense_reduction)
        try:
            engine._reduce_non_expert_gradients([torch.ones(1, device=engine.device)], elements_per_buffer=1)
            assert len(reductions) == 1
            assert dist.get_world_size(group=reductions[0][0]) == 2
            assert reductions[0][1] == 1
        finally:
            engine.destroy()


class TestSingletonDataParallelGroup(DistributedTest):
    world_size = 2

    def test_singleton_dp_group_skips_reduction_with_other_ranks(self, monkeypatch):

        class LinearLoss(Module):

            def __init__(self):
                super().__init__()
                self.weight = Parameter(torch.tensor([1.0, -2.0]))

            def forward(self, inputs):
                return (self.weight * inputs).sum()

        model = LinearLoss()
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "train_batch_size": self.world_size,
            "gradient_clipping": 0.0,
            "zero_optimization": {
                "stage": 0
            },
            "zero_allow_untested_optimizer": True,
        }
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config_dict)
        singleton_dp_groups = [dist.new_group([rank]) for rank in range(self.world_size)]
        dp_group = singleton_dp_groups[dist.get_rank()]
        monkeypatch.setattr("deepspeed.runtime.engine.groups._get_sequence_data_parallel_group", lambda: dp_group)
        dense_reduction_calls = []
        original_reduction = engine.allreduce_no_retain

        def track_dense_reduction(*args, **kwargs):
            dense_reduction_calls.append((args, kwargs))
            return original_reduction(*args, **kwargs)

        monkeypatch.setattr(engine, "allreduce_no_retain", track_dense_reduction)
        inputs = torch.tensor([3.0, 4.0], device=engine.device)
        try:
            engine.backward(engine(inputs))
            engine.step()
            torch.testing.assert_close(engine.module.weight, torch.tensor([-2.0, -6.0], device=engine.device))
            assert not dense_reduction_calls
        finally:
            engine.destroy()


class TestPipelineParallelSingletonDataParallelGroup(DistributedTest):
    world_size = 2

    def test_singleton_dp_group_skips_reduction_with_pipeline_parallelism(self, monkeypatch):
        # Exercises the self.pipeline_parallelism branch of _reduce_non_expert_gradients:
        # a 2-stage pipeline with a singleton data-parallel group must skip the dense
        # reduction (an identity allreduce) while the pipeline still trains correctly.
        layers = [Linear(1, 1, bias=False), Linear(1, 1, bias=False)]
        for layer in layers:
            layer.weight.data.fill_(1.0)

        model = PipelineModule(layers=layers, num_stages=2, loss_fn=MSELoss())
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        config_dict = {
            "train_batch_size": self.world_size,
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": 1,
            "gradient_clipping": 0.0,
            "zero_optimization": {
                "stage": 0
            },
            "zero_allow_untested_optimizer": True,
        }
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config_dict)
        assert dist.get_world_size(engine.mpu.get_data_parallel_group()) == 1
        dense_reduction_calls = []
        original_reduction = engine.allreduce_no_retain

        def track_dense_reduction(*args, **kwargs):
            dense_reduction_calls.append((args, kwargs))
            return original_reduction(*args, **kwargs)

        monkeypatch.setattr(engine, "allreduce_no_retain", track_dense_reduction)
        engine.set_dataiterator(RepeatingLoader([(torch.ones(1, 1), torch.zeros(1, 1))]))
        try:
            engine.train_batch()
            expected_weight = torch.tensor([1.0 - 2.0], device=engine.device)
            for weight in engine.module.parameters():
                torch.testing.assert_close(weight, expected_weight)
            assert not dense_reduction_calls
        finally:
            engine.destroy()


@pytest.mark.parametrize("zero_stage", [1, 2, 3])
class TestZeroUnbalancedGradients(DistributedTest):
    world_size = 1

    def test(self, zero_stage):
        config_dict = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": 2,
            "steps_per_print": 1,
            "zero_optimization": {
                "stage": zero_stage
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3
                }
            },
        }
        if get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}
        elif get_accelerator().is_fp16_supported():
            config_dict["fp16"] = {"enabled": True, "initial_scale_power": 8}
        hidden_dim = 4

        model = SimpleModel(hidden_dim=hidden_dim)
        model, _, _, _ = deepspeed.initialize(config=config_dict, model=model, model_parameters=model.parameters())
        data_loader = random_dataloader(model=model, total_samples=16, hidden_dim=hidden_dim, device=model.device)

        run_unbalanced_gradients(model, data_loader)
        model.destroy()


# testing the fix https://github.com/deepspeedai/DeepSpeed/pull/1227
class TestZero3RepeatForwardLoop(DistributedTest):
    world_size = 1

    def test(self, zero_stage=3):
        config_dict = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": 2,
            "steps_per_print": 1,
            "zero_optimization": {
                "stage": zero_stage,
                "stage3_param_persistence_threshold": 0,
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3
                }
            },
        }
        if get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}
        elif get_accelerator().is_fp16_supported():
            config_dict["fp16"] = {"enabled": True, "initial_scale_power": 8}
        hidden_dim = 4

        class AlbertLikeModel(torch.nn.Module):

            def __init__(self, hidden_dim):
                super().__init__()
                self.linear = torch.nn.Linear(hidden_dim, hidden_dim)
                self.cross_entropy_loss = torch.nn.CrossEntropyLoss()

            def forward(self, x, y):
                # run the same layer multiple times in a loop - to test a stack of forwards, followed by a stack of backwards
                hidden = x
                for i in range(3):
                    hidden = hidden + self.linear(hidden)
                return self.cross_entropy_loss(hidden, y)

        model = AlbertLikeModel(hidden_dim=hidden_dim)
        model, _, _, _ = deepspeed.initialize(config=config_dict, model=model, model_parameters=model.parameters())
        data_loader = random_dataloader(model=model, total_samples=16, hidden_dim=hidden_dim, device=model.device)

        for i, batch in enumerate(data_loader):
            loss = model(batch[0], batch[1])
            model.backward(loss)
            model.step()

        model.destroy()


class _GroupMPU:
    """Hands the engine the given data-parallel and model-parallel groups."""

    def __init__(self, data_parallel_group, model_parallel_group):
        self.data_parallel_group = data_parallel_group
        self.model_parallel_group = model_parallel_group

    def get_data_parallel_group(self):
        return self.data_parallel_group

    def get_data_parallel_world_size(self):
        return dist.get_world_size(group=self.data_parallel_group)

    def get_data_parallel_rank(self):
        return dist.get_rank(group=self.data_parallel_group)

    def get_model_parallel_group(self):
        return self.model_parallel_group

    def get_model_parallel_world_size(self):
        return dist.get_world_size(group=self.model_parallel_group)

    def get_model_parallel_rank(self):
        return dist.get_rank(group=self.model_parallel_group)


def _rank_check_config(enable_sanity_checks=True):
    return {
        "train_micro_batch_size_per_gpu": 2,
        "zero_allow_untested_optimizer": True,
        "zero_optimization": {
            "stage": 3,
            "stage3_param_persistence_threshold": 0,
            "enable_sanity_checks": enable_sanity_checks,
        },
    }


class TestZero3RankChecksAfterOtherModels(DistributedTest):
    """Ranks that built different ZeRO-3 models before still train one model together (#9098).

    ZeRO-3 numbers parameters and modules with counters that live for the whole process, so here the same model
    gets different ids on the two ranks, and the checks that ranks agree must compare positions instead.
    """
    world_size = 2

    @pytest.mark.parametrize("earlier", ["zero_init", "engine"])
    def test(self, earlier):
        rank = dist.get_rank()
        own_group = [dist.new_group([r]) for r in range(self.world_size)][rank]
        all_ranks = dist.new_group(list(range(self.world_size)))
        hidden_dim = 8
        config = _rank_check_config()
        # Rank 1 builds more parameters (zero_init), or more parameters and modules (engine), than rank 0.
        if earlier == "zero_init":
            if rank == 1:
                with deepspeed.zero.Init(data_parallel_group=own_group):
                    Linear(hidden_dim, hidden_dim)
        else:
            other = torch.nn.Sequential(*[Linear(hidden_dim, hidden_dim) for _ in range(1 + 2 * rank)])
            other_engine, _, _, _ = deepspeed.initialize(config=config,
                                                         model=other,
                                                         mpu=_GroupMPU(own_group, own_group))
            other_engine.destroy()

        # The earlier engine's mpu stays the process's default after destroy(), so this engine is given its own.
        model = SimpleModel(hidden_dim)
        model, _, _, _ = deepspeed.initialize(config=config,
                                              model=model,
                                              model_parameters=model.parameters(),
                                              optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
                                              mpu=_GroupMPU(all_ranks, own_group))
        assert model.dp_world_size == self.world_size
        # The ids differ across ranks, or this would not test anything.
        first_id = torch.tensor([next(model.module.parameters()).ds_id], device=model.device)
        ids = [torch.zeros_like(first_id) for _ in range(self.world_size)]
        dist.all_gather(ids, first_id)
        assert ids[0] != ids[1]

        # The trace checks run when the second step starts, the bucket check in every backward.
        data_loader = random_dataloader(model=model,
                                        total_samples=6,
                                        hidden_dim=hidden_dim,
                                        device=model.device,
                                        dtype=torch.float32)
        for batch in data_loader:
            loss = model(batch[0], batch[1])
            model.backward(loss)
            model.step()
        model.destroy()


class _TwoLinears(Module):
    """Two layers of the same shape, built in either order but always held as first, then second."""

    def __init__(self, hidden_dim, build_second_first):
        super().__init__()
        if build_second_first:
            second = Linear(hidden_dim, hidden_dim)
            first = Linear(hidden_dim, hidden_dim)
        else:
            first = Linear(hidden_dim, hidden_dim)
            second = Linear(hidden_dim, hidden_dim)
        self.first = first
        self.second = second
        self.cross_entropy_loss = torch.nn.CrossEntropyLoss()

    def forward(self, x, y):
        return self.cross_entropy_loss(self.second(self.first(x)), y)


class TestZero3RankChecksParameterOrder(DistributedTest):
    """Ranks whose parameters agree by position but not in ds_id order are refused.

    Under zero.Init a parameter's ds_id follows the order it was built in, so rank 1, which builds the second layer
    first, numbers the same parameters in another order. ZeRO-3 sorts the parameters of a gradient reduce-scatter
    and of a coalesced fetch by ds_id, so the ranks would pair one layer's tensors with the other's.
    """
    world_size = 2

    def _engine_and_batches(self, enable_sanity_checks):
        hidden_dim = 8
        config = _rank_check_config(enable_sanity_checks)
        with deepspeed.zero.Init(config_dict_or_path=config):
            module = _TwoLinears(hidden_dim, build_second_first=dist.get_rank() == 1)
        engine, _, _, _ = deepspeed.initialize(config=config,
                                               model=module,
                                               model_parameters=module.parameters(),
                                               optimizer=torch.optim.SGD(module.parameters(), lr=0.1))
        data_loader = random_dataloader(model=engine,
                                        total_samples=4,
                                        hidden_dim=hidden_dim,
                                        device=engine.device,
                                        dtype=torch.float32)
        return engine, iter(data_loader)

    def test_bucket_check(self):
        # The sanity check on each gradient bucket refuses in the first backward.
        engine, batches = self._engine_and_batches(enable_sanity_checks=True)
        try:
            x, y = next(batches)
            loss = engine(x, y)
            with pytest.raises(RuntimeError, match="disagreement on list contents"):
                engine.backward(loss)
        finally:
            engine.destroy()

    def test_trace_check(self):
        # Without the sanity checks, the trace check refuses when the second forward starts.
        engine, batches = self._engine_and_batches(enable_sanity_checks=False)
        try:
            x, y = next(batches)
            engine.backward(engine(x, y))
            engine.step()
            x, y = next(batches)
            with pytest.raises(RuntimeError, match="disagreement on list contents"):
                engine(x, y)
        finally:
            engine.destroy()


class TestZero3RankChecksOverAGroup(DistributedTest):
    """The rank checks can compare only a group's ranks, and the ranks outside it don't have to call them."""
    world_size = 3

    def test(self):
        rank = dist.get_rank()
        group = dist.new_group([1, 2])
        if rank == 0:
            return
        assert_ints_same_as_other_ranks([3, 5], group=group)
        with pytest.raises(RuntimeError, match="disagreement on list contents"):
            assert_ints_same_as_other_ranks([3, rank], group=group)
        with pytest.raises(RuntimeError, match="disagreement on list length"):
            assert_ints_same_as_other_ranks([3] * rank, group=group)


# testing the fix https://github.com/deepspeedai/DeepSpeed/pull/1227
# also reproduces the https://github.com/deepspeedai/DeepSpeed/pull/1372
@pytest.mark.parametrize("zero_stage", [2, 3])
@pytest.mark.parametrize("freeze_params", [True, False])
class TestZeroToFP32(DistributedTest):
    world_size = 2

    def test_1_param_group(self, tmpdir, zero_stage, freeze_params):
        # XXX: ideally refactor with the 2_param_group test as 75% is the same
        # force all params to be partitioned by forcing threshold=0
        config_dict = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": 2,
            "steps_per_print": 1,
            "zero_optimization": {
                "stage": zero_stage,
                "stage3_param_persistence_threshold": 0,
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3
                }
            },
        }
        if get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}
        elif get_accelerator().is_fp16_supported():
            config_dict["fp16"] = {"enabled": True, "initial_scale_power": 8}

        class MyModel(torch.nn.Module):

            def __init__(self, hidden_dim, n_layers, freeze_params):
                super().__init__()
                # to reproduce https://github.com/deepspeedai/DeepSpeed/pull/1372 it is important that
                # the number of total elements is uneven:
                # (1) 4 layers of 3*(3+1)=12 elements each, 48 in total
                self.ll = torch.nn.ModuleList(torch.nn.Linear(hidden_dim, hidden_dim) for i in range(n_layers))
                # (2) the following adds 4+1=5 elements
                self.classifier = torch.nn.Linear(4, 1)
                # total 48+5=53 (uneven as desired) elements
                self.cross_entropy_loss = torch.nn.CrossEntropyLoss()
                if freeze_params:
                    self.ll[0].weight.requires_grad = False
                    self.ll[0].bias.requires_grad = False

            def forward(self, x, y):
                hidden = x
                for l in self.ll:
                    hidden = l(hidden)
                return self.cross_entropy_loss(hidden, y)

        hidden_dim = 3  # do not change

        world_size = dist.get_world_size()
        # we want at least 2x layers as there are gpus to trigger round_robin_fp16_groups reshuffle in zero2
        n_layers = world_size * 2
        model = MyModel(hidden_dim=hidden_dim, n_layers=n_layers, freeze_params=freeze_params)

        model, _, _, _ = deepspeed.initialize(config=config_dict, model=model, model_parameters=model.parameters())
        # Flush zero stage 3 cache
        model.empty_partition_cache()

        data_loader = random_dataloader(model=model, total_samples=16, hidden_dim=hidden_dim, device=model.device)

        for i, batch in enumerate(data_loader):
            loss = model(batch[0], batch[1])
            model.backward(loss)
            model.step()

        model.empty_partition_cache()
        model.save_checkpoint(tmpdir)

        # make sure all sides saved it
        dist.barrier()

        orig_state_dict = {}
        for name, param in model.module.named_parameters():
            if zero_stage == 3:
                with deepspeed.zero.GatheredParameters(param, modifier_rank=None):
                    orig_state_dict[name] = param.detach().cpu()
            else:
                orig_state_dict[name] = param.detach().cpu()

        if zero_stage == 3:
            with deepspeed.zero.GatheredParameters(model.parameters(), modifier_rank=None):
                fp32_model = load_state_dict_from_zero_checkpoint(model.module, tmpdir)
                fp32_state_dict = fp32_model.state_dict()
        else:
            fp32_model = load_state_dict_from_zero_checkpoint(model.module, tmpdir)
            fp32_state_dict = fp32_model.state_dict()

        if dist.get_rank() == 0:
            for name in orig_state_dict.keys():
                # float() workaround for torch<1.6
                assert torch.allclose(orig_state_dict[name].float(), fp32_state_dict[name].float())

        model.destroy()

    def test_2_param_groups(self, tmpdir, zero_stage, freeze_params):
        # TODO:
        # - need to test with multiple param groups
        # force all params to be partitioned by forcing threshold=0
        config_dict = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": 2,
            "steps_per_print": 1,
            "zero_allow_untested_optimizer": 1,
            "zero_optimization": {
                "stage": zero_stage,
                "stage3_param_persistence_threshold": 0,
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3
                }
            },
        }
        if get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}
        elif get_accelerator().is_fp16_supported():
            config_dict["fp16"] = {"enabled": True, "initial_scale_power": 8}

        class MyModel(torch.nn.Module):

            def __init__(self, hidden_dim, n_layers, freeze_params):
                super().__init__()
                self.ll = torch.nn.ModuleList(torch.nn.Linear(hidden_dim, hidden_dim) for i in range(n_layers))
                self.cross_entropy_loss = torch.nn.CrossEntropyLoss()
                if freeze_params:
                    self.ll[0].weight.requires_grad = False
                    self.ll[0].bias.requires_grad = False

            def forward(self, x, y):
                hidden = x
                for l in self.ll:
                    hidden = l(hidden)
                return self.cross_entropy_loss(hidden, y)

        hidden_dim = 3

        world_size = dist.get_world_size()
        n_layers = world_size * 2
        model = MyModel(hidden_dim=hidden_dim, n_layers=n_layers, freeze_params=freeze_params)

        optim_groups = [
            {
                "params": [l.weight for l in model.ll],
                "weight_decay": 0.01,
            },
            {
                "params": [l.bias for l in model.ll],
                "weight_decay": 0.0
            },
        ]
        optim = torch.optim.SGD(optim_groups, lr=0.1)

        model, _, _, _ = deepspeed.initialize(
            model=model,
            model_parameters=model.parameters(),
            optimizer=optim,
            config=config_dict,
        )
        model.empty_partition_cache()

        data_loader = random_dataloader(model=model, total_samples=16, hidden_dim=hidden_dim, device=model.device)

        for i, batch in enumerate(data_loader):
            loss = model(batch[0], batch[1])
            model.backward(loss)
            model.step()

        model.empty_partition_cache()
        model.save_checkpoint(tmpdir)

        # make sure all sides saved it
        dist.barrier()

        orig_state_dict = {}
        for name, param in model.module.named_parameters():
            if zero_stage == 3:
                with deepspeed.zero.GatheredParameters(param, modifier_rank=None):
                    orig_state_dict[name] = param.detach().cpu()
            else:
                orig_state_dict[name] = param.detach().cpu()

        if zero_stage == 3:
            with deepspeed.zero.GatheredParameters(model.parameters(), modifier_rank=None):
                fp32_model = load_state_dict_from_zero_checkpoint(model.module, tmpdir)
                fp32_state_dict = fp32_model.state_dict()
        else:
            fp32_model = load_state_dict_from_zero_checkpoint(model.module, tmpdir)
            fp32_state_dict = fp32_model.state_dict()

        if dist.get_rank() == 0:
            for name in orig_state_dict.keys():
                # float() workaround for torch<1.6
                assert torch.allclose(orig_state_dict[name].float(), fp32_state_dict[name].float())

        model.destroy()


@pytest.mark.parametrize("allgather_bucket_size", [1000, 1001])
class TestIncorectAllgatherBucketSize(DistributedTest):
    world_size = 1

    def test(self, allgather_bucket_size, zero_stage=2):
        config_dict = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": 2,
            "steps_per_print": 1,
            "zero_optimization": {
                "stage": zero_stage,
                "allgather_bucket_size": allgather_bucket_size,
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3
                }
            },
        }
        if get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}
        elif get_accelerator().is_fp16_supported():
            config_dict["fp16"] = {"enabled": True, "initial_scale_power": 8}
        hidden_dim = 4

        model = SimpleModel(hidden_dim=hidden_dim)
        if allgather_bucket_size % 2 == 0:
            model, _, _, _ = deepspeed.initialize(config=config_dict, model=model, model_parameters=model.parameters())
        else:
            with pytest.raises(AssertionError) as assertinfo:
                model, _, _, _ = deepspeed.initialize(config=config_dict,
                                                      model=model,
                                                      model_parameters=model.parameters())
            assert ("allgather_bucket_size must be a multiple of nccl_start_alignment_factor" in str(assertinfo))


class TestPartitionNcclAlignment(DistributedTest):
    world_size = 2

    def test(self, zero_stage=2):
        config_dict = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": 2,
            "steps_per_print": 1,
            "zero_optimization": {
                "stage": zero_stage
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3
                }
            },
        }
        if get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}
        elif get_accelerator().is_fp16_supported():
            config_dict["fp16"] = {"enabled": True, "initial_scale_power": 8}
        hidden_dim = 4

        model = SimpleModel(hidden_dim=hidden_dim)
        model, _, _, _ = deepspeed.initialize(config=config_dict, model=model, model_parameters=model.parameters())

        # get nccl all-gather send buffers alignment factor
        nccl_start_alignment_factor = model.optimizer.nccl_start_alignment_factor

        parallel_partitioned_bit16_groups = (model.optimizer.parallel_partitioned_bit16_groups
                                             if zero_stage == 2 else model.optimizer.parallel_partitioned_fp16_groups)
        for data_parallel_partitions in parallel_partitioned_bit16_groups:
            for partition_id, partitioned_data in enumerate(data_parallel_partitions):
                # verify that data partition start locations are 4-byte aligned
                assert (partitioned_data.data_ptr() % (2 * nccl_start_alignment_factor) == 0)


def _ds_initialize_for_param_partitioning_testing(model: Module, cfg: dict) -> DeepSpeedEngine:
    ds_engine, _, _, _ = deepspeed.initialize(config=cfg, model=model, model_parameters=model.parameters())

    return ds_engine


def _assert_partition_status(model: Module, valid_statuses: Set[ZeroParamStatus]) -> None:
    for _, param in model.named_parameters():
        assert param.ds_status in valid_statuses, param.ds_summary()


def _assert_fully_available(model: Module) -> None:
    for _, param in model.named_parameters():
        assert param.ds_status == ZeroParamStatus.AVAILABLE


class EltwiseMultiplicationModule(Module):

    def __init__(self, weight: Parameter) -> None:
        super().__init__()
        self.weight = weight

    def forward(self, x: Tensor) -> Tensor:
        _assert_fully_available(self)
        result = self.weight * x

        return result


class EltwiseMultiplicationTestNetwork_Dict(Module):
    """used for testing purposes"""

    def __init__(
        self,
        weight1: Parameter,
        weight2: Parameter,
        weight3: Parameter,
    ) -> None:
        super().__init__()
        self.__layer1 = EltwiseMultiplicationModule(weight1)
        self.__layer2 = EltwiseMultiplicationModule(weight2)
        self.__layer3 = EltwiseMultiplicationModule(weight3)

        self.loss = L1Loss(reduction="none")

    def forward(self, x: Tensor, y: Tensor, use_module_trace: bool, param_prefetching: bool) -> Dict[str, Tensor]:
        _assert_partition_status(
            self,
            {
                ZeroParamStatus.NOT_AVAILABLE,
                ZeroParamStatus.INFLIGHT,
                ZeroParamStatus.AVAILABLE,
            } if use_module_trace else {ZeroParamStatus.NOT_AVAILABLE},
        )

        pre_layer_expected_states = {
            ZeroParamStatus.INFLIGHT if param_prefetching else ZeroParamStatus.NOT_AVAILABLE,
            ZeroParamStatus.AVAILABLE,
        }

        post_layer_expected_states = {
            ZeroParamStatus.AVAILABLE if param_prefetching else ZeroParamStatus.NOT_AVAILABLE,
        }

        _assert_partition_status(self.__layer1, pre_layer_expected_states)
        hidden1 = self.__layer1(x)
        _assert_partition_status(self.__layer1, post_layer_expected_states)

        _assert_partition_status(self.__layer2, pre_layer_expected_states)
        hidden2 = self.__layer2(hidden1)
        _assert_partition_status(self.__layer2, post_layer_expected_states)

        _assert_partition_status(self.__layer3, pre_layer_expected_states)
        y_hat = self.__layer3(hidden2)
        _assert_partition_status(self.__layer3, post_layer_expected_states)

        loss = self.loss(y_hat, y)

        _assert_partition_status(
            self,
            {
                ZeroParamStatus.NOT_AVAILABLE,
                ZeroParamStatus.INFLIGHT,
                ZeroParamStatus.AVAILABLE,
            } if use_module_trace else {ZeroParamStatus.NOT_AVAILABLE},
        )

        return {
            "hidden1": hidden1,
            "hidden2": hidden2,
            "y_hat": y_hat,
            "loss": loss,
        }

    @staticmethod
    def to_dict(outputs: Dict[str, Tensor]) -> Dict[str, Tensor]:
        return outputs


class EltwiseMultiplicationNamedTuple(NamedTuple):
    hidden1: Tensor
    hidden2: Tensor
    y_hat: Tensor
    loss: Tensor


class EltwiseMultiplicationTestNetwork_NamedTuple(EltwiseMultiplicationTestNetwork_Dict):

    def forward(self, *args, **kwargs) -> EltwiseMultiplicationNamedTuple:
        outputs_dicts = super().forward(*args, **kwargs)
        return EltwiseMultiplicationNamedTuple(
            hidden1=outputs_dicts["hidden1"],
            hidden2=outputs_dicts["hidden2"],
            y_hat=outputs_dicts["y_hat"],
            loss=outputs_dicts["loss"],
        )

    @staticmethod
    def to_dict(outputs: EltwiseMultiplicationNamedTuple) -> Dict[str, Tensor]:
        return {
            "hidden1": outputs.hidden1,
            "hidden2": outputs.hidden2,
            "y_hat": outputs.y_hat,
            "loss": outputs.loss,
        }


EltwiseMultiplication_namedtuple = namedtuple("EltwiseMultiplication_namedtuple",
                                              ["hidden1", "hidden2", "y_hat", "loss"])


class EltwiseMultiplicationTestNetwork_namedtuple(EltwiseMultiplicationTestNetwork_Dict):

    def forward(self, *args, **kwargs) -> EltwiseMultiplication_namedtuple:
        outputs_dicts = super().forward(*args, **kwargs)
        return EltwiseMultiplication_namedtuple(
            hidden1=outputs_dicts["hidden1"],
            hidden2=outputs_dicts["hidden2"],
            y_hat=outputs_dicts["y_hat"],
            loss=outputs_dicts["loss"],
        )

    @staticmethod
    def to_dict(outputs: EltwiseMultiplicationNamedTuple) -> Dict[str, Tensor]:
        return {
            "hidden1": outputs.hidden1,
            "hidden2": outputs.hidden2,
            "y_hat": outputs.y_hat,
            "loss": outputs.loss,
        }


class EltwiseMultiplicationTestNetwork_Tuple(EltwiseMultiplicationTestNetwork_Dict):

    def forward(self, *args, **kwargs) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        outputs_dicts = super().forward(*args, **kwargs)
        return (
            outputs_dicts["hidden1"],
            outputs_dicts["hidden2"],
            outputs_dicts["y_hat"],
            outputs_dicts["loss"],
        )

    @staticmethod
    def to_dict(outputs: Tuple[Tensor, Tensor, Tensor, Tensor]) -> Dict[str, Tensor]:
        return {
            "hidden1": outputs[0],
            "hidden2": outputs[1],
            "y_hat": outputs[2],
            "loss": outputs[3],
        }


class EltwiseMultiplicationTestNetwork_List(EltwiseMultiplicationTestNetwork_Dict):

    def forward(self, *args, **kwargs) -> List[Tensor]:
        outputs_dicts = super().forward(*args, **kwargs)
        return [
            outputs_dicts["hidden1"],
            outputs_dicts["hidden2"],
            outputs_dicts["y_hat"],
            outputs_dicts["loss"],
        ]

    @staticmethod
    def to_dict(outputs: List[Tensor]) -> Dict[str, Tensor]:
        return {
            "hidden1": outputs[0],
            "hidden2": outputs[1],
            "y_hat": outputs[2],
            "loss": outputs[3],
        }


class GradClearingParameter(Parameter):

    def __setattr__(self, name, value):
        if name == "grad" and value is None and getattr(self, "count_grad_clears", False):
            self.grad_clear_count += 1
        super().__setattr__(name, value)


class TestZero3SubgroupGradientClearing(DistributedTest):
    world_size = 1

    @pytest.mark.parametrize("sub_group_size", [8, 1000000])
    @pytest.mark.parametrize("gradient_accumulation_steps", [1, 2])
    @pytest.mark.parametrize("offload_optimizer", [False, True])
    def test_training_matches_adamw(self, sub_group_size, gradient_accumulation_steps, offload_optimizer):
        device = get_accelerator().device_name()
        torch.manual_seed(1234)
        model = torch.nn.Sequential(Linear(4, 4), Linear(4, 4), Linear(4, 2)).to(device)
        reference = deepcopy(model)
        for layer in model:
            layer.weight = GradClearingParameter(layer.weight.detach())
            layer.bias = GradClearingParameter(layer.bias.detach())
        reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.01)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        config = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "gradient_clipping": 0.5,
            "zero_allow_untested_optimizer": True,
            "zero_force_ds_cpu_optimizer": False,
            "zero_optimization": {
                "stage": 3,
                "sub_group_size": sub_group_size,
                "overlap_comm": False,
                "offload_optimizer": {
                    "device": "cpu" if offload_optimizer else "none"
                },
            },
        }
        engine, optimizer, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config)
        parameters = list(engine.module.parameters())
        for _ in range(3):
            for _ in range(gradient_accumulation_steps):
                inputs = torch.randn(2, 4, device=device)
                reference_loss = reference(inputs).square().mean()
                (reference_loss / gradient_accumulation_steps).backward()
                loss = engine(inputs).square().mean()
                torch.testing.assert_close(loss, reference_loss)
                engine.backward(loss)
                for param in parameters:
                    param.grad_clear_count = 0
                    param.count_grad_clears = True
                engine.step()
                for param in parameters:
                    param.count_grad_clears = False
                    # Pin #8586: a parameter may be cleared in optimizer.step and engine
                    # cleanup, but must not be revisited once for every sub-group.
                    assert param.grad_clear_count <= 2

            torch.nn.utils.clip_grad_norm_(reference.parameters(), 0.5)
            reference_optimizer.step()
            reference_optimizer.zero_grad()
            for param, expected in zip(parameters, reference.parameters()):
                torch.testing.assert_close(safe_get_full_fp32_param(param), expected, rtol=1e-5, atol=1e-6)
                assert param.grad is None
            assert optimizer.micro_step_id == 0
            assert not optimizer._epilogue_ran_this_backward


class TestZero3ParamPartitioningBase(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize("param_persistence_threshold", [0, 10])
    def test_param_persistence_threshold(self, param_persistence_threshold):
        self._test(param_persistence_threshold=param_persistence_threshold)

    @pytest.mark.parametrize("fp16_enabled", [True, False])
    def test_fp16_enabled(self, fp16_enabled):
        if not get_accelerator().is_fp16_supported():
            pytest.skip("fp16 is not supported")
        self._test(fp16_enabled=fp16_enabled)

    @pytest.mark.parametrize("contiguous_gradients", [True, False])
    def test_contiguous_gradients(self, contiguous_gradients):
        self._test(contiguous_gradients=contiguous_gradients)

    @pytest.mark.parametrize("offload_optimizer", [True, False])
    def test_offload_optimizer(self, offload_optimizer):
        self._test(offload_optimizer=offload_optimizer)

    @pytest.mark.parametrize("zero_grad", [True, False])
    def test_zero_grad(self, zero_grad):
        self._test(zero_grad=zero_grad)

    @pytest.mark.parametrize("prefetching", [True, False])
    def test_prefetching(self, prefetching):
        self._test(prefetching=prefetching)

    @pytest.mark.parametrize("reduce_scatter", [True, False])
    def test_reduce_scatter(self, reduce_scatter):
        self._test(reduce_scatter=reduce_scatter)

    @pytest.mark.parametrize("model_class", [
        EltwiseMultiplicationTestNetwork_Dict, EltwiseMultiplicationTestNetwork_NamedTuple,
        EltwiseMultiplicationTestNetwork_namedtuple, EltwiseMultiplicationTestNetwork_Tuple,
        EltwiseMultiplicationTestNetwork_List
    ])
    def test_model_class(self, model_class):
        self._test(model_class=model_class)

    def _test(
        self,
        param_persistence_threshold: int = 0,
        fp16_enabled: bool = False,
        contiguous_gradients: bool = False,
        offload_optimizer: bool = False,
        zero_grad: bool = False,
        prefetching: bool = False,
        reduce_scatter: bool = False,
        model_class: EltwiseMultiplicationTestNetwork_Dict = EltwiseMultiplicationTestNetwork_Dict,
    ) -> None:
        if offload_optimizer and not contiguous_gradients:
            return

        m = 3
        n = 5
        weights = [Parameter(torch.zeros((m, n), dtype=torch.float32)) for _ in range(3)]
        model = model_class(*weights)
        prefetch_bucket_size = sum([p.numel() for p in model.parameters(recurse=True)])
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 3,
                "stage3_max_reuse_distance": 0,
                "stage3_param_persistence_threshold": param_persistence_threshold,
                "contiguous_gradients": contiguous_gradients,
                "stage3_prefetch_bucket_size": prefetch_bucket_size if prefetching else 0,
                "reduce_scatter": reduce_scatter,
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1.0
                }
            },
        }

        if fp16_enabled:
            config_dict["fp16"] = {"enabled": True, "loss_scale": 1.0}
        elif get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}

        if offload_optimizer:
            config_dict["zero_optimization"]["offload_optimizer"] = {
                "device": "cpu",
                "pin_memory": True,
            }

        ds_engine = _ds_initialize_for_param_partitioning_testing(model, config_dict)
        for i, weight in enumerate(weights):
            weight.ds_tensor.data = torch.full_like(weight.ds_tensor.data, (i + 1) * (1 + dist.get_rank()))

        def create_tensor(vals, dtype: torch.dtype = None) -> Tensor:
            return torch.as_tensor(
                vals,
                dtype=dtype or (torch.float16 if fp16_enabled else torch.float32),
                device=ds_engine.device,
            )

        expected_hidden1 = create_tensor([
            [1, 1, 1, 1, 1],
            [1, 1, 1, 2, 2],
            [2, 2, 2, 2, 2],
        ])
        expected_hidden2 = create_tensor([
            [2, 2, 2, 2, 2],
            [2, 2, 2, 8, 8],
            [8, 8, 8, 8, 8],
        ])
        expected_yhat = create_tensor([[6, 6, 6, 6, 6], [6, 6, 6, 48, 48], [48, 48, 48, 48, 48]])
        expected_loss = create_tensor([
            [5, 5, 5, 5, 5],
            [5, 5, 5, 47, 47],
            [47, 47, 47, 47, 47],
        ])

        for train_iter in range(3):
            activations = ds_engine(
                x=torch.ones(
                    (m, n),
                    dtype=torch.float16 if fp16_enabled else torch.float32,
                    device=ds_engine.device,
                ),
                y=torch.ones(
                    (m, n),
                    dtype=torch.float16 if fp16_enabled else torch.float32,
                    device=ds_engine.device,
                ),
                use_module_trace=train_iter > 0,
                param_prefetching=prefetching and train_iter > 0,
            )
            # for ease in testing convert outputs to dict.
            activations = model_class.to_dict(activations)
            assert torch.allclose(activations["hidden1"], expected_hidden1)
            assert torch.allclose(activations["hidden2"], expected_hidden2)
            assert torch.allclose(activations["y_hat"], expected_yhat)
            assert torch.allclose(activations["loss"], expected_loss)

            ds_engine.backward(activations["loss"].sum())

            # check the gradients
            grad_partitions = ds_engine.optimizer.get_fp32_grad_partitions()
            assert set(grad_partitions.keys()) == {0
                                                   }, f"should have one parameter group but got {len(grad_partitions)}"
            assert set(grad_partitions[0].keys()) == {0, 1, 2}
            dloss_wrt_layer1 = grad_partitions[0][0]
            dloss_wrt_layer2 = grad_partitions[0][1]
            dloss_wrt_layer3 = grad_partitions[0][2]

            assert dloss_wrt_layer1.dtype == torch.float
            assert dloss_wrt_layer2.dtype == torch.float
            assert dloss_wrt_layer3.dtype == torch.float

            # layer1 = [..., 1, 2, ...]
            # layer2 = [..., 2, 4, ...]
            # layer3 = [..., 3, 6, ...]
            # dloss_wrt_layer3 = hidden2
            # dloss_wrt_layer2 = layer3 * hidden1
            # dloss_wrt_layer1 = layer3 * layer2 * x

            grad_multiplier = 1 if zero_grad else (train_iter + 1)
            if dist.get_rank() == 0:
                assert torch.allclose(
                    dloss_wrt_layer3.to(get_accelerator().device_name()),
                    grad_multiplier * create_tensor([2] * 8, torch.float),
                )
                assert torch.allclose(
                    dloss_wrt_layer2.to(get_accelerator().device_name()),
                    grad_multiplier * create_tensor([3 * 1] * 8, torch.float),
                )
                assert torch.allclose(
                    dloss_wrt_layer1.to(get_accelerator().device_name()),
                    grad_multiplier * create_tensor([3 * 2 * 1] * 8, torch.float),
                )
            elif dist.get_rank() == 1:
                # parameters dont split evenly across ranks so rank 1 has a zero-padded
                # partition
                assert torch.allclose(
                    dloss_wrt_layer3.to(get_accelerator().device_name()),
                    grad_multiplier * create_tensor(([8] * 7) + [0], torch.float),
                )
                assert torch.allclose(
                    dloss_wrt_layer2.to(get_accelerator().device_name()),
                    grad_multiplier * create_tensor(([6 * 2] * 7) + [0], torch.float),
                )
                assert torch.allclose(
                    dloss_wrt_layer1.to(get_accelerator().device_name()),
                    grad_multiplier * create_tensor(([6 * 4 * 1] * 7) + [0], torch.float),
                )
            else:
                raise RuntimeError("test has world size of two")

            if zero_grad:
                ds_engine.optimizer.zero_grad()

        # TODO. add testing for this - for now we just call it to make sure it
        # doesn't throw
        ds_engine.optimizer.step()
        # taking an optimizer step invalidates all parameters, make sure everything
        # has been partitioned afterwards
        _assert_partition_status(ds_engine, {ZeroParamStatus.NOT_AVAILABLE})
        if zero_grad:
            # zero_grad() after the last backward discarded its gradients.
            assert math.isclose(ds_engine.optimizer._global_grad_norm, 0.0)
        else:
            assert not math.isclose(ds_engine.optimizer._global_grad_norm, 0.0)

        ds_engine.destroy()


@pytest.mark.parametrize("init_context_manager", [True, False])
@pytest.mark.parametrize("reduce_scatter", [True, False])
class TestZero3ParamPartitioningLargeParam(DistributedTest):
    world_size = 2

    def test(self, init_context_manager: bool, reduce_scatter: bool, param_sz: int = 8100) -> None:

        class LargeParamModel(Module):

            def __init__(self):
                super().__init__()
                self.param = Parameter(torch.zeros((param_sz, ), dtype=torch.float32))

                # only do weight initialization on root rank to
                # make sure we are broadcasting correctly from rank 0
                if dist.get_rank() == 0:
                    partition_sz = math.ceil(self.param.numel() / dist.get_world_size())
                    offset = 0
                    for rank in range(dist.get_world_size()):
                        with torch.no_grad():
                            self.param[offset:offset + partition_sz].fill_(rank)
                        offset += partition_sz

            def forward(self, x: Tensor) -> Tensor:
                return x * self.param

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 3,
                "stage3_max_reuse_distance": 0,
                "contiguous_gradients": True,
                "overlap_comm": True,
                "reduce_scatter": reduce_scatter,
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1.0
                }
            },
        }
        if get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}
        elif get_accelerator().is_fp16_supported():
            config_dict["fp16"] = {"enabled": True, "loss_scale": 1.0}
        with deepspeed.zero.Init(mem_efficient_linear=False,
                                 enabled=init_context_manager,
                                 config_dict_or_path=config_dict):
            model = LargeParamModel()
        ds_engine = _ds_initialize_for_param_partitioning_testing(model, config_dict)

        for train_iter in range(3):  # test multiple iterations to cover prefetching
            activation: Tensor = ds_engine(torch.ones(param_sz, dtype=torch.float16, device=ds_engine.device))

            partition_sz = math.ceil(param_sz / self.world_size)
            for rank_idx, start_idx in enumerate(range(0, param_sz, partition_sz)):
                activation_from_partition = activation[start_idx:start_idx + partition_sz]
                assert torch.allclose(
                    activation_from_partition,
                    torch.full_like(activation_from_partition, rank_idx),
                )

            ds_engine.backward(activation.sum())
            ds_engine.allreduce_gradients()

            avgd_gradients = ds_engine.optimizer.averaged_gradients
            assert set(avgd_gradients.keys()) == {0}, "should only have one parameter group"
            (weight_gradient, ) = avgd_gradients[0]
            expected_weight_gradient = (train_iter + 1) * torch.full_like(weight_gradient, 1)

            assert torch.allclose(weight_gradient, expected_weight_gradient)

        ds_engine.destroy()


@pytest.mark.parametrize("init_context_manager", [True, False])
class TestZero3ParamPartitioningManyParams(DistributedTest):
    world_size = 2

    def test(self, init_context_manager: bool, param_sz: int = 100, n_layers: int = 100) -> None:

        class ManyParamModel(Module):

            def __init__(self) -> None:
                super().__init__()

                self.modulelist = ModuleList(
                    EltwiseMultiplicationModule(weight=Parameter(torch.empty((param_sz, ), dtype=torch.float32)))
                    for _ in range(n_layers))

                for layer_num, module in enumerate(self.modulelist):
                    with deepspeed.zero.GatheredParameters(module.weight, modifier_rank=0):
                        param: Parameter = module.weight
                        partition_sz = math.ceil(param.numel() / dist.get_world_size())
                        offset = 0
                        for rank in range(dist.get_world_size()):
                            with torch.no_grad():
                                param[offset:offset + partition_sz].fill_(2 * layer_num * rank)
                            offset += partition_sz

            def forward(self, x: Tensor) -> Tensor:
                activations = []

                for module in self.modulelist:
                    x = module(x)
                    activations.append(x)

                return activations

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 3,
                "stage3_max_reuse_distance": 0,
                "contiguous_gradients": True,
                "overlap_comm": True,
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1.0
                }
            },
        }
        if get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}
        elif get_accelerator().is_fp16_supported():
            config_dict["fp16"] = {"enabled": True, "loss_scale": 1.0}

        with deepspeed.zero.Init(config_dict_or_path=config_dict,
                                 mem_efficient_linear=False,
                                 enabled=init_context_manager):
            model = ManyParamModel()

        ds_engine = _ds_initialize_for_param_partitioning_testing(model, config_dict)

        dtype = preferred_dtype()
        for _ in range(3):  # test multiple iterations to cover prefetching
            activations: List[Tensor] = ds_engine(torch.ones((param_sz, ), dtype=dtype, device=ds_engine.device))
            assert len(activations) == n_layers

            partition_sz = math.ceil(param_sz / self.world_size)
            expected_activations = torch.empty(param_sz, dtype=dtype, device=ds_engine.device)
            for start_idx in range(0, param_sz, partition_sz):
                expected_activations[start_idx:start_idx + partition_sz] = dist.get_rank()

            for layer_num, activation in enumerate(activations):
                expected_activations *= 2 * layer_num
                assert torch.allclose(activation, expected_activations)

            # TODO. finish writing this test
            ds_engine.backward(activations[-1].sum())

            avgd_gradients = ds_engine.optimizer.averaged_gradients
            assert set(avgd_gradients.keys()) == {0}, "should only have one parameter group"
            weight_gradients: List[Tensor] = avgd_gradients[0]

            for layer_num, activation in enumerate(weight_gradients):
                pass

        ds_engine.destroy()


class TestZero3InitForParentWeightInitialization(DistributedTest):
    world_size = 2

    def test(self):

        class ModelWhereParentInitializesChildWeights(Module):

            def __init__(self) -> None:
                super().__init__()

                self.linear = Linear(12, 1)

                self.apply(self.__init_weights)

            def __init_weights(self, module):
                if isinstance(module, Linear):
                    with torch.no_grad():
                        module.weight.fill_(1 + dist.get_rank())

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 3,
                "stage3_max_reuse_distance": 0,
                "contiguous_gradients": True,
                "overlap_comm": True,
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1.0
                }
            },
        }
        if get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}
        elif get_accelerator().is_fp16_supported():
            config_dict["fp16"] = {"enabled": True, "loss_scale": 1.0}

        with deepspeed.zero.Init(config_dict_or_path=config_dict, mem_efficient_linear=False, enabled=True):
            model = ModelWhereParentInitializesChildWeights()

        assert model.linear.weight.ds_tensor.numel() == math.ceil(12 / self.world_size)
        assert torch.allclose(
            model.linear.weight.ds_tensor,
            torch.full_like(model.linear.weight.ds_tensor, 1),
        )


"""
@pytest.mark.parametrize("param_persistence_threshold", [0, 10])
@pytest.mark.parametrize("contiguous_gradients", [True, False])
@pytest.mark.parametrize("offload_optimizer", [True, False])
@pytest.mark.parametrize("zero_grad", [True, False])
@pytest.mark.parametrize("prefetching", [True, False])
@pytest.mark.parametrize("reduce_scatter", [True, False])
@pytest.mark.parametrize(
    "model_class",
    [
        EltwiseMultiplicationTestNetwork_Dict,
        EltwiseMultiplicationTestNetwork_NamedTuple,
        EltwiseMultiplicationTestNetwork_namedtuple,
        EltwiseMultiplicationTestNetwork_Tuple,
        EltwiseMultiplicationTestNetwork_List,
    ],
)
"""


@pytest.mark.skip("not working")
class TestZero3ParamPartitioningBaseBF16(DistributedTest):
    world_size = 2

    def test(
        self,
        param_persistence_threshold: int,
        contiguous_gradients: bool,
        offload_optimizer: bool,
        zero_grad: bool,
        prefetching: bool,
        reduce_scatter: bool,
        model_class: EltwiseMultiplicationTestNetwork_Dict,
    ) -> None:
        if offload_optimizer and not contiguous_gradients:
            return

        m = 3
        n = 5
        weights = [Parameter(torch.zeros((m, n), dtype=torch.float32)) for _ in range(3)]
        model = model_class(*weights)
        prefetch_bucket_size = sum([p.numel() for p in model.parameters(recurse=True)])
        cfg = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 3,
                "stage3_max_reuse_distance": 0,
                "stage3_param_persistence_threshold": param_persistence_threshold,
                "contiguous_gradients": contiguous_gradients,
                "stage3_prefetch_bucket_size": prefetch_bucket_size if prefetching else 0,
                "reduce_scatter": reduce_scatter,
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1.0
                }
            },
            "bf16": {
                "enabled": True,
                "loss_scale": 1.0,
            },
        }

        if offload_optimizer:
            cfg["zero_optimization"]["offload_optimizer"] = {
                "device": "cpu",
                "pin_memory": True,
            }

        ds_engine = _ds_initialize_for_param_partitioning_testing(model, cfg)
        for i, weight in enumerate(weights):
            weight.ds_tensor.data = torch.full_like(weight.ds_tensor.data, (i + 1) * (1 + dist.get_rank()))

        def create_tensor(vals):
            return torch.as_tensor(vals, dtype=torch.bfloat16, device=ds_engine.device)

        expected_hidden1 = create_tensor([
            [1, 1, 1, 1, 1],
            [1, 1, 1, 2, 2],
            [2, 2, 2, 2, 2],
        ])
        expected_hidden2 = create_tensor([
            [2, 2, 2, 2, 2],
            [2, 2, 2, 8, 8],
            [8, 8, 8, 8, 8],
        ])
        expected_yhat = create_tensor([[6, 6, 6, 6, 6], [6, 6, 6, 48, 48], [48, 48, 48, 48, 48]])
        expected_loss = create_tensor([
            [5, 5, 5, 5, 5],
            [5, 5, 5, 47, 47],
            [47, 47, 47, 47, 47],
        ])

        for train_iter in range(3):
            _assert_partition_status(ds_engine, {ZeroParamStatus.NOT_AVAILABLE})
            activations = ds_engine(
                x=torch.ones((m, n), dtype=torch.bfloat16, device=ds_engine.device),
                y=torch.ones((m, n), dtype=torch.bfloat16, device=ds_engine.device),
                use_module_trace=train_iter > 0,
                param_prefetching=prefetching and train_iter > 0,
            )
            # for ease in testing convert outputs to dict.
            activations = model_class.to_dict(activations)
            assert torch.allclose(activations["hidden1"], expected_hidden1)
            assert torch.allclose(activations["hidden2"], expected_hidden2)
            assert torch.allclose(activations["y_hat"], expected_yhat)
            assert torch.allclose(activations["loss"], expected_loss)

            ds_engine.backward(activations["loss"].sum())
            _assert_partition_status(ds_engine, {ZeroParamStatus.NOT_AVAILABLE})

            # check the gradients
            grad_partitions = ds_engine.optimizer.get_fp32_grad_partitions()
            assert set(grad_partitions.keys()) == {0
                                                   }, f"should have one parameter group but got {len(grad_partitions)}"
            assert set(grad_partitions[0].keys()) == {0, 1, 2}
            dloss_wrt_layer1 = grad_partitions[0][0]
            dloss_wrt_layer2 = grad_partitions[0][1]
            dloss_wrt_layer3 = grad_partitions[0][2]

            # layer1 = [..., 1, 2, ...]
            # layer2 = [..., 2, 4, ...]
            # layer3 = [..., 3, 6, ...]
            # dloss_wrt_layer3 = hidden2
            # dloss_wrt_layer2 = layer3 * hidden1
            # dloss_wrt_layer1 = layer3 * layer2 * x

            expected_grad_dtype = torch.float32 if offload_optimizer else torch.bfloat16

            grad_multiplier = 1 if zero_grad else (train_iter + 1)
            if dist.get_rank() == 0:
                assert torch.allclose(
                    dloss_wrt_layer3.to(get_accelerator().device_name()),
                    grad_multiplier * create_tensor([2] * 8).to(expected_grad_dtype),
                )
                assert torch.allclose(
                    dloss_wrt_layer2.to(get_accelerator().device_name()),
                    grad_multiplier * create_tensor([3 * 1] * 8).to(expected_grad_dtype),
                )
                assert torch.allclose(
                    dloss_wrt_layer1.to(get_accelerator().device_name()),
                    grad_multiplier * create_tensor([3 * 2 * 1] * 8).to(expected_grad_dtype),
                )
            elif dist.get_rank() == 1:
                # parameters dont split evenly across ranks so rank 1 has a zero-padded
                # partition
                assert torch.allclose(
                    dloss_wrt_layer3.to(get_accelerator().device_name()),
                    grad_multiplier * create_tensor(([8] * 7) + [0]).to(expected_grad_dtype),
                )
                assert torch.allclose(
                    dloss_wrt_layer2.to(get_accelerator().device_name()),
                    grad_multiplier * create_tensor(([6 * 2] * 7) + [0]).to(expected_grad_dtype),
                )
                assert torch.allclose(
                    dloss_wrt_layer1.to(get_accelerator().device_name()),
                    grad_multiplier * create_tensor(([6 * 4 * 1] * 7) + [0]).to(expected_grad_dtype),
                )
            else:
                raise RuntimeError("test has world size of two")

            if zero_grad:
                ds_engine.optimizer.zero_grad()

        # TODO. add testing for this - for now we just call it to make sure it
        # doesn't throw
        ds_engine.optimizer.step()
        _assert_partition_status(ds_engine, {ZeroParamStatus.NOT_AVAILABLE})

        ds_engine.destroy()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
class TestParamPartitioningSkipInit(DistributedTest):
    world_size = 2

    def test(self, dtype):

        if not dtype in get_accelerator().supported_dtypes():
            pytest.skip("{dtype} is not supported")

        config_dict = {
            "train_batch_size": 4,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-4
                }
            },
            "zero_optimization": {
                "stage": 3
            },
        }

        if dtype == torch.bfloat16:
            if get_accelerator().is_bf16_supported():
                config_dict["bf16"] = {"enabled": True}
            else:
                pytest.skip("bfloat16 is not supported on this accelerator")
        elif dtype == torch.float16:
            if get_accelerator().is_fp16_supported():
                config_dict["fp16"] = {"enabled": True}
            else:
                pytest.skip("fp16 is not supported on this accelerator")
        hidden_dim = 10

        class SubModel(torch.nn.Module):

            def __init__(self, input_size, output_size, dropout_prob=0.5, device=None):
                super(SubModel, self).__init__()
                self.linear = torch.nn.Linear(input_size, output_size, device=device)
                self.dropout = torch.nn.Dropout(dropout_prob)
                self.module_list = torch.nn.ModuleList([torch.nn.Linear(input_size, output_size, device=device)])

            def forward(self, x):
                x = self.linear(x)
                x = self.dropout(x)
                x = self.module_list[0](x)
                return x

        class MyModel(torch.nn.Module):

            def __init__(self, hidden_dim):
                super(MyModel, self).__init__()
                self.l1 = skip_init(Linear, hidden_dim, hidden_dim)
                self.l2 = skip_init(SubModel, hidden_dim, hidden_dim)
                self.l3 = torch.nn.Linear(hidden_dim, hidden_dim)
                self.cel = torch.nn.CrossEntropyLoss()
                self.l4 = skip_init(SubModel, hidden_dim, hidden_dim)

            def forward(self, x, y):
                x = self.l1(x)
                x = self.l2(x)
                x = self.l3(x)
                x = self.l4(x)
                loss = self.cel(x, y)
                val = [x, loss]
                return val

        with deepspeed.zero.Init(config_dict_or_path=config_dict):
            model = MyModel(hidden_dim)
        world_size = dist.get_world_size()
        ds_tensor_numel = math.ceil(hidden_dim * hidden_dim / world_size)
        assert model.l1.weight.ds_tensor.numel() == ds_tensor_numel
        assert model.l2.linear.weight.ds_tensor.numel() == ds_tensor_numel
        assert model.l2.module_list[0].weight.ds_tensor.numel() == ds_tensor_numel
        assert model.l3.weight.ds_tensor.numel() == ds_tensor_numel
        assert model.l4.linear.weight.ds_tensor.numel() == ds_tensor_numel
        assert model.l4.module_list[0].weight.ds_tensor.numel() == ds_tensor_numel

        model, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)
        data_loader = random_dataloader(model=model,
                                        total_samples=16,
                                        hidden_dim=hidden_dim,
                                        device=model.device,
                                        dtype=dtype)
        dist.barrier()
        for n, batch in enumerate(data_loader):
            loss = model(batch[0], batch[1])
            loss = loss[1]
            model.backward(loss)
            model.step()

        model.destroy()


class TestZeroOffloadStage1(DistributedTest):
    world_size = 2

    def test(self):
        config_dict = {
            "train_batch_size": 4,
            "gradient_accumulation_steps": 2,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-4
                }
            },
            "zero_optimization": {
                "stage": 1,
                "offload_optimizer": {
                    "device": "cpu"
                }
            },
        }
        if get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}
        elif get_accelerator().is_fp16_supported():
            config_dict["fp16"] = {"enabled": True}
        hidden_dim = 10

        model = SimpleModel(hidden_dim)
        model, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)
        data_loader = random_dataloader(model=model, total_samples=50, hidden_dim=hidden_dim, device=model.device)
        dist.barrier()
        for n, batch in enumerate(data_loader):
            loss = model(batch[0], batch[1])
            model.backward(loss)
            model.step()

        model.destroy()


@pytest.mark.parametrize("return_type", [tuple, list, dict])
class TestZero3DictFwd(DistributedTest):
    world_size = 1

    def test(self, return_type):
        if get_accelerator().device_name() == "cpu":
            pytest.skip("CPU accelerator does not support this test yet")
        config_dict = {
            "train_batch_size": 4,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-4
                }
            },
            "zero_optimization": {
                "stage": 3
            },
        }
        if get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}
        elif get_accelerator().is_fp16_supported():
            config_dict["fp16"] = {"enabled": True}
        hidden_dim = 10

        class MyModel(torch.nn.Module):

            def __init__(self, hidden_dim):
                super(MyModel, self).__init__()
                self.l1 = torch.nn.Linear(hidden_dim, hidden_dim)
                self.cel = torch.nn.CrossEntropyLoss()

            def forward(self, x, y):
                x = self.l1(x)
                loss = self.cel(x, y)
                if return_type == dict:
                    val = {"a": x, "loss": loss, "b": 1, "c": None}
                elif return_type == list:
                    val = [x, loss]
                elif return_type == tuple:
                    val = (x, loss)
                else:
                    raise NotImplementedError
                return val

        with deepspeed.zero.Init(config=config_dict):
            model = MyModel(hidden_dim)

        model, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)
        data_loader = random_dataloader(model=model, total_samples=50, hidden_dim=hidden_dim, device=model.device)
        dist.barrier()
        for n, batch in enumerate(data_loader):
            loss = model(batch[0], batch[1])
            if return_type == dict:
                loss = loss["loss"]
            else:
                loss = loss[1]
            model.backward(loss)
            model.step()

        model.destroy()


@pytest.mark.parametrize("zero_stage", [1, 2, 3])
class TestZeroAdamOptimizerStepCount(DistributedTest):
    world_size = 1

    def test(self, zero_stage):
        # We verify trhee conditions:
        # 1. global_steps starts at 0
        # 2. All subgroups have the same step count
        # 3. The global step count is the same as the step count of the first subgroup

        # force all params to be partitioned by forcing threshold=0
        config_dict = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": 2,
            "steps_per_print": 1,
            "zero_optimization": {
                "stage": zero_stage,
                "stage3_param_persistence_threshold": 0,
                "sub_group_size": 4,
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3
                }
            },
        }
        if get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}
        elif get_accelerator().is_fp16_supported():
            config_dict["fp16"] = {"enabled": True, "initial_scale_power": 8}
        hidden_dim = 4

        model = SimpleModel(hidden_dim=hidden_dim, nlayers=12)
        model, optimizer, _, _ = deepspeed.initialize(config=config_dict,
                                                      model=model,
                                                      model_parameters=model.parameters())
        data_loader = random_dataloader(model=model, total_samples=16, hidden_dim=hidden_dim, device=model.device)

        assert model.global_steps == 0

        for batch in data_loader:
            loss = model(batch[0], batch[1])
            model.backward(loss)

            is_gradient_accumulation_boundary = model.is_gradient_accumulation_boundary()
            model.step()

            if is_gradient_accumulation_boundary:
                step_counts = []

                if zero_stage == 3:
                    for sub_group_id, _ in enumerate(optimizer.fp16_groups):
                        fp32_param = optimizer.fp32_partitioned_groups_flat[sub_group_id]
                        state = optimizer.optimizer.state[fp32_param]
                        step_counts.append(state["step"])
                elif zero_stage == 1 or zero_stage == 2:
                    for param_group in optimizer.optimizer.param_groups:
                        for param in param_group["params"]:
                            state = optimizer.optimizer.state[param]
                            step_counts.append(state["step"])

                assert all(step == step_counts[0] for step in step_counts)
                assert model.global_steps == step_counts[0]

        model.destroy()


@pytest.mark.parametrize("zero_stage", [1, 2, 3])
class TestZeroFrozenWeights(DistributedTest):
    world_size = 2

    def test(self, zero_stage):
        config_dict = {
            "train_batch_size": 4,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-4
                }
            },
            "zero_optimization": {
                "stage": zero_stage
            },
        }
        if get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}
        elif get_accelerator().is_fp16_supported():
            config_dict["fp16"] = {"enabled": True}
        hidden_dim = 10

        class MyModel(torch.nn.Module):

            def __init__(self, hidden_dim):
                super(MyModel, self).__init__()
                self.l1 = torch.nn.Linear(hidden_dim, hidden_dim)
                self.l2 = torch.nn.Linear(hidden_dim, hidden_dim)
                self.act = torch.nn.ReLU()
                self.cel = torch.nn.CrossEntropyLoss()

                # freeze one fc
                self.l2.weight.requires_grad = False
                self.l2.bias.requires_grad = False

            def forward(self, x, y):
                x = self.l1(x)
                x = self.act(x)
                x = self.l2(x)
                loss = self.cel(x, y)
                val = (x, loss)
                return val

        with deepspeed.zero.Init(config_dict_or_path=config_dict, enabled=zero_stage == 3):
            model = MyModel(hidden_dim)

        model, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)
        data_loader = random_dataloader(model=model, total_samples=50, hidden_dim=hidden_dim, device=model.device)
        dist.barrier()
        for n, batch in enumerate(data_loader):
            loss = model(batch[0], batch[1])
            loss = loss[1]
            model.backward(loss)
            model.step()

        model.destroy()


@pytest.mark.parametrize("force_ds_optim", [True, False])
class TestZeroOffloadOptim(DistributedTest):
    world_size = 1

    def test(self, force_ds_optim):
        config_dict = {
            "train_batch_size": 4,
            "gradient_accumulation_steps": 2,
            "steps_per_print": 1,
            "zero_optimization": {
                "stage": 1,
                "offload_optimizer": {
                    "device": "cpu"
                }
            },
            "zero_force_ds_cpu_optimizer": force_ds_optim,
        }
        if get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}
        elif get_accelerator().is_fp16_supported():
            config_dict["fp16"] = {"enabled": True}
        hidden_dim = 10

        model = SimpleModel(hidden_dim)

        optimizer = torch.optim.Adam(model.parameters())

        if force_ds_optim:
            with pytest.raises(ZeRORuntimeException):
                model, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config_dict)
        else:
            model, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config_dict)


def test_zero3_failed_master_copy_preserves_original_error(monkeypatch):
    from deepspeed.runtime.zero.stage3 import DeepSpeedZeroOptimizer_Stage3

    # Under memory pressure, creating a completion event can itself fail and hide the original copy error.
    def unavailable_event(self):
        raise MemoryError("cannot allocate completion event")

    monkeypatch.setattr(type(get_accelerator()), "Event", unavailable_event)
    with pytest.raises(RuntimeError):
        DeepSpeedZeroOptimizer_Stage3._copy_pinned_master_to_device(None, torch.empty(2), torch.ones(3))


@pytest.mark.skipif(not get_accelerator().is_bf16_supported(), reason="bf16 is not supported on this accelerator")
@pytest.mark.parametrize("ratio", [1.0, 0.5])
class TestZero3OffloadPinnedCopyBack(DistributedTest):
    """With pin_memory, the CPU master partitions are pinned, as in ZeRO-1/2, and the updated masters must reach the
    device with the same values as the direct copy from pageable memory (pin_memory False): the parameters after
    training are compared bitwise. The pinned run must actually go through the pinned copy, or the test would compare
    the direct copy with itself."""
    world_size = 2

    def _train(self, pin_memory, ratio):
        hidden_dim = 256
        config_dict = {
            "train_micro_batch_size_per_gpu": 2,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3
                }
            },
            "bf16": {
                "enabled": True
            },
            "zero_optimization": {
                "stage": 3,
                "sub_group_size": 20000,
                "offload_optimizer": {
                    "device": "cpu",
                    "pin_memory": pin_memory,
                    "ratio": ratio
                }
            },
        }
        torch.manual_seed(0)
        model = SimpleModel(hidden_dim, nlayers=4)
        model, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)
        optimizer = model.optimizer
        cpu_masters = [m for m in optimizer.fp32_partitioned_groups_flat if m.device.type == "cpu" and m.numel() > 0]
        pinned_masters = sum(get_accelerator().is_pinned(m) for m in cpu_masters)
        pinned_copies = []
        copy_pinned_master = optimizer._copy_pinned_master_to_device

        def counting_copy(dst, src):
            pinned_copies.append(src.numel())
            copy_pinned_master(dst, src)

        optimizer._copy_pinned_master_to_device = counting_copy
        # This test covers the copy above; the bf16 copy written by DeepSpeedCPUAdam is TestZero3CpuAdamCopyBack's.
        optimizer._can_copy_back_from_cpu_adam = lambda sub_group_id: False
        torch.manual_seed(1)
        data_loader = random_dataloader(model=model,
                                        total_samples=6,
                                        hidden_dim=hidden_dim,
                                        device=model.device,
                                        dtype=torch.bfloat16)
        for batch in data_loader:
            loss = model(batch[0], batch[1])
            model.backward(loss)
            model.step()
        params = []
        for p in model.module.parameters():
            with deepspeed.zero.GatheredParameters([p]):
                params.append(p.detach().clone().cpu())
        return params, len(cpu_masters), pinned_masters, len(pinned_copies)

    def test(self, ratio):
        if get_accelerator().device_name() == "cpu":
            pytest.skip("optimizer offload copies the master weights back to an accelerator; on the CPU accelerator "
                        "they never leave the host")
        direct, direct_cpu_masters, direct_pinned, direct_copies = self._train(pin_memory=False, ratio=ratio)
        pinned, pinned_cpu_masters, pinned_pinned, pinned_copies = self._train(pin_memory=True, ratio=ratio)
        assert direct_cpu_masters > 0 and direct_pinned == 0 and direct_copies == 0
        assert pinned_cpu_masters > 0 and pinned_pinned == pinned_cpu_masters and pinned_copies > 0
        assert len(direct) == len(pinned)
        for a, b in zip(direct, pinned):
            assert torch.equal(a, b)


@pytest.mark.skipif(not get_accelerator().is_bf16_supported(), reason="bf16 is not supported on this accelerator")
class TestZero3AutocastSharesMasterWeights(DistributedTest):
    """With torch autocast and no bf16 / fp16 section, the model keeps its weights in float32, the master dtype, so
    ZeRO-3 without optimizer offload must use each partition as its own master copy (_create_fp32_partitions) instead
    of keeping a second float32 copy. The check compares the partition's torch.device with the optimizer's device
    name. (With "bf16": {"enabled": true} as well, the partitions are bf16 and this branch is not taken.)"""
    world_size = 2

    def test(self):
        hidden_dim = 64
        config_dict = {
            "train_micro_batch_size_per_gpu": 2,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3
                }
            },
            "torch_autocast": {
                "enabled": True,
                "dtype": "bfloat16"
            },
            "zero_optimization": {
                "stage": 3
            },
        }
        torch.manual_seed(0)
        model = SimpleModel(hidden_dim, nlayers=2)
        model, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)
        optimizer = model.optimizer
        partitions = [p for p in optimizer.fp16_partitioned_groups_flat if p is not None]
        assert partitions and all(p.dtype == torch.float32 for p in partitions)
        for model_partition, master in zip(optimizer.fp16_partitioned_groups_flat,
                                           optimizer.fp32_partitioned_groups_flat):
            assert master is model_partition
        data_loader = random_dataloader(model=model,
                                        total_samples=4,
                                        hidden_dim=hidden_dim,
                                        device=model.device,
                                        dtype=torch.float32)
        for batch in data_loader:
            loss = model(batch[0], batch[1])
            model.backward(loss)
            model.step()


class TestZero3Fp32SharesMasterWeights(DistributedTest):
    """A float32 model with no bf16 / fp16 section is in the master dtype too, so ZeRO-3 without optimizer offload
    uses each partition as its own master copy, and training must match torch.optim.Adam on an unsharded copy."""
    world_size = 2

    def test(self):
        hidden_dim = 64
        config_dict = {
            "train_micro_batch_size_per_gpu": 2,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-2
                }
            },
            "zero_optimization": {
                "stage": 3
            },
            # The reference does not clip; DeepSpeed clips the global gradient norm to 1.0 by default.
            "gradient_clipping": 0.0,
        }
        torch.manual_seed(0)
        model = SimpleModel(hidden_dim, nlayers=2)
        device = get_accelerator().current_device_name()
        reference = deepcopy(model).to(device)
        reference_optimizer = torch.optim.Adam(reference.parameters(), lr=1e-2)
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)
        optimizer = engine.optimizer
        for model_partition, master in zip(optimizer.fp16_partitioned_groups_flat,
                                           optimizer.fp32_partitioned_groups_flat):
            assert master is model_partition

        for step in range(3):
            # The same batch on every rank, so the averaged gradient is the reference's.
            generator = torch.Generator().manual_seed(100 + step)
            x = torch.randn(2, hidden_dim, generator=generator).to(device)
            y = torch.randint(0, hidden_dim, (2, ), generator=generator).to(device)
            loss = engine(x, y)
            engine.backward(loss)
            engine.step()
            reference_loss = reference(x, y)
            reference_loss.backward()
            reference_optimizer.step()
            reference_optimizer.zero_grad()
            torch.testing.assert_close(loss, reference_loss, rtol=1e-5, atol=1e-6)

        for param, reference_param in zip(engine.module.parameters(), reference.parameters()):
            torch.testing.assert_close(safe_get_full_fp32_param(param), reference_param, rtol=1e-5, atol=1e-6)


class _SometimesUsedLayerModel(Module):
    """SimpleModel's loss over a few layers, plus one layer that runs only while ``use_extra`` is set."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.linears = ModuleList([Linear(hidden_dim, hidden_dim) for _ in range(3)])
        self.extra = Linear(hidden_dim, hidden_dim)
        self.use_extra = True
        self.cross_entropy_loss = torch.nn.CrossEntropyLoss()

    def forward(self, x, y):
        for layer in self.linears:
            x = layer(x)
        if self.use_extra:
            x = self.extra(x)
        return self.cross_entropy_loss(x, y)


def _train_zero3_cpu_offload(ratio,
                             clip,
                             pin_memory=True,
                             dtype="bf16",
                             piece_numel=None,
                             patch=None,
                             sometimes_used_layer=False,
                             overflow_first_step=False):
    """3 steps of ZeRO-3 with the optimizer offloaded to the CPU (sub-groups much smaller than the model);
    ``patch(optimizer)`` runs after initialization. With ``sometimes_used_layer``, one layer runs only in the first step.
    With ``overflow_first_step``, the first loss is multiplied by inf. Returns (parameters after training, their
    gradients as safe_get_full_grad reads them after the last step, engine)."""
    hidden_dim = 256
    config_dict = {
        "train_micro_batch_size_per_gpu": 2,
        "gradient_clipping": clip,
        "optimizer": {
            "type": "Adam",
            "params": {
                "lr": 1e-3
            }
        },
        "zero_optimization": {
            "stage": 3,
            "sub_group_size": 20000,
            "offload_optimizer": {
                "device": "cpu",
                "pin_memory": pin_memory,
                "ratio": ratio
            }
        },
    }
    if dtype == "bf16":
        config_dict["bf16"] = {"enabled": True}
    else:
        config_dict["fp16"] = {"enabled": True, "initial_scale_power": 8, "hysteresis": 1}
    torch.manual_seed(0)
    model = _SometimesUsedLayerModel(hidden_dim) if sometimes_used_layer else SimpleModel(hidden_dim, nlayers=4)
    model, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)
    if piece_numel is not None:
        model.optimizer._cpu_adam_copy_piece_numel = piece_numel
    if patch is not None:
        patch(model.optimizer)
    torch.manual_seed(1)
    data_loader = random_dataloader(model=model,
                                    total_samples=6,
                                    hidden_dim=hidden_dim,
                                    device=model.device,
                                    dtype=torch.bfloat16 if dtype == "bf16" else torch.half)
    for step, batch in enumerate(data_loader):
        if sometimes_used_layer:
            model.module.use_extra = step == 0
        loss = model(batch[0], batch[1])
        if overflow_first_step and step == 0:
            loss = loss * float("inf")
        model.backward(loss)
        model.step()
    params = []
    for p in model.module.parameters():
        with deepspeed.zero.GatheredParameters([p]):
            params.append(p.detach().clone().cpu())
    grads = [safe_get_full_grad(p).detach().clone().cpu() for p in model.module.parameters()]
    return params, grads, model


def _scale_gradients_in_place(optimizer):
    """The reference: every sub-group's gradients are scaled in place before a plain CPU Adam step."""
    optimizer._grad_scale_for_cpu_adam = lambda sub_group_id, total_norm: None


def _record_grad_scales(factors):

    def patch(optimizer):
        original = optimizer._grad_scale_for_cpu_adam

        def wrapped(sub_group_id, total_norm):
            factor = original(sub_group_id, total_norm)
            factors.append(factor)
            return factor

        optimizer._grad_scale_for_cpu_adam = wrapped

    return patch


@pytest.mark.skipif(not get_accelerator().is_bf16_supported(), reason="bf16 is not supported on this accelerator")
@pytest.mark.parametrize("ratio", [1.0, 0.5])
@pytest.mark.parametrize("clip", [1e-3, 1e6])
@pytest.mark.parametrize("pin_memory", [True, False])
class TestZero3CpuAdamGradScale(DistributedTest):
    """For CPU sub-groups, ZeRO-3 passes the clipping factor to DeepSpeedCPUAdam, which applies it while loading each
    gradient, instead of multiplying the CPU gradients in place first. The same float multiply, so the parameters after
    training, and the gradients read after the last step, must be bitwise equal to the in-place path. Clip 1e-3 clips
    every step (factor below 1); clip 1e6 never does (factor 1)."""
    world_size = 2

    def test(self, ratio, clip, pin_memory):
        factors = []
        separate, separate_grads, _ = _train_zero3_cpu_offload(ratio,
                                                               clip,
                                                               pin_memory=pin_memory,
                                                               patch=_scale_gradients_in_place)
        fused, fused_grads, _ = _train_zero3_cpu_offload(ratio,
                                                         clip,
                                                         pin_memory=pin_memory,
                                                         patch=_record_grad_scales(factors))
        used = [f for f in factors if f is not None]
        assert used, "no sub-group took the fused path"
        assert all(f < 1.0 for f in used) if clip < 1.0 else all(f == 1.0 for f in used)
        assert len(separate) == len(fused)
        for a, b in zip(separate + separate_grads, fused + fused_grads):
            assert torch.equal(a, b)


@pytest.mark.skipif(not get_accelerator().is_bf16_supported(), reason="bf16 is not supported on this accelerator")
@pytest.mark.parametrize("ratio", [1.0, 0.5])
class TestZero3CpuAdamCopyBack(DistributedTest):
    """For CPU sub-groups with pinned memory, one DeepSpeedCPUAdam pass updates the fp32 parameters and writes their
    bfloat16 copy into two pinned buffers that are copied to the device piece by piece, instead of an Adam pass followed
    by copying the fp32 master to the device and casting it there. The parameters after training must be bitwise equal
    to the separate passes. Pieces much smaller than a sub-group reuse both buffers many times per step."""
    world_size = 2

    def test(self, ratio):
        if get_accelerator().device_name() == "cpu":
            pytest.skip("on the CPU accelerator the partitions never leave the host, so there is nothing to copy back")
        calls = []

        def record(optimizer):
            original = optimizer._cpu_adam_step_and_copy_back

            def wrapped(sub_group_id, grad_scale):
                calls.append(sub_group_id)
                return original(sub_group_id, grad_scale)

            optimizer._cpu_adam_step_and_copy_back = wrapped

        separate, _, _ = _train_zero3_cpu_offload(ratio, 1e-3, piece_numel=1000, patch=_scale_gradients_in_place)
        fused, _, _ = _train_zero3_cpu_offload(ratio, 1e-3, piece_numel=1000, patch=record)
        assert calls, "no sub-group took the fused copy-back path"
        assert len(separate) == len(fused)
        for a, b in zip(separate, fused):
            assert torch.equal(a, b)


@pytest.mark.skipif(not get_accelerator().is_bf16_supported(), reason="bf16 is not supported on this accelerator")
@pytest.mark.parametrize("pin_memory", [True, False])
class TestZero3CpuAdamUnusedLayer(DistributedTest):
    """A layer used only in the first step: its offloaded gradient is not overwritten afterwards, the optimizer reads
    it again in every later step, and the in-place path multiplies it by every step's factor. With every sub-group on
    the fused path, the parameters after training, and the gradients read after the last step, must be bitwise equal
    to the in-place path."""
    world_size = 2

    def test(self, pin_memory):
        factors = []
        separate, separate_grads, _ = _train_zero3_cpu_offload(1.0,
                                                               1e-3,
                                                               pin_memory=pin_memory,
                                                               patch=_scale_gradients_in_place,
                                                               sometimes_used_layer=True)
        fused, fused_grads, _ = _train_zero3_cpu_offload(1.0,
                                                         1e-3,
                                                         pin_memory=pin_memory,
                                                         patch=_record_grad_scales(factors),
                                                         sometimes_used_layer=True)
        assert factors and all(f is not None for f in factors), "a sub-group did not take the fused path"
        assert len(separate) == len(fused)
        for a, b in zip(separate + separate_grads, fused + fused_grads):
            assert torch.equal(a, b)


@pytest.mark.skipif(not get_accelerator().is_fp16_supported(), reason="fp16 is not supported on this accelerator")
class TestZero3CpuAdamFp16Overflow(DistributedTest):
    """fp16 with a dynamic loss scale and an overflow in the first step: the step is skipped and the loss scale lowered
    on both paths, and the later fused steps (the factor includes the loss scale) match the in-place path bitwise."""
    world_size = 2

    def test(self):
        factors = []
        separate, _, separate_engine = _train_zero3_cpu_offload(1.0,
                                                                1.0,
                                                                dtype="fp16",
                                                                patch=_scale_gradients_in_place,
                                                                overflow_first_step=True)
        fused, _, fused_engine = _train_zero3_cpu_offload(1.0,
                                                          1.0,
                                                          dtype="fp16",
                                                          patch=_record_grad_scales(factors),
                                                          overflow_first_step=True)
        assert any(f is not None for f in factors), "no sub-group took the fused path"
        assert fused_engine.skipped_steps == separate_engine.skipped_steps == 1
        assert fused_engine.optimizer.loss_scale == separate_engine.optimizer.loss_scale
        assert fused_engine.optimizer.loss_scale < 2**8
        for a, b in zip(separate, fused):
            assert torch.equal(a, b)


@pytest.mark.parametrize("training", [True, False])
class TestZeroPartitionCache(DistributedTest):
    world_size = 1

    def test_training_partition_cache(self, training):
        hidden_dim = 10
        config_dict = {
            "train_batch_size": 2,
            "zero_optimization": {
                "stage": 3,
                "stage3_param_persistence_threshold": hidden_dim,
            },
        }
        if get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}
        elif get_accelerator().is_fp16_supported():
            config_dict["fp16"] = {"enabled": True, "initial_scale_power": 8}
        if training:
            config_dict["optimizer"] = {"type": "Adam"}

        with deepspeed.zero.Init(config_dict_or_path=config_dict):
            model = SimpleModel(hidden_dim, empty_grad=False)

        model, _, _, _ = deepspeed.initialize(model=model, config=config_dict)

        data_loader = random_dataloader(
            model=model,
            total_samples=6,
            hidden_dim=hidden_dim,
            device=model.device,
        )

        for _, batch in enumerate(data_loader):
            loss = model(batch[0], batch[1])
            if training:
                model.backward(loss)
                model.step()

        persist_param_size = sum([p.numel() for p in model.parameters() if p.ds_persist])

        assert persist_param_size >= sum([p.numel() for p in model.parameters()])

        model.empty_partition_cache()
        assert sum([p.numel() for p in model.parameters()]) == 0

        model.destroy()


class TestZero3RestartTrace(DistributedTest):
    """Ranks in different trace states record the next trace together once each calls restart_trace() (#9098).

    reset_step() compares the ranks' traces, in a collective, only on ranks whose trace is incomplete. So a rank
    without a trace, such as one that has just joined the group, would wait in that collective alone.
    """
    world_size = 2

    def test_matches_training_without_restart(self):
        hidden_dim = 8
        config = {
            "train_micro_batch_size_per_gpu": 2,
            "zero_allow_untested_optimizer": True,
            "zero_optimization": {
                "stage": 3,
                "stage3_param_persistence_threshold": 0,
            },
        }

        def build_engine():
            torch.manual_seed(0)
            model = SimpleModel(hidden_dim)
            engine, _, _, _ = deepspeed.initialize(config=config,
                                                   model=model,
                                                   model_parameters=model.parameters(),
                                                   optimizer=torch.optim.SGD(model.parameters(), lr=0.1))
            return engine

        def train(engine, batches):
            losses = []
            for x, y in batches:
                loss = engine(x, y)
                engine.backward(loss)
                engine.step()
                losses.append(loss.detach())
            return losses

        reference = build_engine()
        batches = list(
            random_dataloader(model=reference,
                              total_samples=12,
                              hidden_dim=hidden_dim,
                              device=reference.device,
                              dtype=torch.float32))
        expected_losses = train(reference, batches)
        expected_params = [safe_get_full_fp32_param(p).clone() for p in reference.module.parameters()]
        reference.destroy()

        engine = build_engine()
        coordinator = engine.optimizer.parameter_offload.get_param_coordinator()
        losses = train(engine, batches[:3])
        assert coordinator.is_complete_trace()
        # Rank 1 alone drops its trace, so the ranks are now in different trace states.
        if dist.get_rank() == 1:
            coordinator.restart_trace()
        # Then every rank restarts. On rank 1 the trace is already invalid, which must not raise.
        coordinator.restart_trace()
        assert coordinator.is_invalid_trace()
        losses += train(engine, batches[3:])
        assert coordinator.is_complete_trace()

        # The trace only decides when parameters are fetched and released, so training must not change at all.
        for actual, expected in zip(losses, expected_losses):
            torch_assert_equal(actual, expected)
        for param, expected in zip(engine.module.parameters(), expected_params):
            torch_assert_equal(safe_get_full_fp32_param(param), expected)
        engine.destroy()


@pytest.mark.parametrize("use_client_optimizer", [True, False])
@pytest.mark.parametrize("empty_weight_group", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
class TestEmptyParameterGroup(DistributedTest):
    world_size = 1

    def test_empty_param_groups(self, dtype, use_client_optimizer, empty_weight_group):
        if dtype == torch.float16 and not get_accelerator().is_fp16_supported():
            pytest.skip("fp16 is not supported")
        model = SimpleModel(hidden_dim=4, nlayers=4)
        param_groups = [
            {
                "params": [] if empty_weight_group else [l.weight for l in model.linears],
                "weight_decay": 0.01,
            },
            {
                "params": [l.bias for l in model.linears] if empty_weight_group else [],
                "weight_decay": 0.0
            },
        ]

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "steps_per_print": 1,
            "zero_optimization": {
                "stage": 3,
                "stage3_param_persistence_threshold": 0,
            },
            "fp16": {
                "enabled": dtype == torch.float16,
            },
            "bf16": {
                "enabled": dtype == torch.bfloat16
            }
        }

        if use_client_optimizer:
            optimizer = torch.optim.AdamW(param_groups, lr=0.1)
            model_parameters = model.parameters()
        else:
            config_dict["optimizer"] = {"type": "adamw"}
            optimizer = None
            model_parameters = param_groups

        model, _, _, _ = deepspeed.initialize(
            model=model,
            model_parameters=model_parameters,
            optimizer=optimizer,
            config=config_dict,
        )

        model.destroy()


class TestZero3SwitchModes(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize("prefetch_ratio", [0.0, 0.5, 1.0])
    def test(self, prefetch_ratio, zero_stage=3):

        hidden_dim = 10
        model = SimpleModel(hidden_dim)

        prefetch_bucket_size = int(sum([p.numel() for p in model.parameters(recurse=True)]) * prefetch_ratio)
        config_dict = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": 2,
            "zero_optimization": {
                "stage": zero_stage,
                "stage3_prefetch_bucket_size": prefetch_bucket_size
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3
                }
            },
        }
        if get_accelerator().is_bf16_supported():
            config_dict["bf16"] = {"enabled": True}
        elif get_accelerator().is_fp16_supported():
            config_dict["fp16"] = {"enabled": True, "initial_scale_power": 8}

        model, _, _, _ = deepspeed.initialize(config=config_dict, model=model, model_parameters=model.parameters())
        data_loader = random_dataloader(model=model, total_samples=16, hidden_dim=hidden_dim, device=model.device)

        for _ in range(3):
            model.train()
            for batch in data_loader:
                loss = model(batch[0], batch[1])
                model.backward(loss)
                model.step()

            model.eval()
            with torch.no_grad():
                for batch in data_loader:
                    loss = model(batch[0], batch[1])

        model.destroy()


# Avoid overwriting client module id
# https://github.com/deepspeedai/DeepSpeed/issues/6772
class TestZero3ClientModuleID(DistributedTest):
    world_size = 2

    def test_client_module_id(self):
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
            },
            "zero_optimization": {
                "stage": 3
            },
        }

        class MyModel(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.id = 3  # ID arbitrary client usage, e.g. GPU placement
                self.fc = Linear(128, 128)

            def forward(self, x):
                return self.fc(x)

        model = MyModel()
        pre_init_m_id = model.id
        model, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)
        post_init_m_id = model.id
        assert pre_init_m_id == post_init_m_id
        model.destroy()


# Training loops that re-initialize DeepSpeed for the same model (e.g. every epoch) need every destroyed
# engine to be reclaimable without disturbing the engine that replaced it.
# https://github.com/deepspeedai/DeepSpeed/issues/7204
class TestDestroyReleasesEngine(DistributedTest):
    world_size = 1

    @pytest.mark.parametrize(
        "zero_stage, offload, grad_accum_dtype",
        [
            (1, False, None),
            (2, False, None),
            (3, False, None),
            (1, True, None),
            (2, True, None),
            (3, True, None),
            # With bf16 parameters, this selects BF16_Optimizer.
            (1, False, "fp32"),
        ])
    def test(self, zero_stage, offload, grad_accum_dtype):
        zero_config = {"stage": zero_stage}
        if offload:
            zero_config["offload_optimizer"] = {"device": "cpu"}
            if zero_stage == 3:
                zero_config["offload_param"] = {"device": "cpu"}
        config_dict = {
            "train_micro_batch_size_per_gpu": 2,
            "zero_optimization": zero_config,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3,
                    "torch_adam": True
                }
            },
        }
        if grad_accum_dtype is not None:
            config_dict["data_types"] = {"grad_accum_dtype": grad_accum_dtype}
        dtype = preferred_dtype()
        if dtype == torch.bfloat16:
            config_dict["bf16"] = {"enabled": True}
        elif dtype == torch.float16:
            config_dict["fp16"] = {"enabled": True, "initial_scale_power": 8}
        hidden_dim = 16
        model = SimpleModel(hidden_dim=hidden_dim)
        engine, optimizer, _, _ = deepspeed.initialize(config=config_dict,
                                                       model=model,
                                                       model_parameters=model.parameters())
        data_loader = random_dataloader(model=engine,
                                        total_samples=8,
                                        hidden_dim=hidden_dim,
                                        device=engine.device,
                                        dtype=dtype)
        for batch in data_loader:
            loss = engine(batch[0], batch[1])
            engine.backward(loss)
            engine.step()
        engine.destroy()

        engine_ref = weakref.ref(engine)
        optimizer_ref = weakref.ref(optimizer)
        # BF16_Optimizer gives each parameter a view of its fp32 gradient buffer. Compare storages: a view keeps
        # the buffer's storage alive even after the buffer's own tensor object has been collected.
        grad_buffer_storages = {
            buffer.untyped_storage().data_ptr()
            for buffer in getattr(optimizer, "fp32_groups_gradients_flat", [])
        }
        del engine, optimizer, data_loader, batch, loss
        gc.collect()
        assert engine_ref() is None, "the kept model still references the destroyed engine"
        assert optimizer_ref() is None, "the kept model still references the destroyed optimizer"
        assert not grad_buffer_storages & self._storages_held_by_params(model), \
            "the kept model still references the destroyed optimizer's gradient buffer"

        # Garbage collection may reclaim a destroyed engine only after the next one has wrapped the model.
        engine, _, _, _ = deepspeed.initialize(config=config_dict, model=model, model_parameters=model.parameters())
        engine.destroy()
        new_engine, _, _, _ = deepspeed.initialize(config=config_dict,
                                                   model=model,
                                                   model_parameters=model.parameters())
        fp32_params = [safe_get_full_fp32_param(p) for p in model.parameters()]
        engine_ref = weakref.ref(engine)
        del engine
        gc.collect()
        assert engine_ref() is None, "the kept model still references the destroyed engine"
        torch_assert_equal([safe_get_full_fp32_param(p) for p in model.parameters()],
                           fp32_params,
                           msg="collecting a destroyed engine changed the engine that replaced it")
        new_engine.destroy()

        model_ref = weakref.ref(model)
        del new_engine, model
        gc.collect()
        assert model_ref() is None, "DeepSpeed still references the model after destroy()"

    # A helper keeps the loop variables out of the test: a leftover ZeRO-3 parameter would keep the model alive.
    def _storages_held_by_params(self, model):
        storages = set()
        for param in model.parameters():
            for value in [param.grad, *vars(param).values()]:
                if torch.is_tensor(value):
                    storages.add(value.untyped_storage().data_ptr())
        return storages


class _SubgroupMPU:
    """An ``mpu`` whose data-parallel group is ``ranks``, a subset of the world, with no model parallelism."""

    def __init__(self, ranks):
        self.ranks = ranks
        self.dp_group = dist.new_group(ranks)
        # new_group is a collective over the world, so every rank creates every rank's own group.
        own_groups = [dist.new_group([rank]) for rank in range(dist.get_world_size())]
        self.mp_group = own_groups[dist.get_rank()]

    def get_model_parallel_rank(self):
        return 0

    def get_model_parallel_world_size(self):
        return 1

    def get_data_parallel_rank(self):
        return self.ranks.index(dist.get_rank())

    def get_data_parallel_world_size(self):
        return len(self.ranks)

    def get_data_parallel_group(self):
        return self.dp_group

    def get_model_parallel_group(self):
        return self.mp_group


class TestZero3OverSubgroup(DistributedTest):
    world_size = 3

    # With sanity checks, every reduced gradient bucket is also checked across the ranks that reduce it.
    @pytest.mark.parametrize("sanity_checks", [False, True])
    def test(self, sanity_checks):
        # ZeRO-3 over ranks 1-2 of a world of three; rank 0 holds no engine. A barrier or a rank-agreement check over
        # the world would wait for rank 0, and one that broadcasts from global rank 0 would never get its data.
        trainer_ranks = [1, 2]
        mpu = _SubgroupMPU(trainer_ranks)
        # Rank 0 waits for the trainers in a group of its own, so it cannot stand in for a world barrier of theirs.
        everyone = dist.new_group(list(range(dist.get_world_size())))
        try:
            if dist.get_rank() in trainer_ranks:
                self._train_like_plain_torch(mpu, sanity_checks)
        finally:
            dist.barrier(group=everyone)

    def _train_like_plain_torch(self, mpu, sanity_checks):
        # Oracle: the same model under plain torch SGD. Both trainer ranks see the same batch, so the gradient ZeRO
        # averages over the subgroup is the reference's. SGD, because its update is linear in the gradient: Adam
        # turns a rounding difference in a near-zero gradient into a difference of the size of the learning rate.
        hidden_dim = 16
        device = get_accelerator().current_device_name()
        torch.manual_seed(1234)
        model = SimpleModel(hidden_dim, nlayers=2)
        reference = deepcopy(model).to(device)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
        config_dict = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_clipping": 0.0,  # on by default; the reference does not clip
            "zero_allow_untested_optimizer": True,
            "zero_optimization": {
                "stage": 3,
                "stage3_param_persistence_threshold": 0,
                "enable_sanity_checks": sanity_checks
            }
        }
        engine, _, _, _ = deepspeed.initialize(config=config_dict,
                                               model=model,
                                               model_parameters=model.parameters(),
                                               optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
                                               mpu=mpu)
        x = torch.randn(2, hidden_dim, generator=torch.Generator().manual_seed(7)).to(device)
        y = torch.tensor([3, 5], device=device)
        for _ in range(3):
            loss = engine(x, y)
            engine.backward(loss)
            engine.step()
            reference_optimizer.zero_grad()
            reference(x, y).backward()
            reference_optimizer.step()

        for param, expected in zip(model.parameters(), reference.parameters()):
            with deepspeed.zero.GatheredParameters([param]):
                torch.testing.assert_close(param.data, expected.data, rtol=1e-4, atol=1e-6)
        engine.destroy()
