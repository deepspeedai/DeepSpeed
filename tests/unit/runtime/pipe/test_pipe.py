# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import copy
import torch.nn as nn
import pytest

import torch

import deepspeed
import deepspeed.comm as dist
from deepspeed.runtime.pipe.topology import PipeDataParallelTopology
from deepspeed.runtime.pipe.module import PipelineModule
from deepspeed.utils import RepeatingLoader
from unit.alexnet_model import AlexNetPipe, train_cifar
from unit.common import DistributedTest
from unit.util import skip_on_arch, no_child_process_in_deepspeed_io

PipeTopo = PipeDataParallelTopology

config_dict = {
    "train_batch_size": 4,
    "grandient_accumulation_steps": 1,
    "steps_per_print": 20,
    "optimizer": {
        "type": "Adam",
        "params": {
            "lr": 0.001,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 3e-7
        }
    },
    "zero_optimization": {
        "stage": 0
    },
    "fp16": {
        "enabled": False
    },
    "pipeline": {
        "seed_layers": True,
        "activation_checkpoint_interval": 1
    }
}


def rel_diff(A, B):
    return abs(A - B) / abs(A)


class PassThroughTarget(nn.Module):

    def __init__(self, hidden_size):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)

    def forward(self, inputs):
        hidden, target = inputs
        return self.linear(hidden), target


class ConsumeTarget(nn.Module):

    def __init__(self, hidden_size):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)
        self.target_requires_grad = []

    def forward(self, inputs):
        hidden, target = inputs
        self.target_requires_grad.append(target.requires_grad)
        return torch.nn.functional.mse_loss(self.linear(hidden), target)


@pytest.mark.parametrize("dynamic_shape", [False, True])
class TestPipeRequiresGradMetadata(DistributedTest):
    world_size = 2
    backend = "gloo"

    def test_non_grad_float_survives_pipeline_boundary(self, dynamic_shape):
        hidden_size = 4
        config = {
            "train_batch_size": 2,
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": 1,
            "optimizer": {
                "type": "SGD",
                "params": {
                    "lr": 0.1
                }
            },
            "pipeline": {
                "activation_checkpoint_interval": 0
            },
        }
        model = PipelineModule(layers=[PassThroughTarget(hidden_size),
                                       ConsumeTarget(hidden_size)],
                               num_stages=2,
                               dynamic_shape=dynamic_shape)
        engine, _, _, _ = deepspeed.initialize(config=config, model=model, model_parameters=model.parameters())
        batch = ((torch.randn(2, hidden_size), torch.randn(2, hidden_size)), torch.zeros(1))
        data_iter = RepeatingLoader([batch])

        def assert_target_does_not_require_grad():
            observed = torch.zeros(1, dtype=torch.int32, device=engine.device)
            if engine.is_last_stage():
                consumer = next(layer for layer in engine.module.forward_funcs if isinstance(layer, ConsumeTarget))
                observed.fill_(consumer.target_requires_grad[-1])
            dist.broadcast(observed, src=1)
            assert observed.item() == 0

        engine.eval_batch(data_iter=data_iter)
        assert_target_does_not_require_grad()

        engine.module.train()
        engine.set_dataiterator(data_iter)
        for _ in range(2):
            engine.train_batch()
            assert_target_does_not_require_grad()


class TestPipeGradientAccumulationScaling(DistributedTest):
    world_size = 2

    def test_gradients_are_scaled_once(self):
        gas = 2
        learning_rate = 0.1
        config = {
            "train_batch_size": gas,
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": gas,
            "gradient_clipping": 0.0,
            "optimizer": {
                "type": "SGD",
                "params": {
                    "lr": learning_rate
                }
            },
            "zero_allow_untested_optimizer": True,
            "pipeline": {
                "activation_checkpoint_interval": 0
            },
        }

        layers = [nn.Linear(1, 1, bias=False), nn.Linear(1, 1, bias=False)]
        for layer in layers:
            layer.weight.data.fill_(1.0)

        model = PipelineModule(layers=layers, num_stages=2, loss_fn=nn.MSELoss())
        engine, _, _, _ = deepspeed.initialize(config=config, model=model, model_parameters=model.parameters())
        engine.set_dataiterator(RepeatingLoader([(torch.ones(1, 1), torch.zeros(1, 1))]))

        engine.train_batch()

        expected_weight = torch.tensor([[1.0 - 2.0 * learning_rate]], device=engine.device)
        actual_weight = next(engine.module.parameters())
        assert torch.allclose(actual_weight, expected_weight)


class TestPipeLastStageOutputCleanup(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize("gas", [1, 2])
    def test_last_stage_frees_forward_outputs_after_backward(self, gas):
        config = {
            "train_batch_size": gas,
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": gas,
            "gradient_clipping": 0.0,
            "optimizer": {
                "type": "SGD",
                "params": {
                    "lr": 0.1
                }
            },
            "zero_allow_untested_optimizer": True,
            "pipeline": {
                "activation_checkpoint_interval": 0
            },
        }

        layers = [nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False)]
        model = PipelineModule(layers=layers, num_stages=2, loss_fn=nn.MSELoss())
        engine, _, _, _ = deepspeed.initialize(config=config, model=model, model_parameters=model.parameters())
        engine.set_dataiterator(RepeatingLoader([(torch.ones(1, 4), torch.zeros(1, 4))]))

        engine.train_batch()

        if engine.is_last_stage():
            assert all(buf is None for buf in engine.pipe_buffers['outputs'])
            assert all(buf is None for buf in engine.pipe_buffers['output_tensors'])


@pytest.mark.parametrize('topo_config', [
    {
        "num_pp": 1,
        "num_dp": 4
    },
    {
        "num_pp": 2,
        "num_dp": 2
    },
    {
        "num_pp": 4,
        "num_dp": 1
    },
])
class TestPipeCifar10(DistributedTest):
    world_size = 4

    def test_pipe_base(self, topo_config):
        skip_on_arch(min_arch=7)
        topo = PipeTopo(**topo_config)
        steps = 100  # must be >=100

        # Allocate model for consistent initial weights.
        init_net = AlexNetPipe()

        base_net = copy.deepcopy(init_net)
        base_model = PipelineModule(layers=base_net.to_layers(), num_stages=1, loss_fn=nn.CrossEntropyLoss())

        # Train with just data parallelism
        base_losses = train_cifar(base_model, config=config_dict, num_steps=steps, fp16=config_dict['fp16']['enabled'])

        test_net = copy.deepcopy(init_net)
        test_model = PipelineModule(layers=test_net.to_layers(), topology=topo, loss_fn=nn.CrossEntropyLoss())

        test_losses = train_cifar(test_model, config=config_dict, num_steps=steps, fp16=config_dict['fp16']['enabled'])

        abs_diffs = [l0 - l1 for l0, l1 in zip(base_losses, test_losses)]
        rel_diffs = [rel_diff(l0, l1) for l0, l1 in zip(base_losses, test_losses)]
        if dist.get_rank() == 0:
            print(f'abs min={min(abs_diffs)} max={max(abs_diffs)} avg={sum(abs_diffs)/len(abs_diffs)}')
            print(f'rel min={min(rel_diffs)} max={max(rel_diffs)} avg={sum(rel_diffs)/len(rel_diffs)}')
            print(f'first: base={base_losses[0]} test={test_losses[0]} abs={abs_diffs[0]} rel={rel_diffs[0]}')

            for lastX in [1, 10, 100]:
                base_avg = sum(base_losses[-lastX:]) / lastX
                test_avg = sum(test_losses[-lastX:]) / lastX
                print(
                    f'last-{lastX}: base={base_avg} test={test_avg} abs={base_avg - test_avg} rel={rel_diff(base_avg, test_avg)}'
                )

        lastX = 100
        base = base_losses[-lastX:]
        base_avg = sum(base) / len(base)
        test = test_losses[-lastX:]
        test_avg = sum(test) / len(test)
        assert rel_diff(base_avg, test_avg) < 0.05  # Originally 0.03, but seeing instability with AMD results

    # def _check_model_params_equal(self, model1, model2):
    #     for p1, p2 in zip(model1.parameters(), model2.parameters()):
    #         if p1.data.ne(p2.data).sum() > 0:
    #             assert False, f"model params not equal"

    def test_pipe_use_reentrant(self, topo_config):
        skip_on_arch(min_arch=7)

        topo = PipeTopo(**topo_config)
        steps = 100  # must be >=100

        # Allocate model for consistent initial weights.
        init_net = AlexNetPipe()

        # Train with not set use_reentrant, default: True
        base_net = copy.deepcopy(init_net)
        base_model = PipelineModule(layers=base_net.to_layers(), topology=topo, loss_fn=nn.CrossEntropyLoss())
        base_losses = train_cifar(base_model, config=config_dict, num_steps=steps, fp16=config_dict['fp16']['enabled'])

        # Train with set use_reentrant=False, this will use ``non_reentrant_checkpoint``
        test_config_dict = copy.deepcopy(config_dict)
        test_config_dict['pipeline']['use_reentrant'] = False
        test_net = copy.deepcopy(init_net)
        test_model = PipelineModule(layers=test_net.to_layers(), topology=topo, loss_fn=nn.CrossEntropyLoss())
        test_losses = train_cifar(test_model,
                                  config=test_config_dict,
                                  num_steps=steps,
                                  fp16=config_dict['fp16']['enabled'])

        abs_diffs = [l0 - l1 for l0, l1 in zip(base_losses, test_losses)]
        rel_diffs = [rel_diff(l0, l1) for l0, l1 in zip(base_losses, test_losses)]
        if dist.get_rank() == 0:
            print(f'abs min={min(abs_diffs)} max={max(abs_diffs)} avg={sum(abs_diffs)/len(abs_diffs)}')
            print(f'rel min={min(rel_diffs)} max={max(rel_diffs)} avg={sum(rel_diffs)/len(rel_diffs)}')
            print(f'first: base={base_losses[0]} test={test_losses[0]} abs={abs_diffs[0]} rel={rel_diffs[0]}')

            for lastX in [1, 10, 100]:
                base_avg = sum(base_losses[-lastX:]) / lastX
                test_avg = sum(test_losses[-lastX:]) / lastX
                print(
                    f'last-{lastX}: base={base_avg} test={test_avg} abs={base_avg - test_avg} rel={rel_diff(base_avg, test_avg)}'
                )
        lastX = 100
        base = base_losses[-lastX:]
        base_avg = sum(base) / len(base)
        test = test_losses[-lastX:]
        test_avg = sum(test) / len(test)
        assert rel_diff(base_avg, test_avg) < 0.05

        # the following check could passed on higher version docker: nvcr.io/nvidia/pytorch:23.07-py3(torch2.1.0 cuda12.1)
        # Check if models have same weights after training
        # self._check_model_params_equal(base_model, test_model)


class DynamicShapeTestLayer(nn.Module):

    def __init__(self, hidden_size):
        super().__init__()
        self.fc = nn.Linear(hidden_size, hidden_size)
        self.shapes = set()

    def forward(self, x):
        self.shapes.add(x.shape)
        y = self.fc(x)
        return y


class DynamicShapeTestModel(nn.Module):

    def __init__(self, n_layers, hidden_size):
        super().__init__()
        self.layers = nn.ModuleList([DynamicShapeTestLayer(hidden_size) for _ in range(n_layers)])


@pytest.mark.parametrize('topo_config', [
    {
        "num_pp": 1,
        "num_dp": 4
    },
    {
        "num_pp": 2,
        "num_dp": 2
    },
    {
        "num_pp": 4,
        "num_dp": 1
    },
])
class TestPipeDynamicShape(DistributedTest):
    world_size = 4

    def test_pipe_base(self, topo_config):
        """This test checks if the pipeline engine can handle dynamic shapes correctly.
        We pass inputs of different shapes to the pipeline engine.
        """

        n_iter = 10
        n_layers = 4
        n_samples = 1024
        batch_size = 4
        channel_dims = [8, 16, 32, 64]
        hidden_size = 16

        topo = PipeTopo(**topo_config)

        model = DynamicShapeTestModel(n_layers, hidden_size)
        model = PipelineModule(layers=model.layers, topology=topo, loss_fn=nn.MSELoss(), dynamic_shape=True)

        # Each batch has different channel dim but we use the same channel dim in the same batch
        xs = [
            torch.randn(channel_dims[(i // batch_size) % len(channel_dims)], hidden_size, dtype=torch.float32)
            for i in range(n_samples)
        ]
        ys = [torch.randn_like(x) for x in xs]

        class CustomDataset(torch.utils.data.Dataset):

            def __init__(self, xs, ys):
                self.xs = xs
                self.ys = ys

            def __len__(self):
                return len(self.xs)

            def __getitem__(self, idx):
                return self.xs[idx], self.ys[idx]

        dataset = CustomDataset(xs, ys)

        config_dict["train_batch_size"] = batch_size

        with no_child_process_in_deepspeed_io():
            engine, _, _, _ = deepspeed.initialize(config=config_dict,
                                                   model=model,
                                                   model_parameters=[p for p in model.parameters()],
                                                   training_data=dataset)

        for _ in range(n_iter):
            _ = engine.train_batch()

        # Check if all layers have seen different shapes
        for layer in model.modules():
            if isinstance(layer, DynamicShapeTestLayer):
                assert len(layer.shapes) > 1


class TestDualPipeV(DistributedTest):
    world_size = [1, 2, 4]

    @pytest.mark.parametrize("checkpoint_interval", [0, 1])
    def test_matches_sequential_model(self, checkpoint_interval, tmpdir):
        """DualPipeV must give the same loss and weights as the unpartitioned model.
        A checkpoint saved by one engine must restore the same weights in a fresh engine.
        """
        from deepspeed.pipe import DualPipeVModule

        num_ranks = dist.get_world_size()
        micro_batches = 2 * num_ranks + 1
        hidden, lr = 8, 0.1
        config = {
            "train_batch_size": micro_batches,
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": micro_batches,
            "optimizer": {
                "type": "SGD",
                "params": {
                    "lr": lr
                }
            },
            "zero_allow_untested_optimizer": True,
            "pipeline": {
                "activation_checkpoint_interval": checkpoint_interval
            },
        }
        torch.manual_seed(0)
        layers = []
        for _ in range(2 * num_ranks):
            layers += [nn.Linear(hidden, hidden), nn.Tanh()]
        reference = copy.deepcopy(nn.Sequential(*layers))
        data = [(torch.randn(1, hidden), torch.randn(1, hidden)) for _ in range(micro_batches)]
        loss_fn = nn.MSELoss()

        model = DualPipeVModule(layers=layers, num_stages=num_ranks, loss_fn=loss_fn, partition_method='uniform')
        engine, _, _, _ = deepspeed.initialize(config=config, model=model, model_parameters=model.parameters())
        engine.set_dataiterator(RepeatingLoader(data))

        def reference_step():
            losses = []
            for x, y in data:
                loss = loss_fn(reference(x), y)
                (loss / micro_batches).backward()
                losses.append(loss.detach())
            with torch.no_grad():
                for p in reference.parameters():
                    p -= lr * p.grad
                    p.grad = None
            return torch.stack(losses).mean()

        def assert_nothing_retained():
            # Slots are per micro-batch, so anything left over is held until the next step overwrites it.
            for key in ('inputs', 'labels', 'outputs', 'grads', 'losses'):
                assert all(slot is None for slot in engine.pipe_buffers[key]), key

        reference_params = dict(reference.named_parameters())
        for _ in range(2):
            loss = engine.train_batch()
            assert torch.allclose(loss.cpu(), reference_step(), atol=1e-5)
            for name, p in engine.module.named_parameters():
                assert torch.allclose(p.detach().cpu(), reference_params[name], atol=1e-5), name
            assert_nothing_retained()

        # Too few micro-batches must be rejected before the eval iterator replaces the training one.
        with pytest.raises(ValueError):
            engine.eval_batch(iter(data), num_micro_batches=1)
        eval_loss = engine.eval_batch(iter(data))
        with torch.no_grad():
            expected = torch.stack([loss_fn(reference(x), y) for x, y in data]).mean()
        assert torch.allclose(eval_loss.cpu(), expected, atol=1e-5)
        assert_nothing_retained()
        loss = engine.train_batch()
        assert torch.allclose(loss.cpu(), reference_step(), atol=1e-5)

        engine.save_checkpoint(tmpdir)
        torch.manual_seed(1)
        fresh = DualPipeVModule(
            layers=[nn.Linear(hidden, hidden) if isinstance(l, nn.Linear) else nn.Tanh() for l in layers],
            num_stages=num_ranks,
            loss_fn=loss_fn,
            partition_method='uniform')
        fresh_engine, _, _, _ = deepspeed.initialize(config=config, model=fresh, model_parameters=fresh.parameters())
        fresh_engine.load_checkpoint(tmpdir)
        for name, p in fresh_engine.module.named_parameters():
            assert torch.allclose(p.detach().cpu(), reference_params[name], atol=1e-5), name
