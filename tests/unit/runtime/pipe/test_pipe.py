# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import copy
import torch.nn as nn
import pytest

import torch

import deepspeed
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.pipe.topology import PipeDataParallelTopology
from deepspeed.runtime.pipe.module import PipelineModule, TiedLayerSpec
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


class TestPipeTiedWeightGradAccumDtype(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize("dtype, offload_optimizer", [(torch.float16, False), (torch.bfloat16, True)])
    def test_tied_gradients_are_summed_over_stages(self, dtype, offload_optimizer):
        """ZeRO-1 with fp32 accumulation must still add up the gradients of a weight tied across stages."""
        is_fp16 = dtype == torch.float16
        accelerator = get_accelerator()
        if not (accelerator.is_fp16_supported() if is_fp16 else accelerator.is_bf16_supported()):
            pytest.skip(f"{dtype} is not supported on this accelerator")

        gas, lr = 2, 0.1
        config = {
            "train_batch_size": gas,
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": gas,
            "gradient_clipping": 0.0,
            "optimizer": {
                "type": "SGD",
                "params": {
                    "lr": lr
                }
            },
            "fp16": {
                "enabled": is_fp16,
                "loss_scale": 128
            },
            "bf16": {
                "enabled": not is_fp16
            },
            "data_types": {
                "grad_accum_dtype": "fp32"
            },
            "zero_optimization": {
                "stage": 1
            },
            "zero_allow_untested_optimizer": True,
            "zero_force_ds_cpu_optimizer": False,
            "pipeline": {
                "activation_checkpoint_interval": 0
            },
        }
        if offload_optimizer:
            config["zero_optimization"]["offload_optimizer"] = {"device": "cpu"}

        # Older CPU builds of torch have no half-precision MSE kernel.
        def loss_fn(output, label):
            return nn.functional.mse_loss(output.float(), label.float())

        layers = [TiedLayerSpec("tied", nn.Linear, 1, 1, bias=False) for _ in range(2)]
        model = PipelineModule(layers=layers, num_stages=2, loss_fn=loss_fn)
        model.tied_modules["tied"].weight.data.fill_(1.0)
        engine, _, _, _ = deepspeed.initialize(config=config, model=model, model_parameters=model.parameters())
        engine.train_batch(iter([(torch.ones(1, 1, dtype=dtype), torch.zeros(1, 1, dtype=dtype))] * gas))

        # The loss is w**4, so d(loss)/dw is 4 at w = 1 and each stage computes half of it.
        actual_weight = engine.module.tied_modules["tied"].weight.detach().float()
        assert torch.allclose(actual_weight, torch.full_like(actual_weight, 1.0 - 4.0 * lr), atol=1e-2)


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


class TestFrozenPipelineStage(DistributedTest):
    world_size = 3

    @pytest.mark.parametrize("frozen_stages,filter_params,clip,zero_stage", [
        ((0, ), True, 0.0, 0),
        ((0, 1), True, 0.25, 0),
        ((0, ), True, 0.25, 0),
        ((1, ), True, 0.0, 0),
        ((1, 2), True, 0.25, 0),
        ((1, 2), False, 0.25, 0),
        ((), True, 0.0, 0),
        ((1, ), True, 0.25, 1),
        ((), True, 0.25, 1),
    ])
    def test_train_and_resume(self, frozen_stages, filter_params, clip, zero_stage, tmpdir):
        torch.manual_seed(42)
        layers = nn.Sequential(*(nn.Linear(2, 2) for _ in range(self.world_size)))
        for stage in frozen_stages:
            layers[stage].requires_grad_(False)
        gas = 3
        config = {
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": gas,
            "gradient_clipping": clip,
            "zero_optimization": {
                "stage": zero_stage
            },
            "zero_allow_untested_optimizer": True,
            "optimizer": {
                "type": "SGD",
                "params": {
                    "lr": 0.1,
                    "momentum": 0.8
                }
            },
        }

        def scheduler(optimizer):
            return torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)

        def build_engine():
            model = PipelineModule(layers=list(copy.deepcopy(layers)),
                                   num_stages=self.world_size,
                                   partition_method="uniform",
                                   loss_fn=nn.MSELoss())
            params = (p for p in model.parameters() if p.requires_grad) if filter_params else model.parameters()
            # Different stages need not have the same number of active optimizer groups.
            if zero_stage == 1 and model.stage_id == 0:
                params = [{"params": [p]} for p in params]
            return deepspeed.initialize(model=model, model_parameters=params, config=config, lr_scheduler=scheduler)[0]

        engine = build_engine()
        reference = copy.deepcopy(layers).to(engine.device)
        optimizer = torch.optim.SGD(reference.parameters(), lr=0.1, momentum=0.8)
        reference_scheduler = scheduler(optimizer)
        stage = engine.stage_id

        for step in range(3):
            if step == 2:
                engine.save_checkpoint(str(tmpdir), tag="resume")
                engine = build_engine()
                load_path, _ = engine.load_checkpoint(str(tmpdir), tag="resume")
                assert load_path is not None
                assert engine.global_steps == step

            batches = [(torch.tensor([[1.0 + step, 2.0 + i]]), torch.tensor([[3.0, -1.0 - i]])) for i in range(gas)]
            optimizer.zero_grad(set_to_none=True)
            loss = sum(
                nn.functional.mse_loss(reference(x.to(engine.device)), y.to(engine.device)) for x, y in batches) / gas
            loss.backward()
            grads = {}

            def accumulate(name):

                def hook(grad):
                    grads[name] = grads.get(name, 0) + grad.detach()

                return hook

            hooks = [
                p.register_hook(accumulate(name)) for name, p in engine.module.named_parameters() if p.requires_grad
            ]
            actual_loss = engine.train_batch(data_iter=iter(batches))
            for hook in hooks:
                hook.remove()
            for (name, actual), expected in zip(engine.module.named_parameters(), reference[stage].parameters()):
                if expected.grad is None:
                    assert name not in grads and actual.grad is None
                else:
                    torch.testing.assert_close(grads[name], expected.grad)
            if clip:
                expected_norm = nn.utils.clip_grad_norm_(reference.parameters(), clip)
                assert expected_norm > clip
                assert float(engine.get_global_grad_norm()) == pytest.approx(expected_norm.item())
            optimizer.step()
            reference_scheduler.step()

            torch.testing.assert_close(actual_loss, loss.detach())
            for actual, expected in zip(engine.module.parameters(), reference[stage].parameters()):
                torch.testing.assert_close(actual, expected)
            assert engine.global_steps == step + 1
            assert engine.lr_scheduler.last_epoch == reference_scheduler.last_epoch

    @pytest.mark.parametrize("load_optimizer_states", [True, False])
    def test_bf16_projector_update_and_resume(self, tmpdir, load_optimizer_states):
        if not get_accelerator().is_bf16_supported():
            pytest.skip("requires BF16")
        # The first clipped update leaves the FP32 master between two BF16 values.
        lr = 0.12
        layers = [nn.Linear(1, 1, bias=False) for _ in range(self.world_size)]
        for stage, layer in enumerate(layers):
            nn.init.ones_(layer.weight)
            layer.requires_grad_(stage == 0)
        config = {
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": 2,
            "gradient_clipping": 0.5,
            "bf16": {
                "enabled": True
            },
            "optimizer": {
                "type": "SGD",
                "params": {
                    "lr": lr,
                    "momentum": 0.5
                }
            },
        }

        def build_engine():
            model = PipelineModule(list(copy.deepcopy(layers)),
                                   num_stages=self.world_size,
                                   partition_method="uniform",
                                   loss_fn=lambda output, label: output.float().sum())
            trainable = (p for p in model.parameters() if p.requires_grad)
            return deepspeed.initialize(model=model, model_parameters=trainable, config=config)[0]

        engine = build_engine()
        x = torch.ones(1, 1, dtype=torch.bfloat16)
        engine.train_batch(iter([(x, x), (x, x)]))
        engine.save_checkpoint(str(tmpdir), tag="bf16")
        engine = build_engine()
        assert engine.load_checkpoint(str(tmpdir), tag="bf16",
                                      load_optimizer_states=load_optimizer_states)[0] is not None
        engine.train_batch(iter([(x, x), (x, x)]))
        # The second update includes the previous momentum only if optimizer state was restored.
        weight = next(engine.module.parameters())
        expected = 1.0
        if engine.is_first_stage():
            expected -= lr * (0.5 + (0.75 if load_optimizer_states else 0.5))
        torch.testing.assert_close(weight, torch.full_like(weight, expected), rtol=0, atol=0)

    @pytest.mark.parametrize("empty_slot", [None, 0, 1])
    def test_zero_elastic_resume(self, tmpdir, empty_slot):
        layers = [nn.Linear(1, 1, bias=False) for _ in range(self.world_size)]
        for stage, layer in enumerate(layers):
            nn.init.ones_(layer.weight)
            layer.requires_grad_(stage == 0)
        config = {
            "train_micro_batch_size_per_gpu": 1,
            "gradient_clipping": 0.5,
            "zero_optimization": {
                "stage": 1,
                "elastic_checkpoint": True
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 0.125
                }
            },
        }

        def build_engine():
            model = PipelineModule(list(copy.deepcopy(layers)),
                                   num_stages=self.world_size,
                                   partition_method="uniform",
                                   loss_fn=lambda output, label: output.sum())
            # Exercise both filtered groups and an explicit empty slot next to frozen parameters.
            params = list(model.parameters())
            if empty_slot != 1:
                params = [p for p in params if p.requires_grad]
            groups = [{"params": params}]
            if empty_slot is not None:
                groups.insert(empty_slot, {"params": []})
            return deepspeed.initialize(model=model, model_parameters=groups, config=config)[0]

        engine = build_engine()
        x = torch.ones(1, 1)
        engine.train_batch(iter([(x, x)]))
        engine.save_checkpoint(str(tmpdir), tag="elastic")
        # Reversing the gradient makes the next update depend on the saved Adam moments.
        engine.train_batch(iter([(-x, x)]))
        expected = next(engine.module.parameters()).detach().clone()
        engine = build_engine()
        assert engine.load_checkpoint(str(tmpdir), tag="elastic")[0] is not None
        engine.train_batch(iter([(-x, x)]))
        if engine.is_first_stage():
            assert expected.item() < 1.0
        else:
            assert expected.item() == 1.0
        torch.testing.assert_close(next(engine.module.parameters()), expected)


class TestPipelineCheckpointGroups(DistributedTest):
    world_size = 2

    def _build(self,
               *,
               layout="spaced",
               zero=0,
               bf16=False,
               elastic=False,
               mismatch=False,
               lr_scheduler=None,
               optimizer=None,
               use_sgd=False):
        layers = [nn.Linear(2, 2), nn.Linear(2, 2)]
        model = PipelineModule(layers,
                               num_stages=self.world_size,
                               partition_method="uniform",
                               loss_fn=lambda output, label: output.float().sum())
        weight, bias = model.parameters()
        groups = [{"params": [weight], "lr": 0.03}, {"params": [bias], "lr": 0.07}]
        if mismatch and dist.get_rank() == 1:
            groups = [{"params": [weight, bias]}]
        if layout == "shifted":
            groups = [groups[0], {"params": []}, groups[1], {"params": []}]
        elif layout == "spaced":
            groups = [{"params": []}, groups[0], {"params": []}, *groups[1:]]
        config = {
            "train_micro_batch_size_per_gpu": 1,
            "gradient_clipping": 0.0,
            "bf16": {
                "enabled": bf16
            },
            "zero_optimization": {
                "stage": zero,
                "elastic_checkpoint": elastic
            },
            "zero_allow_untested_optimizer": True,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 0.01,
                    "torch_adam": True
                }
            } if elastic and not use_sgd else {
                "type": "SGD",
                "params": {
                    "lr": 0.01,
                    "momentum": 0.8
                }
            },
        }

        def scheduler(optimizer):
            return torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)

        return deepspeed.initialize(model=model,
                                    model_parameters=groups,
                                    config=config,
                                    optimizer=optimizer,
                                    lr_scheduler=lr_scheduler or scheduler)[0]

    @pytest.mark.parametrize("zero,bf16,elastic", [(0, False, False), (0, True, False), (1, False, False),
                                                   (1, True, False), (1, False, True)])
    def test_resume_compact_groups(self, tmpdir, zero, bf16, elastic):
        if bf16 and not get_accelerator().is_bf16_supported():
            pytest.skip("requires BF16")
        torch.manual_seed(42)
        x = torch.ones(1, 2, dtype=torch.bfloat16 if bf16 else torch.float32)
        # Older engines discarded empty groups before constructing the scheduler
        # and partitioning the optimizer. Write that layout through the public API.
        engine = self._build(layout="compact", zero=zero, bf16=bf16, elastic=elastic)
        engine.train_batch(iter([(x, x)]))
        engine.save_checkpoint(str(tmpdir), tag="compact")
        restored = self._build(zero=zero, bf16=bf16, elastic=elastic)
        assert restored.load_checkpoint(str(tmpdir), tag="compact")[0] is not None

        if elastic:
            for state in restored.basic_optimizer.state.values():
                if "step" in state:
                    assert state["step"].ndim == 0

        for batch in (-x, x):
            rates = restored.lr_scheduler.get_last_lr()
            assert rates == engine.lr_scheduler.get_last_lr()
            engine.train_batch(iter([(batch, x)]))
            restored.train_batch(iter([(batch, x)]))
            for actual, expected in zip(restored.module.parameters(), engine.module.parameters()):
                torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("zero,bf16,load_optimizer", [(0, False, True), (0, False, False), (0, True, True),
                                                          (1, False, True), (1, True, True)])
    def test_resume_shifted_empty_groups(self, tmpdir, zero, bf16, load_optimizer):
        if bf16 and not get_accelerator().is_bf16_supported():
            pytest.skip("requires BF16")
        torch.manual_seed(42)
        x = torch.ones(1, 2, dtype=torch.bfloat16 if bf16 else torch.float32)

        def schedule(optimizer):
            # LambdaLR uses the saved base rates for the *next* update.
            return torch.optim.lr_scheduler.LambdaLR(optimizer, [lambda step: 0.5**step, lambda step: 0.9**step])

        options = dict(zero=zero, bf16=bf16, lr_scheduler=schedule)
        reference = self._build(**options)
        reference.train_batch(iter([(x, x)]))
        reference.save_checkpoint(str(tmpdir), tag="slots")
        if not load_optimizer:
            # Compare two fresh optimizers when the caller only restores the scheduler.
            reference = self._build(**options)
            reference.load_checkpoint(str(tmpdir), tag="slots", load_optimizer_states=False)
        restored = self._build(**options, layout="shifted")
        assert restored.load_checkpoint(str(tmpdir), tag="slots", load_optimizer_states=load_optimizer)[0]
        for batch in (-x, x, -x):
            assert restored.lr_scheduler.get_last_lr() == reference.lr_scheduler.get_last_lr()
            reference.train_batch(iter([(batch, x)]))
            restored.train_batch(iter([(batch, x)]))
            for actual, expected in zip(restored.module.parameters(), reference.module.parameters()):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("kind", ["one_cycle", "cyclic", "swa", "warmup"])
    def test_elastic_resume_group_settings(self, tmpdir, kind):

        def schedule(optimizer):
            if kind == "warmup":
                return deepspeed.runtime.lr_schedules.WarmupDecayLR(optimizer, total_num_steps=10, warmup_num_steps=4)

            # These bounds describe the two active groups, independent of empty slots.
            peaks = [0.02, 0.04]
            if kind == "swa":
                return torch.optim.swa_utils.SWALR(optimizer, swa_lr=peaks, anneal_epochs=8)
            if kind == "one_cycle":
                return torch.optim.lr_scheduler.OneCycleLR(optimizer,
                                                           max_lr=peaks,
                                                           base_momentum=[0.8, 0.81],
                                                           total_steps=10)
            return torch.optim.lr_scheduler.CyclicLR(optimizer, base_lr=0.01, max_lr=peaks, step_size_up=2)

        torch.manual_seed(42)
        options = dict(zero=1, elastic=True, use_sgd=kind == "cyclic", lr_scheduler=schedule)
        x = torch.ones(1, 2)
        reference = self._build(**options)
        for batch in (x, -x):
            reference.train_batch(iter([(batch, x)]))
        reference.save_checkpoint(str(tmpdir), tag="cycle")
        restored = self._build(layout="shifted", **options)
        restored.load_checkpoint(str(tmpdir), tag="cycle")

        for batch in (x * 2, -x):
            assert restored.lr_scheduler.get_last_lr() == reference.lr_scheduler.get_last_lr()
            for expected, actual in zip(reference.basic_optimizer.param_groups, restored.basic_optimizer.param_groups):
                assert actual["lr"] == expected["lr"]
                key = "momentum" if kind == "cyclic" else "betas"
                assert actual[key] == expected[key]
            reference.train_batch(iter([(batch, x)]))
            restored.train_batch(iter([(batch, x)]))
            for actual, expected in zip(restored.module.parameters(), reference.module.parameters()):
                torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("legacy,save_rates", [(False, False), (True, True), (True, False)])
    def test_elastic_client_scheduler(self, tmpdir, legacy, save_rates):
        from deepspeed.checkpoint.constants import OPTIMIZER_STATE_DICT, PARAM_GROUPS
        from deepspeed.runtime.pipe.module import PipelineError

        class ClientSchedule:

            def __init__(self, optimizer):
                self.optimizer = optimizer
                self.steps = 0

            def step(self):
                self.steps += 1
                for group in self.optimizer.param_groups:
                    group["lr"] *= 0.5

            def state_dict(self):
                state = {"steps": self.steps}
                if save_rates:
                    state["_last_lr"] = [g["lr"] for g in self.optimizer.param_groups]
                return state

            def load_state_dict(self, state):
                self.steps = state["steps"]

        options = dict(zero=1, elastic=True, lr_scheduler=ClientSchedule)
        x = torch.ones(1, 2)
        reference = self._build(**options)
        reference.train_batch(iter([(x, x)]))
        reference.save_checkpoint(str(tmpdir), tag="client")
        if legacy:
            # Old elastic writers saved only per-parameter state in the optimizer shards.
            if dist.get_rank() == 0:
                for path in tmpdir.join("client").listdir("*optim_states.pt"):
                    shard = torch.load(str(path), map_location="cpu", weights_only=False)
                    shard[OPTIMIZER_STATE_DICT].pop(PARAM_GROUPS, None)
                    torch.save(shard, str(path))
            dist.barrier()

        restored = self._build(**options)
        if legacy and not save_rates:
            with pytest.raises((ValueError, PipelineError)):
                restored.load_checkpoint(str(tmpdir), tag="client")
            return

        assert restored.load_checkpoint(str(tmpdir), tag="client")[0]
        assert restored.get_lr() == reference.get_lr()
        for engine in (reference, restored):
            engine.train_batch(iter([(-x, x)]))
        for actual, expected in zip(restored.module.parameters(), reference.module.parameters()):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_elastic_resume_before_first_step(self, tmpdir):
        x = torch.ones(1, 2)
        source = self._build(zero=1, elastic=True)
        source.save_checkpoint(str(tmpdir), tag="initial")
        restored = self._build(zero=1, elastic=True, layout="shifted")
        # The destination has momentum, but the checkpoint has none yet.
        restored.train_batch(iter([(-x, x)]))
        assert restored.load_checkpoint(str(tmpdir), tag="initial")[0]
        for batch in (x, -x):
            source.train_batch(iter([(batch, x)]))
            restored.train_batch(iter([(batch, x)]))
            for actual, expected in zip(restored.module.parameters(), source.module.parameters()):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("custom_optimizer", [False, True])
    def test_custom_group_order(self, tmpdir, custom_optimizer):
        from deepspeed.runtime.pipe.module import PipelineError

        class IndexedSGD(torch.optim.SGD):

            def step(self, closure=None):
                for i, group in enumerate(self.param_groups):
                    group["weight_decay"] = 0.1 * i
                return super().step(closure)

        class IndexedLR(torch.optim.lr_scheduler.StepLR):

            def get_lr(self):
                return [rate / (i + 1) for i, rate in enumerate(self.base_lrs)]

        def build(layout, explicit=False):

            def schedule(opt):
                # Reproduce an older checkpoint with an empty slot on only one stage.
                if explicit and dist.get_rank() == 1:
                    opt.add_param_group({"params": []})
                    opt.param_groups.insert(0, opt.param_groups.pop())
                return torch.optim.lr_scheduler.StepLR(opt, 1) if custom_optimizer else IndexedLR(opt, 1)

            return self._build(layout=layout,
                               optimizer=IndexedSGD if custom_optimizer else torch.optim.SGD,
                               lr_scheduler=schedule)

        x = torch.ones(1, 2)
        source = build("compact")
        source.train_batch(iter([(x, x)]))
        source.save_checkpoint(str(tmpdir), tag="original")
        resumed = build("spaced")
        assert resumed.load_checkpoint(str(tmpdir), tag="original")[0]
        # The first scheduler step selects the rate used by the second update.
        for batch in (-x, x):
            for engine in (source, resumed):
                engine.train_batch(iter([(batch, x)]))
            for actual, expected in zip(resumed.module.parameters(), source.module.parameters()):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        # Neither stage may continue if only one needs an unsafe remap.
        build("compact", explicit=True).save_checkpoint(str(tmpdir), tag="explicit")
        with pytest.raises((ValueError, PipelineError)):
            resumed.load_checkpoint(str(tmpdir), tag="explicit")

    def test_one_stage_cannot_restore(self, tmpdir):
        from deepspeed.runtime.pipe.module import PipelineError
        self._build(layout="compact").save_checkpoint(str(tmpdir), tag="compact")
        engine = self._build(mismatch=True)
        # Only stage one changed a nonempty group. Neither stage may resume.
        with pytest.raises((ValueError, PipelineError)):
            engine.load_checkpoint(str(tmpdir), tag="compact")

    def test_skip_regrouped_optimizer(self, tmpdir):
        engine = self._build(layout="compact")
        x = torch.ones(1, 2)
        engine.train_batch(iter([(x, x)]))
        engine.save_checkpoint(str(tmpdir), tag="compact")

        # Resume the model and training progress with a new optimizer layout.
        restored = self._build(mismatch=True)
        initial_rates = restored.lr_scheduler.get_last_lr()
        path, _ = restored.load_checkpoint(str(tmpdir),
                                           tag="compact",
                                           load_optimizer_states=False,
                                           load_lr_scheduler_states=False)
        assert path is not None
        assert restored.global_steps == engine.global_steps == 1
        assert not restored.basic_optimizer.state
        assert restored.lr_scheduler.get_last_lr() == initial_rates
        for actual, expected in zip(restored.module.parameters(), engine.module.parameters()):
            torch.testing.assert_close(actual, expected)
