# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import deepspeed
from deepspeed.pipe import DualPipeVModule, PipelineModule, TiedLayerSpec
from deepspeed.runtime.checkpoint_engine.torch_checkpoint_engine import TorchCheckpointEngine
from unit.common import DistributedTest
from unit.simple_model import *
from unit.checkpoint.common import checkpoint_correctness_verification
from unit.util import skip_on_arch
from deepspeed.accelerator import get_accelerator

import pytest


class TestPipelineCheckpoint(DistributedTest):
    world_size = 4

    @pytest.mark.parametrize("zero_stage", [0, 1])
    def test_checkpoint_pipe_engine(self, zero_stage, tmpdir):
        skip_on_arch(min_arch=7)
        # fp16 is only enabled for zero_stage > 0; skip that parametrization on
        # accelerators without fp16 support instead of failing the sanity check.
        if zero_stage > 0 and not get_accelerator().is_fp16_supported():
            pytest.skip("fp16 is not supported on this accelerator")

        config_dict = {
            "train_batch_size": 2,
            "train_micro_batch_size_per_gpu": 1,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-5
                }
            },
            "zero_optimization": {
                "stage": zero_stage
            },
            "fp16": {
                "enabled": zero_stage > 0
            },
            "scheduler": {
                "type": "OneCycle",
                "params": {
                    "cycle_first_step_size": 1000,
                    "cycle_first_stair_count": 500,
                    "cycle_second_step_size": 1000,
                    "cycle_second_stair_count": 500,
                    "decay_step_size": 1000,
                    "cycle_min_lr": 0.0001,
                    "cycle_max_lr": 0.0010,
                    "decay_lr_rate": 0.001,
                    "cycle_min_mom": 0.85,
                    "cycle_max_mom": 0.99,
                    "decay_mom_rate": 0.0
                }
            }
        }

        models = [LinearStackPipe(num_stages=2) for _ in range(2)]
        checkpoint_correctness_verification(config_dict=config_dict,
                                            models=models,
                                            hidden_dim=models[0].hidden_dim,
                                            tmpdir=tmpdir,
                                            load_optimizer_states=True,
                                            load_lr_scheduler_states=True,
                                            train_batch=True,
                                            dtype=torch.float16 if zero_stage > 0 else torch.float32)

    @pytest.mark.parametrize("base_topo,test_topo", [])
    def test_checkpoint_pipe_module(self, base_topo, test_topo, tmpdir):
        checkpoint_engine = TorchCheckpointEngine()
        base_model = LinearStackPipe(topology=base_topo)
        base_model.save_state_dict(tmpdir, checkpoint_engine=checkpoint_engine)

        dist.barrier()

        test_model = LinearStackPipe(topology=test_topo)
        test_model.load_state_dir(tmpdir, checkpoint_engine=checkpoint_engine)

        # Base and test can have different lengths, so make sure we map from the
        # smaller to larger model
        if len(base_model.forward_funcs) < len(test_model.forward_funcs):
            A = base_model
            B = test_model
        else:
            A = test_model
            B = base_model

        # Compare layers individually since partitions are different
        for idx, A_layer in enumerate(A.forward_funcs):
            if not hasattr(A_layer, 'parameters'):
                # Skip functionals, etc.
                continue

            # Find the corresponding layer in B
            global_idx = idx + A._local_start
            B_local_idx = global_idx - B._local_start
            B_layer = B.forward_funcs[B_local_idx]

            # Compare layer parameters
            for p0, p1 in zip(A_layer.parameters(), B_layer.parameters()):
                assert torch.allclose(p0, p1, atol=1e-07), f"Model state {p0} is not equal to {p1}"


def _embed_forward(module, token_ids):
    return module(token_ids)


def _lm_head_forward(module, hidden_states):
    return torch.nn.functional.linear(hidden_states, module.weight)


class TestTiedPipelineCheckpoint(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize('case', ['wrapped', 'mixed', 'legacy', 'legacy_untied', 'exclude_frozen', 'dualpipe'])
    def test_checkpoint_round_trip(self, case, tmp_path):
        dualpipe = case == 'dualpipe'
        legacy = case in ('legacy', 'legacy_untied')
        legacy_untied = case == 'legacy_untied'
        exclude_frozen = case == 'exclude_frozen'
        has_bias = exclude_frozen or legacy_untied
        module_class = DualPipeVModule if dualpipe else PipelineModule
        layer_keys = ['tied0', 'tied1', 'tied0', 'tied1'] if dualpipe else ['tied0', 'tied0']
        config = {'train_batch_size': 4, 'train_micro_batch_size_per_gpu': 1}

        def make_engine():
            layers = []
            for idx, key in enumerate(layer_keys):
                forward_fn = torch.nn.Linear.forward
                if idx > 0 and (case == 'mixed' or legacy):
                    forward_fn = None
                layers.append(TiedLayerSpec(key, torch.nn.Linear, 2, 2, bias=has_bias, forward_fn=forward_fn))
            model = module_class(layers, num_stages=self.world_size, partition_method='uniform')
            if exclude_frozen:
                model.tied_modules['tied0'].bias.requires_grad_(False)
            engine, _, _, _ = deepspeed.initialize(model=model, config=config)
            return engine

        engine = make_engine()
        with torch.no_grad():
            for key, layer in engine.module.tied_modules.items():
                layer.weight.fill_(layer_keys.index(key) + 1)
                if has_bias:
                    layer.bias.fill_(7)
        engine.save_checkpoint(tmp_path, tag='tied', exclude_frozen_parameters=exclude_frozen)

        # Simulate a legacy mixed checkpoint in which only the later stage wrote the tied weight.
        if legacy and dist.get_rank() == 0:
            (tmp_path / 'tied' / 'layer_00-model_states.pt').unlink(missing_ok=True)
        dist.barrier()

        fresh = make_engine()
        with torch.no_grad():
            for layer in fresh.module.tied_modules.values():
                layer.weight.zero_()
                if has_bias:
                    layer.bias.fill_(9)
        load_path, _ = fresh.load_checkpoint(tmp_path, tag='tied', load_module_strict=not exclude_frozen)

        assert load_path is not None
        for key, layer in fresh.module.tied_modules.items():
            assert torch.equal(layer.weight, torch.full_like(layer.weight, layer_keys.index(key) + 1))
            if exclude_frozen:
                assert torch.equal(layer.bias, torch.full_like(layer.bias, 9))
            elif legacy_untied:
                expected_bias = 9 if dist.get_rank() == 0 else 7
                assert torch.equal(layer.bias, torch.full_like(layer.bias, expected_bias))
        for idx in range(int(legacy), len(layer_keys)):
            assert (tmp_path / 'tied' / f'layer_{idx:02d}-model_states.pt').is_file()

        if legacy_untied:
            # Strict legacy loading must still reject a fallback checkpoint missing the tied weight.
            if dist.get_rank() == 1:
                ckpt_file = tmp_path / 'tied' / 'layer_01-model_states.pt'
                state = torch.load(ckpt_file, weights_only=True)
                state.pop('weight')
                torch.save(state, ckpt_file)
            dist.barrier()
            strict_fresh = make_engine()
            with pytest.raises(RuntimeError, match="Missing key"):
                strict_fresh.load_checkpoint(tmp_path, tag='tied', load_module_strict=True)

    @pytest.mark.parametrize('checkpointable_layers', [None, ['Linear']])
    def test_tied_layer_activation_checkpointing(self, checkpointable_layers):
        checkpointed = []

        def checkpoint(function, *inputs):
            checkpointed.append(True)
            return function(*inputs)

        layers = [
            TiedLayerSpec('tied', torch.nn.Linear, 2, 2, forward_fn=torch.nn.Linear.forward)
            for _ in range(self.world_size)
        ]
        model = PipelineModule(layers,
                               num_stages=self.world_size,
                               partition_method='uniform',
                               activation_checkpoint_func=checkpoint,
                               checkpointable_layers=checkpointable_layers)
        if checkpointable_layers is not None:
            model.compile(backend='eager')
        model.set_checkpoint_interval(1)
        model(torch.ones(1, 2, device=get_accelerator().current_device_name(), requires_grad=True))

        assert checkpointed == [True]

    @pytest.mark.parametrize('use_reentrant', [True, False])
    def test_tied_embedding_activation_checkpointing_train_batch(self, use_reentrant):
        vocab_size, hidden_size = 8, 4
        init_weight = torch.arange(vocab_size * hidden_size, dtype=torch.float32).reshape(vocab_size, hidden_size) / 10
        token_ids = torch.tensor([1, 3], dtype=torch.long)
        labels = torch.tensor([2, 5], dtype=torch.long)

        def run_step(checkpoint_interval):
            layers = [
                TiedLayerSpec('embed', torch.nn.Embedding, vocab_size, hidden_size, forward_fn=_embed_forward),
                TiedLayerSpec('embed', torch.nn.Embedding, vocab_size, hidden_size, forward_fn=_lm_head_forward),
            ]
            model = PipelineModule(layers,
                                   num_stages=self.world_size,
                                   partition_method='uniform',
                                   loss_fn=torch.nn.CrossEntropyLoss())
            with torch.no_grad():
                model.tied_modules['embed'].weight.copy_(init_weight)
            config = {
                'train_batch_size': 2,
                'train_micro_batch_size_per_gpu': 2,
                'optimizer': {
                    'type': 'SGD',
                    'params': {
                        'lr': 0.1
                    }
                },
                'pipeline': {
                    'activation_checkpoint_interval': checkpoint_interval,
                    'use_reentrant': use_reentrant
                },
            }
            engine, _, _, _ = deepspeed.initialize(model=model, config=config)
            batch_iter = iter([(token_ids, labels)])
            engine.train_batch(data_iter=batch_iter)
            return engine.module.tied_modules['embed'].weight.detach().cpu().clone()

        baseline = run_step(checkpoint_interval=0)
        checkpointed = run_step(checkpoint_interval=1)

        assert not torch.equal(checkpointed, init_weight)
        assert torch.allclose(checkpointed, baseline, atol=1e-6)
