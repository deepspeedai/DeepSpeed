# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""A trainer and a hybrid engine rollout with a layout of its own, connected by ``weight_sync``."""

import gc
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

import deepspeed
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.rollout import (HybridEngineRollout, HybridEngineRolloutConfig, RolloutRequest, SamplingConfig,
                                       build_rollout)
from deepspeed.runtime.rollout import weight_sync
from deepspeed.runtime.rollout.zero3_repartition import TrainerMPU, Zero3Repartition
from deepspeed.utils import groups
from unit.common import DistributedTest
from unit.runtime.rollout.test_weight_sync import _DataParallelMPU, _full_params, _layouts

transformers = pytest.importorskip('transformers')

TOKENIZER = SimpleNamespace(pad_token_id=0, eos_token_id=None)
CONFIG = HybridEngineRolloutConfig(return_log_probs=True)


def _causal_lm(seed, tied=True, layers=1):
    config = transformers.LlamaConfig(vocab_size=64,
                                      hidden_size=64,
                                      intermediate_size=128,
                                      num_hidden_layers=layers,
                                      num_attention_heads=4,
                                      num_key_value_heads=2,
                                      pad_token_id=0,
                                      bos_token_id=1,
                                      eos_token_id=None,
                                      tie_word_embeddings=tied,
                                      attn_implementation='eager')
    torch.manual_seed(seed)
    return transformers.LlamaForCausalLM(config)


def _trainer(model, zero_stage, mpu=None, **extra):
    config = {
        **extra,
        'train_micro_batch_size_per_gpu': 1,
        'optimizer': {
            'type': 'Adam',
            'params': {
                'lr': 1e-2,
                'torch_adam': True
            }
        },
        'zero_optimization': {
            'stage': zero_stage,
            'stage3_param_persistence_threshold': 0
        },
    }
    return deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config, mpu=mpu)[0]


def _generation_engine(model, tp_size, mpu=None, **config):
    """An engine that only generates, split over ``tp_size`` ranks by AutoTP."""
    config['train_micro_batch_size_per_gpu'] = 1
    if tp_size > 1:
        config['tensor_parallel'] = {'autotp_size': tp_size}
    return deepspeed.initialize(model=model, config=config, mpu=mpu)[0]


def _train(trainer, step):
    generator = torch.Generator().manual_seed(100 * step + dist.get_rank())
    tokens = torch.randint(1, 64, (1, 8), generator=generator).to(get_accelerator().current_device_name())
    trainer.backward(trainer(input_ids=tokens, labels=tokens).loss)
    trainer.step()


def _check_rollout(rollout, trainer, reference):
    """The rollout generates what a plain model with the trainer's current weights does. Collective over the world."""
    full = _full_params(trainer)
    problem = None
    if rollout is not None:
        device = get_accelerator().current_device_name()
        reference.load_state_dict(full, strict=False)
        reference.to(device).eval()
        prompt = torch.randint(1, 64, (2, 6), generator=torch.Generator().manual_seed(7)).to(device)
        tokens, log_probs = prompt, []
        with torch.no_grad():
            for _ in range(4):
                scores = reference(input_ids=tokens).logits[:, -1].float().log_softmax(-1)
                log_prob, token = scores.max(-1, keepdim=True)
                tokens, log_probs = torch.cat([tokens, token], dim=1), log_probs + [log_prob]
        batch = rollout.generate(RolloutRequest(prompt, torch.ones_like(prompt)),
                                 SamplingConfig(max_new_tokens=4, temperature=0.0))
        if not torch.equal(batch.input_ids, tokens):
            problem = f'generated {batch.input_ids.tolist()}, not {tokens.tolist()}'
        elif not torch.allclose(batch.rollout_log_probs, torch.cat(log_probs, dim=1), rtol=0, atol=1e-4):
            problem = f'log-probs {batch.rollout_log_probs.tolist()}, not {torch.cat(log_probs, dim=1).tolist()}'
    # One rank failing alone would leave the others waiting.
    problems = [None] * dist.get_world_size()
    dist.all_gather_object(problems, problem)
    assert not any(problems), problems


class TestRolloutWeightSync(DistributedTest):
    world_size = 4

    @pytest.mark.parametrize('zero_stage, tp_size, tied', [(1, 2, True), (2, 4, True), (3, 2, False), (3, 2, True),
                                                           (3, 1, True)])
    def test_sync_weights_brings_the_trainers_weights_into_another_layout(self, zero_stage, tp_size, tied):
        trainer = _trainer(_causal_lm(0, tied), zero_stage)
        rollout = build_rollout(CONFIG,
                                generation_engine=_generation_engine(_causal_lm(1, tied), tp_size),
                                tokenizer=TOKENIZER,
                                train_engine=trainer)
        with mock.patch.object(weight_sync, 'AffineWeightSync', wraps=weight_sync.AffineWeightSync) as planned:
            for step in range(3):
                _train(trainer, step)
                rollout.sync_weights(step)
                _check_rollout(rollout, trainer, _causal_lm(2, tied))
        assert planned.call_count == 1

    # The rollout is on ranks 2 and 3: one that they split, or one on each that holds the model whole.
    @pytest.mark.parametrize('trainer_ranks, tp_size', [([0, 1], 2), ([0, 1], 1), ([0, 1, 2, 3], 1)])
    def test_a_rollout_on_some_of_the_ranks(self, trainer_ranks, tp_size):
        rank = dist.get_rank()
        trainer_mpu, whole_mpu = _DataParallelMPU(trainer_ranks), _DataParallelMPU([2, 3])
        tp_group = dist.new_group([2, 3])
        singles = [dist.new_group([member]) for member in range(4)]
        trainer = rollout = None
        if rank in (2, 3):
            tp_groups = groups.TensorParallelGroups(singles[rank], tp_group, process_wide=False)
            generation_engine = _generation_engine(_causal_lm(1), tp_size, mpu=tp_groups if tp_size > 1 else whole_mpu)
            rollout = HybridEngineRollout(generation_engine, TOKENIZER, CONFIG)
        if rank in trainer_ranks:
            trainer = _trainer(_causal_lm(0), 3, mpu=trainer_mpu)
        sync = weight_sync.weight_sync(engine=trainer, rollout=rollout)
        for step in range(2):
            if trainer is not None:
                _train(trainer, step)
            sync()
            _check_rollout(rollout, trainer, _causal_lm(2))

    def test_the_trainer_moves_to_other_ranks_between_syncs(self):
        four = TrainerMPU([0, 1, 2, 3])
        trainer = _trainer(_causal_lm(0), 3, mpu=four)
        rollout = HybridEngineRollout(_generation_engine(_causal_lm(1), 2), TOKENIZER, CONFIG, train_engine=trainer)
        # Only after AutoTP has made its groups. Before 2.14, torch names those by how many groups a rank is in, and it
        # destroys groups in the order of their names. If ranks 0 and 1 were in one more by then, the orders would
        # differ, and NCCL would wait forever after the test.
        two = TrainerMPU([0, 1])
        moves = {(0, 1): Zero3Repartition(trainer, two), (0, 1, 2, 3): Zero3Repartition(trainer, four)}
        with mock.patch.object(weight_sync, 'AffineWeightSync', wraps=weight_sync.AffineWeightSync) as planned:
            for step, ranks in enumerate([(0, 1, 2, 3), (0, 1), (0, 1, 2, 3), (0, 1)]):
                if step:
                    rollout.weight_sync.release()
                    moves[ranks].execute()
                holds = dist.get_rank() in ranks
                if holds:
                    # One backward for each step of the kept global batch.
                    for _ in range(trainer.gradient_accumulation_steps()):
                        _train(trainer, step)
                rollout.sync_weights(step)
                _check_rollout(rollout, trainer if holds else None, _causal_lm(2))
        assert planned.call_count == 2

    def test_a_sync_after_a_move_lets_go_of_the_old_shards(self):
        # In bf16, since after a move ZeRO-3's fp32 training itself keeps the first partitions referenced.
        bf16 = {'enabled': True}
        trainer = _trainer(_causal_lm(0), 3, mpu=TrainerMPU([0, 1, 2, 3]), bf16=bf16)
        generation_engine = _generation_engine(_causal_lm(1), 2, bf16=bf16)
        rollout = HybridEngineRollout(generation_engine, TOKENIZER, train_engine=trainer)
        rollout.sync_weights(0)
        shard = next(trainer.module.parameters()).ds_tensor
        old = StorageWeakRef(shard.untyped_storage())
        # Not released before the move, so the old shards stay allocated until the next sync.
        Zero3Repartition(trainer, TrainerMPU([0, 1])).execute()

        rollout.sync_weights(1)

        gc.collect()
        freed = [None] * 4
        dist.all_gather_object(freed, old.expired())
        # A rank that left keeps its last shards itself.
        assert freed[:2] == [True, True], freed

    def test_weights_derived_from_the_old_ones_are_refreshed_after_the_copy(self):
        trainer = _trainer(_causal_lm(0), 3)
        rollout = HybridEngineRollout(_generation_engine(_causal_lm(1), 2), TOKENIZER, train_engine=trainer)
        norm = 'model.norm.weight'  # whole on every rank
        weights = dict(rollout.engine.module.named_parameters())
        seen = []
        with mock.patch.object(rollout, 'refresh_weights', side_effect=lambda: seen.append(weights[norm].clone())):
            for step in range(2):
                _train(trainer, step)
                rollout.sync_weights(step)
                assert len(seen) == step + 1
                assert torch.equal(seen[-1].cpu(), _full_params(trainer)[norm])

    @pytest.mark.parametrize('other', ['dtype', 'model'])
    def test_a_rollout_that_cannot_take_the_weights_is_refused_on_every_rank(self, other):
        trainer = _trainer(_causal_lm(0), 3)
        if other == 'dtype':
            generation_engine, message = _generation_engine(_causal_lm(1), 2, bf16={'enabled': True}), 'float32'
        else:
            generation_engine, message = _generation_engine(_causal_lm(1, layers=2), 2), 'layers.1'
        rollout = HybridEngineRollout(generation_engine, TOKENIZER, train_engine=trainer)
        with pytest.raises(ValueError, match=message):
            rollout.sync_weights(0)

    @pytest.mark.parametrize('mistake', ['some ranks pass layouts', 'layouts beside a rollout', 'no rollout'])
    def test_a_call_that_is_not_one_of_the_two_forms_is_refused_on_every_rank(self, mistake):
        rank = dist.get_rank()
        trainer = _trainer(_causal_lm(0), 3)
        # On one rank alone, so that the others would wait for it.
        rollout = SimpleNamespace(engine=trainer) if rank == 3 and mistake != 'no rollout' else None
        layouts = {'target_layouts': _layouts(2), 'replicas': [[0, 1], [2, 3]]}
        if mistake == 'no rollout' or (mistake == 'some ranks pass layouts' and rank == 3):
            layouts = {}
        with pytest.raises(ValueError, match='target_layouts and replicas'):
            weight_sync.weight_sync(engine=trainer, rollout=rollout, **layouts)

    def test_a_rollout_with_the_ranks_of_a_group_is_refused(self):
        # Its engine describes its layout by global ranks, which in another torch world are other processes.
        trainer = _trainer(_causal_lm(0), 3)
        group = dist.new_group([0, 1, 2, 3])
        with pytest.raises(ValueError, match="ranks='group'"):
            weight_sync.weight_sync(engine=trainer,
                                    rollout=SimpleNamespace(engine=trainer),
                                    group=group,
                                    ranks='group')

    def test_a_rollout_over_the_trainer_itself_has_nothing_to_copy(self):
        trainer = _trainer(_causal_lm(0), 1)
        rollout = HybridEngineRollout(trainer, TOKENIZER, train_engine=trainer)
        rollout.sync_weights(0)
        assert rollout.weight_sync is None
