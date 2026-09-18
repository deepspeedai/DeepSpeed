# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import torch
import os
import numpy as np
import deepspeed
from deepspeed.accelerator import get_accelerator
import pytest
from deepspeed.runtime.data_pipeline.data_sampling import data_sampler
from deepspeed.runtime.data_pipeline.data_sampling.data_analyzer import DataAnalyzer
from deepspeed.runtime.data_pipeline.data_sampling.indexed_dataset import MMapIndexedDataset
from unit.common import DistributedTest
from unit.simple_model import SimpleModel, random_dataset
from deepspeed.runtime.data_pipeline.curriculum_scheduler import CurriculumScheduler
from deepspeed.runtime.data_pipeline.data_routing.scheduler import RandomLTDScheduler


class MPU():

    def __init__(self, tp_world_size):
        self.rank = deepspeed.comm.get_rank()
        self.world_size = deepspeed.comm.get_world_size()
        self.tp_world_size = tp_world_size

        for i in range(0, self.world_size, tp_world_size):
            ranks = range(i, i + tp_world_size)
            group = deepspeed.comm.new_group(ranks)
            if self.rank in ranks:
                self.tp_group = group

        for i in range(0, tp_world_size):
            ranks = range(i, self.world_size, tp_world_size)
            group = deepspeed.comm.new_group(ranks)
            if self.rank in ranks:
                self.dp_group = group

    def get_model_parallel_rank(self):
        return self.rank % self.tp_world_size

    def get_model_parallel_world_size(self):
        return self.tp_world_size

    def get_data_parallel_rank(self):
        return self.rank // self.tp_world_size

    def get_data_parallel_world_size(self):
        return self.world_size // self.tp_world_size

    def get_data_parallel_group(self):
        return self.dp_group

    def get_model_parallel_group(self):
        return self.tp_group


def _curriculum_scheduler(min_difficulty, max_difficulty, difficulty_step, schedule_type="fixed_linear"):
    config = {
        "min_difficulty": min_difficulty,
        "max_difficulty": max_difficulty,
        "schedule_type": schedule_type,
        "schedule_config": {
            "total_curriculum_step": 100,
            "difficulty_step": difficulty_step,
        },
    }
    if schedule_type == "fixed_root":
        config["schedule_config"]["root_degree"] = 2
    return CurriculumScheduler(config)


@pytest.mark.parametrize("schedule_type", ["fixed_linear", "fixed_root"])
@pytest.mark.parametrize("min_difficulty, difficulty_step", [(8, 16), (1, 8), (10, 8), (64, 16), (8, 8), (100, 64)])
def test_curriculum_never_starts_below_min_difficulty(schedule_type, min_difficulty, difficulty_step):
    # Rounding down to a multiple of difficulty_step used to push the first steps under
    # the configured start: min_difficulty 8 with difficulty_step 16 gave a difficulty
    # of 0, which is a zero-length sequence for the seqlen metric. The step alignment the
    # constructor warns about has to survive the new floor, so it is asserted alongside.
    scheduler = _curriculum_scheduler(min_difficulty, 1024, difficulty_step, schedule_type)
    difficulties = [scheduler.get_difficulty(step) for step in range(100)]
    assert min(difficulties) >= min_difficulty
    assert max(difficulties) <= 1024
    assert all(difficulty % difficulty_step == 0 for difficulty in difficulties)


def test_curriculum_first_difficulty_is_the_aligned_min():
    # min_difficulty 8 is not a multiple of difficulty_step 16, so it cannot itself be a
    # difficulty. The schedule starts at the first multiple at or above it, 16, which is
    # the only value that is both no lower than asked and aligned to the step.
    scheduler = _curriculum_scheduler(8, 1024, 16)
    assert scheduler.get_difficulty(0) == 16

    # a min_difficulty that is already a multiple is used unchanged
    assert _curriculum_scheduler(64, 1024, 16).get_difficulty(0) == 64


def test_curriculum_tops_out_at_the_configured_max():
    # max_difficulty is not a multiple of difficulty_step here. The existing clamp caps
    # the ramp at the configured value, and this change does not touch that end.
    scheduler = _curriculum_scheduler(16, 1000, 16)
    assert scheduler.get_difficulty(200) == 1000


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16])
class TestDataEfficiency(DistributedTest):
    world_size = 2

    def test_curriculum_learning(self, dtype):
        if get_accelerator().device_name() == "cpu":
            pytest.skip("CPU accelerator does not support this test yet")
        if not dtype in get_accelerator().supported_dtypes():
            pytest.skip(f"This test does not support {dtype=}.")

        config_dict = {
            "train_batch_size": 2,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 0.00015,
                    "weight_decay": 0.01
                }
            },
            "gradient_clipping": 1.0,
            "data_efficiency": {
                "enabled": True,
                "seed": 1234,
                "data_sampling": {
                    "enabled": True,
                    "num_workers": 0,
                    "curriculum_learning": {
                        "enabled": True,
                        "data_cluster_path": "/tmp",
                        "curriculum_metrics": {
                            "dummy_metric": {
                                "index_to_sample_path": "dummy",
                                "index_to_metric_path": "dummy",
                                "difficulty_type": "value",
                                "clustering_type": "single_cluster",
                                "min_difficulty": 2,
                                "max_difficulty": 10,
                                "schedule_type": "fixed_root",
                                "schedule_config": {
                                    "total_curriculum_step": 8,
                                    "difficulty_step": 2,
                                    "root_degree": 1
                                }
                            }
                        }
                    }
                }
            }
        }

        if dtype == torch.float16:
            config_dict["fp16"] = {"enabled": True, "loss_scale": 0, "initial_scale_power": 8}
        else:
            config_dict["bf16"] = {"enabled": True}

        def data_post_process(data, data_sampler_state_dict):
            assert 'dummy_metric' in data_sampler_state_dict['current_difficulties']
            return data

        hidden_dim = 10
        model = SimpleModel(hidden_dim)
        dataset = random_dataset(20, hidden_dim, torch.device('cpu'), dtype=dtype)
        model, _, data_loader, _ = deepspeed.initialize(config=config_dict,
                                                        model=model,
                                                        training_data=dataset,
                                                        model_parameters=model.parameters(),
                                                        mpu=MPU(1))
        if model.mpu.get_data_parallel_rank() == 0 and not os.path.exists('/tmp'):
            os.makedirs('/tmp')
        model.set_data_post_process_func(data_post_process)
        for n, batch in enumerate(data_loader):
            x = batch[0].to(get_accelerator().current_device_name())
            y = batch[1].to(get_accelerator().current_device_name())
            loss = model(x, y)
            model.backward(loss)
            model.step()
            if n >= 10:
                break


class TestCurriculumCheckpointResume(DistributedTest):
    world_size = 1

    def test_resume_sees_the_same_batches(self, tmpdir):
        # A run that saves and resumes from a checkpoint should train on the same batches,
        # and so reach the same losses, as a run that never stopped.
        device = get_accelerator().current_device_name()
        hidden_dim = 10
        dataset = random_dataset(20, hidden_dim, torch.device('cpu'), dtype=torch.float32)

        def new_engine(cluster_path):
            config_dict = {
                "train_batch_size": 2,
                "optimizer": {
                    "type": "Adam",
                    "params": {
                        "lr": 0.00015,
                        "torch_adam": True
                    }
                },
                "data_efficiency": {
                    "enabled": True,
                    "seed": 1234,
                    "data_sampling": {
                        "enabled": True,
                        "num_workers": 0,
                        "curriculum_learning": {
                            "enabled": True,
                            "data_cluster_path": cluster_path,
                            "curriculum_metrics": {
                                "dummy_metric": {
                                    "index_to_sample_path": "dummy",
                                    "index_to_metric_path": "dummy",
                                    "difficulty_type": "value",
                                    "clustering_type": "single_cluster",
                                    "min_difficulty": 2,
                                    "max_difficulty": 10,
                                    "schedule_type": "fixed_root",
                                    "schedule_config": {
                                        "total_curriculum_step": 8,
                                        "difficulty_step": 2,
                                        "root_degree": 1
                                    }
                                }
                            }
                        }
                    }
                }
            }
            torch.manual_seed(42)
            model = SimpleModel(hidden_dim)
            engine, _, data_loader, _ = deepspeed.initialize(config=config_dict,
                                                             model=model,
                                                             training_data=dataset,
                                                             model_parameters=model.parameters())
            return engine, data_loader

        def train(engine, data_loader, steps):
            inputs, losses = [], []
            for batch in data_loader:
                x = batch[0].to(device)
                y = batch[1].to(device)
                loss = engine(x, y)
                engine.backward(loss)
                engine.step()
                inputs.append(batch[0].clone())
                losses.append(loss.item())
                if len(losses) == steps:
                    break
            return inputs, losses

        # 16 steps of 2 from 20 samples crosses into the second epoch after the resume,
        # so the cluster reshuffle happens in the resumed run too.
        engine, data_loader = new_engine(str(tmpdir.join("straight")))
        expected_inputs, expected_losses = train(engine, data_loader, 16)

        cluster_path = str(tmpdir.join("resumed"))
        engine, data_loader = new_engine(cluster_path)
        inputs, losses = train(engine, data_loader, 8)
        engine.save_checkpoint(str(tmpdir.join("ckpt")))

        engine, data_loader = new_engine(cluster_path)
        engine.load_checkpoint(str(tmpdir.join("ckpt")))
        more_inputs, more_losses = train(engine, data_loader, 8)
        inputs += more_inputs
        losses += more_losses

        for step, (got, want) in enumerate(zip(inputs, expected_inputs)):
            assert torch.equal(got, want), f"step {step} trained on a different batch"
        assert losses == expected_losses


def identity_metric(batch):
    return batch


def test_data_analyzer_runs_only_the_specific_threads(tmp_path):
    # specific_threads is for rerunning some of the map threads, e.g. the ones that failed.
    analyzer = DataAnalyzer(torch.arange(20),
                            num_threads=4,
                            specific_threads=[2, 3],
                            batch_size=2,
                            metric_names=["value"],
                            metric_functions=[identity_metric],
                            metric_types=["single_value_per_sample"],
                            metric_dtypes=[torch.int64],
                            save_path=str(tmp_path))
    analyzer.run_map()

    thread_dirs = sorted(d.name for d in (tmp_path / "value").iterdir())
    assert thread_dirs == ["worker0_thread2", "worker0_thread3"]
    for thread, expected in [(2, range(10, 15)), (3, range(15, 20))]:
        fname = tmp_path / "value" / f"worker0_thread{thread}" / "value_sample_to_metric"
        stored = MMapIndexedDataset(str(fname), skip_warmup=True)
        assert [int(v[0]) for v in stored] == list(expected)


class _SingleRankGroup:

    def size(self):
        return 1


def _curriculum_sampler(cluster_path):
    config = {
        "seed": 1234,
        "data_sampling": {
            "num_epochs": 3,
            "curriculum_learning": {
                "enabled": True,
                "data_cluster_path": cluster_path,
                "curriculum_metrics": {
                    "seqlen": {
                        "index_to_sample_path": "unused",
                        "index_to_metric_path": "unused",
                        "difficulty_type": "value",
                        "clustering_type": "single_cluster",
                        "min_difficulty": 2,
                        "max_difficulty": 10,
                        "schedule_type": "fixed_root",
                        "schedule_config": {
                            "total_curriculum_step": 8,
                            "difficulty_step": 2,
                            "root_degree": 1
                        }
                    }
                }
            }
        }
    }
    return data_sampler.DeepSpeedDataSampler(config,
                                             one_epoch_total_samples=40,
                                             micro_batch_size=4,
                                             data_parallel_rank=0,
                                             data_parallel_size=1,
                                             data_parallel_group=_SingleRankGroup(),
                                             gradient_accumulation_steps=1,
                                             global_rank=0)


def test_data_sampler_resumes_where_it_left_off(tmp_path, monkeypatch):
    # With one rank, rank 0 already holds every batch, so the collectives have nothing to do.
    monkeypatch.setattr(data_sampler.dist, "barrier", lambda *args, **kwargs: None)
    monkeypatch.setattr(data_sampler.dist, "broadcast", lambda *args, **kwargs: None)

    straight = iter(_curriculum_sampler(str(tmp_path / "straight")))
    expected = [next(straight) for _ in range(30)]

    # Stop halfway, then resume in a fresh sampler. 30 batches of 4 from 40 samples also
    # runs the cluster out after the save, so the reshuffle has to continue the same RNG.
    first = _curriculum_sampler(str(tmp_path / "resumed"))
    first_iter = iter(first)
    batches = [next(first_iter) for _ in range(15)]
    state = first.state_dict()
    np.random.seed(0)  # other code using numpy's global RNG must not change the result

    resumed = _curriculum_sampler(str(tmp_path / "resumed"))
    resumed.load_state_dict(state)
    resumed_iter = iter(resumed)
    batches += [next(resumed_iter) for _ in range(15)]

    assert batches == expected


@pytest.mark.parametrize("bit_generator", [np.random.MT19937, np.random.Philox])
def test_data_sampler_loads_checkpoints_from_before_the_rng_fix(tmp_path, monkeypatch, bit_generator):
    # Older checkpoints only hold numpy's global RNG state. With the default MT19937 that is a
    # tuple, but an application that swapped in another bit generator saved a dict. Either way,
    # loading must restore the global RNG and leave the sampler's own RNG alone.
    monkeypatch.setattr(data_sampler.dist, "barrier", lambda *args, **kwargs: None)
    monkeypatch.setattr(data_sampler.dist, "broadcast", lambda *args, **kwargs: None)
    original_bit_generator = np.random.get_bit_generator()
    np.random.set_bit_generator(bit_generator(7))
    try:
        state = _curriculum_sampler(str(tmp_path)).state_dict()
        del state["sampler_rng_state"]
        expected_global_draw = np.random.random()
        np.random.random()

        resumed = _curriculum_sampler(str(tmp_path))
        expected_sampler_draw = _curriculum_sampler(str(tmp_path)).np_rng.random()
        resumed.load_state_dict(state)

        assert np.random.random() == expected_global_draw
        assert resumed.np_rng.random() == expected_sampler_draw
    finally:
        np.random.set_bit_generator(original_bit_generator)


@pytest.mark.parametrize("minimum, increment, expected", [(8, 16, 16), (10, 8, 16), (16, 8, 16)])
def test_random_ltd_respects_minimum_sequence_length(minimum, increment, expected):
    scheduler = RandomLTDScheduler({
        "total_layer_num": 4,
        "random_ltd_layer_num": 2,
        "global_batch_size": 2,
        "layer_token_lr_schedule": {
            "enabled": False
        },
        "random_ltd_schedule": {
            "min_value": minimum,
            "max_value": 64,
            "schedule_type": "fixed_linear",
            "schedule_config": {
                "require_steps": 100,
                "seq_per_step": increment
            },
        },
    })
    scheduler.update_seq(0)
    assert scheduler.get_current_seq() == expected
    assert scheduler.state_dict()["consumed_layer_tokens"] == 2 * (2 * expected + 2 * 64)
    values = []
    for step in range(101):
        scheduler.update_seq(step)
        values.append(scheduler.get_current_seq())
    assert min(values) >= minimum
    assert all(value % increment == 0 for value in values)
    assert values[-1] == 64


def test_random_ltd_minimum_in_training_loop(tmpdir, monkeypatch):
    from deepspeed.runtime.data_pipeline.data_routing.basic_layer import RandomLayerTokenDrop
    from deepspeed.runtime.data_pipeline.data_routing.helper import convert_to_random_ltd

    class SequenceModel(torch.nn.Module):

        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Linear(4, 4) for _ in range(4)])

        def forward(self, hidden_states):
            for layer in self.layers:
                hidden_states = layer(hidden_states)
            return hidden_states.square().mean()

    monkeypatch.setenv("LOCAL_RANK", "0")
    deepspeed.comm.init_distributed(get_accelerator().communication_backend_name(),
                                    auto_mpi_discovery=False,
                                    init_method=f"file://{tmpdir}/random_ltd_rdzv",
                                    rank=0,
                                    world_size=1)
    try:
        model = SequenceModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        engine, _, _, _ = deepspeed.initialize(model=model,
                                               optimizer=optimizer,
                                               config={
                                                   "train_batch_size": 2,
                                                   "data_efficiency": {
                                                       "enabled": True,
                                                       "data_routing": {
                                                           "enabled": True,
                                                           "random_ltd": {
                                                               "enabled": True,
                                                               "total_layer_num": 4,
                                                               "random_ltd_layer_num": 2,
                                                               "random_ltd_layer_id": [1, 2],
                                                               "model_mask_name": None,
                                                               "micro_batch_size": 2,
                                                               "hidden_state_order": "batch_seq_dim",
                                                               "model_type": "decoder",
                                                               "random_ltd_schedule": {
                                                                   "min_value": 8,
                                                                   "max_value": 64,
                                                                   "schedule_type": "fixed_linear",
                                                                   "schedule_config": {
                                                                       "require_steps": 100,
                                                                       "seq_per_step": 16,
                                                                   },
                                                               },
                                                           },
                                                       },
                                                   },
                                               })
        engine = convert_to_random_ltd(engine, torch.nn.Linear)
        selected = [
            layer for layer in engine.module.modules()
            if isinstance(layer, RandomLayerTokenDrop) and layer.random_ltd_scheduler is not None
        ]
        assert len(selected) == 2
        observed_lengths = []
        for layer in selected:
            layer.random_ltd_layer.register_forward_pre_hook(
                lambda module, args: observed_lengths.append(args[0].shape[1]))
        # CPU exercises the retention boundary; CUDA also exercises gather/scatter kernels.
        sequence_length = 64 if engine.device.type == "cuda" else 16
        for _ in range(3):
            inputs = torch.ones(2, sequence_length, 4, device=engine.device)
            loss = engine(inputs)
            assert engine.random_ltd_scheduler.get_current_seq() == 16
            engine.backward(loss)
            engine.step()
        assert observed_lengths == [16] * 6
        assert engine.random_ltd_scheduler.state_dict()["consumed_layer_tokens"] == 3 * 2 * (2 * 16 + 2 * 64)
    finally:
        deepspeed.comm.destroy_process_group()
