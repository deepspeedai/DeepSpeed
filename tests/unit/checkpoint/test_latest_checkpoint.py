# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import os
import threading
import time
from types import SimpleNamespace

import deepspeed
import deepspeed.comm as dist

import pytest
from deepspeed.checkpoint import UNIVERSAL_CHECKPOINT_INFO
from deepspeed.checkpoint.ds_to_universal import main as convert_to_universal
from unit.common import DistributedTest
from unit.simple_model import *

from unit.checkpoint.common import checkpoint_correctness_verification
from deepspeed.ops.op_builder import FusedAdamBuilder

if not deepspeed.ops.__compatible_ops__[FusedAdamBuilder.NAME]:
    pytest.skip("This op had not been implemented on this system.", allow_module_level=True)


class TestLatestCheckpoint(DistributedTest):
    world_size = 1

    def test_existing_latest(self, tmpdir):
        config_dict = {
            "train_batch_size": 2,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 0.00015
                }
            }
        }
        hidden_dim = 10
        models = [SimpleModel(hidden_dim=hidden_dim) for _ in range(2)]
        checkpoint_correctness_verification(config_dict=config_dict,
                                            models=models,
                                            hidden_dim=hidden_dim,
                                            tmpdir=tmpdir,
                                            load_optimizer_states=True,
                                            load_lr_scheduler_states=False,
                                            empty_tag=True,
                                            dtype=torch.float)

    def test_missing_latest(self, tmpdir):
        config_dict = {
            "train_batch_size": 2,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 0.00015
                }
            }
        }
        hidden_dim = 10
        model = SimpleModel(hidden_dim)
        model, _, _, _ = deepspeed.initialize(config=config_dict, model=model, model_parameters=model.parameters())
        # should be no-op, since latest doesn't exist
        model.load_checkpoint(tmpdir)


class TestLatestWrittenAfterAllRanks(DistributedTest):
    world_size = 2

    def test_latest_waits_for_slow_rank(self, tmpdir):
        # A crash while another rank is still writing its shard must not leave `latest`
        # pointing at an incomplete tag, so `latest` may only name a tag whose files
        # from every rank are already on disk.
        config_dict = {
            "train_batch_size": 2,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 0.00015,
                    "torch_adam": True
                }
            },
            "zero_optimization": {
                "stage": 1
            }
        }
        hidden_dim = 10
        model = SimpleModel(hidden_dim)
        model, _, _, _ = deepspeed.initialize(config=config_dict, model=model, model_parameters=model.parameters())

        save_dir = os.path.join(str(tmpdir), "ckpt")
        tag = "tag1"
        slow_rank_shard = os.path.join(save_dir, tag, "zero_pp_rank_1_mp_rank_00_optim_states.pt")
        latest_path = os.path.join(save_dir, "latest")

        if dist.get_rank() == 1:
            # Slow this rank down at the checkpoint writer's `save(state_dict, path)` contract,
            # so the test holds for any engine implementation that routes writes through it.
            checkpoint_engine = model.checkpoint_engine
            engine_save = checkpoint_engine.save

            def slow_save(state_dict, path, *args, **kwargs):
                if os.path.basename(path) == os.path.basename(slow_rank_shard):
                    time.sleep(2)
                return engine_save(state_dict, path, *args, **kwargs)

            checkpoint_engine.save = slow_save

        shard_present_when_latest_appeared = []

        def watch_latest():
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if os.path.isfile(latest_path):
                    with open(latest_path) as fd:
                        if fd.read() == tag:
                            shard_present_when_latest_appeared.append(os.path.isfile(slow_rank_shard))
                            return
                time.sleep(0.005)

        watcher = None
        if dist.get_rank() == 0:
            watcher = threading.Thread(target=watch_latest)
            watcher.start()

        model.save_checkpoint(save_dir, tag=tag)

        if watcher is not None:
            watcher.join()
            assert shard_present_when_latest_appeared == [True]
            # `latest` is replaced atomically, so no temporary file is left behind.
            leftovers = [name for name in os.listdir(save_dir) if name.startswith("latest.")]
            assert leftovers == []


class TestLatestUniversalInvalidatedOnSave(DistributedTest):
    world_size = 2

    @staticmethod
    def _make_config(load_universal=False):
        return {
            "train_batch_size": 2,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 0.00015,
                    "torch_adam": True
                }
            },
            "zero_optimization": {
                "stage": 1
            },
            "checkpoint": {
                "load_universal": load_universal
            }
        }

    def _init_engine(self, hidden_dim, load_universal=False):
        config_dict = self._make_config(load_universal=load_universal)
        model = SimpleModel(hidden_dim)
        engine, _, _, _ = deepspeed.initialize(config=config_dict, model=model, model_parameters=model.parameters())
        return engine

    @staticmethod
    def _train_steps(engine, hidden_dim, steps):
        data_loader = random_dataloader(model=engine,
                                        total_samples=steps,
                                        hidden_dim=hidden_dim,
                                        device=engine.device,
                                        dtype=torch.float32)
        for batch in data_loader:
            loss = engine(batch[0], batch[1])
            engine.backward(loss)
            engine.step()

    def test_regular_save_invalidates_stale_latest_universal(self, tmpdir):
        # A regular save into a directory holding a converted checkpoint must remove any
        # stale `latest_universal` pointer so a tagless universal restart cannot silently
        # roll back to the older converted checkpoint.
        hidden_dim = 10
        save_dir = os.path.join(str(tmpdir), "ckpt")
        latest_path = os.path.join(save_dir, "latest")
        latest_universal_path = os.path.join(save_dir, "latest_universal")

        # Run 1: train 2 steps and save global_step2.
        engine = self._init_engine(hidden_dim, load_universal=False)
        self._train_steps(engine, hidden_dim, 2)
        assert engine.global_steps == 2
        client_state = {UNIVERSAL_CHECKPOINT_INFO: {}, "iteration": engine.global_steps, "run": "run1"}
        engine.save_checkpoint(save_dir, client_state=client_state)
        engine.destroy()

        # Convert global_step2 into the same checkpoint root, which writes `latest_universal`.
        dist.barrier()
        if dist.get_rank() == 0:
            args = SimpleNamespace(input_folder=os.path.join(save_dir, "global_step2"),
                                   output_folder=os.path.join(save_dir, "global_step2_universal"),
                                   num_extract_workers=1,
                                   num_merge_workers=1,
                                   keep_temp_folder=False,
                                   strict=True,
                                   inject_missing_state=False)
            convert_to_universal(args)
        dist.barrier()

        with open(latest_universal_path) as fd:
            assert fd.read().strip() == "global_step2_universal"

        # Run 2: resume from the converted checkpoint with load_universal=True.
        engine = self._init_engine(hidden_dim, load_universal=True)
        load_path, client_state = engine.load_checkpoint(save_dir, tag="global_step2_universal")
        assert os.path.basename(os.path.dirname(load_path)) == "global_step2_universal"
        assert engine.global_steps == 2
        assert client_state["run"] == "run1"

        # save_latest=False must leave both `latest` and `latest_universal` intact.
        self._train_steps(engine, hidden_dim, 1)
        assert engine.global_steps == 3
        engine.save_checkpoint(save_dir, save_latest=False, client_state={"run": "run2_no_latest"})
        with open(latest_universal_path) as fd:
            assert fd.read().strip() == "global_step2_universal"
        with open(latest_path) as fd:
            assert fd.read().strip() == "global_step2"

        # A regular save with save_latest=True removes stale `latest_universal` and updates `latest`.
        self._train_steps(engine, hidden_dim, 1)
        assert engine.global_steps == 4
        engine.save_checkpoint(save_dir, client_state={"run": "run2"})
        assert not os.path.exists(latest_universal_path)
        with open(latest_path) as fd:
            assert fd.read().strip() == "global_step4"
        engine.destroy()

        # Restart with load_universal=True and no tag must fail loudly and name global_step4,
        # without mutating load_universal so an explicit universal tag still loads step 2.
        engine = self._init_engine(hidden_dim, load_universal=True)
        with pytest.raises(ValueError, match=r"Invalid for universal checkpoint:.*global_step4"):
            engine.load_checkpoint(save_dir)
        assert engine.load_universal_checkpoint()
        load_path, client_state = engine.load_checkpoint(save_dir, tag="global_step2_universal")
        assert os.path.basename(os.path.dirname(load_path)) == "global_step2_universal"
        assert engine.global_steps == 2
        assert client_state["run"] == "run1"
        engine.destroy()

        # Restart with load_universal=False and no tag loads the newer regular checkpoint.
        engine = self._init_engine(hidden_dim, load_universal=False)
        load_path, client_state = engine.load_checkpoint(save_dir)
        assert os.path.basename(os.path.dirname(load_path)) == "global_step4"
        assert engine.global_steps == 4
        assert client_state["run"] == "run2"
        engine.destroy()
