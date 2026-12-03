# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Regression tests for DecoupledCheckpointEngine.commit error propagation (#9192).

Only data-parallel writer ranks own a checkpoint subprocess. When a writer's subprocess is
dead (or its commit times out) the writer raises, and the non-writer ranks used to block
forever in the barrier inside commit(). The unit tests build the engine without spawning a real
subprocess and check that every rank now raises together. The training-loop tests run a real writer
subprocess through DeepSpeedEngine and also check that teardown runs no unmatched collective.
"""

import os

import pytest
import torch

import deepspeed
import deepspeed.comm as dist
from deepspeed.runtime.checkpoint_engine.checkpoint_engine import CheckpointCommitInfo
from deepspeed.runtime.checkpoint_engine.decoupled_checkpoint_engine import (CheckpointSize, DecoupledCheckpointEngine,
                                                                             DecoupledEvent)

from unit.common import DistributedTest
from unit.simple_model import SimpleModel, random_dataloader


class _DeadProcess:

    def is_alive(self):
        return False


class _AliveProcess:

    def is_alive(self):
        return True


class _DiesAfterProcess:
    """Reports alive for the first `alive_checks` health checks, then dead."""

    def __init__(self, alive_checks):
        self.remaining = alive_checks

    def is_alive(self):
        self.remaining -= 1
        return self.remaining >= 0


class _NeverSetEvent:
    """An mp.Event the writer never sets: wait(timeout) returns False, as on a real timeout."""

    def __init__(self):
        self.wait_calls = 0

    def wait(self, timeout=None):
        self.wait_calls += 1
        return False

    def clear(self):
        pass


class _RecordingQueue:

    def __init__(self):
        self.items = []

    def put(self, item):
        self.items.append(item)


def _make_engine(ckpt_process, size_known):
    # Bypass __init__ so no checkpoint subprocess is spawned.
    engine = DecoupledCheckpointEngine.__new__(DecoupledCheckpointEngine)
    engine.name = "DecoupledCheckpointEngine"
    engine.global_rank = dist.get_rank()
    engine.local_rank = 0
    engine.dp_writer_config = None
    engine.ckpt_process = ckpt_process
    engine.save_event = None
    engine.save_queue = None
    engine._cleanup_called = True  # keep __del__ from touching the fake process
    engine.checkpoint_size = CheckpointSize()
    if size_known:
        engine.checkpoint_size.set_pre_size(0.0)
        engine.checkpoint_size.set_post_size(1.0)
    info = CheckpointCommitInfo(tag="step1", save_dir="unused", save_latest=True)
    engine.commit_info = info
    return engine, info


class TestDecoupledCommitErrorPropagation(DistributedTest):
    world_size = 2
    backend = "gloo"

    @pytest.mark.parametrize("size_known", [False, True])
    def test_dead_writer_raises_on_every_rank(self, size_known):
        writer = dist.get_rank() == 0
        engine, info = _make_engine(_DeadProcess() if writer else None, size_known)
        with pytest.raises(RuntimeError, match="not running" if writer else "failed on another rank"):
            engine.commit(info)

    @pytest.mark.parametrize("failure", ["timeout", "died_while_waiting"])
    def test_writer_wait_failure_raises_on_every_rank(self, failure):
        writer = dist.get_rank() == 0
        if writer:
            # The writer stays alive (or dies after the health check) and never signals save_event.
            # Event.wait(timeout) returning False is how a real mp.Event reports a timeout, so the
            # engine's own timeout loop runs to completion without any wall-clock wait.
            process = _AliveProcess() if failure == "timeout" else _DiesAfterProcess(alive_checks=1)
            engine, info = _make_engine(process, size_known=True)
            engine.save_event = _NeverSetEvent()
            engine.save_queue = _RecordingQueue()
        else:
            engine, info = _make_engine(None, size_known=True)
        expected = {"timeout": "timed out", "died_while_waiting": "died unexpectedly"}[failure]
        with pytest.raises(RuntimeError, match=expected if writer else "failed on another rank"):
            engine.commit(info)
        if writer:
            assert [event for _, event in engine.save_queue.items] == [DecoupledEvent.COMMIT_EVENT]
            assert engine.save_event.wait_calls > 0

    def test_successful_commit_returns_on_every_rank(self):
        engine, info = _make_engine(None, size_known=True)
        assert engine.commit(info) is True
        assert engine.get_commit_info() is None


def _decoupled_engine(hidden_dim):
    # The deepspeed launcher sets these and the writer config needs them; the test harness does not set them.
    os.environ.setdefault("CROSS_RANK", "0")
    os.environ.setdefault("CROSS_SIZE", "1")
    config_dict = {
        "train_micro_batch_size_per_gpu": 1,
        "steps_per_print": 1000,
        "optimizer": {
            "type": "Adam",
            "params": {
                "lr": 1e-3
            }
        },
        "zero_optimization": {
            "stage": 0
        },
        "checkpoint": {
            "writer": {
                "type": "python",
                "decoupled": True,
                # One writer per machine: on a single machine only rank 0 owns a checkpoint process.
                "data_parallel": "machine"
            }
        },
    }
    model = SimpleModel(hidden_dim)
    engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)
    return engine


def _train_step(engine, batch):
    loss = engine(batch[0], batch[1])
    engine.backward(loss)
    engine.step()


def _read_latest(save_dir):
    with open(os.path.join(save_dir, "latest")) as fd:
        return fd.read().strip()


def _assert_collectives_still_aligned():
    # Every rank contributes rank + 1. If one rank had issued an extra collective before this point,
    # the two ranks would pair different collectives: the sum comes out wrong or this call never returns.
    value = torch.tensor([dist.get_rank() + 1], dtype=torch.int32)
    dist.all_reduce(value, op=dist.ReduceOp.SUM)
    world_size = dist.get_world_size()
    assert value.item() == world_size * (world_size + 1) // 2


class TestDecoupledCommitTrainingLoop(DistributedTest):
    world_size = 2
    backend = "gloo"
    # The decoupled engine starts its own writer subprocess, which daemonic workers cannot do.
    non_daemonic_procs = True
    # A regression here shows up as a hang, so fail fast instead of waiting for the default timeout.
    exec_timeout = 180

    def test_writer_crash_fails_every_rank(self, tmpdir):
        hidden_dim = 8
        engine = _decoupled_engine(hidden_dim)
        data = list(
            random_dataloader(model=engine,
                              total_samples=3,
                              hidden_dim=hidden_dim,
                              device=engine.device,
                              dtype=torch.float))
        save_dir = str(tmpdir)

        _train_step(engine, data[0])
        engine.save_checkpoint(save_dir, tag="good")
        _train_step(engine, data[1])
        assert _read_latest(save_dir) == "good"

        engine.save_checkpoint(save_dir, tag="bad")
        ckpt_process = engine.checkpoint_engine.ckpt_process
        writer = ckpt_process is not None
        if writer:
            ckpt_process.kill()
            ckpt_process.join()

        with pytest.raises(RuntimeError):
            _train_step(engine, data[2])

        dist.barrier()
        assert _read_latest(save_dir) == "good"

        # Engines are finalized rank by rank (destroy() or __del__), so tear down the non-writer first and
        # check that its cleanup does not wait for the writer.
        if not writer:
            engine.destroy()
        _assert_collectives_still_aligned()
        if writer:
            engine.destroy()

    def test_cleanup_flushes_pending_save_without_collectives(self, tmpdir):
        hidden_dim = 8
        engine = _decoupled_engine(hidden_dim)
        data = list(
            random_dataloader(model=engine,
                              total_samples=1,
                              hidden_dim=hidden_dim,
                              device=engine.device,
                              dtype=torch.float))
        save_dir = str(tmpdir)

        _train_step(engine, data[0])
        engine.save_checkpoint(save_dir, tag="pending")
        writer = engine.checkpoint_engine.ckpt_process is not None

        # Training ends before the next step() commits the save. Only the writer tears down here.
        if writer:
            engine.destroy()
            model_states = os.path.join(save_dir, "pending", "mp_rank_00_model_states.pt")
            assert torch.load(model_states, weights_only=False)["module"] is not None
        _assert_collectives_still_aligned()
        if not writer:
            engine.destroy()
