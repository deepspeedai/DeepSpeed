# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Regression tests for DecoupledCheckpointEngine.commit error propagation (#9192).

Only data-parallel writer ranks own a checkpoint subprocess. When a writer's subprocess is
dead (or its commit times out) the writer raises, and the non-writer ranks used to block
forever in the barrier inside commit(). These tests build the engine without spawning a real
subprocess and check that every rank now raises together.
"""

import pytest

import deepspeed.comm as dist
from deepspeed.runtime.checkpoint_engine.checkpoint_engine import CheckpointCommitInfo
from deepspeed.runtime.checkpoint_engine.decoupled_checkpoint_engine import (CheckpointSize, DecoupledCheckpointEngine)

from unit.common import DistributedTest


class _DeadProcess:

    def is_alive(self):
        return False


class _AliveProcess:

    def is_alive(self):
        return True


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

    def test_writer_timeout_raises_on_every_rank(self):
        writer = dist.get_rank() == 0
        engine, info = _make_engine(_AliveProcess() if writer else None, size_known=True)
        if writer:

            class _Queue:

                def put(self, item):
                    pass

            def _timeout(*args, **kwargs):
                raise RuntimeError("[DecoupledCheckpointEngine] Checkpoint commit timed out")

            engine.save_queue = _Queue()
            engine._wait_for_event_with_timeout = _timeout
        with pytest.raises(RuntimeError, match="timed out" if writer else "failed on another rank"):
            engine.commit(info)

    def test_successful_commit_returns_on_every_rank(self):
        engine, info = _make_engine(None, size_known=True)
        assert engine.commit(info) is True
        assert engine.get_commit_info() is None
