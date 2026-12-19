# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import pytest

from deepspeed.runtime.pipe.engine import PipelineEngine


def _make_engine(**attrs):
    """Build a PipelineEngine without running __init__ (no GPU/dist init).

    The methods under test only touch a handful of attributes, so they can
    be exercised on CPU with stubbed inner calls.
    """
    engine = PipelineEngine.__new__(PipelineEngine)
    engine._force_grad_boundary = False
    engine.pipeline_enable_backward_allreduce = True
    engine.using_bf16_optimizer = False
    engine.global_rank = 1
    engine.wall_clock_breakdown = lambda: False
    for name, value in attrs.items():
        setattr(engine, name, value)
    return engine


def _raising(message="simulated failure"):

    def _raise(*args, **kwargs):
        raise RuntimeError(message)

    return _raise


def test_exec_reduce_grads_bf16_branch_resets_boundary_on_error():
    engine = _make_engine(using_bf16_optimizer=True, _bf16_reduce_grads=_raising())
    with pytest.raises(RuntimeError, match="simulated failure"):
        engine._exec_reduce_grads()
    assert engine.is_gradient_accumulation_boundary() is False


def test_exec_reduce_grads_allreduce_branch_resets_boundary_on_error():
    engine = _make_engine(using_bf16_optimizer=False, allreduce_gradients=_raising())
    with pytest.raises(RuntimeError, match="simulated failure"):
        engine._exec_reduce_grads()
    assert engine.is_gradient_accumulation_boundary() is False


def test_exec_optimizer_step_resets_boundary_on_error():
    engine = _make_engine(_take_model_step=_raising())
    with pytest.raises(RuntimeError, match="simulated failure"):
        engine._exec_optimizer_step()
    assert engine.is_gradient_accumulation_boundary() is False


def test_exec_reduce_grads_bf16_branch_success_keeps_boundary_clear():
    called = []
    engine = _make_engine(using_bf16_optimizer=True, _bf16_reduce_grads=lambda: called.append(True))
    engine._exec_reduce_grads()
    assert called == [True]
    assert engine.is_gradient_accumulation_boundary() is False


def test_exec_reduce_grads_allreduce_branch_success_keeps_boundary_clear():
    called = []
    engine = _make_engine(using_bf16_optimizer=False, allreduce_gradients=lambda **kwargs: called.append(kwargs))
    engine._exec_reduce_grads()
    assert len(called) == 1
    assert engine.is_gradient_accumulation_boundary() is False


def test_exec_optimizer_step_success_keeps_boundary_clear():
    called = []
    engine = _make_engine(_take_model_step=lambda lr_kwargs=None: called.append(lr_kwargs))
    engine._exec_optimizer_step(lr_kwargs={"lr": 0.001})
    assert called == [{"lr": 0.001}]
    assert engine.is_gradient_accumulation_boundary() is False
