# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Byte-budgeted reuse of the activation-offload host-buffer pool (``max_cpu_buffer_pool_bytes``)."""

import pytest
import torch

from deepspeed.runtime.activation_checkpointing.offload_activations import _ActivationOffloadEngine


def _engine(**kwargs):
    return _ActivationOffloadEngine(use_pin_memory=False, use_streams=False, min_offload_bytes=0, **kwargs)


def _step(engine, shape, count):
    """One step: take ``count`` host buffers of ``shape`` (offload), then return them all (backward restore)."""
    template = torch.empty(shape, dtype=torch.bfloat16)
    taken = [engine._empty_cpu_like(template) for _ in range(count)]
    for host, key in taken:
        engine._pool_cpu_buffer(key, host)


def test_auto_budget_reuses_every_buffer_of_a_repeated_step():
    engine = _engine(max_cpu_buffer_pool_bytes="auto")
    _step(engine, (64, 128), 6)
    _step(engine, (64, 128), 6)
    assert engine.stats.host_buffer_allocations == 6  # the second step allocates nothing
    assert engine.stats.host_buffer_reuses == 6
    assert engine._cpu_buffer_pool_bytes == 6 * 64 * 128 * 2


def test_count_cap_reallocates_what_it_dropped():
    engine = _engine(max_cpu_buffer_pool_count=2)
    _step(engine, (64, 128), 6)
    _step(engine, (64, 128), 6)
    assert engine.stats.host_buffer_allocations == 6 + 4  # only 2 of 6 survived the first step


def test_auto_budget_evicts_shapes_not_used_recently():
    engine = _engine(max_cpu_buffer_pool_bytes="auto")
    _step(engine, (64, 128), 4)  # 4 x 16 KiB
    _step(engine, (128, 128), 4)  # 4 x 32 KiB: the peak in use grows to 128 KiB
    # The pool never holds more free bytes than the peak in use, and the older shape went first.
    assert engine._cpu_buffer_pool_bytes <= engine._host_in_use_peak_bytes
    assert len(engine._cpu_buffer_pool.get(((128, 128), torch.bfloat16, torch.strided, False), [])) == 4
    assert engine.stats.host_buffer_evictions == 4


def test_explicit_byte_budget():
    engine = _engine(max_cpu_buffer_pool_bytes=3 * 64 * 128 * 2)
    _step(engine, (64, 128), 6)
    assert engine._cpu_buffer_pool_count == 3


def test_no_byte_budget_keeps_the_count_cap_behaviour():
    engine = _engine(max_cpu_buffer_pool_count=4096)
    _step(engine, (64, 128), 6)
    assert engine._cpu_buffer_pool_count == 6


@pytest.mark.parametrize("value", [-1, "fixed", 1.5])
def test_invalid_byte_budget_is_rejected(value):
    with pytest.raises(ValueError, match="max_cpu_buffer_pool_bytes"):
        _engine(max_cpu_buffer_pool_bytes=value)
