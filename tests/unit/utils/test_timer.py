# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from unittest import mock

import pytest
import torch

import deepspeed
from deepspeed.accelerator import get_accelerator
from deepspeed.utils.timer import SynchronizedWallClockTimer
from unit.common import DistributedTest
from unit.simple_model import SimpleModel, random_dataset

# Allowed difference in ms between the timer and the reference events recorded right inside it.
TOLERANCE_MS = 0.05


@pytest.fixture
def run_matmuls():
    accelerator = get_accelerator()
    if accelerator.use_host_timers():
        pytest.skip("this accelerator times with host timers, not device events")
    x = torch.randn(2048, 2048, device=accelerator.device_name())
    y = torch.empty_like(x)

    def run(num_matmuls):
        for _ in range(num_matmuls):
            torch.mm(x, x, out=y)

    return run


def time_intervals(timer, run_matmuls, matmuls_per_interval):
    # Each interval is also measured by its own reference events, recorded just inside the timer's
    # events. The reference durations are the expected values.
    reference_events = []
    for num_matmuls in matmuls_per_interval:
        # Queue work first so the timer's and the reference's start events complete together on the
        # device, however long the host takes between recording them.
        run_matmuls(10)
        reference_start = get_accelerator().Event(enable_timing=True)
        reference_stop = get_accelerator().Event(enable_timing=True)
        timer.start()
        reference_start.record()
        run_matmuls(num_matmuls)
        reference_stop.record()
        timer.stop()
        reference_events.append((reference_start, reference_stop))
    get_accelerator().synchronize()
    return [start.elapsed_time(stop) for start, stop in reference_events]


def test_elapsed_is_latest_interval_and_elapsed_total_is_sum(run_matmuls):
    timer = SynchronizedWallClockTimer()('op')
    expected = time_intervals(timer, run_matmuls, [5, 20, 10])

    assert timer.elapsed(reset=False) == pytest.approx(expected[-1], abs=TOLERANCE_MS)
    assert timer.elapsed_total(reset=False) == pytest.approx(sum(expected), abs=TOLERANCE_MS)
    assert timer.mean() == pytest.approx(sum(expected) / len(expected), abs=TOLERANCE_MS)
    # A read without reset must not consume anything: the engine reads its timers twice per step.
    assert timer.elapsed_total(reset=False) == pytest.approx(sum(expected), abs=TOLERANCE_MS)


def test_reset_starts_a_new_total(run_matmuls):
    timer = SynchronizedWallClockTimer()('op')
    expected = time_intervals(timer, run_matmuls, [5, 20])
    assert timer.elapsed_total(reset=True) == pytest.approx(sum(expected), abs=TOLERANCE_MS)

    expected = time_intervals(timer, run_matmuls, [10])
    assert timer.elapsed(reset=False) == pytest.approx(expected[0], abs=TOLERANCE_MS)
    assert timer.elapsed_total(reset=False) == pytest.approx(expected[0], abs=TOLERANCE_MS)
    assert timer.mean() == pytest.approx(expected[0], abs=TOLERANCE_MS)


@pytest.mark.parametrize("steps_per_print, synchronized", [(None, True), (2, True), (2, False)])
class TestEngineThroughputTimer(DistributedTest):
    world_size = 1

    def test_reports_without_device_synchronization(self, steps_per_print, synchronized):
        hidden_dim = 10
        config = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": 2,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3,
                    "torch_adam": True
                }
            },
            "timers": {
                "throughput": {
                    "synchronized": synchronized
                }
            },
        }
        if steps_per_print is not None:
            config["steps_per_print"] = steps_per_print
        model = SimpleModel(hidden_dim)
        dataset = random_dataset(24, hidden_dim, "cpu", dtype=torch.float)
        # The engine's own dataloader and forward pass must not start the timer per micro-batch.
        engine, _, loader, _ = deepspeed.initialize(config=config,
                                                    model=model,
                                                    model_parameters=model.parameters(),
                                                    training_data=dataset)
        loader.num_local_io_workers = 0  # We can't do nested mp.pool
        messages = []
        engine.tput_timer.logging = messages.append
        with mock.patch.object(get_accelerator(), "synchronize", wraps=get_accelerator().synchronize) as synchronize:
            for batch in loader:
                engine.backward(engine(batch[0].to(engine.device), batch[1].to(engine.device)))
                engine.step()

        # Six optimizer steps: the first window starts after step 2, and reports follow steps 4 and 6.
        assert synchronize.call_count == 0
        assert len(messages) == (0 if steps_per_print is None else 2)
        if steps_per_print is None:
            assert engine.tput_timer.avg_samples_per_sec() == float("-inf")
        else:
            assert engine.tput_timer.avg_samples_per_sec() > 0
