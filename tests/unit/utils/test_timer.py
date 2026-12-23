# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import re
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

import deepspeed
import deepspeed.utils.timer as timer_module
from deepspeed.accelerator import get_accelerator
from deepspeed.utils.config import DeepSpeedThroughputTimerConfig
from deepspeed.utils.timer import SynchronizedWallClockTimer, ThroughputTimer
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


BATCH_SIZE = 8


def reported(messages, key):
    return [float(re.search(rf"{key}=([^,]+)", message).group(1)) for message in messages]


@pytest.fixture
def fake_clock(monkeypatch):
    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(timer_module, "time", SimpleNamespace(time=lambda: clock.now))
    return clock


@pytest.fixture
def device_synchronize_calls(monkeypatch):
    calls = []
    synchronize = get_accelerator().synchronize

    def counting_synchronize():
        calls.append(None)
        synchronize()

    monkeypatch.setattr(get_accelerator(), "synchronize", counting_synchronize)
    return calls


@pytest.fixture
def event_waits(run_matmuls, monkeypatch):
    accelerator = get_accelerator()
    waits = []

    class CountingEvent(accelerator.Event):

        def synchronize(self):
            waits.append(self)
            return super().synchronize()

    monkeypatch.setattr(type(accelerator), "Event", property(lambda self: CountingEvent))
    return waits


def test_throughput_timer_reports_windows(fake_clock):
    messages = []
    timer = ThroughputTimer(DeepSpeedThroughputTimerConfig(synchronized=False),
                            BATCH_SIZE,
                            steps_per_output=5,
                            logging_fn=messages.append)
    # Seconds per optimizer step of two micro-steps. Steps 1 and 2 are not timed; reports follow steps 5 and 10.
    averages = []
    for seconds in [0.5] * 5 + [1.0] * 2 + [0.5] * 3:
        for micro_step in range(2):
            fake_clock.now += seconds / 2
            timer.step(global_step=micro_step == 1)
        averages.append(timer.avg_samples_per_sec())

    assert reported(messages, "CurrSamplesPerSec") == pytest.approx([BATCH_SIZE * 3 / 1.5, BATCH_SIZE * 5 / 3.5])
    assert reported(messages, "RunningAvgSamplesPerSec") == pytest.approx([BATCH_SIZE * 3 / 1.5, BATCH_SIZE * 8 / 5.0])
    # Between reports, the average covers the completed windows.
    assert averages == pytest.approx([float("-inf")] * 4 + [BATCH_SIZE * 3 / 1.5] * 5 + [BATCH_SIZE * 8 / 5.0])


def test_throughput_timer_reports_device_time(run_matmuls, event_waits, device_synchronize_calls):
    accelerator = get_accelerator()
    messages = []
    timer = ThroughputTimer(DeepSpeedThroughputTimerConfig(),
                            BATCH_SIZE,
                            steps_per_output=5,
                            logging_fn=messages.append)
    # Reference events recorded just inside the report windows of steps 3-5, 6-10, 11-15 and 16-20.
    windows = [(accelerator.Event(enable_timing=True), accelerator.Event(enable_timing=True)) for _ in range(4)]
    for step in range(1, 21):
        run_matmuls(step % 4 + 1)
        if step % 5 == 0:
            windows[step // 5 - 1][1].record()
        timer.step(global_step=True)
        if step == 2 or (step % 5 == 0 and step < 20):
            windows[step // 5][0].record()

    # The reporting rank waits for each window's end, and nothing else.
    assert len(event_waits) == len(messages) == 4
    assert device_synchronize_calls == []
    windows[-1][1].synchronize()
    expected_ms = [start.elapsed_time(stop) for start, stop in windows]
    reported_ms = [
        BATCH_SIZE * steps / current * 1000
        for steps, current in zip([3, 5, 5, 5], reported(messages, "CurrSamplesPerSec"))
    ]
    # After a report the device is idle, so the host time between the timer's start event and the reference's
    # counts toward the window.
    assert reported_ms == pytest.approx(expected_ms, abs=0.25)


@pytest.mark.parametrize("steps_per_output, report_speed", [(5, False), (None, True)])
def test_throughput_timer_does_not_wait_without_reports(run_matmuls, event_waits, device_synchronize_calls,
                                                        steps_per_output, report_speed):
    messages = []
    timer = ThroughputTimer(DeepSpeedThroughputTimerConfig(),
                            BATCH_SIZE,
                            steps_per_output=steps_per_output,
                            logging_fn=messages.append)
    for _ in range(20):
        run_matmuls(1)
        timer.step(global_step=True, report_speed=report_speed)

    assert event_waits == []
    assert device_synchronize_calls == []
    assert messages == []
    assert timer.avg_samples_per_sec() == float("-inf")


@pytest.mark.parametrize("steps_per_print", [None, 2])
class TestEngineThroughputTimer(DistributedTest):
    world_size = 1

    def test_reports_without_device_synchronization(self, steps_per_print):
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
