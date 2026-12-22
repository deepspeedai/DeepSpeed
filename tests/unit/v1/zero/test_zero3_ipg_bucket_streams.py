# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""CPU-only unit tests for the ZeRO-3 IPG bucket stream ordering.

The writer copies a gradient into its bucket on the stream that produced the gradient, keeps the
allocator hint for that copy (``record_stream`` on the copy stream), and the reduction synchronises
with all of those streams once per bucket instead of doing a cross-stream wait per gradient. The
accelerator is faked exactly like ``tests/unit/v1/zero/test_overlap_comm_record_stream.py``, so
these tests need no device. Reflow additionally reads the bucket on its copy stream; its pending
read event has to be waited for by every producer stream of the next fill.
"""

import collections
from contextlib import contextmanager

import pytest
import torch

from deepspeed.runtime.zero import stage3 as zero_stage3
from deepspeed.runtime.zero.stage3 import DeepSpeedZeroOptimizer_Stage3, IPGBucketZ3
from deepspeed.runtime.reflow import reflow_stage3 as zero_reflow_stage3
from deepspeed.runtime.reflow.reflow_stage3 import ReflowOptimizer_Stage3


class _FakeEvent:

    def __init__(self, pending=True):
        self.pending = pending
        self.recorded_on = []

    def record(self, stream=None):
        self.recorded_on.append(stream)

    def query(self):
        return not self.pending


class _FakeStream:

    def __init__(self, name):
        self.name = name
        self.waited_events = []
        self.waited_streams = []

    def wait_event(self, event):
        self.waited_events.append(event)

    def wait_stream(self, stream):
        self.waited_streams.append(stream)

    def __repr__(self):
        return f"_FakeStream({self.name})"


class _FakeAccelerator:

    def __init__(self, resolves_data_dependency=False, synchronized_device=False):
        self._resolves_data_dependency = resolves_data_dependency
        self._synchronized_device = synchronized_device
        self.current = _FakeStream("producer")
        self.reduce_stream = _FakeStream("reduce")

    def resolves_data_dependency(self):
        return self._resolves_data_dependency

    def is_synchronized_device(self):
        return self._synchronized_device

    def handles_memory_backpressure(self):
        return True

    def current_stream(self):
        return self.current

    @contextmanager
    def stream(self, stream):
        # Switch the current stream like the real accelerator context does, so that code which
        # mistakenly records a stream inside ``with stream(reduce)`` is visible to the tests.
        previous = self.current
        self.current = stream
        try:
            yield
        finally:
            self.current = previous

    def Event(self):
        return _FakeEvent()


@pytest.fixture(autouse=True)
def record_stream_calls(monkeypatch):
    """Record ``torch.Tensor.record_stream`` calls; CPU tensors reject the fake stream objects."""

    calls = []

    def _record_stream(self, stream):
        calls.append(stream)

    monkeypatch.setattr(torch.Tensor, "record_stream", _record_stream)
    return calls


class _FakeParam:

    def __init__(self, numel, shape=None):
        self.grad = torch.arange(numel, dtype=torch.float32).reshape(shape or (numel, ))
        self.ds_numel = self.grad.numel()
        self.ds_shape = tuple(self.grad.shape)
        self.ds_id = id(self)


def _build_optimizer(monkeypatch,
                     accelerator,
                     *,
                     optimizer_cls=DeepSpeedZeroOptimizer_Stage3,
                     contiguous_gradients=True,
                     zenflow=False,
                     bucket_numel=32,
                     reduce_bucket_size=32):
    optimizer = optimizer_cls.__new__(optimizer_cls)
    optimizer.contiguous_gradients = contiguous_gradients
    optimizer.zenflow = zenflow
    optimizer.reduce_scatter = False
    optimizer.reduce_bucket_size = reduce_bucket_size
    optimizer.reduce_and_partition_stream = accelerator.reduce_stream
    optimizer.enable_sanity_checks = False
    optimizer.param_reduce_events = collections.deque()
    optimizer.max_param_reduce_events = 2
    bucket = IPGBucketZ3(buffer=torch.zeros(bucket_numel))
    optimizer.ipg_buckets = {torch.float32: bucket}
    optimizer.get_param_comm_dtype = lambda param: torch.float32
    optimizer._get_param_partition_group = lambda param: None
    monkeypatch.setattr(zero_stage3, "get_accelerator", lambda: accelerator)
    return optimizer


def _build_reflow_optimizer(monkeypatch, accelerator):
    optimizer = _build_optimizer(monkeypatch, accelerator, optimizer_cls=ReflowOptimizer_Stage3)
    monkeypatch.setattr(zero_reflow_stage3, "get_accelerator", lambda: accelerator)
    optimizer._ipg_read_events = {}
    optimizer._ipg_read_waited = {}
    return optimizer


def _make_reduce_callable(optimizer):
    """Stub the reduction body; this test only covers its stream ordering."""

    def _unused_avg_scatter(grad_bucket, communication_data_type):
        return []

    optimizer._assert_same_partition_group = lambda params: None
    optimizer._DeepSpeedZeroOptimizer_Stage3__avg_scatter_contiguous_grads = _unused_avg_scatter
    optimizer._DeepSpeedZeroOptimizer_Stage3__avg_scatter_grads = _unused_avg_scatter
    optimizer.partition_grads = lambda params, grad_partitions: None
    optimizer.is_zenflow_select_boundary = lambda: False
    return lambda: optimizer._DeepSpeedZeroOptimizer_Stage3__reduce_and_partition_ipg_grads(torch.float32)


def _add_grad(optimizer, accelerator, stream, param):
    accelerator.current = stream
    optimizer._add_grad_to_ipg_bucket(param)


def test_add_grad_copies_on_the_producing_stream(monkeypatch):
    accelerator = _FakeAccelerator()
    optimizer = _build_optimizer(monkeypatch, accelerator)
    producer = _FakeStream("p0")
    param = _FakeParam(4)

    _add_grad(optimizer, accelerator, producer, param)

    # The bucket slice shares the buffer's storage and got the gradient's values.
    assert param.grad.data_ptr() == optimizer.ipg_buckets[torch.float32].buffer.data_ptr()
    assert torch.equal(param.grad, torch.arange(4, dtype=torch.float32))
    # Nothing to wait for on the first fill.
    assert producer.waited_events == []


def test_completed_reuse_copies_on_the_producer_stream(monkeypatch, record_stream_calls):
    accelerator = _FakeAccelerator()
    optimizer = _build_optimizer(monkeypatch, accelerator)
    reduce = _make_reduce_callable(optimizer)
    p0 = _FakeStream("p0")
    _add_grad(optimizer, accelerator, p0, _FakeParam(4))
    reduce()
    bucket = optimizer.ipg_buckets[torch.float32]
    bucket.reuse_event.pending = False

    _add_grad(optimizer, accelerator, p0, _FakeParam(4))

    # The previous reduction has completed by the time the next fill starts (the epilogue syncs the
    # reduce stream): no wait, and the copy goes back to the producing stream.
    assert p0.waited_events == []
    assert record_stream_calls == [p0, p0]
    assert bucket.reuse_event is None


def test_pending_reuse_copies_on_the_reduce_stream_without_blocking_producers(monkeypatch,
                                                                                 record_stream_calls):
    accelerator = _FakeAccelerator()
    optimizer = _build_optimizer(monkeypatch, accelerator)
    reduce = _make_reduce_callable(optimizer)
    p0, p1 = _FakeStream("p0"), _FakeStream("p1")
    _add_grad(optimizer, accelerator, p0, _FakeParam(4))
    reduce()
    bucket = optimizer.ipg_buckets[torch.float32]
    reuse_event = bucket.reuse_event

    # The reduction is still reading the buffer when the next fill starts. The copies are issued on
    # the reduce stream (ordered after the reduction there), so the producing streams -- the compute
    # streams -- do not wait.
    _add_grad(optimizer, accelerator, p0, _FakeParam(4))
    _add_grad(optimizer, accelerator, p1, _FakeParam(4))
    _add_grad(optimizer, accelerator, p0, _FakeParam(4))

    assert p0.waited_events == []
    assert p1.waited_events == []
    assert record_stream_calls[-3:] == [accelerator.reduce_stream] * 3
    # One wait per copied gradient, and the compute streams were only awaited by the reduce stream.
    assert accelerator.reduce_stream.waited_events == [reuse_event] * 3
    # [p0] is the reduction waiting for the first fill's producer; the rest are the three copies.
    assert accelerator.reduce_stream.waited_streams == [p0, p0, p1, p0]
    # Copies issued on the reduce stream are ordered with the reduction there; the reduction must
    # not wait on the producing streams a second time.
    assert bucket.copy_streams == set()


def test_reduce_waits_for_every_producer_stream(monkeypatch):
    accelerator = _FakeAccelerator()
    optimizer = _build_optimizer(monkeypatch, accelerator)
    reduce = _make_reduce_callable(optimizer)
    p0, p1 = _FakeStream("p0"), _FakeStream("p1")
    _add_grad(optimizer, accelerator, p0, _FakeParam(4))
    _add_grad(optimizer, accelerator, p1, _FakeParam(4))

    reduce()

    # Read after write: the reduction waits on both producer streams, once for the whole bucket.
    assert set(accelerator.reduce_stream.waited_streams) == {p0, p1}


def test_reduce_does_not_wait_on_an_empty_bucket(monkeypatch):
    accelerator = _FakeAccelerator()
    optimizer = _build_optimizer(monkeypatch, accelerator)
    reduce = _make_reduce_callable(optimizer)

    reduce()

    assert accelerator.reduce_stream.waited_streams == []


def test_oversized_gradient_is_still_a_waited_for_producer(monkeypatch):
    # A bucket kept in fp32 can have a buffer smaller than reduce_bucket_size (stage3.py:838-845),
    # so the copy decision has to use _ipg_bucket_capacity() and an oversized gradient must stay
    # the original tensor, which the reduction still reads on the reduce stream.
    accelerator = _FakeAccelerator()
    optimizer = _build_optimizer(monkeypatch, accelerator, bucket_numel=8, reduce_bucket_size=1024)
    reduce = _make_reduce_callable(optimizer)
    producer = _FakeStream("p0")
    oversized = _FakeParam(16)

    _add_grad(optimizer, accelerator, producer, oversized)
    reduce()

    assert oversized.grad.data_ptr() != optimizer.ipg_buckets[torch.float32].buffer.data_ptr()
    assert accelerator.reduce_stream.waited_streams == [producer]


def test_non_contiguous_gradients_track_the_producer_stream(monkeypatch):
    accelerator = _FakeAccelerator()
    optimizer = _build_optimizer(monkeypatch, accelerator, contiguous_gradients=False)
    reduce = _make_reduce_callable(optimizer)
    producer = _FakeStream("p0")
    param = _FakeParam(4)

    _add_grad(optimizer, accelerator, producer, param)
    reduce()

    # Without the contiguous copy the reduction reads param.grad itself, so its producer has to be
    # waited for; the values are untouched.
    assert param.grad.data_ptr() != optimizer.ipg_buckets[torch.float32].buffer.data_ptr()
    assert accelerator.reduce_stream.waited_streams == [producer]


def test_two_optimizers_do_not_share_reuse_state(monkeypatch):
    # The stream state lives on the bucket, never in a closure shared by optimizer instances.
    acc_a = _FakeAccelerator()
    optimizer_a = _build_optimizer(monkeypatch, acc_a)
    reduce_a = _make_reduce_callable(optimizer_a)

    _add_grad(optimizer_a, acc_a, _FakeStream("a0"), _FakeParam(4))
    reduce_a()

    acc_b = _FakeAccelerator()
    optimizer_b = _build_optimizer(monkeypatch, acc_b)
    producer_b = _FakeStream("b0")
    _add_grad(optimizer_b, acc_b, producer_b, _FakeParam(4))
    assert producer_b.waited_events == []


def test_devices_that_resolve_dependencies_keep_the_original_flow(monkeypatch):
    accelerator = _FakeAccelerator(resolves_data_dependency=True)
    optimizer = _build_optimizer(monkeypatch, accelerator)
    reduce = _make_reduce_callable(optimizer)
    producer = _FakeStream("p0")
    param = _FakeParam(4)

    _add_grad(optimizer, accelerator, producer, param)
    reduce()

    # No cross-stream waits on a device that resolves data dependencies by itself.
    assert producer.waited_events == []
    assert accelerator.reduce_stream.waited_streams == []
    assert torch.equal(param.grad, torch.arange(4, dtype=torch.float32))


def test_zenflow_transposed_copy_still_lands_in_the_bucket(monkeypatch):
    accelerator = _FakeAccelerator()
    optimizer = _build_optimizer(monkeypatch, accelerator, zenflow=True)
    producer = _FakeStream("p0")
    param = _FakeParam(6, shape=(2, 3))
    expected = param.grad.t().contiguous()

    _add_grad(optimizer, accelerator, producer, param)

    assert param.grad.shape == (3, 2)
    assert torch.equal(param.grad, expected)


def test_cleared_bucket_forgets_the_pending_reduction(monkeypatch):
    accelerator = _FakeAccelerator()
    optimizer = _build_optimizer(monkeypatch, accelerator)
    reduce = _make_reduce_callable(optimizer)
    _add_grad(optimizer, accelerator, _FakeStream("p0"), _FakeParam(4))
    reduce()
    optimizer.ipg_buckets[torch.float32].clear_params()

    producer = _FakeStream("p1")
    _add_grad(optimizer, accelerator, producer, _FakeParam(4))

    # A new step starts from a clean slate: no wait against the previous step's reduction.
    assert producer.waited_events == []


def test_clearing_stale_bucket_orders_the_next_fill_after_pending_copies(monkeypatch, record_stream_calls):
    accelerator = _FakeAccelerator()
    optimizer = _build_optimizer(monkeypatch, accelerator)
    p0 = _FakeStream("p0")
    _add_grad(optimizer, accelerator, p0, _FakeParam(4))
    bucket = optimizer.ipg_buckets[torch.float32]

    # The fill was never reduced and its copies may still be in flight.
    optimizer._clear_stale_ipg_buckets()

    assert bucket.params == [] and bucket.elements == 0
    fence = bucket.reuse_event
    assert fence is not None and fence.recorded_on == [accelerator.reduce_stream]
    assert accelerator.reduce_stream.waited_streams == [p0]

    # The first fill of the next step waits for the fence (on the reduce stream, not on the compute
    # stream), so it cannot overwrite the buffer while those copies are still running.
    _add_grad(optimizer, accelerator, _FakeStream("p1"), _FakeParam(4))
    assert record_stream_calls[-1] is accelerator.reduce_stream
    assert accelerator.reduce_stream.waited_events == [fence]


def test_clearing_stale_bucket_keeps_a_pending_reduction_ordered(monkeypatch):
    accelerator = _FakeAccelerator()
    optimizer = _build_optimizer(monkeypatch, accelerator)
    reduce = _make_reduce_callable(optimizer)
    _add_grad(optimizer, accelerator, _FakeStream("p0"), _FakeParam(4))
    reduce()
    bucket = optimizer.ipg_buckets[torch.float32]
    pending_read = bucket.reuse_event

    optimizer._clear_stale_ipg_buckets()

    fence = bucket.reuse_event
    assert fence is not None and fence is not pending_read
    assert accelerator.reduce_stream.waited_events == [pending_read]
    assert fence.recorded_on == [accelerator.reduce_stream]


def test_clearing_stale_bucket_drops_a_completed_reduction(monkeypatch):
    accelerator = _FakeAccelerator()
    optimizer = _build_optimizer(monkeypatch, accelerator)
    reduce = _make_reduce_callable(optimizer)
    _add_grad(optimizer, accelerator, _FakeStream("p0"), _FakeParam(4))
    reduce()
    bucket = optimizer.ipg_buckets[torch.float32]
    bucket.reuse_event.pending = False

    optimizer._clear_stale_ipg_buckets()

    assert bucket.reuse_event is None
    assert accelerator.reduce_stream.waited_events == []


def test_allocation_event_orders_the_first_fill(monkeypatch, record_stream_calls):
    accelerator = _FakeAccelerator()
    optimizer = _build_optimizer(monkeypatch, accelerator)
    bucket = optimizer.ipg_buckets[torch.float32]

    optimizer._record_ipg_buffer_allocation(bucket)
    allocated = bucket.reuse_event
    assert allocated is not None and allocated.recorded_on == [accelerator.current]

    producer = _FakeStream("p0")
    _add_grad(optimizer, accelerator, producer, _FakeParam(4))

    # A pending allocation read orders the first fill after the allocating stream, via the reduce
    # stream so the producing stream keeps running.
    assert record_stream_calls == [accelerator.reduce_stream]
    assert accelerator.reduce_stream.waited_events == [allocated]


def test_completed_allocation_event_lets_the_first_fill_copy_on_the_producer_stream(monkeypatch,
                                                                                     record_stream_calls):
    accelerator = _FakeAccelerator()
    optimizer = _build_optimizer(monkeypatch, accelerator)
    bucket = optimizer.ipg_buckets[torch.float32]
    optimizer._record_ipg_buffer_allocation(bucket)
    bucket.reuse_event.pending = False
    producer = _FakeStream("p0")

    _add_grad(optimizer, accelerator, producer, _FakeParam(4))

    assert record_stream_calls == [producer]
    assert bucket.reuse_event is None


def test_grad_is_recorded_on_the_copy_stream(monkeypatch, record_stream_calls):
    accelerator = _FakeAccelerator()
    optimizer = _build_optimizer(monkeypatch, accelerator)
    producer = _FakeStream("p0")
    param = _FakeParam(4)

    _add_grad(optimizer, accelerator, producer, param)

    # The copy releases param.grad's source storage on the producing stream while the copy may
    # still be in flight, so exactly that stream has to be recorded, not the reduce stream.
    assert record_stream_calls == [producer]
    assert param.grad.data_ptr() == optimizer.ipg_buckets[torch.float32].buffer.data_ptr()


def test_synchronized_device_skips_record_stream(monkeypatch, record_stream_calls):
    accelerator = _FakeAccelerator(synchronized_device=True)
    optimizer = _build_optimizer(monkeypatch, accelerator)
    producer = _FakeStream("p0")
    param = _FakeParam(4)

    _add_grad(optimizer, accelerator, producer, param)

    # Synchronized devices order all streams implicitly, so the hint is not needed.
    assert record_stream_calls == []
    assert torch.equal(param.grad, torch.arange(4, dtype=torch.float32))


def test_no_copy_path_does_not_record_stream(monkeypatch, record_stream_calls):
    accelerator = _FakeAccelerator()
    optimizer = _build_optimizer(monkeypatch, accelerator, contiguous_gradients=False)
    producer = _FakeStream("p0")
    param = _FakeParam(4)

    _add_grad(optimizer, accelerator, producer, param)

    # Without the contiguous copy the gradient keeps its own storage and is never released here.
    assert record_stream_calls == []
    assert param.grad.data_ptr() != optimizer.ipg_buckets[torch.float32].buffer.data_ptr()


def test_reflow_pending_read_orders_fill_on_the_reduce_stream(monkeypatch, record_stream_calls):
    accelerator = _FakeAccelerator()
    optimizer = _build_reflow_optimizer(monkeypatch, accelerator)
    event = _FakeEvent()
    optimizer._ipg_read_events[torch.float32] = event
    p0, p1 = _FakeStream("p0"), _FakeStream("p1")

    _add_grad(optimizer, accelerator, p0, _FakeParam(4))
    _add_grad(optimizer, accelerator, p0, _FakeParam(4))
    _add_grad(optimizer, accelerator, p1, _FakeParam(4))

    # Reflow's pending copy_grad_stream read belongs to the previous fill; the copies of this fill
    # are issued on the reduce stream, waiting for that read there, and stay ordered for every
    # producer stream of the fill. The producing streams do not wait.
    assert p0.waited_events == []
    assert p1.waited_events == []
    assert record_stream_calls == [accelerator.reduce_stream] * 3
    assert accelerator.reduce_stream.waited_events == [event] * 3
    assert accelerator.reduce_stream.waited_streams == [p0, p0, p1]
    assert optimizer._ipg_read_events[torch.float32] is event


def test_reflow_new_read_event_supersedes_the_waited_one(monkeypatch, record_stream_calls):
    accelerator = _FakeAccelerator()
    optimizer = _build_reflow_optimizer(monkeypatch, accelerator)
    first, second = _FakeEvent(), _FakeEvent()
    producer = _FakeStream("p0")

    optimizer._set_ipg_read_event(torch.float32, first)
    _add_grad(optimizer, accelerator, producer, _FakeParam(4))
    optimizer._set_ipg_read_event(torch.float32, second)
    _add_grad(optimizer, accelerator, producer, _FakeParam(4))

    # A new pending read supersedes the old one, so the next fill waits for the new event.
    assert accelerator.reduce_stream.waited_events == [first, second]
    assert record_stream_calls == [accelerator.reduce_stream] * 2
    assert producer.waited_events == []


def test_reflow_completed_read_lets_the_fill_copy_on_the_producer_stream(monkeypatch, record_stream_calls):
    accelerator = _FakeAccelerator()
    optimizer = _build_reflow_optimizer(monkeypatch, accelerator)
    event = _FakeEvent(pending=False)
    optimizer._ipg_read_events[torch.float32] = event
    producer = _FakeStream("p0")

    _add_grad(optimizer, accelerator, producer, _FakeParam(4))

    assert record_stream_calls == [producer]
    assert accelerator.reduce_stream.waited_events == []
