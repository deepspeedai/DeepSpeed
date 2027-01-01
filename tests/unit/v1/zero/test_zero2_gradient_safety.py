# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""ZeRO-1/2 offload gradient storage ownership and stream ordering tests."""

from contextlib import contextmanager, nullcontext
import copy
import os
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch

import deepspeed
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.ops import __compatible_ops__
from deepspeed.runtime.zero import stage_1_and_2 as zero
from deepspeed.runtime.zero.offload_config import DeepSpeedZeroOffloadOptimizerConfig
from deepspeed.utils import safe_get_full_grad, safe_set_full_grad
from deepspeed.utils.timer import NoopTimer
from unit.common import DistributedTest


def make_optimizer(dtype=torch.bfloat16, device=None, low_precision=False, cpu_offload=True):
    # ZeRO-1/2 offload keeps gradients on the accelerator. record_stream has no CPU kernel,
    # so a CPU default makes CUDA runners call aten::record_stream on CPU storage.
    if device is None:
        device = get_accelerator().device_name()
    opt = zero.DeepSpeedZeroOptimizer.__new__(zero.DeepSpeedZeroOptimizer)
    opt.cpu_offload = cpu_offload
    opt._uses_low_precision = False
    opt._offload_gradient_safety_enabled = cpu_offload
    opt._host_owned_compact_partitions = set()
    opt._offload_unpublished_param_ids = set()
    opt.cpu_offload_pin_memory = False
    opt.device = "cpu"
    opt.dtype = dtype
    opt.master_weights_and_grads_dtype = dtype if low_precision else torch.float32
    opt.low_precision_master_weights_and_grads = low_precision
    opt.use_grad_accum_attribute = False
    opt.partition_gradients = True
    opt.contiguous_gradients = True
    opt.overlap_comm = False
    opt.zenflow = False
    # These stubs drive copy_grads_in_partition directly and skip the reduction that fills the
    # compact partition buffer. Pin them to the host accumulator path, which Muon and ZenFlow still
    # use; the compact layout is covered by the engine tests in test_zero2_offload_multi_backward.py.
    opt._use_compact_grad_partition_buffer = lambda group_idx: False
    opt.has_moe_layers = False
    opt.autoep_folding_tp_group = None
    opt.gradient_accumulation_steps = 1
    opt.set_gradient_accumulation_boundary(True)
    opt.compute_grad_norm = True
    opt.averaged_gradients = {}
    opt._muon_pending_momentum = {}
    opt.micro_step_id = 0
    opt._pending_offload_events = {}
    opt._offload_accumulated_param_ids = set()
    opt._offload_partition_only_param_ids = set()
    # The group accumulator is created on the first non-boundary accumulation.
    opt.accumulated_grads_in_cpu = [None]
    opt.partition_size = [8]
    opt.norm_for_param_grads = {}
    opt.local_overflow = torch.zeros(1, dtype=torch.bool, device=device)
    opt.overflow = False
    opt.dp_process_group = None
    opt.model_parallel_rank = 0
    opt.model_parallel_group = None
    opt.ignore_unused_parameters = True
    opt.temp_grad_buffer_for_gpu_offload = torch.zeros(8, dtype=dtype, device=device)
    param = torch.nn.Parameter(torch.zeros(8, dtype=dtype, device=device))
    param.param_idx_in_group = 0
    opt.param_id = {id(param): 0}
    opt.grad_position = {0: [0, 0, 0, 8]}
    opt.bit16_groups = [[param]]
    opt.bit16_groups_flat = [param.detach()]
    opt.params_in_partition = [[param]]
    opt.params_already_reduced = [False]
    opt.extra_large_param_to_reduce = {}
    opt.reduce_bucket_size = 4
    opt.ipg_buckets = {torch.float32: zero.IPGBucket(buffer=[torch.empty(16, dtype=dtype, device=device)])}
    master = torch.nn.Parameter(torch.zeros(8, dtype=opt.master_weights_and_grads_dtype))
    master.grad = torch.zeros_like(master)
    opt.single_partition_of_fp32_groups = [master]
    opt.get_param_comm_dtype = lambda p: torch.float32
    opt.report_ipg_memory_usage = lambda *args: None
    return opt, param, master


def backward_values(opt, param, values, boundaries):
    for index, (value, boundary) in enumerate(zip(values, boundaries, strict=True)):
        opt.micro_step_id = index
        opt.set_gradient_accumulation_boundary(boundary)
        param.grad = torch.full_like(param, value)
        opt.copy_grads_in_partition(param)
        param.grad = None
    opt._wait_for_offload_copies()


@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_offload_overflow_tracking_does_not_read_device_scalars(bad):
    opt, param, _ = make_optimizer()
    finite = torch.ones_like(param)
    invalid = torch.full_like(param, bad)

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
        opt.update_offload_overflow_tracker(finite)
        opt.update_offload_overflow_tracker(None)
        opt.update_offload_overflow_tracker(invalid)
        opt.update_offload_overflow_tracker(finite)

    # A Python bool conversion here synchronizes once per parameter during backward.
    assert "aten::_local_scalar_dense" not in {event.key for event in profiler.key_averages()}
    assert opt.local_overflow.item()
    opt.reset_cpu_buffers()
    opt.update_offload_overflow_tracker(finite)
    assert not opt.local_overflow.item()


def test_allreduce_and_scatter_accepts_legacy_rank_tensor_buckets():
    opt = zero.DeepSpeedZeroOptimizer.__new__(zero.DeepSpeedZeroOptimizer)
    captured = {}

    def capture(small_bucket,
                communication_data_type,
                log=None,
                divide=True,
                process_group=None,
                bucket_ranks=None,
                output_bucket=None):
        captured["small_bucket"] = small_bucket
        captured["bucket_ranks"] = bucket_ranks
        captured["output_bucket"] = output_bucket

    opt.allreduce_and_copy_with_multiple_ranks = capture
    tensor = torch.ones(2)
    output = torch.empty_like(tensor)

    opt.allreduce_and_scatter([(0, tensor), (1, tensor, output)], torch.float32)

    assert captured["small_bucket"][0] is tensor
    assert captured["small_bucket"][1] is tensor
    assert captured["bucket_ranks"] == [0, 1]
    assert captured["output_bucket"][0] is None
    assert captured["output_bucket"][1] is output


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("cpu_offload", [False, True])
@pytest.mark.parametrize("bucket_size", [4, 8, 16])
def test_oversized_copy_is_independent_and_preserves_routing(dtype, cpu_offload, bucket_size):
    opt, param, _ = make_optimizer(dtype, cpu_offload=cpu_offload)
    opt.reduce_bucket_size = bucket_size
    opt.reduce_ipg_grads = lambda **kwargs: None
    original = torch.arange(8, dtype=dtype, device=param.device)
    param.grad = original
    original_alias = original.view_as(original)
    opt.reduce_independent_p_g_buckets_and_remove_grads(param, 0)
    oversized = param.numel() > bucket_size
    assert (torch.float32 in opt.extra_large_param_to_reduce) == oversized
    assert torch.equal(param.grad, original_alias)
    assert param.grad.dtype == dtype
    independent = not oversized or cpu_offload
    assert (param.grad.data_ptr() != original_alias.data_ptr()) == independent
    original_alias.fill_(42)
    assert torch.equal(param.grad, torch.full_like(param, 42)) != independent
    assert opt.ipg_buckets[torch.float32].elements == 8
    assert opt.ipg_buckets[torch.float32].params == [(0, 0, 0)]


@pytest.mark.parametrize("low_precision", [False, True], ids=["fp32-master", "bf16-master"])
@pytest.mark.parametrize("first_boundary", [False, True], ids=["nonboundary-first", "boundary-first"])
def test_default_offload_accumulates_across_nonboundary_backwards(low_precision, first_boundary):
    opt, param, master = make_optimizer(low_precision=low_precision)
    backward_values(opt, param, [1, 2, 4], [first_boundary, False, True])
    assert torch.equal(master.grad, torch.full_like(master, 7))


@pytest.mark.parametrize("low_precision", [False, True], ids=["fp32-master", "bf16-master"])
def test_boundary_offload_can_be_finalized_without_another_backward(low_precision):
    opt, param, master = make_optimizer(low_precision=low_precision)
    backward_values(opt, param, [3], [True])
    opt.finalize_gradient_accumulation_boundary()
    opt.finalize_gradient_accumulation_boundary()
    opt._wait_for_offload_copies()
    assert torch.equal(master.grad, torch.full_like(master, 3))


@pytest.mark.parametrize("low_precision", [False, True], ids=["fp32-master", "bf16-master"])
def test_single_boundary_offload_avoids_auxiliary_storage_and_copy(monkeypatch, low_precision):
    opt, param, master = make_optimizer(low_precision=low_precision)
    prepare_step(opt, param, master, monkeypatch)
    ref = torch.nn.Parameter(master.detach().clone())
    ref_optimizer = torch.optim.Adam([ref], lr=0.01)
    original_copy = torch.Tensor.copy_
    copies = []

    def count_copy(destination, source, *args, **kwargs):
        copies.append(destination.data_ptr())
        return original_copy(destination, source, *args, **kwargs)

    for value in [2, 3, 4]:
        copies.clear()
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "copy_", count_copy)
            backward_values(opt, param, [value], [True])
        # Pin the resource regression: one partition copy, and no host accumulator is allocated.
        assert copies == [master.grad.data_ptr()]
        assert opt.accumulated_grads_in_cpu[0] is None
        assert torch.equal(master.grad, torch.full_like(master, value))
        opt.finalize_gradient_accumulation_boundary()
        opt.step()
        ref.grad = torch.full_like(ref, value)
        ref_optimizer.step()
        assert torch.equal(master, ref)


@pytest.mark.parametrize("low_precision", [False, True], ids=["fp32-master", "bf16-master"])
@pytest.mark.parametrize("source_offset,dest_offset,num_elements", [(0, 0, 8), (2, 1, 3), (5, 4, 3)])
def test_boundary_first_offload_preserves_owned_fragment_and_accumulation_dtype(low_precision, source_offset,
                                                                                dest_offset, num_elements):
    opt, param, master = make_optimizer(low_precision=low_precision)
    opt.grad_position[0] = [0, source_offset, dest_offset, num_elements]
    master.grad.fill_(123)
    reference = torch.nn.Parameter(torch.zeros_like(param))
    # BF16 rounds 256 + 1 back to 256; accumulating in the FP32 master would differ.
    for value, boundary in [(256, True), (1, False), (2, True)]:
        (reference * value).sum().backward()
        backward_values(opt, param, [value], [boundary])
        opt.finalize_gradient_accumulation_boundary()
        opt._wait_for_offload_copies()
        expected = torch.full_like(master, 123)
        expected.narrow(0, dest_offset, num_elements).copy_(reference.grad.narrow(0, source_offset, num_elements))
        assert torch.equal(master.grad, expected)


def test_reduction_and_offload_consume_owned_oversized_buffer():
    opt, param, master = make_optimizer()
    opt.is_param_in_current_partition = {0: True}
    opt.average_tensor = lambda tensor, dtype: tensor.add_(2)
    param.grad = torch.ones_like(param)
    alias = param.grad.view_as(param)
    opt.reduce_independent_p_g_buckets_and_remove_grads(param, 0)
    alias.fill_(float("nan"))
    opt.reduce_ipg_grads()
    assert torch.equal(master.grad, torch.full_like(master, 3))
    assert param.grad is None
    assert not opt.extra_large_param_to_reduce
    assert not opt.ipg_buckets[torch.float32].params
    assert not opt.local_overflow.item()


class FakeEvent:

    def __init__(self, on_sync=lambda: None):
        self.producer = None
        self.synced = False
        self.on_sync = on_sync
        self.completes = {}

    def record(self, stream):
        self.producer = stream
        self.completes = stream.issued()

    def synchronize(self):
        self.on_sync()
        self.synced = True


class FakeStream:

    def __init__(self):
        self.waited = []
        self.waited_streams = []
        self.operations = 0
        # How many operations of each stream finish before this stream's next operation.
        self.ordered_after = {}

    def issued(self):
        return {**self.ordered_after, self: self.operations}

    def wait_event(self, event):
        self.waited.append(event)
        self._order_after(event.completes)

    def wait_stream(self, stream):
        self.waited_streams.append(stream)
        self._order_after(stream.issued())

    def _order_after(self, completes):
        for stream, operations in completes.items():
            self.ordered_after[stream] = max(self.ordered_after.get(stream, 0), operations)


def fake_accelerator(current):
    return SimpleNamespace(resolves_data_dependency=lambda: False,
                           current_stream=lambda: current,
                           Event=FakeEvent,
                           stream=lambda stream: nullcontext())


@pytest.mark.parametrize("overlap", [False, True])
def test_average_waits_all_producers_even_without_overlap(monkeypatch, overlap):
    opt, _, _ = make_optimizer()
    current, other, consumer = FakeStream(), FakeStream(), FakeStream()
    bucket = opt.ipg_buckets[torch.float32]
    monkeypatch.setattr(zero, "get_accelerator", lambda: fake_accelerator(current))
    opt._record_bucket_producer(bucket)
    monkeypatch.setattr(zero, "get_accelerator", lambda: fake_accelerator(other))
    opt._record_bucket_producer(bucket)
    monkeypatch.setattr(zero, "get_accelerator", lambda: fake_accelerator(current))
    opt.overlap_comm = overlap
    opt.reduction_stream = consumer
    opt.reduce_scatter = False
    opt._record_gradient_stream = lambda tensor, stream: None
    used = consumer if overlap else current
    opt.gradient_reduction_w_predivide = lambda *args: pytest.fail("missing producer waits") if len(used.waited
                                                                                                    ) != 2 else None
    opt.average_tensor(torch.zeros(8), torch.float32)
    assert set(used.waited) == set(bucket.ready_events.values())
    # Overlap keeps the pre-existing compute-waits-on-reduction barrier.
    assert current.waited_streams == ([consumer] if overlap else [])
    bucket.reuse_events[0] = FakeEvent()
    bucket.clear()
    assert not bucket.ready_events
    assert bucket.reuse_events


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("cpu_offload", [False, True])
def test_bucket_accesses_are_ordered_across_hook_streams(monkeypatch, overlap, cpu_offload):
    opt, param, _ = make_optimizer(cpu_offload=cpu_offload)
    opt.reduce_bucket_size = 8
    opt.overlap_comm = overlap
    opt.reduction_stream = FakeStream()
    opt.reduce_scatter = False
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: None)
    opt.ipg_buckets[torch.float32].buffer.append(torch.empty(16, dtype=param.dtype, device=param.device))
    params = [param]
    for index, numel in enumerate([4, 4, 16], start=1):
        extra = torch.nn.Parameter(torch.zeros(numel, dtype=param.dtype, device=param.device))
        extra.param_idx_in_group = index
        opt.param_id[id(extra)] = index
        opt.bit16_groups[0].append(extra)
        opt.params_already_reduced.append(False)
        params.append(extra)
    opt.is_param_in_current_partition = {index: False for index in range(len(params))}
    current = [None]

    @contextmanager
    def on_stream(stream):
        previous, current[0] = current[0], stream
        try:
            yield
        finally:
            current[0] = previous

    accelerator = SimpleNamespace(resolves_data_dependency=lambda: False,
                                  current_stream=lambda: current[0],
                                  Event=FakeEvent,
                                  stream=on_stream)
    monkeypatch.setattr(zero, "get_accelerator", lambda: accelerator)
    first, second, flusher, oversized = FakeStream(), FakeStream(), FakeStream(), FakeStream()
    names = {first: "A", second: "B", flusher: "C", oversized: "D", opt.reduction_stream: "R"}
    # Every access here writes its elements: hook copies, the in-place reduction, autograd's gradient.
    accesses, unordered, reductions = [], [], []

    def access(tensor):
        stream = current[0]
        stream.operations += 1
        # Holding a view keeps the storage alive, so no later tensor can reuse its address.
        view = tensor.view(-1)
        for earlier, operation, previous in accesses:
            same_storage = previous.untyped_storage().data_ptr() == view.untyped_storage().data_ptr()
            overlaps = (previous.storage_offset() < view.storage_offset() + view.numel()
                        and view.storage_offset() < previous.storage_offset() + previous.numel())
            ordered = earlier is stream or stream.ordered_after.get(earlier, 0) >= operation
            if same_storage and overlaps and not ordered:
                unordered.append(f"{names[earlier]}{operation} -> {names[stream]}{stream.operations}")
        accesses.append((stream, stream.operations, view))

    original_copy = torch.Tensor.copy_

    def tracked_copy(destination, source, *args, **kwargs):
        access(destination)
        return original_copy(destination, source, *args, **kwargs)

    def reduce(tensor, dtype):
        access(tensor)
        reductions.append(tensor)

    monkeypatch.setattr(torch.Tensor, "copy_", tracked_copy)
    opt.gradient_reduction_w_predivide = reduce
    # Hooks on A, B, A, D: B's hook flushes A's gradient, the second A hook rewrites elements that flush read,
    # the oversized gradient's hook on D flushes the bucket again, and a flush on C reduces the oversized one.
    for param, stream in zip(params, [first, second, first, oversized]):
        with on_stream(stream):
            param.grad = torch.ones_like(param)
            access(param.grad)
            opt.reduce_independent_p_g_buckets_and_remove_grads(param, 0)
    with on_stream(flusher):
        opt.reduce_ipg_grads()
    assert len(reductions) == 3
    assert unordered == []


@pytest.mark.parametrize("cpu_offload", [False, True])
def test_released_gradient_waits_for_its_reduction(monkeypatch, cpu_offload):
    opt, param, _ = make_optimizer(cpu_offload=cpu_offload)
    opt.reduce_scatter = False
    opt.is_param_in_current_partition = {0: False}
    producer, flusher = FakeStream(), FakeStream()
    # The caching allocator gives a freed block to the next allocation on the block's own stream at once,
    # unless record_stream named the other streams still using it.
    recorded, reads = {}, []
    monkeypatch.setattr(
        torch.Tensor, "record_stream",
        lambda tensor, stream: recorded.setdefault(tensor.untyped_storage().data_ptr(), set()).add(stream))

    def reduce(tensor, dtype):
        if tensor.numel():
            stream = zero.get_accelerator().current_stream()
            stream.operations += 1
            reads.append((stream, stream.operations, tensor))

    opt.gradient_reduction_w_predivide = reduce
    # The oversized gradient comes from its hook's stream; the next flush reduces it on another stream, and a
    # rank that does not own it releases it right after.
    monkeypatch.setattr(zero, "get_accelerator", lambda: fake_accelerator(producer))
    param.grad = torch.ones_like(param)
    opt.reduce_independent_p_g_buckets_and_remove_grads(param, 0)
    monkeypatch.setattr(zero, "get_accelerator", lambda: fake_accelerator(flusher))
    opt.reduce_ipg_grads()
    assert param.grad is None
    [(stream, operation, tensor)] = reads
    assert stream is not producer
    users = recorded.get(tensor.untyped_storage().data_ptr(), set())
    assert stream in users or producer.ordered_after.get(stream, 0) >= operation


def test_first_bucket_write_waits_for_the_allocating_stream(monkeypatch):
    # The caching allocator may give the new bucket a block whose previous tensor still has work queued on the
    # allocating stream, so a hook on another stream must not write the bucket before that work is done.
    opt, param, _ = make_optimizer(cpu_offload=False)
    opt.ready_for_gradients = False
    opt.reduce_bucket_size = 2 * param.numel()
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: None)
    allocating, writer = FakeStream(), FakeStream()
    allocating.operations = 1
    accelerator = fake_accelerator(allocating)
    accelerator.current_device_name = lambda: param.device
    monkeypatch.setattr(zero, "get_accelerator", lambda: accelerator)
    opt.setup_buckets()
    accelerator.current_stream = lambda: writer
    ordered_at_write = []
    original_copy = torch.Tensor.copy_

    def tracked_copy(destination, source, *args, **kwargs):
        ordered_at_write.append(writer.ordered_after.get(allocating, 0))
        return original_copy(destination, source, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", tracked_copy)
    param.grad = torch.ones_like(param)
    opt.reduce_independent_p_g_buckets_and_remove_grads(param, 0)
    assert ordered_at_write == [1]


def test_noncontiguous_reduction_waits_for_and_keeps_its_input(monkeypatch):
    # Without contiguous gradients a flush reads the gradients themselves: it must wait for the streams that
    # produced them, and a rank that does not own one must not free it before the flush has read it.
    opt, param, _ = make_optimizer(cpu_offload=False)
    opt.contiguous_gradients = False
    opt.reduce_bucket_size = param.numel()
    opt.is_param_in_current_partition = {0: False}
    opt.sequence_parallel_size = 1
    opt.gradient_average = False
    opt.unflatten = torch._utils._unflatten_dense_tensors
    producer, flusher = FakeStream(), FakeStream()
    producer.operations = 1
    ordered_at_read, recorded = [], set()

    def flatten(grads):
        flusher.operations += 1
        ordered_at_read.append(flusher.ordered_after.get(producer, 0))
        return torch._utils._flatten_dense_tensors(grads)

    opt.flatten = flatten
    monkeypatch.setattr(dist, "all_reduce", lambda tensor, group=None: None)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: recorded.add(
        (tensor.data_ptr(), stream)))
    monkeypatch.setattr(zero, "get_accelerator", lambda: fake_accelerator(producer))
    param.grad = torch.ones_like(param)
    address = param.grad.data_ptr()
    opt.reduce_independent_p_g_buckets_and_remove_grads(param, 0)
    monkeypatch.setattr(zero, "get_accelerator", lambda: fake_accelerator(flusher))
    opt.reduce_ipg_grads()
    assert param.grad is None
    assert ordered_at_read == [1]
    assert (address, flusher) in recorded or producer.ordered_after.get(flusher, 0) >= flusher.operations


@pytest.mark.parametrize("producers", [1, 2])
def test_bucket_reuse_waits_for_previous_consumer(monkeypatch, producers):
    opt, param, _ = make_optimizer()
    opt.reduce_bucket_size = 16
    bucket = opt.ipg_buckets[torch.float32]
    event = FakeEvent()
    bucket.reuse_events[0] = event
    opt._record_gradient_stream = lambda tensor, stream: None
    for index in range(producers):
        if index:
            param = torch.nn.Parameter(torch.zeros_like(param))
            param.param_idx_in_group = index
            opt.param_id[id(param)] = index
            opt.params_already_reduced.append(False)
        stream = FakeStream()
        monkeypatch.setattr(zero, "get_accelerator", lambda: fake_accelerator(stream))
        param.grad = torch.ones_like(param)
        opt.reduce_independent_p_g_buckets_and_remove_grads(param, 0)
        assert stream.waited == [event]
        assert bucket.reuse_events[0] is event
        assert bucket.ready_events[stream].producer is stream
    assert len(bucket.ready_events) == producers


@pytest.mark.parametrize("bucket_size,elements", [(16, 0), (16, 8), (4, 8)])
def test_only_buffer_consumers_replace_reuse_event(monkeypatch, bucket_size, elements):
    opt, param, _ = make_optimizer()
    opt.reduce_bucket_size = bucket_size
    opt.is_param_in_current_partition = {0: True}
    opt.average_tensor = lambda *args: None
    opt.copy_grads_in_partition = lambda param, group_idx=None: None
    bucket = opt.ipg_buckets[torch.float32]
    bucket.elements = elements
    previous, consumer = FakeEvent(), FakeStream()
    bucket.reuse_events[0] = previous
    if elements:
        param.grad = torch.ones_like(param)
        bucket.params.append((0, 0, 0))
    if elements > bucket_size:
        opt.extra_large_param_to_reduce[torch.float32] = param
    monkeypatch.setattr(zero, "get_accelerator", lambda: fake_accelerator(consumer))
    opt.reduce_ipg_grads()
    if 0 < elements <= bucket_size:
        assert bucket.reuse_events[0] is not previous
        assert bucket.reuse_events[0].producer is consumer
    else:
        assert bucket.reuse_events[0] is previous


def test_cpu_offload_orders_successive_writes_across_streams(monkeypatch):
    opt, param, master = make_optimizer()
    first, second = FakeStream(), FakeStream()
    opt._record_gradient_stream = lambda tensor, stream: None
    monkeypatch.setattr(zero, "get_accelerator", lambda: fake_accelerator(first))
    param.grad = torch.ones_like(param)
    opt.update_offload_overflow_tracker_for_param_grad(param)
    opt.async_inplace_copy_grad_to_fp32_buffer_from_gpu(param)
    assert not first.waited
    event = opt._pending_offload_events.get(first)

    original_copy = torch.Tensor.copy_

    def copy_after_wait(destination, source, **kwargs):
        assert second.waited == [event]
        return original_copy(destination, source, **kwargs)

    monkeypatch.setattr(zero, "get_accelerator", lambda: fake_accelerator(second))
    monkeypatch.setattr(torch.Tensor, "copy_", copy_after_wait)
    param.grad = torch.full_like(param, 3)
    opt.update_offload_overflow_tracker_for_param_grad(param)
    assert second.waited == [event]
    opt.async_inplace_copy_grad_to_fp32_buffer_from_gpu(param)
    assert torch.equal(master.grad, torch.full_like(master, 3))
    assert opt._pending_offload_events[first] is event
    assert opt._pending_offload_events[second].producer is second


def test_record_stream_is_separate_from_readiness(monkeypatch):
    opt, _, _ = make_optimizer()
    stream = FakeStream()
    recorded = []
    monkeypatch.setattr(zero, "get_accelerator", lambda: fake_accelerator(stream))
    opt._record_gradient_stream(SimpleNamespace(record_stream=recorded.append), stream)
    assert recorded == [stream]
    assert not stream.waited


@pytest.mark.parametrize("first_boundary", [False, True], ids=["host-accumulator", "optimizer-partition"])
def test_cpu_accumulator_waits_before_pageable_source_is_read(first_boundary):
    opt, param, master = make_optimizer()
    backward_values(opt, param, [1], [first_boundary])

    # The earlier CPU copy only lands once its event completes.
    def complete_copy():
        if first_boundary:
            master.grad.fill_(3)
        if opt.accumulated_grads_in_cpu[0] is not None:
            opt.accumulated_grads_in_cpu[0].fill_(3)

    event = FakeEvent(complete_copy)
    opt._pending_offload_events["producer"] = event
    opt.micro_step_id = 1
    opt.set_gradient_accumulation_boundary(True)
    param.grad = torch.full_like(param, 4)
    opt.copy_grads_in_partition(param)
    assert event.synced
    assert torch.equal(master.grad, torch.full_like(master, 7))


class NoopTimers:

    def __call__(self, name):
        return SimpleNamespace(start=lambda: None, stop=lambda: None)

    def log(self, names):
        pass


def prepare_step(opt, param, master, monkeypatch, mock_collectives=True):
    if mock_collectives:
        monkeypatch.setattr(zero.dist, "get_rank", lambda **kwargs: 0)
        monkeypatch.setattr(zero.dist, "all_reduce", lambda *args, **kwargs: None)
    monkeypatch.setattr(zero, "all_gather_dp_groups", lambda **kwargs: None)
    monkeypatch.setattr(zero, "see_memory_usage", lambda *args, **kwargs: None)
    opt.custom_loss_scaler = False
    opt.loss_scaler = SimpleNamespace(cur_scale=1.0, update_scale=lambda overflow: None)
    opt.check_grad_overflow = True
    opt.clip_grad = 0.0
    opt.timers = NoopTimers()
    opt.optimizer = torch.optim.Adam([master], lr=0.01)
    opt.torch_autocast_gradscaler = None
    opt.real_dp_process_group = [None]
    opt.parallel_partitioned_bit16_groups = [[param.detach()]]
    opt.param_buffer_of_bit16_for_cpu_offload_groups = [torch.zeros_like(param)]
    opt.bit16_groups_flat = [param.detach()]
    opt.nccl_start_alignment_factor = 2
    opt.allgather_bucket_size = 16
    opt._lazy_init_hp_params_optimizer_state = lambda: None
    opt._update_model_bit16_weights = lambda index: None


def test_step_consumes_gradients_after_offload_copies_complete(monkeypatch):
    opt, param, master = make_optimizer()
    prepare_step(opt, param, master, monkeypatch)
    ref = torch.nn.Parameter(master.detach().clone())
    ref_optimizer = torch.optim.Adam([ref], lr=0.01)
    backward_values(opt, param, [2], [True])
    # Only the completed copy holds the gradient the CPU optimizer must consume.
    event = FakeEvent(lambda: master.grad.fill_(5))
    opt._pending_offload_events["producer"] = event
    opt.step()
    ref.grad = torch.full_like(ref, 5)
    ref_optimizer.step()
    assert event.synced
    assert not opt.overflow
    assert torch.equal(master, ref)


@pytest.mark.parametrize("low_precision", [False, True], ids=["fp32-master", "bf16-master"])
@pytest.mark.parametrize("first_boundary", [False, True], ids=["nonboundary-first", "boundary-first"])
@pytest.mark.parametrize("overflow", [False, True], ids=["successful-step", "overflow-step"])
def test_offload_first_use_after_another_backward_starts_fresh(monkeypatch, low_precision, first_boundary, overflow):
    opt, param, master = make_optimizer(low_precision=low_precision)
    prepare_step(opt, param, master, monkeypatch)
    ref = torch.nn.Parameter(master.detach().clone())
    ref_optimizer = torch.optim.Adam([ref], lr=0.01)
    # Warm the persistent auxiliary buffer before testing first use in a later window.
    backward_values(opt, param, [8], [False])
    opt.finalize_gradient_accumulation_boundary()
    opt.step()
    ref.grad = torch.full_like(ref, 8)
    ref_optimizer.step()
    assert torch.equal(master, ref)
    if overflow:
        # A boundary-only overflow must clear partition-only state without reusing the warmed buffer.
        backward_values(opt, param, [7], [True])
        opt.finalize_gradient_accumulation_boundary()
        opt.local_overflow.fill_(True)
        opt.step()
        assert opt.overflow
        assert torch.equal(master, ref)
    # Other parameters have already contributed to the new window; this one has not.
    opt.micro_step_id = 1
    opt.set_gradient_accumulation_boundary(first_boundary)
    param.grad = torch.full_like(param, 2)
    opt.copy_grads_in_partition(param)
    param.grad = None
    opt.micro_step_id = 2
    opt.set_gradient_accumulation_boundary(True)
    param.grad = torch.full_like(param, 4)
    opt.copy_grads_in_partition(param)
    opt._wait_for_offload_copies()
    assert torch.equal(master.grad, torch.full_like(master, 6))
    opt.step()
    ref.grad = torch.full_like(ref, 6)
    ref_optimizer.step()
    assert torch.equal(master, ref)
    # A later boundary-only window must not reuse the warmed auxiliary sum.
    backward_values(opt, param, [3], [True])
    opt.finalize_gradient_accumulation_boundary()
    opt.step()
    ref.grad = torch.full_like(ref, 3)
    ref_optimizer.step()
    assert torch.equal(master, ref)


@pytest.mark.parametrize("low_precision", [False, True], ids=["fp32-master", "bf16-master"])
def test_idle_parameter_window_does_not_reuse_previous_gradient(monkeypatch, low_precision):
    opt, param, master = make_optimizer(low_precision=low_precision)
    prepare_step(opt, param, master, monkeypatch)
    ref = torch.nn.Parameter(master.detach().clone())
    ref_optimizer = torch.optim.Adam([ref], lr=0.01)

    backward_values(opt, param, [2], [True])
    opt.step()
    ref.grad = torch.full_like(ref, 2)
    ref_optimizer.step()
    assert torch.equal(master, ref)

    # The parameter receives no gradient in this window, so the optimizer must see zero, not the stale sum.
    opt.micro_step_id = 0
    opt.set_gradient_accumulation_boundary(True)
    opt.step()
    ref.grad = torch.zeros_like(ref)
    ref_optimizer.step()
    assert torch.equal(master, ref)


@pytest.mark.parametrize("low_precision", [False, True], ids=["fp32-master", "bf16-master"])
def test_idle_parameter_stays_zero_beside_active_neighbor(monkeypatch, low_precision):
    opt, first, _ = make_optimizer(low_precision=low_precision)
    dtype, device = first.dtype, first.device
    second = torch.nn.Parameter(torch.zeros_like(first))
    second.param_idx_in_group = 1
    opt.param_id[id(second)] = 1
    # Both parameters write neighboring slices of one group buffer and one partition gradient.
    opt.grad_position = {0: [0, 0, 0, 8], 1: [0, 0, 8, 8]}
    opt.bit16_groups = [[first, second]]
    opt.params_in_partition = [[first, second]]
    opt.params_already_reduced = [False, False]
    opt.partition_size = [16]
    master = torch.nn.Parameter(torch.zeros(16, dtype=opt.master_weights_and_grads_dtype))
    master.grad = torch.zeros_like(master)
    opt.single_partition_of_fp32_groups = [master]
    prepare_step(opt, first, master, monkeypatch)
    opt.parallel_partitioned_bit16_groups = [[torch.zeros(16, dtype=dtype, device=device)]]
    opt.param_buffer_of_bit16_for_cpu_offload_groups = [torch.zeros(16, dtype=dtype, device=device)]
    opt.bit16_groups_flat = [torch.zeros(16, dtype=dtype, device=device)]
    ref = torch.nn.Parameter(master.detach().clone())
    ref_optimizer = torch.optim.Adam([ref], lr=0.01)

    def window(grads):
        for micro_step, boundary in enumerate([False, True]):
            opt.micro_step_id = micro_step
            opt.set_gradient_accumulation_boundary(boundary)
            for param, values in grads:
                param.grad = torch.full_like(param, values[micro_step])
                opt.copy_grads_in_partition(param)
                param.grad = None
        opt._wait_for_offload_copies()
        opt.finalize_gradient_accumulation_boundary()
        opt.step()

    window([(first, [1, 3]), (second, [2, 4])])
    ref.grad = torch.cat([torch.full((8, ), 4.0), torch.full((8, ), 6.0)]).to(ref.dtype)
    ref_optimizer.step()
    assert torch.equal(master, ref)

    # Only the first parameter runs; the idle neighbor's slice must reach Adam as zero, not its previous sum.
    window([(first, [5, 7])])
    ref.grad = torch.cat([torch.full((8, ), 12.0), torch.zeros(8)]).to(ref.dtype)
    ref_optimizer.step()
    assert torch.equal(master, ref)


@pytest.mark.parametrize("operation", ["reset", "legacy_load", "universal_load"])
def test_cpu_buffer_reuse_waits_for_offload_copies(operation):
    opt, _, _ = make_optimizer()
    event = FakeEvent()
    opt._pending_offload_events["producer"] = event
    opt._load_legacy_checkpoint = lambda *args: None
    opt._load_universal_checkpoint = lambda *args: None
    if operation == "reset":
        opt.reset_cpu_buffers()
    else:
        opt.load_state_dict([], checkpoint_folder="checkpoint" if operation == "universal_load" else None)
    assert event.synced
    assert not opt._pending_offload_events


def _distributed_default_training(rank, rendezvous):
    os.environ["LOCAL_RANK"] = str(rank)
    accelerator = get_accelerator()
    accelerator.set_device(rank)
    device = accelerator.device_name()
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(__compatible_ops__, "deepspeed_shm_comm", False)
        dist.init_distributed(accelerator.communication_backend_name(),
                              auto_mpi_discovery=False,
                              init_method=rendezvous,
                              rank=rank,
                              world_size=2,
                              timeout=timedelta(seconds=60))
    try:
        # ZeRO-1 and NVMe offload share the CPU gradient path, so they must be protected too.
        constructor_cases = [
            (True, True, None, False),
            (True, False, None, False),
            (False, True, "cpu", True),
            (True, True, "none", False),
            (True, True, "cpu", True),
            (True, False, "cpu", True),
            (True, True, "nvme", True),
        ]
        for partition_grads, contiguous, offload, expected in constructor_cases:
            model = torch.nn.Linear(4, 4).to(device)
            offload_config = DeepSpeedZeroOffloadOptimizerConfig(device=offload) if offload else None
            opt = zero.DeepSpeedZeroOptimizer(torch.optim.SGD(model.parameters(), lr=0.01), {
                param: name
                for name, param in model.named_parameters()
            },
                                              NoopTimer(), {},
                                              partition_grads=partition_grads,
                                              contiguous_gradients=contiguous,
                                              offload_optimizer_config=offload_config,
                                              reduce_bucket_size=8)
            assert opt._offload_gradient_safety_enabled is expected
            opt.destroy()

        # Use actual two-rank training and an independent full-batch reference.
        cases = [
            ({
                "stage": 2
            }, False),
            ({
                "stage": 2,
                "overlap_comm": True
            }, False),
            ({
                "stage": 2,
                "offload_optimizer": {
                    "device": "cpu"
                }
            }, True),
            ({
                "stage": 2,
                "offload_optimizer": {
                    "device": "cpu"
                },
                "overlap_comm": True
            }, True),
            ({
                "stage": 2,
                "offload_optimizer": {
                    "device": "cpu"
                },
                "contiguous_gradients": False
            }, True),
            ({
                "stage": 1
            }, False),
            ({
                "stage": 1,
                "offload_optimizer": {
                    "device": "cpu"
                }
            }, True),
        ]
        for zero_config, expected in cases:
            torch.manual_seed(42)
            model = torch.nn.Linear(4, 4)
            reference = copy.deepcopy(model)
            reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
            model.to(device)
            config = {
                "train_micro_batch_size_per_gpu": 2,
                "gradient_accumulation_steps": 2,
                "zero_allow_untested_optimizer": True,
                "zero_force_ds_cpu_optimizer": False,
                "zero_optimization": {
                    "reduce_bucket_size": 8,
                    **zero_config
                },
            }
            engine, opt, _, _ = deepspeed.initialize(model=model,
                                                     optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
                                                     config=config,
                                                     dist_init_required=False)
            try:
                assert opt._offload_gradient_safety_enabled is expected
                for step in range(2):
                    reference_optimizer.zero_grad()
                    for microstep in range(2):
                        inputs = (torch.arange(16, dtype=torch.float32).reshape(4, 4) + step + microstep) / 16
                        target = inputs.flip(-1) / 2
                        (torch.nn.functional.mse_loss(reference(inputs), target) / 2).backward()
                        local_inputs = inputs.chunk(2)[rank].to(device)
                        local_target = target.chunk(2)[rank].to(device)
                        engine.backward(torch.nn.functional.mse_loss(engine(local_inputs), local_target))
                        if microstep == 1:
                            for param, ref in zip(model.parameters(), reference.parameters()):
                                torch.testing.assert_close(param.get_full_hp_grad().cpu(),
                                                           ref.grad,
                                                           rtol=1e-5,
                                                           atol=1e-6,
                                                           msg=f"gradient mismatch: {zero_config}, step={step}")
                        engine.step()
                    reference_optimizer.step()
                    assert engine.global_steps == step + 1
                    for param, ref in zip(model.parameters(), reference.parameters()):
                        torch.testing.assert_close(param.cpu(), ref, rtol=1e-5, atol=1e-6)
            finally:
                engine.destroy()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(get_accelerator().device_name() not in ("cpu", "cuda")
                    or (get_accelerator().device_name() == "cuda" and get_accelerator().device_count() < 2),
                    reason="Requires CPU or two CUDA devices")
def test_two_rank_offload_and_nonoffload_training(tmp_path):
    torch.multiprocessing.spawn(_distributed_default_training,
                                args=(f"file://{tmp_path / 'training-rendezvous'}", ),
                                nprocs=2,
                                join=True)


@pytest.mark.skipif(get_accelerator().device_name() != "cuda" or not get_accelerator().is_available(),
                    reason="CUDA required for actual stream ordering")
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("cpu_offload", [False, True])
@pytest.mark.parametrize("bucket_size", [4, 16], ids=["oversized", "bucketed"])
def test_cuda_producer_handoff(overlap, cpu_offload, bucket_size):
    opt, param, _ = make_optimizer(device="cuda", cpu_offload=cpu_offload)
    opt.reduce_bucket_size = bucket_size
    producer, consumer = get_accelerator().Stream(), get_accelerator().Stream()
    opt.reduction_stream = consumer
    opt.overlap_comm = overlap
    opt.reduce_ipg_grads = lambda **kwargs: None
    # A reduction that does not wait for the producer reads these zeros instead of the gradient.
    param.grad = torch.zeros_like(param)
    opt.ipg_buckets[torch.float32].buffer[0].zero_()
    producer.wait_stream(get_accelerator().current_stream())
    consumer.wait_stream(get_accelerator().current_stream())
    with get_accelerator().stream(producer):
        torch.cuda._sleep(2_000_000)  #ignore-cuda
        param.grad.fill_(7)
        opt.reduce_independent_p_g_buckets_and_remove_grads(param, 0)
    opt.reduce_scatter = False
    result = []
    opt.gradient_reduction_w_predivide = lambda tensor, dtype: result.append(tensor.clone())
    with get_accelerator().stream(consumer):
        opt.average_tensor(param.grad.view(-1), torch.float32)
    consumer.synchronize()
    assert torch.equal(result[0].cpu(), torch.full((8, ), 7, dtype=torch.bfloat16))


@pytest.mark.skipif(get_accelerator().device_name() != "cuda" or not get_accelerator().is_available(),
                    reason="CUDA required for actual stream ordering")
@pytest.mark.parametrize("cpu_offload", [False, True])
def test_cuda_bucket_rewrite_waits_for_reduction(cpu_offload):
    opt, param, _ = make_optimizer(device="cuda", cpu_offload=cpu_offload)
    opt.reduce_bucket_size = 8
    opt.reduce_scatter = False
    later = torch.nn.Parameter(torch.zeros(4, dtype=param.dtype, device="cuda"))
    later.param_idx_in_group = 1
    opt.param_id[id(later)] = 1
    opt.bit16_groups[0].append(later)
    opt.params_already_reduced.append(False)
    opt.is_param_in_current_partition = {0: False, 1: False}
    result = []
    opt.gradient_reduction_w_predivide = lambda tensor, dtype: result.append(tensor.clone())
    writer, reducer = get_accelerator().Stream(), get_accelerator().Stream()
    writer.wait_stream(get_accelerator().current_stream())
    with get_accelerator().stream(writer):
        param.grad = torch.full_like(param, 7)
        opt.reduce_independent_p_g_buckets_and_remove_grads(param, 0)
    reducer.wait_stream(writer)
    # The flush reads the bucket late, as when it is queued behind a collective, while the next hook
    # writes the same elements from another stream.
    with get_accelerator().stream(reducer):
        torch.cuda._sleep(2_000_000)  #ignore-cuda
        opt.reduce_ipg_grads()
    with get_accelerator().stream(writer):
        later.grad = torch.full_like(later, 9)
        opt.reduce_independent_p_g_buckets_and_remove_grads(later, 0)
    reducer.synchronize()
    assert torch.equal(result[0].cpu(), torch.full((8, ), 7, dtype=torch.bfloat16))


@pytest.mark.skipif(get_accelerator().device_name() != "cuda" or not get_accelerator().is_available(),
                    reason="CUDA required for actual stream ordering")
@pytest.mark.parametrize("zero_stage", [1, 2])
class TestFullGradAccessAfterOffloadBackward(DistributedTest):
    world_size = 1

    @pytest.mark.parametrize("access", ["get", "set"])
    def test_waits_for_host_gradient_copies(self, zero_stage, access):
        if not __compatible_ops__[deepspeed.ops.op_builder.CPUAdamBuilder.NAME]:
            pytest.skip("CPUAdam is required for offloaded low-precision masters")
        if not get_accelerator().is_bf16_supported():
            pytest.skip("BF16 is not supported")
        device = get_accelerator().current_device_name()
        torch.manual_seed(42)
        model = torch.nn.Linear(4, 4)
        reference = copy.deepcopy(model).to(device=device, dtype=torch.bfloat16)
        config = {
            "train_micro_batch_size_per_gpu": 2,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 0.01
                }
            },
            # The host converts a bf16 host gradient on read, outside the copy's stream order.
            "bf16": {
                "enabled": True,
                "bf16_master_weights_and_grads": True
            },
            "zero_optimization": {
                "stage": zero_stage,
                "offload_optimizer": {
                    "device": "cpu"
                }
            },
        }
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        inputs = torch.randn(2, 2, 4, device=device, dtype=torch.bfloat16)
        # The first backward initializes cuBLAS on the autograd thread, which synchronizes the device.
        engine.backward(engine(inputs[0]).float().pow(2).mean())
        engine.step()
        reference.load_state_dict(engine.module.state_dict())
        reference(inputs[1]).float().pow(2).mean().backward()

        loss = engine(inputs[1]).float().pow(2).mean()
        # Hold back the boundary copies to the host, as a collective waiting for a slower rank does.
        torch.cuda._sleep(200_000_000)  #ignore-cuda
        engine.backward(loss)
        if access == "get":
            for param, ref in zip(engine.module.parameters(), reference.parameters()):
                torch.testing.assert_close(safe_get_full_grad(param).to(ref.dtype), ref.grad)
        else:
            value = torch.full((4, 4), 0.5)
            safe_set_full_grad(engine.module.weight, value)
            get_accelerator().synchronize()
            torch.testing.assert_close(safe_get_full_grad(engine.module.weight).cpu(), value)
        engine.destroy()
