# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""Storage ownership and ordering of native segment-KI GLU projections."""

from contextlib import ExitStack

import pytest
import torch

from deepspeed.accelerator import get_accelerator
from deepspeed.module_inject.kernel_reference import grouped_linear as ref_grouped_linear
from deepspeed.ops.module_inject import get_fused_glu_op

DEV = get_accelerator().device_name()
pytestmark = pytest.mark.skipif(DEV != "cuda", reason="requires the native CUDA GLU backend")  #ignore-cuda


def test_glu_concat_cache_hit():
    # A WMMA-only run cannot validate storage reuse or stream ordering.
    # Verify one cold concat followed by a real hit on cache-capable devices.
    op = get_fused_glu_op()
    x = torch.ones(8, 128, device=DEV, dtype=torch.bfloat16)
    weights = [torch.ones(64, 128, device=DEV, dtype=x.dtype) for _ in range(2)]
    op.refresh_weights()
    with torch.autograd.profiler.profile() as profile:
        op.grouped_linear(x, weights, True)
        op.grouped_linear(x, weights, True)
    cats = sum(event.name == "aten::cat" for event in profile.function_events)
    if not cats:
        pytest.skip("this dispatch uses no cached concatenation")
    assert cats == 1
    op.refresh_weights()


def test_glu_cache_does_not_retain_parameters():
    from torch.multiprocessing.reductions import StorageWeakRef

    op = get_fused_glu_op()
    x = torch.ones(8, 128, device=DEV, dtype=torch.bfloat16)
    weights = [torch.nn.Parameter(torch.ones(64, 128, device=DEV, dtype=x.dtype)) for _ in range(2)]
    refs = [StorageWeakRef(w.untyped_storage()) for w in weights]
    with torch.enable_grad():
        op.grouped_linear(x, weights, True)
    del weights
    assert all(ref.expired() for ref in refs)


@pytest.mark.parametrize("replace", [0, 1])
@torch.no_grad()
def test_glu_recycled_weight_address(replace):
    """A new gate or up allocation at the same address must get its own projection."""
    if not hasattr(torch.cuda, "MemPool"):  #ignore-cuda
        pytest.skip("requires a private allocation pool to isolate address reuse")
    op = get_fused_glu_op()
    x = torch.ones(8, 128, device=DEV, dtype=torch.bfloat16)
    pool = torch.cuda.MemPool()  #ignore-cuda
    weights = [torch.full((64, 128), 1 / 128, device=DEV, dtype=x.dtype) for _ in range(2)]
    with torch.cuda.use_mem_pool(pool):  #ignore-cuda
        weights[replace] = weights[replace].clone()
    address = weights[replace].data_ptr()
    op.grouped_linear(x, weights, True)
    weights[replace] = None
    with torch.cuda.use_mem_pool(pool):  #ignore-cuda
        weights[replace] = torch.full_like(weights[1 - replace], -1 / 128)
    if weights[replace].data_ptr() != address:
        pytest.skip("allocator did not recycle the released weight address")

    actual = op.grouped_linear(x, weights, True)[0]
    expected = ref_grouped_linear(x.float(), [w.float() for w in weights], True)[0]
    torch.testing.assert_close(actual.float(), expected, atol=5e-3, rtol=5e-3)


@pytest.mark.parametrize("transpose", [0, 1], ids=["gate", "up"])
@torch.no_grad()
def test_glu_shared_storage_with_different_strides(transpose):
    """A transpose can preserve both the pointer and the shape."""
    op = get_fused_glu_op()
    # Stay above the two-tile WMMA range, which requires contiguous weights.
    # Backends that cache the concatenation still use it for this batch size.
    x = torch.ones(128, 128, device=DEV, dtype=torch.bfloat16)
    weights = [torch.full((128, 128), 1 / 128, device=DEV, dtype=x.dtype) for _ in range(2)]
    weights[transpose][0].neg_()
    op.grouped_linear(x, weights, True)
    weights[transpose] = weights[transpose].t()
    actual = op.grouped_linear(x, weights, True)[0]
    expected = ref_grouped_linear(x.float(), [w.float() for w in weights], True)[0]
    torch.testing.assert_close(actual.float(), expected, atol=5e-3, rtol=5e-3)


@pytest.mark.parametrize("capture", [False, True], ids=["eager", "replay"])
@torch.no_grad()
def test_glu_pending_concat_on_another_stream(capture):
    """Both eager dispatch and graph replay can race a pending concat."""
    op = get_fused_glu_op()
    accelerator = get_accelerator()
    x = torch.ones(8, 128, device=DEV, dtype=torch.bfloat16)
    weights = [torch.full((64, 128), sign / 128, device=DEV, dtype=x.dtype) for sign in (1, -1)]
    expected = ref_grouped_linear(x.float(), [w.float() for w in weights], True)[0]
    producer, consumer = accelerator.Stream(), accelerator.Stream()
    # Warm both streams with the opposite result, so a recycled buffer
    # cannot make an unsynchronized read look like a valid cache hit.
    weights[1].neg_()
    for stream in (producer, consumer):
        stream.wait_stream(accelerator.current_stream())
        with accelerator.stream(stream):
            op.grouped_linear(x, weights, True)
        stream.synchronize()
    op.refresh_weights()
    weights[1].neg_()
    graph = accelerator.create_graph() if capture else None
    producer.wait_stream(accelerator.current_stream())
    consumer.wait_stream(accelerator.current_stream())
    with accelerator.stream(producer):
        torch.cuda._sleep(100_000_000)  #ignore-cuda
        op.grouped_linear(x, weights, True)
        if capture:
            # The graph context manager synchronizes at entry, hiding this race.
            graph.capture_begin()
            captured = op.grouped_linear(x, weights, True)[0]
            graph.capture_end()
    assert not producer.query(), "the producer must still be running"
    with accelerator.stream(consumer):
        if capture:
            accelerator.replay_graph(graph)
            observed = captured.clone()
        else:
            observed = op.grouped_linear(x, weights, True)[0]
    consumer.synchronize()
    producer.synchronize()
    torch.testing.assert_close(observed.float(), expected, atol=5e-3, rtol=5e-3)


@torch.no_grad()
def test_glu_capture_does_not_publish_uninitialized_weights():
    """A captured concat has not run yet when an eager caller first sees the weights."""
    op = get_fused_glu_op()
    x = torch.ones(8, 128, device=DEV, dtype=torch.bfloat16)
    weights = [torch.full((64, 128), sign / 128, device=DEV, dtype=x.dtype) for sign in (1, -1)]
    expected = ref_grouped_linear(x.float(), [w.float() for w in weights], True)[0]
    accelerator = get_accelerator()
    stream = accelerator.Stream()
    stream.wait_stream(accelerator.current_stream())
    with accelerator.stream(stream):
        op.grouped_linear(x, weights, True)
    stream.synchronize()
    op.refresh_weights()

    graph = accelerator.create_graph()
    with accelerator.capture_to_graph(graph, stream=stream):
        captured = op.grouped_linear(x, weights, True)[0]
    eager = op.grouped_linear(x, weights, True)[0]
    torch.testing.assert_close(eager.float(), expected, atol=5e-3, rtol=5e-3)
    accelerator.replay_graph(graph)
    torch.testing.assert_close(captured.float(), expected, atol=5e-3, rtol=5e-3)


@torch.no_grad()
def test_glu_refresh_preserves_concurrent_tp_replay():
    """A second model can use its new projections before the first one finishes decoding."""
    from deepspeed.module_inject import segment_ki as ki

    accelerator = get_accelerator()
    op = get_fused_glu_op()
    first, second = torch.nn.Module(), torch.nn.Module()
    for model in (first, second):
        ki._bind_backend(model, "_op", op, {}, lambda m: (m._op, ))
    x = torch.ones(8, 128, device=DEV, dtype=torch.bfloat16)
    a = [torch.full((64, 128), 1 / 128, device=DEV, dtype=x.dtype) for _ in range(2)]
    b = [w.clone() for w in a]
    op.refresh_weights()
    expected = op.grouped_linear(x, a, True)[0].clone()
    op.grouped_linear(x, b, True)
    accelerator.current_stream().synchronize()
    with ki.segki_capture(first, accelerator) as graph:
        captured = op.grouped_linear(x, a, True)[0]
    with ExitStack() as other_reader:
        with ki.segki_tp_rollout(first):
            for _ in range(2):
                b[1].neg_()
                ki.segki_refresh(second)
                actual = op.grouped_linear(x, b, True)[0]
                reference = ref_grouped_linear(x.float(), [w.float() for w in b], True)[0]
                torch.testing.assert_close(actual.float(), reference, atol=5e-3, rtol=5e-3)
                ki.segki_replay(graph, accelerator)
                torch.testing.assert_close(captured, expected)
            # A second reader starts after the refresh and outlives the first.
            other_reader.enter_context(ki.segki_tp_rollout(first))
        ki.segki_replay(graph, accelerator)
        torch.testing.assert_close(captured, expected)
