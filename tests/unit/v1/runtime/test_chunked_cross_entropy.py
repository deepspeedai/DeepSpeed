# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""The chunked causal-LM loss must equal Hugging Face's ForCausalLMLoss, in value and in gradient."""

import importlib.util

import pytest
import torch

loss_utils = pytest.importorskip("transformers.loss.loss_utils")

# NVML-based discovery leaves CUDA uninitialized in the parent before pytest --forked starts workers.
_CUDA_AVAILABLE = torch.cuda.device_count() > 0  #ignore-cuda
_TRITON_ON_CUDA = (_CUDA_AVAILABLE and importlib.util.find_spec("triton") is not None
                   and getattr(torch.version, "hip", None) is None)
# Each backend on the device it runs on; the Triton one only where CUDA and Triton exist.
BACKEND_DEVICES = [
    pytest.param("torch", "cpu", id="torch"),
    pytest.param("triton",
                 "cuda",
                 id="triton",
                 marks=pytest.mark.skipif(not _TRITON_ON_CUDA, reason="the Triton backend needs CUDA and Triton")),
]


@pytest.fixture(autouse=True)
def _load_loss_runtime_in_the_worker(request):
    global ChunkedCausalLMLoss, chunked_cross_entropy, install_chunked_causal_lm_loss, triton_backend_available
    global _TRITON_ON_CUDA
    # The shared Triton helper probes its driver on import, so load it after pytest has forked its worker.
    from deepspeed.runtime.chunked_cross_entropy import (ChunkedCausalLMLoss, chunked_cross_entropy,
                                                         install_chunked_causal_lm_loss, triton_backend_available)
    _TRITON_ON_CUDA = _CUDA_AVAILABLE and triton_backend_available()
    if "backend" in request.fixturenames and request.getfixturevalue("backend") == "triton" and not _TRITON_ON_CUDA:
        pytest.skip("the Triton backend needs CUDA and Triton")


def _inputs(batch, seq, vocab, dtype, seed=0, ignore_every=5, device="cpu"):
    generator = torch.Generator().manual_seed(seed)
    # A wide logit range exercises the log-sum-exp stabilization.
    logits = (torch.randn(batch, seq, vocab, generator=generator) * 6).to(dtype)
    labels = torch.randint(0, vocab, (batch, seq), generator=generator)
    labels[:, ::ignore_every] = -100
    return logits.to(device), labels.to(device)


def _loss_and_grad(loss_function, logits, labels, vocab, **kwargs):
    leaf = logits.clone().requires_grad_(True)
    loss = loss_function(leaf, labels, vocab, **kwargs)
    loss.backward()
    return loss.detach(), leaf.grad


def _ordered_bits(tensor):
    """Integers whose difference is the distance in representable values, for 16-bit floats."""
    bits = tensor.contiguous().view(torch.int16).to(torch.int32)
    return torch.where(bits < 0, -32768 - bits, bits)


def _ulp_distance_statistics(actual, expected, rows_per_chunk):
    actual_rows = actual.reshape(-1, actual.shape[-1])
    expected_rows = expected.reshape(-1, expected.shape[-1])
    max_distance = 0
    matching = 0
    for start in range(0, actual_rows.shape[0], rows_per_chunk):
        distance = (_ordered_bits(actual_rows[start:start + rows_per_chunk]) -
                    _ordered_bits(expected_rows[start:start + rows_per_chunk])).abs()
        max_distance = max(max_distance, distance.max().item())
        matching += (distance == 0).sum().item()
    return max_distance, matching / actual.numel()


@pytest.mark.parametrize("backend, device", BACKEND_DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("block_rows", [None, 7])
def test_matches_hugging_face_loss_and_gradient(backend, device, dtype, block_rows):
    # A vocabulary larger than one Triton tile, and not a multiple of it, crosses tile boundaries.
    vocab = 4099 if backend == "triton" else 257
    logits, labels = _inputs(2, 33, vocab, dtype, device=device)

    expected_loss, expected_grad = _loss_and_grad(loss_utils.ForCausalLMLoss, logits, labels, vocab)
    loss, grad = _loss_and_grad(ChunkedCausalLMLoss(block_rows=block_rows, backend=backend), logits, labels, vocab)

    assert loss.dtype == expected_loss.dtype == torch.float32
    torch.testing.assert_close(loss, expected_loss, rtol=1e-6, atol=1e-6)
    assert grad.dtype == dtype
    if dtype == torch.float32:
        torch.testing.assert_close(grad, expected_grad, rtol=1e-5, atol=1e-8)
    else:
        # Both round the same FP32 gradient formula to the logits' dtype once; FP32 evaluation order
        # may move a value that sits on a rounding boundary by one representable step.
        distance = (_ordered_bits(grad) - _ordered_bits(expected_grad)).abs()
        assert distance.max().item() <= 1
        assert (distance == 0).float().mean().item() >= 0.99


@pytest.mark.parametrize("backend, device", BACKEND_DEVICES)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("masked_tiles", [(0, 4096), (0, 8192), (4096, 8192), (8192, 12288)])
def test_masked_vocabulary_tiles_match_cross_entropy(backend, device, dtype, masked_tiles):
    # A masked prefix must not poison later finite tiles, even when their maximum is negative.
    generator = torch.Generator().manual_seed(41)
    logits = torch.randn(4, 12291, generator=generator) * 3
    if masked_tiles == (0, 8192):
        logits -= 1000
    logits[:, masked_tiles[0]:masked_tiles[1]] = -float("inf")
    logits = logits.to(device=device, dtype=dtype)
    target = torch.tensor([12288, 12289, -100, 12290], device=device)

    for reduction in ("none", "sum", "mean"):
        reference = logits.clone().requires_grad_(True)
        actual = logits.clone().requires_grad_(True)
        expected_loss = torch.nn.functional.cross_entropy(reference.float(), target, reduction=reduction)
        loss = chunked_cross_entropy(actual, target, reduction=reduction, backend=backend)
        expected_loss.sum().backward()
        loss.sum().backward()

        assert torch.isfinite(loss).all()
        assert torch.isfinite(actual.grad).all()
        torch.testing.assert_close(loss, expected_loss, rtol=1e-5, atol=2e-4)
        rtol = 2e-4 if dtype == torch.float32 else 1e-2
        torch.testing.assert_close(actual.grad, reference.grad, rtol=rtol, atol=2e-7)
        assert torch.count_nonzero(actual.grad[:, masked_tiles[0]:masked_tiles[1]]) == 0
        assert torch.count_nonzero(actual.grad[2]) == 0


@pytest.mark.parametrize("backend, device", BACKEND_DEVICES)
def test_normalizes_by_num_items_in_batch_like_hugging_face(backend, device):
    vocab = 64
    logits, labels = _inputs(2, 17, vocab, torch.bfloat16, seed=3, device=device)
    num_items = torch.tensor(50)

    expected_loss, expected_grad = _loss_and_grad(loss_utils.ForCausalLMLoss,
                                                  logits,
                                                  labels,
                                                  vocab,
                                                  num_items_in_batch=num_items)
    loss, grad = _loss_and_grad(ChunkedCausalLMLoss(backend=backend),
                                logits,
                                labels,
                                vocab,
                                num_items_in_batch=num_items)

    torch.testing.assert_close(loss, expected_loss, rtol=1e-6, atol=1e-6)
    distance = (_ordered_bits(grad) - _ordered_bits(expected_grad)).abs()
    assert distance.max().item() <= 1


@pytest.mark.parametrize("labels_kind", ["long", "float", "none"])
def test_uses_given_shift_labels_like_hugging_face(labels_kind):
    vocab = 64
    logits, labels = _inputs(1, 19, vocab, torch.float32, seed=4)
    shift_labels = torch.roll(labels, shifts=-3, dims=-1)
    if labels_kind == "float":
        labels = labels.float() + 0.5
    elif labels_kind == "none":
        labels = None

    expected_loss, expected_grad = _loss_and_grad(loss_utils.ForCausalLMLoss,
                                                  logits,
                                                  labels,
                                                  vocab,
                                                  shift_labels=shift_labels)
    loss, grad = _loss_and_grad(ChunkedCausalLMLoss(), logits, labels, vocab, shift_labels=shift_labels)

    torch.testing.assert_close(loss, expected_loss, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("backend, device", BACKEND_DEVICES)
@pytest.mark.parametrize("block_rows", [0, -1])
def test_nonpositive_block_rows_are_rejected_at_all_public_entry_points(backend, device, block_rows):
    with pytest.raises(ValueError, match="block_rows"):
        ChunkedCausalLMLoss(block_rows=block_rows, backend=backend)
    logits = torch.zeros((4, 8), device=device)
    target = torch.ones(4, dtype=torch.long, device=device)
    with pytest.raises(ValueError, match="block_rows"):
        chunked_cross_entropy(logits, target, block_rows=block_rows, backend=backend)

    model = _tiny_causal_lm(seed=17)
    original_loss = model.loss_function
    with pytest.raises(ValueError, match="block_rows"):
        install_chunked_causal_lm_loss(model, block_rows=block_rows, backend=backend)
    assert model.loss_function is original_loss


def test_fractional_block_rows_are_not_silently_coerced():
    with pytest.raises(TypeError, match="block_rows"):
        ChunkedCausalLMLoss(block_rows=0.5)
    with pytest.raises(TypeError, match="block_rows"):
        chunked_cross_entropy(torch.zeros(4, 8), torch.ones(4, dtype=torch.long), block_rows=0.5)


@pytest.mark.parametrize("backend, device", BACKEND_DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bool, torch.int32])
def test_nonlong_class_indices_are_rejected_like_the_stock_loss(backend, device, dtype):
    logits, labels = _inputs(1, 7, 17, torch.float32, seed=19, device=device)
    value = 1.5 if dtype == torch.float32 else 1
    bad = torch.full(labels.shape, value, dtype=dtype, device=device)
    loss_function = ChunkedCausalLMLoss(block_rows=3, backend=backend)
    with pytest.raises(RuntimeError):
        loss_utils.ForCausalLMLoss(logits, bad, 17)
    with pytest.raises(RuntimeError):
        loss_function(logits, bad, 17)
    with pytest.raises(RuntimeError):
        loss_utils.ForCausalLMLoss(logits, labels, 17, shift_labels=bad)
    with pytest.raises(RuntimeError):
        loss_function(logits, labels, 17, shift_labels=bad)
    with pytest.raises(RuntimeError):
        torch.nn.functional.cross_entropy(logits.reshape(-1, 17), bad.reshape(-1))
    with pytest.raises(RuntimeError):
        chunked_cross_entropy(logits.reshape(-1, 17), bad.reshape(-1), backend=backend)


def test_torch_20_uses_the_one_argument_async_assert_contract(monkeypatch):
    generator = torch.Generator().manual_seed(23)
    logits = torch.randn(4, 8, generator=generator).requires_grad_(True)
    target = torch.tensor([1, 2, 3, 4])
    expected_logits = logits.detach().clone().requires_grad_(True)
    expected = torch.nn.functional.cross_entropy(expected_logits, target)
    expected.backward()
    assert_async = torch._assert_async

    def legacy_assert_async(condition):
        return assert_async(condition)

    # This collaborator exposes the documented Torch 2.0 signature while still executing the real assertion.
    monkeypatch.setattr(torch, "__version__", "2.0.0")
    monkeypatch.setattr(torch, "_assert_async", legacy_assert_async)
    actual = chunked_cross_entropy(logits, target, backend="torch")
    actual.backward()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(logits.grad, expected_logits.grad, rtol=1e-5, atol=1e-8)
    with pytest.raises(RuntimeError):
        chunked_cross_entropy(logits.detach(), torch.tensor([1, 8, 3, 4]), backend="torch")


@pytest.mark.parametrize("backend, device", BACKEND_DEVICES)
def test_ignored_rows_get_no_gradient_and_all_ignored_is_nan(backend, device):
    logits = torch.randn(6, 11, device=device, requires_grad=True)
    target = torch.tensor([3, -100, 5, -100, 0, 10], device=device)

    chunked_cross_entropy(logits, target, block_rows=4, backend=backend).backward()
    assert torch.all(logits.grad[1] == 0) and torch.all(logits.grad[3] == 0)
    assert torch.all(logits.grad[0] != 0)

    all_ignored = torch.full((6, ), -100, device=device)
    expected = torch.nn.functional.cross_entropy(logits.detach(), all_ignored)
    assert torch.isnan(expected) and torch.isnan(chunked_cross_entropy(logits.detach(), all_ignored, backend=backend))


@pytest.mark.parametrize("backend, device", BACKEND_DEVICES)
def test_double_backward_raises_instead_of_dropping_the_second_derivative(backend, device):
    logits = torch.randn(4, 16, device=device, requires_grad=True)
    target = torch.tensor([1, 2, 3, 4], device=device)
    loss = chunked_cross_entropy(logits, target, backend=backend)

    # A gradient penalty needs the loss's second derivative, which neither backend computes. It must fail rather
    # than silently leave that term out while the rest of the objective still backpropagates.
    with pytest.raises(RuntimeError):
        (grad, ) = torch.autograd.grad(loss, logits, create_graph=True)
        (loss + grad.pow(2).sum()).backward()


@pytest.mark.parametrize("backend, device", BACKEND_DEVICES)
def test_a_strided_target_is_read_by_row(backend, device):
    logits = torch.randn(9, 13, device=device, requires_grad=True)
    target = torch.randint(0, 13, (9, ), device=device)
    target[2] = -100
    # Same labels, but every other element of a wider tensor, so the target's stride is 2.
    strided = torch.stack([target, torch.zeros_like(target)], dim=1)[:, 0]
    assert not strided.is_contiguous()

    expected = chunked_cross_entropy(logits.detach(), target, backend=backend)
    torch.testing.assert_close(chunked_cross_entropy(logits.detach(), strided, backend=backend), expected)


def test_an_out_of_range_target_raises_on_cpu():
    logits = torch.randn(4, 8)
    for bad in (8, -3):
        with pytest.raises(RuntimeError, match="out of range"):
            chunked_cross_entropy(logits, torch.tensor([1, bad, 2, 3]), backend="torch")


@pytest.mark.skipif(not _TRITON_ON_CUDA, reason="the Triton backend needs CUDA and Triton")
def test_an_out_of_range_target_fails_the_triton_backend_instead_of_reading_another_row():
    """A device-side assert poisons the CUDA context, so this runs in its own process."""
    if not _TRITON_ON_CUDA:
        pytest.skip("the Triton backend needs CUDA and Triton")
    import subprocess
    import sys
    import textwrap
    program = textwrap.dedent("""
        import torch
        from deepspeed.runtime.chunked_cross_entropy import chunked_cross_entropy
        logits = torch.randn(4, 8, device="cuda")
        loss = chunked_cross_entropy(logits, torch.tensor([1, 8, 2, 3], device="cuda"), backend="triton")
        print("LOSS", loss.item())
    """)
    completed = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=300)
    assert completed.returncode != 0, completed.stdout
    assert "LOSS" not in completed.stdout


def test_a_named_backend_that_cannot_run_raises_instead_of_substituting():
    with pytest.raises(RuntimeError, match="needs CUDA logits and Triton"):
        chunked_cross_entropy(torch.randn(4, 8), torch.tensor([1, 2, 3, 4]), backend="triton")
    with pytest.raises(ValueError, match="Unsupported chunked cross-entropy backend"):
        ChunkedCausalLMLoss(backend="fast")


def test_saves_no_full_vocabulary_float32_tensor():
    """Backward may keep only the given logits and per-row values, not an FP32 copy the size of the logits."""
    rows, vocab = 64, 1000
    logits = torch.randn(rows, vocab, dtype=torch.bfloat16, requires_grad=True)
    target = torch.randint(0, vocab, (rows, ))
    saved = []

    def pack(tensor):
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        chunked_cross_entropy(logits, target, block_rows=16)
    float_sizes = [tensor.numel() for tensor in saved if tensor.dtype == torch.float32]
    assert float_sizes and max(float_sizes) <= rows


def _tiny_causal_lm(seed, vocab_size=97):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(seed)
    config = transformers.LlamaConfig(vocab_size=vocab_size,
                                      hidden_size=32,
                                      intermediate_size=64,
                                      num_hidden_layers=2,
                                      num_attention_heads=4,
                                      num_key_value_heads=2,
                                      max_position_embeddings=64)
    return transformers.LlamaForCausalLM(config)


def test_installed_loss_trains_a_hugging_face_model_like_the_stock_loss():
    stock = _tiny_causal_lm(seed=11)
    chunked = _tiny_causal_lm(seed=11)
    installed = install_chunked_causal_lm_loss(chunked, block_rows=5)
    assert chunked.loss_function is installed
    input_ids = torch.randint(0, 97, (2, 23), generator=torch.Generator().manual_seed(1))
    labels = input_ids.clone()
    labels[:, :4] = -100

    stock_loss = stock(input_ids=input_ids, labels=labels).loss
    chunked_loss = chunked(input_ids=input_ids, labels=labels).loss
    stock_loss.backward()
    chunked_loss.backward()

    torch.testing.assert_close(chunked_loss, stock_loss, rtol=1e-6, atol=1e-6)
    for (name, stock_parameter), chunked_parameter in zip(stock.named_parameters(), chunked.parameters()):
        torch.testing.assert_close(chunked_parameter.grad, stock_parameter.grad, rtol=1e-4, atol=1e-7, msg=name)


@pytest.mark.parametrize("backend, device", BACKEND_DEVICES)
def test_installed_loss_trains_with_a_masked_vocabulary(backend, device):
    vocab = 8193
    stock = _tiny_causal_lm(seed=31, vocab_size=vocab).to(device)
    chunked = _tiny_causal_lm(seed=31, vocab_size=vocab).to(device)
    install_chunked_causal_lm_loss(chunked, backend=backend)

    def mask_vocabulary(module, inputs, logits):
        mask = torch.arange(vocab, device=logits.device) < 4096
        return logits.masked_fill(mask, -float("inf"))

    stock.lm_head.register_forward_hook(mask_vocabulary)
    chunked.lm_head.register_forward_hook(mask_vocabulary)
    optimizers = [torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9) for model in (stock, chunked)]
    generator = torch.Generator().manual_seed(7)
    for _ in range(3):
        input_ids = torch.randint(4096, vocab, (2, 9), generator=generator).to(device)
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        stock_loss = stock(input_ids=input_ids, labels=input_ids).loss
        chunked_loss = chunked(input_ids=input_ids, labels=input_ids).loss
        stock_loss.backward()
        chunked_loss.backward()
        assert torch.isfinite(chunked_loss)
        torch.testing.assert_close(chunked_loss, stock_loss, rtol=1e-6, atol=1e-6)
        for (name, reference), actual in zip(stock.named_parameters(), chunked.parameters()):
            assert torch.isfinite(actual.grad).all(), name
            torch.testing.assert_close(actual.grad, reference.grad, rtol=1e-4, atol=1e-7, msg=name)
        for optimizer in optimizers:
            optimizer.step()
        for (name, reference), actual in zip(stock.named_parameters(), chunked.parameters()):
            torch.testing.assert_close(actual, reference, rtol=1e-5, atol=1e-7, msg=name)


@pytest.mark.parametrize("backend, device", BACKEND_DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bool])
def test_installed_loss_rejects_malformed_labels_like_a_stock_model(backend, device, dtype):
    stock = _tiny_causal_lm(seed=29).to(device)
    chunked = _tiny_causal_lm(seed=29).to(device)
    install_chunked_causal_lm_loss(chunked, block_rows=3, backend=backend)
    input_ids = torch.ones((1, 7), dtype=torch.long, device=device)
    value = 1.5 if dtype == torch.float32 else 1
    labels = torch.full(input_ids.shape, value, dtype=dtype, device=device)
    with pytest.raises(RuntimeError):
        stock(input_ids=input_ids, labels=labels)
    with pytest.raises(RuntimeError):
        chunked(input_ids=input_ids, labels=labels)


@pytest.mark.parametrize("assignment", ["read-only", "type-error", "ignored"])
def test_install_reports_a_nonwritable_stock_loss_without_changing_it(assignment):

    class ReadOnlyModel:

        @property
        def loss_function(self):
            return loss_utils.ForCausalLMLoss

    class RejectingModel(ReadOnlyModel):

        @ReadOnlyModel.loss_function.setter
        def loss_function(self, value):
            if assignment == "type-error":
                raise TypeError("loss_function assignment is not supported")

    model = ReadOnlyModel() if assignment == "read-only" else RejectingModel()
    with pytest.raises(ValueError, match="not writable"):
        install_chunked_causal_lm_loss(model)
    assert model.loss_function is loss_utils.ForCausalLMLoss


def test_install_refuses_a_model_that_does_not_use_the_stock_loss():
    model = _tiny_causal_lm(seed=0)
    install_chunked_causal_lm_loss(model)
    with pytest.raises(ValueError, match="stock Hugging Face ForCausalLMLoss"):
        install_chunked_causal_lm_loss(model)


@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA is needed to measure peak memory")
def test_real_vocabulary_backward_peak_drops_by_the_float32_tensors():
    """A bounded real-vocabulary case preserves accuracy and rejects stock-loss memory use."""
    import gc

    cuda = torch.cuda  #ignore-cuda
    tokens, vocab = 128, 151936
    torch_block_rows = 8
    generator = torch.Generator(device="cuda").manual_seed(5)

    gc.collect()
    cuda.empty_cache()
    cuda.synchronize()
    initial_allocated = cuda.memory_allocated()
    initial_reserved = cuda.memory_reserved()

    logits = (torch.randn(1, tokens, vocab, device="cuda", generator=generator) * 3).to(torch.bfloat16)
    labels = torch.randint(0, vocab, (1, tokens), device="cuda", generator=generator)
    float32_logits_bytes = tokens * vocab * 4

    def backward_peak(loss_function):
        leaf = logits.clone().requires_grad_(True)
        loss = None
        try:
            gc.collect()
            cuda.empty_cache()
            cuda.synchronize()
            before_allocated = cuda.memory_allocated()
            cuda.reset_peak_memory_stats()
            loss = loss_function(leaf, labels, vocab)
            loss.backward()
            cuda.synchronize()
            peak_allocated = cuda.max_memory_allocated() - before_allocated
            return loss.detach(), leaf.grad, peak_allocated
        finally:
            leaf = loss = None

    expected_loss = expected_grad = loss = grad = candidates = None
    try:
        expected_loss, expected_grad, stock_peak = backward_peak(loss_utils.ForCausalLMLoss)
        required_savings = 2 * float32_logits_bytes

        candidates = [("torch", ChunkedCausalLMLoss(block_rows=torch_block_rows, backend="torch"))]
        if triton_backend_available():
            candidates.append(("triton", ChunkedCausalLMLoss(backend="triton")))

        for backend, loss_function in candidates:
            loss, grad, peak_allocated = backward_peak(loss_function)
            torch.testing.assert_close(loss, expected_loss, rtol=1e-5, atol=1e-5)
            max_distance, matching_fraction = _ulp_distance_statistics(grad, expected_grad, rows_per_chunk=8)
            assert max_distance <= 1
            assert matching_fraction >= 0.999
            assert stock_peak - peak_allocated >= required_savings, (stock_peak, peak_allocated, required_savings)
            loss = grad = None
    finally:
        candidates = expected_loss = expected_grad = loss = grad = labels = logits = None
        gc.collect()
        cuda.synchronize()
        cuda.empty_cache()
        post_allocated = cuda.memory_allocated()
        post_reserved = cuda.memory_reserved()

    assert post_allocated <= initial_allocated + 1024**2, (initial_allocated, post_allocated)
    assert post_reserved <= initial_reserved + 1024**2, (initial_reserved, post_reserved)


@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="CUDA is needed to check forked initialization")
def test_collection_leaves_cuda_initialization_fork_safe():
    import os
    import subprocess
    import sys
    import textwrap
    program = textwrap.dedent("""
        import os
        import runpy
        import sys
        import torch
        runpy.run_path(sys.argv[1])
        pid = os.fork()
        if pid == 0:
            try:
                torch.ones(1, device="cuda")
            except RuntimeError as error:
                sys.stderr.write(str(error))
                os._exit(1)
            os._exit(0)
        _, status = os.waitpid(pid, 0)
        if os.WIFEXITED(status):
            sys.exit(os.WEXITSTATUS(status))
        sys.exit(1)
    """)
    env = os.environ.copy()
    env.pop("PYTORCH_NVML_BASED_CUDA_CHECK", None)
    result = subprocess.run([sys.executable, "-c", program, os.path.abspath(__file__)],
                            env=env,
                            capture_output=True,
                            text=True,
                            timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
