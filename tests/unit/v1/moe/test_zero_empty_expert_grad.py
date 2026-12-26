# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Regression tests for `_ZeroEmptyExpertGrad.backward` (issue #9262).

The backward must zero the gradients of empty-expert rows out of place:
autograd may share the grad buffer with sibling branches, so mutating it in
place corrupts their gradients, and branching on GPU data to skip the copy
forces a host sync that breaks torch.compile(fullgraph=True).
"""

import pytest
import torch

from deepspeed.accelerator import get_accelerator
from deepspeed.moe.ep_experts import _ZeroEmptyExpertGrad

# "cuda" is only a runnable device when the active accelerator IS CUDA; on other
# backends (XPU, ...) is_available() is true but a "cuda" tensor cannot allocate.
_HAS_CUDA = get_accelerator().device_name() == "cuda" and get_accelerator().is_available()
_DEVICES = ["cpu"] + (["cuda"] if _HAS_CUDA else [])

E, H, D = 4, 6, 5


def _ne(*counts, device):
    return torch.tensor(counts, device=device)


def _make_ctx(num_tokens_per_expert):
    ctx = type("Ctx", (), {})()
    ctx.saved_tensors = (num_tokens_per_expert, )
    ctx.needs_input_grad = (True, False)
    return ctx


@pytest.mark.parametrize("device", _DEVICES)
def test_backward_does_not_mutate_shared_grad_buffer(device):
    # grad_output buffers are caller-visible when passed explicitly as
    # grad_outputs, so an in-place backward zeroes the caller's tensor.
    ne = _ne(2, 0, 3, 1, device=device)
    g = torch.randn(E, H, D, device=device)
    ctx = _make_ctx(ne)

    grad_in = g.detach().clone().requires_grad_(False)
    out, _ = _ZeroEmptyExpertGrad.backward(ctx, grad_in)

    assert torch.equal(g, grad_in), "backward mutated its grad_output argument"
    assert out.data_ptr() != grad_in.data_ptr(), "backward returned its input buffer instead of a new tensor"

    expected = g * (ne != 0).view(-1, 1, 1).to(g.dtype)
    assert torch.equal(out.cpu(), expected.cpu())


@pytest.mark.parametrize("device", _DEVICES)
def test_backward_through_autograd_leaves_grad_outputs_intact(device):
    ne = _ne(1, 0, 0, 2, device=device)
    w = torch.randn(E, H, D, device=device, requires_grad=True)
    out = _ZeroEmptyExpertGrad.apply(w, ne)
    g = torch.randn(E, H, D, device=device)
    # Snapshot g before backward: with the old in-place backward, g itself was zeroed,
    # so expectations derived from g after backward were already masked and the test
    # could not see the mutation.
    g_snapshot = g.clone()

    (grad_w, ) = torch.autograd.grad(out, w, grad_outputs=g, retain_graph=True)

    assert torch.equal(g.cpu(), g_snapshot.cpu()), "backward mutated the caller's grad_outputs buffer"

    # The grad the engine handed to backward must not have been zeroed in place:
    # re-running with the same buffer would otherwise see zeros on empty rows.
    (grad_w2, ) = torch.autograd.grad(out, w, grad_outputs=g)
    assert torch.equal(g.cpu(), g_snapshot.cpu()), "backward mutated the caller's grad_outputs buffer"
    assert torch.equal(grad_w, grad_w2)
    expected = g_snapshot * (ne != 0).view(-1, 1, 1).to(g_snapshot.dtype)
    assert torch.equal(grad_w.cpu(), expected.cpu())


@pytest.mark.parametrize("device", _DEVICES)
def test_two_roots_sharing_one_grad_buffer(device):
    # Two backward roots seeded with the same buffer: if the first root's
    # backward mutates it, the second root's gradient is corrupted.
    ne = _ne(2, 0, 1, 3, device=device)
    w = torch.randn(E, H, D, device=device, requires_grad=True)
    a = _ZeroEmptyExpertGrad.apply(w, ne)
    c = torch.randn(E, H, D, device=device)
    b = w * c
    g = torch.randn(E, H, D, device=device)
    # Snapshot g before backward: if the guarded root's backward mutates g, expectations
    # derived from g after backward reproduce the corruption and the test cannot see it.
    g_snapshot = g.clone()

    # Both roots are seeded with the same buffer g, as torch.autograd.backward
    # passes caller tensors through to the graph uncopied.
    torch.autograd.backward([a, b], [g, g])

    assert torch.equal(g.cpu(), g_snapshot.cpu()), "the first root's backward corrupted the second root's seed"
    masked = g_snapshot * (ne != 0).view(-1, 1, 1).to(g_snapshot.dtype)
    expected = masked + g_snapshot * c  # root 1 contributes masked(g), root 2 contributes g * c
    assert torch.allclose(w.grad.cpu(), expected.cpu(), atol=1e-5)


@pytest.mark.parametrize("device", _DEVICES)
def test_all_live_experts_full_gradient(device):
    ne = _ne(1, 2, 3, 4, device=device)
    w = torch.randn(E, H, D, device=device, requires_grad=True)
    out = _ZeroEmptyExpertGrad.apply(w, ne)
    g = torch.randn(E, H, D, device=device)

    (grad_w, ) = torch.autograd.grad(out, w, grad_outputs=g)

    assert torch.equal(grad_w.cpu(), g.cpu())


@pytest.mark.parametrize("device", _DEVICES)
def test_compiled_fullgraph_no_data_dependent_guard(device):
    if not hasattr(torch, "_grouped_mm"):
        pytest.skip("torch.compile test targets the grouped-mm expert path era torch builds")

    def f(w, ne):
        out = _ZeroEmptyExpertGrad.apply(w, ne)
        return out.sum()

    compiled = torch.compile(f, fullgraph=True, dynamic=False)
    w = torch.randn(E, H, D, device=device, requires_grad=True)

    # One call with an empty expert and one with every expert live must trace
    # through a single graph: a data-dependent guard on inactive.any() would
    # raise UserError or trigger a recompile here.
    ne_empty = _ne(2, 0, 3, 1, device=device)
    (g1, ) = torch.autograd.grad(compiled(w, ne_empty), w)
    ne_live = _ne(2, 1, 3, 1, device=device)
    (g2, ) = torch.autograd.grad(compiled(w, ne_live), w)

    assert torch.equal(g1.cpu(), (ne_empty != 0).view(-1, 1, 1).expand_as(w).to(w.dtype).cpu())
    assert torch.equal(g2.cpu(), torch.ones_like(w).cpu())
