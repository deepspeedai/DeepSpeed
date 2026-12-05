# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
Regression tests for TorchBackend.all_gather_base / all_gather_coalesced
on Gloo and non-member ranks (issue #9193), and for the coalescing
manager work handles (PR #9196 review).

- The fake-handle tests cover _CoalescedWork without any distributed setup.
- The Gloo tests run the two repaired backend methods for real on 3 CPU
  ranks: the world group plus a [0, 1] subgroup whose rank 2 is a
  non-member (new_group returns the NON_GROUP_MEMBER int there).
- The coalescing-manager tests fake the torch >= 2.1 manager, whose
  per-op handles are _IllegalWork placeholders, to prove the coalesced
  path never waits on or returns them. The torch 2.0 fallback (the
  manager yields nothing and appends the end-coalescing work to `reqs`)
  is covered the same way.
"""

import contextlib

import torch
import deepspeed.comm as dist

from deepspeed.comm.torch import _CoalescedWork, TorchBackend
from unit.v1.moe.autoep_test_utils import run_cpu_gloo_test


class _FakeWork:

    def __init__(self, result):
        self.result = result
        self.wait_calls = 0

    def wait(self):
        self.wait_calls += 1
        return self.result

    def is_completed(self):
        return True

    def is_success(self):
        return self.result is not False


def test_wait_returns_true_when_all_works_succeed():
    works = [_FakeWork(True), _FakeWork(True)]
    assert _CoalescedWork(works).wait() is True
    assert all(work.wait_calls == 1 for work in works)


def test_wait_returns_false_when_a_work_fails():
    works = [_FakeWork(True), _FakeWork(False)]
    assert _CoalescedWork(works).wait() is False
    assert all(work.wait_calls == 1 for work in works)


def test_wait_returns_true_when_a_work_returns_none():
    works = [_FakeWork(None), _FakeWork(True)]
    assert _CoalescedWork(works).wait() is True
    assert all(work.wait_calls == 1 for work in works)


def _bare_backend():
    # Full TorchBackend.__init__ builds the shm C++ op, which is
    # unavailable on CPU-only installs; all_gather_base and
    # all_gather_coalesced only need all_gather_function, so bypass
    # __init__ the same way test_pipe_grad_boundary.py does for
    # PipelineEngine.
    backend = TorchBackend.__new__(TorchBackend)
    # Same function TorchBackend.__init__ picks via get_all_gather_function().
    backend.all_gather_function = TorchBackend.get_all_gather_function()
    return backend


def test_all_gather_base_gloo(tmp_path):
    run_cpu_gloo_test(_check_all_gather_base, tmp_path, world_size=3)


def _check_all_gather_base(rank, world_size, _shared_tmpdir):
    backend = _bare_backend()
    inp = torch.full((2, ), float(rank))
    # synchronous
    out = torch.zeros(2 * world_size)
    backend.all_gather_base(out, inp)
    assert torch.equal(out, torch.tensor([0., 0., 1., 1., 2., 2.]))
    # asynchronous
    out_async = torch.zeros(2 * world_size)
    handle = backend.all_gather_base(out_async, inp, async_op=True)
    assert handle is not None
    handle.wait()
    assert torch.equal(out_async, torch.tensor([0., 0., 1., 1., 2., 2.]))


def test_all_gather_coalesced_subgroup_gloo(tmp_path):
    run_cpu_gloo_test(_check_all_gather_coalesced_subgroup, tmp_path, world_size=3)


def _check_all_gather_coalesced_subgroup(rank, world_size, _shared_tmpdir):
    backend = _bare_backend()
    subgroup = dist.new_group([0, 1])
    a_in = torch.full((2, ), float(rank))
    b_in = torch.full((3, ), float(rank + 10))
    a_out = torch.full((4, ), -7.0)
    b_out = torch.full((6, ), -7.0)
    ret = backend.all_gather_coalesced([a_out, b_out], [a_in, b_in], group=subgroup)
    if rank == 2:
        # Non-member ranks get the NON_GROUP_MEMBER int from new_group;
        # both methods must return early and leave destinations untouched.
        assert ret is None
        assert torch.equal(a_out, torch.full((4, ), -7.0))
        assert torch.equal(b_out, torch.full((6, ), -7.0))
        base_out = torch.full((6, ), -7.0)
        assert backend.all_gather_base(base_out, a_in, group=subgroup) is None
        assert torch.equal(base_out, torch.full((6, ), -7.0))
    else:
        assert torch.equal(a_out, torch.tensor([0., 0., 1., 1.]))
        assert torch.equal(b_out, torch.tensor([10., 10., 10., 11., 11., 11.]))


def test_all_gather_coalesced_world_gloo(tmp_path):
    run_cpu_gloo_test(_check_all_gather_coalesced_world, tmp_path, world_size=3)


def _check_all_gather_coalesced_world(rank, world_size, _shared_tmpdir):
    backend = _bare_backend()
    a_in = torch.full((2, ), float(rank))
    b_in = torch.full((3, ), float(rank + 10))
    # synchronous
    a_out = torch.zeros(6)
    b_out = torch.zeros(9)
    backend.all_gather_coalesced([a_out, b_out], [a_in, b_in])
    assert torch.equal(a_out, torch.tensor([0., 0., 1., 1., 2., 2.]))
    assert torch.equal(b_out, torch.tensor([10., 10., 10., 11., 11., 11., 12., 12., 12.]))
    # asynchronous: the fallback returns a _CoalescedWork covering all handles
    a_out_async = torch.zeros(6)
    b_out_async = torch.zeros(9)
    handle = backend.all_gather_coalesced([a_out_async, b_out_async], [a_in, b_in], async_op=True)
    assert handle is not None
    assert handle.wait() is True
    assert torch.equal(a_out_async, torch.tensor([0., 0., 1., 1., 2., 2.]))
    assert torch.equal(b_out_async, torch.tensor([10., 10., 10., 11., 11., 11., 12., 12., 12.]))


class _IllegalWorkFake:
    """Mimics the _IllegalWork placeholder from torch's distributed_c10d
    module (torch >= 2.1): gathers issued inside a _coalescing_manager
    return this placeholder, and any wait() on it raises ValueError."""

    def __init__(self, issued):
        self.wait_called = False
        issued.append(self)

    def wait(self, timeout=None):
        self.wait_called = True
        raise ValueError("Illegal to call wait on IllegalWork object")

    def is_completed(self):
        raise ValueError("Illegal to call is_completed on IllegalWork object")

    def is_success(self):
        raise ValueError("Illegal to call is_success on IllegalWork object")


class _FakeCoalescingManager:
    """Mimics torch >= 2.1 _CoalescingManager: the manager's exit appends
    the single real coalesced work to the yielded manager."""

    def __init__(self):
        self.works = []

    def append(self, work):
        self.works.append(work)

    def wait(self):
        for work in self.works:
            work.wait()


@contextlib.contextmanager
def _fake_coalescing_manager_21(group, device, reqs, async_op):
    manager = _FakeCoalescingManager()
    yield manager
    real = _FakeWork(True)
    if async_op:
        manager.append(real)
    else:
        real.wait()


_end_coalescing_works = []


@contextlib.contextmanager
def _fake_coalescing_manager_20(group, device, reqs, async_op):
    # torch 2.0 yields nothing; _end_coalescing appends the real handle
    # to the request list instead.
    yield None
    real = _FakeWork(True)
    _end_coalescing_works.append(real)
    reqs.append(real)


def _patch_coalescing_path(monkeypatch, manager_factory):
    issued = []

    def fake_all_gather_into_tensor(output_tensor, input_tensor, group=None, async_op=True):
        return _IllegalWorkFake(issued)

    # NB: patch by module object, not by dotted string: the
    # `deepspeed.comm` package binds the name `torch` to the top-level
    # torch package, so "deepspeed.comm.torch.*" string paths resolve
    # to the wrong module.
    import sys
    torch_comm = sys.modules["deepspeed.comm.torch"]
    monkeypatch.setattr(torch_comm, "_coalescing_supported", lambda group: True)
    monkeypatch.setattr(torch_comm, "get_coalescing_manager", manager_factory)
    # Backend-specific access by design: the coalesced path calls the c10d
    # gather directly, so the fake must replace that attribute. This file is
    # exempted from check-torchdist for this line (see .pre-commit-config.yaml);
    # public ops above go through deepspeed.comm instead.
    monkeypatch.setattr("torch.distributed.distributed_c10d.all_gather_into_tensor", fake_all_gather_into_tensor)
    return issued


def test_coalesced_sync_does_not_wait_on_illegal_works(monkeypatch):
    backend = _bare_backend()
    issued = _patch_coalescing_path(monkeypatch, _fake_coalescing_manager_21)
    out = torch.zeros(4)
    assert backend.all_gather_coalesced([out], [torch.zeros(2)]) is None
    assert issued and all(not work.wait_called for work in issued)


def test_coalesced_async_returns_manager_handle_not_illegal_work(monkeypatch):
    backend = _bare_backend()
    issued = _patch_coalescing_path(monkeypatch, _fake_coalescing_manager_21)
    out = torch.zeros(4)
    handle = backend.all_gather_coalesced([out], [torch.zeros(2)], async_op=True)
    assert handle is not None
    assert all(handle is not work for work in issued)
    handle.wait()
    assert issued and all(not work.wait_called for work in issued)


def test_coalesced_torch20_async_returns_end_coalescing_work(monkeypatch):
    _end_coalescing_works.clear()
    backend = _bare_backend()
    issued = _patch_coalescing_path(monkeypatch, _fake_coalescing_manager_20)
    out = torch.zeros(4)
    handle = backend.all_gather_coalesced([out], [torch.zeros(2)], async_op=True)
    assert handle is _end_coalescing_works[-1]
    assert handle.wait() is True
    assert handle.wait_calls == 1
    assert all(not work.wait_called for work in issued)


def test_coalesced_torch20_sync_waits_on_end_coalescing_work(monkeypatch):
    _end_coalescing_works.clear()
    backend = _bare_backend()
    issued = _patch_coalescing_path(monkeypatch, _fake_coalescing_manager_20)
    out = torch.zeros(4)
    assert backend.all_gather_coalesced([out], [torch.zeros(2)]) is None
    assert _end_coalescing_works[-1].wait_calls == 1
    assert all(not work.wait_called for work in issued)
