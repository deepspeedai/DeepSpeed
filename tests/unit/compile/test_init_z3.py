# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

# init_z3 must reject schedules that run the prefetch pass when scipy is missing
# (its bandwidth profiler imports scipy lazily, so the failure otherwise appears
# mid-training as a Dynamo BackendCompilerFailed), while schedules that skip
# prefetch - the offload-default and custom schedules - stay scipy-free.
#
# _require_scipy_for_prefetch takes the resolved (step, passes) schedule list and
# raises ValueError when it contains prefetch.schedule_prefetch and scipy is
# unavailable.

import pytest

from deepspeed.compile import init_z3
from deepspeed.compile.passes import prefetch, zero3_compile


def _patch_no_scipy(monkeypatch):
    monkeypatch.setattr(init_z3.importlib.util, "find_spec", lambda name: None if name == "scipy" else object())


def test_prefetch_in_schedule_without_scipy_raises(monkeypatch):
    _patch_no_scipy(monkeypatch)
    schedule = [
        (0, [zero3_compile.add_z3_gather_release]),
        (5, [zero3_compile.add_z3_gather_release, prefetch.schedule_prefetch]),
    ]
    with pytest.raises(ValueError, match="requires scipy"):
        init_z3._require_scipy_for_prefetch(schedule)


def test_schedule_without_prefetch_without_scipy_is_allowed(monkeypatch):
    _patch_no_scipy(monkeypatch)
    # The offload_parameters default schedule: gather/release only, no prefetch.
    init_z3._require_scipy_for_prefetch([(0, [zero3_compile.add_z3_gather_release])])
