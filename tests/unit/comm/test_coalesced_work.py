# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from deepspeed.comm.torch import _CoalescedWork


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


def test_wait_returns_false_if_any_work_fails():
    assert _CoalescedWork([_FakeWork(True), _FakeWork(False)]).wait() is False


def test_wait_treats_none_as_success():
    # Noop and some shims return None from wait(); callers that write
    # `if handle.wait()` should still treat that as completed.
    assert _CoalescedWork([_FakeWork(None), _FakeWork(True)]).wait() is True
    assert _CoalescedWork([_FakeWork(None), _FakeWork(None)]).wait() is True
