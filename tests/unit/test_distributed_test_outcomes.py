# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Contract tests for how a DistributedTest reports what its process raised.

The test builds a sandbox containing the real conftest.py and pytest.ini plus one DistributedTest class, runs
pytest on it in a subprocess, and asserts on each test's outcome -- the same surface a CI run sees. pytest.fail,
and a pytest.raises that saw nothing raised, raise pytest's Failed, which is not an Exception; it used to leave
the run waiting forever, so the subprocess runs under a timeout.
"""

import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = TESTS_DIR.parent
# Long enough to start one process per test on a slow runner, far shorter than a hang.
TIMEOUT_SECONDS = 300

SANDBOX_TESTS = '''
import pytest

from unit.common import DistributedTest


class TestOutcomes(DistributedTest):
    world_size = 1

    def test_fail(self):
        pytest.fail('the process called pytest.fail')

    def test_raises_saw_nothing(self):
        with pytest.raises(ValueError):
            pass

    def test_assert(self):
        assert False, 'the process asserted'

    def test_skip(self):
        pytest.skip('the process skipped')

    def test_pass(self):
        pass
'''


def _run_sandbox():
    root = tempfile.mkdtemp(prefix="distributed_outcomes_")
    try:
        for name in ("conftest.py", "pytest.ini"):
            shutil.copy(TESTS_DIR / name, Path(root) / name)
        (Path(root) / "test_sandbox.py").write_text(SANDBOX_TESTS)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(REPO_DIR), str(TESTS_DIR)]))
        # Options meant for the outer run, such as -x or -k, would change which sandbox tests run.
        env.pop("PYTEST_ADDOPTS", None)
        # A session of its own, so a hung run's worker processes can be killed with it.
        process = subprocess.Popen(
            [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--color=no", "-rA", "test_sandbox.py"],
            cwd=root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True)
        try:
            output, _ = process.communicate(timeout=TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            output, _ = process.communicate()
            raise AssertionError(f'the sandbox run did not finish in {TIMEOUT_SECONDS} s:\n{output}')
        return output
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_every_outcome_of_a_distributed_test_is_reported():
    output = _run_sandbox()

    def status(name):
        # The conftest under test forces verbose mode, so each test prints its own outcome line.
        match = re.search(rf'TestOutcomes::{name} (PASSED|FAILED|SKIPPED|ERROR)', output)
        assert match, f'no outcome for {name}:\n{output}'
        return match.group(1)

    assert status('test_fail') == 'FAILED' and 'Failed: the process called pytest.fail' in output
    assert status('test_raises_saw_nothing') == 'FAILED' and 'Failed: DID NOT RAISE' in output
    assert status('test_assert') == 'FAILED' and 'AssertionError: the process asserted' in output
    assert status('test_skip') == 'SKIPPED' and 'the process skipped' in output
    assert status('test_pass') == 'PASSED'
