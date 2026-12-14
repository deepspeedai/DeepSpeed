# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import os
import shutil
import subprocess
import sys

import pytest
import torch

try:
    from op_builder.mps import CPUAdamBuilder
except ImportError:
    from deepspeed.ops.op_builder.mps import CPUAdamBuilder


@pytest.mark.parametrize("torch_has_openmp, ldflags", [(True, []), (False, ["-L/brew/libomp/lib", "-lomp"])])
def test_links_libomp_only_when_torch_has_no_openmp(monkeypatch, torch_has_openmp, ldflags):
    builder = CPUAdamBuilder()
    monkeypatch.setattr(torch.backends.openmp, "is_available", lambda: torch_has_openmp)

    def brew(command, **kwargs):
        assert command == ["brew", "--prefix", "libomp"]
        return b"/brew/libomp\n"

    monkeypatch.setattr(subprocess, "check_output", brew)
    assert "-fopenmp" in builder.cxx_args()
    assert builder.extra_ldflags() == ldflags


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple Silicon Mac with MPS")
@pytest.mark.skipif(shutil.which("ninja") is None, reason="building the op needs ninja")
@pytest.mark.skipif(not torch.backends.openmp.is_available(), reason="needs a PyTorch built with OpenMP")
def test_cpu_adam_step_runs_with_two_openmp_threads():
    # Without Homebrew libomp the kernel builds serial, and there is no second runtime to run into.
    if CPUAdamBuilder()._libomp_prefix() is None:
        pytest.skip("needs Homebrew libomp")
    # Two OpenMP runtimes in one process abort at the first parallel region, so step in a child process.
    script = ("import torch\n"
              "from deepspeed.ops.adam import DeepSpeedCPUAdam\n"
              "param = torch.nn.Parameter(torch.ones(1 << 16))\n"
              "param.grad = torch.full_like(param, 0.5)\n"
              "DeepSpeedCPUAdam([param], lr=1e-2).step()\n"
              "assert bool((param < 1).all()), 'the step did not update the parameter'\n")
    env = dict(os.environ,
               DS_ACCELERATOR="mps",
               OMP_NUM_THREADS="2",
               PYTHONPATH=os.pathsep.join(path for path in sys.path if path))
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=1200)
    assert result.returncode == 0, result.stderr[-2000:]
