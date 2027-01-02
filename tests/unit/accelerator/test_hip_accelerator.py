# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import sys
from types import SimpleNamespace

import pytest
import torch

from accelerator import hip_accelerator, real_accelerator
from accelerator.hip_accelerator import HIP_Accelerator


def make_accelerator():
    return object.__new__(HIP_Accelerator)


def test_init_keeps_cuda_device_semantics():
    accelerator = HIP_Accelerator()
    assert accelerator.device_name() == 'cuda'
    assert accelerator.device_name(1) == 'cuda:1'
    assert accelerator.communication_backend_name() == ('nccl' if sys.platform != 'win32' else 'gloo')


def test_windows_falls_back_to_gloo(monkeypatch):
    monkeypatch.setattr(hip_accelerator.sys, "platform", "win32")
    assert HIP_Accelerator().communication_backend_name() == 'gloo'
    monkeypatch.setattr(hip_accelerator.sys, "platform", "linux")
    assert HIP_Accelerator().communication_backend_name() == 'nccl'


def test_visible_devices_use_hip_env():
    accelerator = make_accelerator()
    env = {}
    accelerator.set_visible_devices_envs(env, [0, 2, 3])
    assert accelerator.visible_devices_envs() == ['HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES']
    assert env == {'HIP_VISIBLE_DEVICES': '0,2,3', 'CUDA_VISIBLE_DEVICES': '0,2,3'}
    assert accelerator.export_envs() == ['NCCL', 'RCCL']


def test_available_memory_uses_mem_get_info(monkeypatch):
    accelerator = make_accelerator()
    calls = []
    gpu = hip_accelerator.torch.cuda  #ignore-cuda
    monkeypatch.setattr(gpu, "mem_get_info", lambda idx: calls.append(idx) or (42, 100))
    monkeypatch.setattr(gpu, "current_device", lambda: 3)

    assert accelerator.available_memory(1) == 42
    assert accelerator.available_memory() == 42
    assert calls == [1, 3]


def test_fp16_always_supported_and_dtypes(monkeypatch):
    accelerator = make_accelerator()
    assert accelerator.is_fp16_supported()
    monkeypatch.setattr(accelerator, "is_bf16_supported", lambda: False)
    assert accelerator.supported_dtypes() == [torch.float, torch.half]
    monkeypatch.setattr(accelerator, "is_bf16_supported", lambda: True)
    assert accelerator.supported_dtypes() == [torch.float, torch.half, torch.bfloat16]


def test_prefer_triton_grouped_mm_is_false():
    assert make_accelerator().prefer_triton_grouped_mm() is False


@pytest.mark.parametrize("arch,expected", [
    ("gfx942:sramecc+:xnack-", ("int8", )),
    ("gfx950", ("int8", "e4m3", "e5m2")),
    ("gfx90a", ()),
])
def test_subchannel_quantization_formats(monkeypatch, arch, expected):
    import deepspeed.ops.triton_ops as triton_ops
    accelerator = make_accelerator()
    monkeypatch.setattr(triton_ops, "is_triton_available", lambda: True)
    gpu = hip_accelerator.torch.cuda  #ignore-cuda
    monkeypatch.setattr(gpu, "current_device", lambda: 0)
    monkeypatch.setattr(gpu, "get_device_properties", lambda idx: SimpleNamespace(gcnArchName=arch))

    assert accelerator.supported_subchannel_quantization_formats() == expected


@pytest.fixture
def fresh_accelerator_selection(monkeypatch):
    """Run get_accelerator() from scratch, with no override and none of the other accelerators detected."""
    monkeypatch.delenv("DS_ACCELERATOR", raising=False)
    monkeypatch.setattr(real_accelerator, "ds_accelerator", None)
    monkeypatch.setattr(real_accelerator, "accel_logger", None)
    for module_name in ("torch_npu", "torch_sdaa", "habana_frameworks", "habana_frameworks.torch",
                        "habana_frameworks.torch.hpu", "torch_mlu", "torch_supa", "torch_xmlir"):
        monkeypatch.setitem(sys.modules, module_name, None)
    if hasattr(torch, "xpu"):
        monkeypatch.setattr(torch.xpu, "is_available", lambda: False)
    if hasattr(torch, "mps"):
        monkeypatch.setattr(torch.mps, "current_allocated_memory",
                            lambda: (_ for _ in ()).throw(RuntimeError("no mps")))
    yield
    # Do not leak a selection made with faked hardware into other tests.
    real_accelerator.ds_accelerator = None


def _fake_gpus(monkeypatch, hip_version, count=1):
    monkeypatch.setattr(torch.version, "hip", hip_version)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)  #ignore-cuda
    monkeypatch.setattr(torch.cuda, "is_available", lambda: count > 0)  #ignore-cuda


def test_auto_detect_selects_hip_on_rocm(monkeypatch, fresh_accelerator_selection):
    _fake_gpus(monkeypatch, "6.4.0")
    assert type(real_accelerator.get_accelerator()).__name__ == "HIP_Accelerator"


def test_auto_detect_selects_cuda_on_nvidia(monkeypatch, fresh_accelerator_selection):
    from accelerator.cuda_accelerator import CUDA_Accelerator
    monkeypatch.setattr(CUDA_Accelerator, "__init__", lambda self: None)
    _fake_gpus(monkeypatch, None)
    assert type(real_accelerator.get_accelerator()).__name__ == "CUDA_Accelerator"


def test_auto_detect_ignores_rocm_without_devices(monkeypatch, fresh_accelerator_selection):
    _fake_gpus(monkeypatch, "6.4.0", count=0)
    assert type(real_accelerator.get_accelerator()).__name__ == "CPU_Accelerator"


def test_hip_override_works_without_visible_devices(monkeypatch, fresh_accelerator_selection):
    # Headless builds (e.g. docker build on a GPU-less host) select HIP explicitly.
    monkeypatch.setenv("DS_ACCELERATOR", "hip")
    _fake_gpus(monkeypatch, "6.4.0", count=0)
    assert type(real_accelerator.get_accelerator()).__name__ == "HIP_Accelerator"


def test_hip_override_rejected_on_non_rocm_torch(monkeypatch, fresh_accelerator_selection):
    monkeypatch.setenv("DS_ACCELERATOR", "hip")
    _fake_gpus(monkeypatch, None)
    with pytest.raises(ValueError, match="ROCm"):
        real_accelerator.get_accelerator()
    assert real_accelerator.ds_accelerator is None


@pytest.mark.parametrize("visible_devices,device_count,expected_slots", [
    ("2,3", 2, [2, 3]),
    ("3,1", 2, [3, 1]),
    ("0,0", 2, [0]),
    (" 3 , 1 , 3 ", 2, [3, 1]),
    ("GPU-0123456789abcdef", 1, ["GPU-0123456789abcdef"]),
])
def test_runner_preserves_hip_visible_devices_with_masked_device_count(monkeypatch, visible_devices, device_count,
                                                                       expected_slots):
    import base64
    import json
    from deepspeed.launcher import runner

    accelerator = make_accelerator()
    monkeypatch.setattr(accelerator, "device_count", lambda: device_count)
    monkeypatch.setattr(runner, "get_accelerator", lambda: accelerator)
    monkeypatch.setattr(runner, "fetch_hostfile", lambda hostfile: None)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", visible_devices)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    launched = {}

    class FakePopen:

        def __init__(self, cmd, env=None):
            launched["cmd"] = cmd
            launched["env"] = env
            self.returncode = 0

        def wait(self):
            return 0

    monkeypatch.setattr(runner.subprocess, "Popen", FakePopen)

    runner.main(["train.py"])

    world_info_arg = next(arg for arg in launched["cmd"] if arg.startswith("--world_info="))
    world_info = json.loads(base64.urlsafe_b64decode(world_info_arg.split("=", 1)[1]).decode("utf-8"))
    assert world_info == {"localhost": expected_slots}
    assert "HIP_VISIBLE_DEVICES" not in launched["env"]
    assert "CUDA_VISIBLE_DEVICES" not in launched["env"]


@pytest.mark.parametrize("visible_devices,slots,expected_env", [
    ("3", 1, "3"),
    ("3,1", 2, "3,1"),
    ("3", 2, "0,1"),
    ("GPU-0123456789abcdef", 1, "GPU-0123456789abcdef"),
])
def test_runner_no_ssh_hostfile_preserves_hip_visible_devices(monkeypatch, tmp_path, visible_devices, slots,
                                                              expected_env):
    import base64
    import json
    from deepspeed.launcher import runner

    hostfile = tmp_path / "hostfile"
    hostfile.write_text(f"localhost slots={slots}\n")

    accelerator = make_accelerator()
    monkeypatch.setattr(runner, "get_accelerator", lambda: accelerator)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", visible_devices)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    launched = {}

    class FakePopen:

        def __init__(self, cmd, env=None):
            launched["cmd"] = cmd
            launched["env"] = env
            self.returncode = 0

        def wait(self):
            return 0

    monkeypatch.setattr(runner.subprocess, "Popen", FakePopen)

    runner.main(["--hostfile", str(hostfile), "--no_ssh", "--node_rank", "0", "--master_addr", "127.0.0.1", "train.py"])

    world_info_arg = next(arg for arg in launched["cmd"] if arg.startswith("--world_info="))
    world_info = json.loads(base64.urlsafe_b64decode(world_info_arg.split("=", 1)[1]).decode("utf-8"))
    worker_env = dict(launched["env"])
    accelerator.set_visible_devices_envs(worker_env, world_info["localhost"])
    assert worker_env["HIP_VISIBLE_DEVICES"] == expected_env
    assert worker_env["CUDA_VISIBLE_DEVICES"] == expected_env

