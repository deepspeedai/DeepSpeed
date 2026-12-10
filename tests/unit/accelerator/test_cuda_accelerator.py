# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from ctypes import c_char_p
from types import SimpleNamespace

import pytest

from accelerator import cuda_accelerator
from accelerator.cuda_accelerator import CUDA_Accelerator


def accelerator_without_nvml_init():
    return object.__new__(CUDA_Accelerator)


@pytest.mark.parametrize("selector", ["GPU-1234", "MIG-5678"])
def test_available_memory_uses_uuid_lookup(monkeypatch, selector):
    accelerator = accelerator_without_nvml_init()
    monkeypatch.setattr(cuda_accelerator.torch.version, "hip", None)
    calls = []
    fake_pynvml = SimpleNamespace(
        nvmlDeviceGetHandleByIndex=lambda index: calls.append(("index", index)) or "index-handle",
        nvmlDeviceGetHandleByUUID=lambda uuid: calls.append(("uuid", c_char_p(uuid).value)) or "uuid-handle",
        nvmlDeviceGetMemoryInfo=lambda handle: SimpleNamespace(free=42 if handle == "uuid-handle" else 0),
    )
    monkeypatch.setattr(cuda_accelerator, "pynvml", fake_pynvml)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", selector)

    assert accelerator.available_memory(0) == 42
    assert calls == [("uuid", selector.encode())]


def test_available_memory_preserves_index_lookup(monkeypatch):
    accelerator = accelerator_without_nvml_init()
    monkeypatch.setattr(cuda_accelerator.torch.version, "hip", None)
    calls = []
    fake_pynvml = SimpleNamespace(
        nvmlDeviceGetHandleByIndex=lambda index: calls.append(("index", index)) or "index-handle",
        nvmlDeviceGetHandleByUUID=lambda uuid: calls.append(("uuid", uuid)) or "uuid-handle",
        nvmlDeviceGetMemoryInfo=lambda handle: SimpleNamespace(free=84 if handle == "index-handle" else 0),
    )
    monkeypatch.setattr(cuda_accelerator, "pynvml", fake_pynvml)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,7")

    assert accelerator.available_memory(1) == 84
    assert calls == [("index", 7)]


@pytest.mark.parametrize("device_index,expected_free,expected_used", [(None, 512, 3584), (0, 1024, 3072)])
def test_hip_memory_queries_use_runtime_device(monkeypatch, device_index, expected_free, expected_used):
    accelerator = accelerator_without_nvml_init()
    monkeypatch.setattr(cuda_accelerator.torch.version, "hip", "6.4.0")
    monkeypatch.setattr(accelerator, "current_device", lambda: 1)
    monkeypatch.setattr(accelerator, "total_memory", lambda index=None: 4096)
    monkeypatch.setattr(accelerator, "memory_allocated", lambda index=None: 64)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-other,GPU-unrelated-nvidia-device")
    # A working NVML on a mixed-vendor host must not supply the HIP device's memory.
    monkeypatch.setattr(
        cuda_accelerator, "pynvml",
        SimpleNamespace(
            nvmlDeviceGetHandleByUUID=lambda uuid: "nvidia",
            nvmlDeviceGetMemoryInfo=lambda handle: SimpleNamespace(free=1, used=2),
        ))

    def runtime_memory(index=None):
        return {0: (1024, 4096), 1: (512, 4096)}[accelerator.current_device() if index is None else index]

    runtime = cuda_accelerator.torch.cuda  #ignore-cuda
    monkeypatch.setattr(runtime, "mem_get_info", runtime_memory)

    assert accelerator.available_memory(device_index) == expected_free
    assert accelerator.device_memory_used(device_index) == expected_used


def test_device_memory_unavailable_without_nvml(monkeypatch):
    accelerator = accelerator_without_nvml_init()
    monkeypatch.setattr(cuda_accelerator.torch.version, "hip", None)
    monkeypatch.setattr(cuda_accelerator, "pynvml", None)
    monkeypatch.setattr(accelerator, "total_memory", lambda index=None: 4096)
    monkeypatch.setattr(accelerator, "memory_allocated", lambda index=None: 64)

    assert accelerator.device_memory_used() is None
    assert accelerator.available_memory() == 4032
