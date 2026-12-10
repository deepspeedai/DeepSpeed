# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from types import SimpleNamespace

import pytest
import torch

from accelerator import hip_accelerator
from accelerator.hip_accelerator import HIP_Accelerator


def make_accelerator():
    return object.__new__(HIP_Accelerator)


def test_init_keeps_cuda_device_semantics():
    accelerator = HIP_Accelerator()
    assert accelerator.device_name() == 'cuda'
    assert accelerator.device_name(1) == 'cuda:1'
    assert accelerator.communication_backend_name() == 'nccl'


def test_visible_devices_use_hip_env():
    accelerator = make_accelerator()
    env = {}
    accelerator.set_visible_devices_envs(env, [0, 2, 3])
    assert accelerator.visible_devices_envs() == ['HIP_VISIBLE_DEVICES']
    assert env == {'HIP_VISIBLE_DEVICES': '0,2,3'}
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
