# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import threading
import torch
import pytest
from unit.simple_model import SimpleModel
from deepspeed import OnDevice
from packaging import version as pkg_version
from deepspeed.accelerator import get_accelerator
from unit.common import DistributedTest


def test_on_device_nested_context_restores_constructors():
    orig_new = torch.Tensor.__new__
    orig_empty = torch.empty
    orig_zeros = torch.zeros
    orig_ones = torch.ones
    orig_full = torch.full

    with OnDevice(dtype=torch.float16, device="meta"):
        outer_before = torch.zeros(2, 3)
        assert outer_before.device.type == "meta"
        assert outer_before.dtype == torch.float16

        with OnDevice(dtype=torch.float32, device="cpu"):
            inner = torch.zeros(2, 3)
            assert inner.device.type == "cpu"
            assert inner.dtype == torch.float32

        outer_after = torch.ones(2, 3)
        assert outer_after.device.type == "meta"
        assert outer_after.dtype == torch.float16

    assert torch.Tensor.__new__ is orig_new
    assert not hasattr(torch.Tensor, "__old_new__")
    assert torch.empty is orig_empty
    assert torch.zeros is orig_zeros
    assert torch.ones is orig_ones
    assert torch.full is orig_full

    after_exit = torch.Tensor(2, 3)
    assert after_exit.device.type == "cpu"
    assert after_exit.dtype == torch.float32


def test_on_device_restores_on_exception_and_preserves_outer_wrappers():
    orig_new = torch.Tensor.__new__
    orig_empty = torch.empty

    def custom_empty(*args, **kwargs):
        return orig_empty(*args, **kwargs)

    torch.empty = custom_empty
    try:
        with pytest.raises(RuntimeError, match="boom"):
            with OnDevice(dtype=torch.float16, device="meta"):
                with OnDevice(dtype=torch.bfloat16, device="cpu"):
                    t = torch.empty(2, 3)
                    assert t.device.type == "cpu"
                    assert t.dtype == torch.bfloat16
                raise RuntimeError("boom")
        assert torch.empty is custom_empty
        assert torch.Tensor.__new__ is orig_new
    finally:
        torch.empty = orig_empty


def test_on_device_tensor_new_kwargs_and_subclass():
    class _SubTensor(torch.Tensor):
        pass

    with OnDevice(dtype=torch.float16, device="meta"):
        t_size = torch.Tensor(2, 3)
        assert type(t_size) is torch.Tensor
        assert t_size.shape == (2, 3)
        assert t_size.device.type == "meta"
        assert t_size.dtype == torch.float16

        t_kw = torch.Tensor(2, 3, device="cpu")
        assert t_kw.shape == (2, 3)
        assert t_kw.device.type == "cpu"
        assert t_kw.dtype == torch.float16

        t_empty = torch.Tensor()
        assert t_empty.shape == (0, )
        assert t_empty.device.type == "meta"
        assert t_empty.dtype == torch.float16

        t_list = torch.Tensor([1.0, 2.0])
        assert t_list.shape == (2, )
        assert t_list.device.type == "meta"
        assert t_list.dtype == torch.float16

        sub = _SubTensor(2, 3)
        assert type(sub) is _SubTensor
        assert sub.shape == (2, 3)
        assert sub.device.type == "meta"
        assert sub.dtype == torch.float16

        sub_kw = _SubTensor(2, 3, device="cpu")
        assert type(sub_kw) is _SubTensor
        assert sub_kw.device.type == "cpu"
        assert sub_kw.dtype == torch.float16

        int_t = torch.Tensor(torch.tensor([1, 2], dtype=torch.int32))
        assert int_t.dtype == torch.int32
        assert int_t.device.type == "meta"

        with pytest.raises(TypeError):
            torch.Tensor(True)


def test_on_device_disabled_is_noop():
    orig_new = torch.Tensor.__new__
    orig_zeros = torch.zeros

    with OnDevice(dtype=torch.float16, device="meta", enabled=False) as ctx:
        assert ctx.enabled is False
        t = torch.zeros(2, 3)
        assert t.device.type == "cpu"
        assert t.dtype == torch.float32

    assert torch.Tensor.__new__ is orig_new
    assert torch.zeros is orig_zeros


def test_on_device_thread_isolation():
    orig_new = torch.Tensor.__new__
    orig_zeros = torch.zeros
    entered = threading.Event()
    checked = threading.Event()
    entered_b = threading.Event()
    checked_b = threading.Event()
    other_result = {}
    second_result = {}

    def worker():
        entered.wait(timeout=5)
        t = torch.zeros(2, 3)
        other_result["device"] = t.device.type
        other_result["dtype"] = t.dtype
        checked.set()

    def worker_in_context():
        with OnDevice(dtype=torch.float64, device="cpu"):
            entered_b.set()
            t = torch.zeros(2, 3)
            second_result["device"] = t.device.type
            second_result["dtype"] = t.dtype
            assert checked_b.wait(timeout=5)

    thread = threading.Thread(target=worker)
    thread_b = threading.Thread(target=worker_in_context)
    thread.start()
    thread_b.start()
    try:
        with OnDevice(dtype=torch.float16, device="meta"):
            entered.set()
            entered_b.set()
            assert checked.wait(timeout=5)
            t_main = torch.zeros(2, 3)
            assert t_main.device.type == "meta"
            assert t_main.dtype == torch.float16
            checked_b.set()
    finally:
        thread.join(timeout=5)
        thread_b.join(timeout=5)

    assert other_result == {"device": "cpu", "dtype": torch.float32}
    assert second_result == {"device": "cpu", "dtype": torch.float64}
    assert torch.Tensor.__new__ is orig_new
    assert torch.zeros is orig_zeros


@pytest.mark.parametrize('device', ['meta', get_accelerator().device_name(0)])
class TestOnDevice(DistributedTest):
    world_size = 1

    def test_on_device(self, device):
        if device == "meta" and pkg_version.parse(torch.__version__) < pkg_version.parse("1.10"):
            pytest.skip("meta tensors only became stable after torch 1.10")

        with OnDevice(dtype=torch.half, device=device):
            model = SimpleModel(4)

        for p in model.parameters():
            assert p.device == torch.device(device)
            assert p.dtype == torch.half
