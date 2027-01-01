# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import threading
import torch
from typing import Callable
from torch import Tensor
from packaging import version as pkg_version


class OnDevice(object):
    """
    Create modules/tensors w. specific devices and dtypes. Examples:

    Create MyModule which consists of many different sub-modules and parameters. In this case we can create
    MyModule as a collection of 'meta' tensors by passing `device='meta'` or we can create the module _directly_
    on a CUDA device by passing `device=f'cuda:{local_rank}'` (where `local_rank` is the local GPU id.

    with OnDevice(dtype=torch.float16, device='meta'):
        model = MyModel()

    with OnDevice(dtype=torch.float16, device=f'cuda:{local_rank}'):
        model = MyModel()

    """

    _orig_tensor_new = torch.Tensor.__new__
    _orig_torch_empty = torch.empty
    _orig_torch_zeros = torch.zeros
    _orig_torch_ones = torch.ones
    _orig_torch_full = torch.full
    _lock = threading.Lock()
    _thread_local = threading.local()
    _active_count = 0
    _saved_originals = None

    def __init__(self, dtype, device="meta", enabled=True):
        self.dtype = dtype
        self.enabled = enabled
        self.device = device
        self._active = False

        if device == "meta" or str(device) == "meta":
            if pkg_version.parse('1.10') > pkg_version.parse(torch.__version__):
                raise NotImplementedError("Meta tensor support is not available, please upgrade to torch 1.10+")

    def fp_tensor_constructor(self, fn: Callable, target_fp_dtype: torch.dtype) -> Callable:

        def wrapped_fn(*args, **kwargs) -> Tensor:
            if kwargs.get("device", None) is None:
                kwargs['device'] = self.device
            tensor: Tensor = fn(*args, **kwargs)
            if tensor.is_floating_point():
                tensor = tensor.to(target_fp_dtype)
            return tensor

        return wrapped_fn

    @staticmethod
    def _construct_tensor(subcls, dtype, default_device, orig_new, orig_empty, *args, **kwargs) -> Tensor:
        target_device = kwargs.get("device", None)
        if target_device is None:
            target_device = default_device
        has_unexpected_kwargs = any(k != "device" for k in kwargs)
        if not has_unexpected_kwargs:
            kwargs = {k: v for k, v in kwargs.items() if k != "device"}

        is_size_args = (not has_unexpected_kwargs and len(args) > 0
                        and all(isinstance(a, int) and not isinstance(a, bool) for a in args)
                        and (len(args) > 1 or not isinstance(args[0], tuple)))
        if is_size_args:
            size = args
        elif (not has_unexpected_kwargs and len(args) == 1 and isinstance(args[0], tuple) and len(args[0]) > 0
              and all(isinstance(x, int) and not isinstance(x, bool) for x in args[0])):
            size = args[0]
        else:
            size = None

        if size is not None:
            tensor = orig_empty(0, device=target_device).new_empty(size)
            if subcls is not torch.Tensor:
                tensor = torch.Tensor._make_subclass(subcls, tensor, require_grad=False)
        else:
            tensor = orig_new(subcls, *args, **kwargs)
            if tensor.device != torch.device(target_device):
                tensor = tensor.to(device=target_device)

        if tensor.is_floating_point():
            tensor = tensor.to(dtype)
        return tensor

    def get_new_tensor_fn_for_dtype(self, dtype: torch.dtype, orig_empty: Callable = None) -> Callable:
        base_empty = orig_empty if orig_empty is not None else OnDevice._orig_torch_empty

        def new_tensor(subcls, *args, **kwargs) -> Tensor:
            return self._construct_tensor(subcls, dtype, self.device, OnDevice._orig_tensor_new, base_empty, *args,
                                          **kwargs)

        return new_tensor

    @classmethod
    def _current_context(cls):
        stack = getattr(cls._thread_local, "stack", None)
        return stack[-1] if stack else None

    def __enter__(self):
        self._active = False
        if not self.enabled:
            return self

        stack = getattr(self._thread_local, "stack", None)
        if stack is None:
            stack = []
            self._thread_local.stack = stack

        cls = type(self)
        with cls._lock:
            if cls._active_count == 0:
                cls._saved_originals = (torch.Tensor.__new__, torch.empty, torch.zeros, torch.ones, torch.full)
                orig_new, orig_empty, orig_zeros, orig_ones, orig_full = cls._saved_originals

                def _dispatch_tensor_new(subcls, *args, **kwargs):
                    ctx = cls._current_context()
                    if ctx is None:
                        return orig_new(subcls, *args, **kwargs)
                    return cls._construct_tensor(subcls, ctx.dtype, ctx.device, orig_new, orig_empty, *args, **kwargs)

                def _dispatch_fp(fn):

                    def _wrapped(*args, **kwargs):
                        ctx = cls._current_context()
                        if ctx is None:
                            return fn(*args, **kwargs)
                        return ctx.fp_tensor_constructor(fn, ctx.dtype)(*args, **kwargs)

                    return _wrapped

                torch.Tensor.__new__ = _dispatch_tensor_new
                torch.empty = _dispatch_fp(orig_empty)
                torch.zeros = _dispatch_fp(orig_zeros)
                torch.ones = _dispatch_fp(orig_ones)
                torch.full = _dispatch_fp(orig_full)

            cls._active_count += 1

        stack.append(self)
        self._active = True
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if not self._active:
            return
        self._active = False

        stack = getattr(self._thread_local, "stack", None)
        if stack:
            stack.pop()

        cls = type(self)
        with cls._lock:
            cls._active_count -= 1
            if cls._active_count == 0 and cls._saved_originals is not None:
                orig_tensor_new, orig_empty, orig_zeros, orig_ones, orig_full = cls._saved_originals
                cls._saved_originals = None
                torch.Tensor.__new__ = orig_tensor_new
                torch.empty = orig_empty
                torch.zeros = orig_zeros
                torch.ones = orig_ones
                torch.full = orig_full
