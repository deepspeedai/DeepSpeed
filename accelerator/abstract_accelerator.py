# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import abc
from abc import ABC


class DeepSpeedAccelerator(ABC):
    supports_nvtx_domain = False

    def __init__(self):
        self._name = None
        self._communication_backend_name = None
        self._compile_backend = None

    @abc.abstractmethod
    def is_synchronized_device(self):
        ...

    @abc.abstractmethod
    def use_host_timers(self):
        ...

    @abc.abstractmethod
    def resolves_data_dependency(self):
        ...

    @abc.abstractmethod
    def handles_memory_backpressure(self):
        ...

    # Device APIs
    @abc.abstractmethod
    def device_name(self, device_index):
        ...

    @abc.abstractmethod
    def device(self, device_index):
        ...

    @abc.abstractmethod
    def set_device(self, device_index):
        ...

    @abc.abstractmethod
    def current_device(self):
        ...

    @abc.abstractmethod
    def current_device_name(self):
        ...

    @abc.abstractmethod
    def device_count(self):
        ...

    @abc.abstractmethod
    def synchronize(self, device_index=None):
        ...

    # RNG APIs
    @abc.abstractmethod
    def random(self):
        ...

    @abc.abstractmethod
    def set_rng_state(self, new_state, device_index=None):
        ...

    @abc.abstractmethod
    def get_rng_state(self, device_index=None):
        ...

    @abc.abstractmethod
    def manual_seed(self, seed):
        ...

    @abc.abstractmethod
    def manual_seed_all(self, seed):
        ...

    @abc.abstractmethod
    def initial_seed(self):
        ...

    @abc.abstractmethod
    def default_generator(self, device_index):
        ...

    # Streams/Events
    @property
    @abc.abstractmethod
    def Stream(self):
        ...

    @abc.abstractmethod
    def stream(self, stream):
        ...

    @abc.abstractmethod
    def current_stream(self, device_index=None):
        ...

    @abc.abstractmethod
    def default_stream(self, device_index=None):
        ...

    @property
    @abc.abstractmethod
    def Event(self):
        ...

    # Memory management
    @abc.abstractmethod
    def empty_cache(self):
        ...

    @abc.abstractmethod
    def memory_allocated(self, device_index=None):
        ...

    @abc.abstractmethod
    def max_memory_allocated(self, device_index=None):
        ...

    @abc.abstractmethod
    def reset_max_memory_allocated(self, device_index=None):
        ...

    @abc.abstractmethod
    def memory_cached(self, device_index=None):
        ...

    @abc.abstractmethod
    def max_memory_cached(self, device_index=None):
        ...

    @abc.abstractmethod
    def reset_max_memory_cached(self, device_index=None):
        ...

    @abc.abstractmethod
    def memory_stats(self, device_index=None):
        ...

    @abc.abstractmethod
    def reset_peak_memory_stats(self, device_index=None):
        ...

    @abc.abstractmethod
    def memory_reserved(self, device_index=None):
        ...

    @abc.abstractmethod
    def max_memory_reserved(self, device_index=None):
        ...

    @abc.abstractmethod
    def total_memory(self, device_index=None):
        ...

    @abc.abstractmethod
    def available_memory(self, device_index=None):
        ...

    # Data types
    @abc.abstractmethod
    def is_bf16_supported(self):
        ...

    @abc.abstractmethod
    def is_fp16_supported(self):
        ...

    # Not abstract: nearly every accelerator supports fp64, so only those that do not need to override.
    def is_fp64_supported(self):
        return True

    @abc.abstractmethod
    def supported_dtypes(self):
        ...

    # Misc
    @abc.abstractmethod
    def is_available(self):
        ...

    @abc.abstractmethod
    def range_push(self, msg, domain=None, category=None):
        ...

    @abc.abstractmethod
    def range_pop(self, domain=None):
        ...

    @abc.abstractmethod
    def lazy_call(self, callback):
        ...

    @abc.abstractmethod
    def communication_backend_name(self):
        ...

    def symmetric_memory_backend_name(self):
        """The symmetric-memory backend a window across hosts allocates under, or None where this
        accelerator has none.

        Torch's symmetric memory is process-wide, so the backend is fixed by the first allocation in
        the process; a window across hosts needs one that reaches another host. Vendors that implement
        cross-host symmetric memory override this; the rest keep windows single-host, where processes
        that map each other copy in place.
        """
        return None

    @abc.abstractmethod
    def is_triton_supported(self):
        ...

    # Whether the fused MoE expert path should prefer a Triton grouped-GEMM
    # kernel over ``torch._grouped_mm`` on this accelerator. Backends override
    # this to return True when the Triton path is faster than the native op
    # (e.g. CUDA sm8x, where ``torch._grouped_mm`` falls back to a slow
    # per-group loop). Defaults to False so backends opt in explicitly.
    def prefer_triton_grouped_mm(self):
        return False

    # Quantization formats (``"e4m3"``, ``"e5m2"``, ``"int8"``) whose fused subchannel-quantized GEMM kernels
    # run on this accelerator. Formats not listed run on a PyTorch reference implementation. Defaults to none
    # so backends opt in explicitly.
    def supported_subchannel_quantization_formats(self):
        return ()

    # Graph operations
    # Whether HybridEngine's graph-captured generation paths are supported.
    # Backends opt in explicitly, and only after implementing
    # is_current_stream_capturing: the static KV cache relies on it to skip
    # host-side checks that are illegal while a graph is being captured.
    # Defaults to False so backends that merely expose a graph API stay on the
    # eager path until they are validated.
    def is_graph_capture_supported(self) -> bool:
        return False

    def is_current_stream_capturing(self) -> bool:
        return False

    @abc.abstractmethod
    def create_graph(self):
        ...

    @abc.abstractmethod
    def capture_to_graph(self, graph, pool=None, stream=None):
        ...

    @abc.abstractmethod
    def replay_graph(self, graph):
        ...

    # Tensor operations
    @property
    @abc.abstractmethod
    def BFloat16Tensor(self):
        ...

    @property
    @abc.abstractmethod
    def ByteTensor(self):
        ...

    @property
    @abc.abstractmethod
    def DoubleTensor(self):
        ...

    @property
    @abc.abstractmethod
    def FloatTensor(self):
        ...

    @property
    @abc.abstractmethod
    def HalfTensor(self):
        ...

    @property
    @abc.abstractmethod
    def IntTensor(self):
        ...

    @property
    @abc.abstractmethod
    def LongTensor(self):
        ...

    # Memory pinning. The public methods below dispatch between the native
    # backend (``deepspeed.utils.pin_memory``, selected via ``DS_PIN_MEMORY_BACKEND``)
    # and the device-specific torch primitives ``_torch_pin_memory``/``_torch_is_pinned``,
    # which subclasses override as needed. The native utility is backend-only and
    # never calls back here.
    def _torch_pin_memory(self, tensor):
        return tensor.pin_memory()

    def _torch_empty_pinned(self, tensor, shape):
        return tensor.new_empty(shape, pin_memory=True)

    def _torch_is_pinned(self, tensor):
        return tensor.is_pinned()

    def register_host_memory(self, address, num_bytes):
        """Register page-locked host memory with the active device runtime."""
        return False

    def unregister_host_memory(self, address):
        """Unregister host memory previously registered with the device runtime."""
        return None

    def pin_memory_alignment(self):
        """Byte alignment required for device-registered host memory; 1 means none."""
        return 1

    # CPU torch pinning is a historical no-op; subclasses that really page-lock
    # keep the default True so tracker accounting matches the docs.
    _torch_pins_host_memory = True

    @staticmethod
    def _shape_numel(shape):
        numel = 1
        for dim in shape:
            numel *= int(dim)
        return numel

    @staticmethod
    def _require_host_device(device):
        import torch
        try:
            dev = torch.device(device)
        except RuntimeError as err:
            raise ValueError(f"pin_empty allocates host memory; device must be cpu, got {device!r}") from err
        if dev.type != "cpu":
            raise ValueError(f"pin_empty allocates host memory; device must be cpu, got {device!r}")

    def _pin_fresh(self, template, shape):
        # Shared scratch path for pin_empty and pin_memory(make_copy=False).
        from deepspeed.utils.pin_memory import get_active_native_pinned_memory
        pins = get_active_native_pinned_memory()
        if pins is not None or self._torch_pins_host_memory:
            from deepspeed.utils.pin_memory_tracker import track_pinned_memory
            track_pinned_memory(self._shape_numel(shape) * template.element_size())
        if pins is not None:
            return pins.pin_empty(template, shape)
        return self._torch_empty_pinned(template, shape)

    def pin_memory(self, tensor, make_copy=True, match_shape=True):
        from deepspeed.utils.pin_memory import get_active_native_pinned_memory
        pins = get_active_native_pinned_memory()
        if pins is not None:
            from deepspeed.utils.pin_memory_tracker import track_pinned_memory
            track_pinned_memory(tensor.nbytes)
            return pins.pin(tensor, make_copy=make_copy, match_shape=match_shape)
        if make_copy:
            if self._torch_pins_host_memory:
                from deepspeed.utils.pin_memory_tracker import track_pinned_memory
                track_pinned_memory(tensor.nbytes)
            return self._torch_pin_memory(tensor)
        # ``tensor`` is only a shape/dtype template here, so page-lock a fresh
        # buffer instead of faulting it in and copying it into a second one.
        shape = tensor.shape if match_shape else (tensor.numel(), )
        return self._pin_fresh(tensor, shape)

    def pin_empty(self, *size, dtype, device="cpu"):
        # Scratch destinations: shape/dtype only, no pageable template of ``size``.
        import torch
        self._require_host_device(device)
        if len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size)):
            shape = tuple(size[0])
        else:
            shape = tuple(size)
        template = torch.empty(0, dtype=dtype, device=device)
        return self._pin_fresh(template, shape)

    def pin_empty_like(self, tensor, device="cpu", dtype=None):
        self._require_host_device(device)
        dtype = tensor.dtype if dtype is None else dtype
        template = tensor.new_empty((0, ), dtype=dtype, device=device)
        return self._pin_fresh(template, tuple(tensor.shape))

    def is_pinned(self, tensor):
        from deepspeed.utils.pin_memory import get_active_native_pinned_memory
        pins = get_active_native_pinned_memory()
        if pins is not None and pins.is_pinned(tensor):
            return True
        return self._torch_is_pinned(tensor)

    def unpin_memory(self, tensor):
        from deepspeed.utils.pin_memory import get_active_native_pinned_memory
        pins = get_active_native_pinned_memory()
        if pins is not None:
            return pins.unpin(tensor)
        return None

    @abc.abstractmethod
    def on_accelerator(self, tensor):
        ...

    @abc.abstractmethod
    def op_builder_dir(self):
        ...

    # create an instance of op builder, specified by class_name
    @abc.abstractmethod
    def create_op_builder(self, class_name):
        ...

    # return an op builder class, specified by class_name
    @abc.abstractmethod
    def get_op_builder(self, class_name):
        ...

    @abc.abstractmethod
    def build_extension(self):
        ...

    @abc.abstractmethod
    def export_envs(self):
        ...

    @abc.abstractmethod
    def visible_devices_envs(self):
        ...

    @abc.abstractmethod
    def set_visible_devices_envs(self, current_env, local_accelerator_ids):
        ...

    @abc.abstractmethod
    def get_compile_backend(self):
        ...

    @abc.abstractmethod
    def set_compile_backend(self, backend):
        ...
