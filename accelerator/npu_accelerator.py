# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
import ctypes
import importlib
import inspect
import os

from .abstract_accelerator import DeepSpeedAccelerator
# During setup stage torch may not be installed, pass on no torch will
# allow op builder related API to be executed.
try:
    import torch
    import torch.npu
except ImportError:
    pass

ACL_SUCCESS = 0
# The host-registration flag is an ACL_HOST_REG_* bitmask. MAPPED page-locks the
# range and adds a device mapping (which DeepSpeed never reads through); it is
# chosen over PINNED because measured H2D on this platform falls back to
# mlock-only speed (~8-9 GB/s) for PINNED-only registrations of larger buffers
# (64 MiB), while MAPPED keeps full DMA bandwidth (~23 GB/s). MAPPED requires
# 4K-aligned addresses, which the native allocator guarantees (posix_memalign);
# see the aclrtHostRegisterV2 API reference:
# https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/latest/API/runtimeapi/aclcppdevg_03_2128.html
ACL_HOST_REG_MAPPED = 0x2


def _npu_host_copy_funcs():
    """Resolve the npurt host-registration functions, or (None, reason).

    torch.npu.npurt() returns the runtime-API module exposing
    npuHostRegister/npuHostUnregister; the binding is maintained with
    torch_npu and initializes the runtime itself.
    """
    if not hasattr(torch, "npu") or not hasattr(torch.npu, "npurt"):
        return None, "torch.npu.npurt is unavailable in this torch_npu build"
    try:
        npurt = torch.npu.npurt()
        return (npurt.npuHostRegister, npurt.npuHostUnregister), None
    except RuntimeError:
        return None, "torch.npu.npurt() failed to initialize the NPU runtime"


_ACL_HOST_ALLOC_FUNCS = None
_ACL_HOST_ALLOC_LIB = None


def _acl_host_alloc_funcs():
    """Resolve aclrtMallocHost/aclrtFreeHost from libascendcl, or (None, None)."""
    global _ACL_HOST_ALLOC_FUNCS, _ACL_HOST_ALLOC_LIB
    if _ACL_HOST_ALLOC_FUNCS is None:
        try:
            lib = ctypes.CDLL("libascendcl.so")
            malloc_host = lib.aclrtMallocHost
            malloc_host.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
            malloc_host.restype = ctypes.c_int
            free_host = lib.aclrtFreeHost
            free_host.argtypes = [ctypes.c_void_p]
            free_host.restype = ctypes.c_int
            _ACL_HOST_ALLOC_LIB = lib
            _ACL_HOST_ALLOC_FUNCS = (malloc_host, free_host)
        except (OSError, AttributeError):
            _ACL_HOST_ALLOC_FUNCS = (None, None)
    return _ACL_HOST_ALLOC_FUNCS


class _AclrtHostAllocHandle(object):
    # NativePinnedMemory-compatible handle backed by DeepSpeed-owned ACL host
    # allocations. Pinned ranges/registration/lifetime tracking are inherited
    # from NativePinnedMemory, matching the CUDA/XPU native path.
    def __init__(self):
        self._malloc_host, self._free_host = _acl_host_alloc_funcs()
        if self._malloc_host is None:
            raise RuntimeError("aclrtMallocHost/aclrtFreeHost are unavailable in libascendcl")
        self._allocations = set()
        self._runtime_ready = False

    def new_cpu_locked_tensor(self, numel, example):
        import torch
        nbytes = numel * example.element_size()
        if nbytes == 0:
            return torch.empty(0, dtype=example.dtype)
        if not self._runtime_ready:
            if hasattr(torch, "npu") and torch.npu.is_available():
                # aclrtMallocHost requires an initialized runtime context; querying
                # the current device lazily initializes it like other torch.npu calls.
                torch.npu.current_device()
            self._runtime_ready = True
        ptr = ctypes.c_void_p()
        rc = self._malloc_host(ctypes.byref(ptr), nbytes)
        if rc != ACL_SUCCESS or not ptr.value:
            raise RuntimeError(f"aclrtMallocHost failed with rc={rc}")
        buf = (ctypes.c_uint8 * nbytes).from_address(ptr.value)
        root = torch.frombuffer(buf, dtype=torch.uint8)
        base = root.view(example.dtype)
        base._ds_pin_buf = buf
        base._ds_pin_root = root
        self._allocations.add(int(ptr.value))
        return base

    def free_cpu_locked_tensor_by_ptr(self, address):
        address = int(address)
        if address == 0:
            return True
        if address not in self._allocations:
            return False
        rc = self._free_host(address)
        if rc != ACL_SUCCESS:
            raise RuntimeError(f"aclrtFreeHost failed with rc={rc}")
        self._allocations.discard(address)
        return True


class NPU_Accelerator(DeepSpeedAccelerator):

    def __init__(self):
        super().__init__()
        self._name = 'npu'
        self._communication_backend_name = 'hccl'
        self._compile_backend = "inductor"
        # dict that holds class name <--> class type mapping i.e.
        # 'AsyncIOBuilder': <class 'op_builder.async_io.AsyncIOBuilder'>
        # this dict will be filled at init stage
        self.class_dict = None

    def is_synchronized_device(self):
        return False

    def use_host_timers(self):
        return self.is_synchronized_device()

    def get_training_quantization_config(self, format_name):
        if format_name == "hifloat8":
            from .npu.hifloat8 import get_hifloat8_config_class

            return get_hifloat8_config_class()
        return None

    def get_grouped_mm(self):
        from deepspeed.ops.npu.grouped_mm import grouped_mm

        return grouped_mm

    def resolves_data_dependency(self):
        return self.is_synchronized_device()

    def handles_memory_backpressure(self):
        return self.is_synchronized_device()

    # Device APIs
    def device_name(self, device_index=None):
        if device_index is None:
            return 'npu'
        return 'npu:{}'.format(device_index)

    def device(self, device_index=None):
        return torch.device('npu', device_index)

    def set_device(self, device_index):
        torch.npu.set_device(device_index)

    def current_device(self):
        return torch.npu.current_device()

    def current_device_name(self):
        return 'npu:{}'.format(torch.npu.current_device())

    def device_count(self):
        return torch.npu.device_count()

    def synchronize(self, device_index=None):
        return torch.npu.synchronize(device_index)

    # RNG APIs
    def random(self):
        return torch.random

    def set_rng_state(self, new_state, device_index=None):
        if device_index is None:
            return torch.npu.set_rng_state(new_state)

        return torch.npu.set_rng_state(new_state, device_index)

    def get_rng_state(self, device_index=None):
        if device_index is None:
            return torch.npu.get_rng_state()

        return torch.npu.get_rng_state(device_index)

    def manual_seed(self, seed):
        return torch.npu.manual_seed(seed)

    def manual_seed_all(self, seed):
        return torch.npu.manual_seed_all(seed)

    def initial_seed(self):
        return torch.npu.initial_seed()

    def default_generator(self, device_index):
        return torch.npu.default_generators[device_index]

    # Streams/Events
    @property
    def Stream(self):
        return torch.npu.Stream

    def stream(self, stream):
        return torch.npu.stream(stream)

    def current_stream(self, device_index=None):
        return torch.npu.current_stream(device_index)

    def default_stream(self, device_index=None):
        return torch.npu.default_stream(device_index)

    @property
    def Event(self):
        return torch.npu.Event

    # Memory management
    def empty_cache(self):
        return torch.npu.empty_cache()

    def memory_allocated(self, device_index=None):
        return torch.npu.memory_allocated(device_index)

    def max_memory_allocated(self, device_index=None):
        return torch.npu.max_memory_allocated(device_index)

    def reset_max_memory_allocated(self, device_index=None):
        return torch.npu.reset_max_memory_allocated(device_index)

    def memory_cached(self, device_index=None):
        return torch.npu.memory_cached(device_index)

    def max_memory_cached(self, device_index=None):
        return torch.npu.max_memory_cached(device_index)

    def reset_max_memory_cached(self, device_index=None):
        return torch.npu.reset_max_memory_cached(device_index)

    def memory_stats(self, device_index=None):
        if hasattr(torch.npu, 'memory_stats'):
            return torch.npu.memory_stats(device_index)

    def reset_peak_memory_stats(self, device_index=None):
        if hasattr(torch.npu, 'reset_peak_memory_stats'):
            return torch.npu.reset_peak_memory_stats(device_index)

    def memory_reserved(self, device_index=None):
        if hasattr(torch.npu, 'memory_reserved'):
            return torch.npu.memory_reserved(device_index)

    def max_memory_reserved(self, device_index=None):
        if hasattr(torch.npu, 'max_memory_reserved'):
            return torch.npu.max_memory_reserved(device_index)

    def total_memory(self, device_index=None):
        return torch.npu.get_device_properties(device_index).total_memory

    def available_memory(self, device_index=None):
        return self.total_memory(device_index) - self.memory_allocated(device_index)

    # Host memory pinning. The NPU accelerator owns the aclrtMapped path so the
    # generic pin_memory dispatcher does not need platform-specific code.
    def _use_aclrt_mapped_pin(self):
        backend = os.environ.get("DS_PIN_MEMORY_BACKEND", "torch").strip().lower()
        return backend in ("native", "aclrt", "aclrt_mapped")

    def _get_aclrt_pins(self):
        pins = getattr(self, "_aclrt_pins", None)
        if pins is None:
            from deepspeed.utils.pin_memory import NativePinnedMemory
            pins = NativePinnedMemory.__new__(NativePinnedMemory)
            pins._handle = _AclrtHostAllocHandle()
            pins._ranges = {}
            pins._finalizers = {}
            pins._device_registered = set()
            self._aclrt_pins = pins
        return pins

    def get_active_pin_manager(self):
        # Expose the manager this accelerator actually uses so tests do not
        # inspect the generic process-wide manager (which the NPU path bypasses).
        if self._use_aclrt_mapped_pin():
            return self._get_aclrt_pins()
        return None

    def pin_memory(self, tensor, make_copy=True, match_shape=True):
        if self._use_aclrt_mapped_pin():
            from deepspeed.utils.pin_memory_tracker import track_pinned_memory
            track_pinned_memory(tensor.nbytes)
            return self._get_aclrt_pins().pin(tensor, make_copy=make_copy, match_shape=match_shape)
        return super().pin_memory(tensor, make_copy=make_copy, match_shape=match_shape)

    def _pin_fresh(self, template, shape):
        if self._use_aclrt_mapped_pin():
            from deepspeed.utils.pin_memory_tracker import track_pinned_memory
            track_pinned_memory(self._shape_numel(shape) * template.element_size())
            return self._get_aclrt_pins().pin_empty(template, shape)
        return super()._pin_fresh(template, shape)

    @staticmethod
    def _is_aclrt_pin_tensor(tensor):
        # Native allocations mark their root tensor; views keep it via _base.
        # After unpin the range is gone, but torch.is_pinned() can still report
        # True for the released ACL host allocation.
        current = tensor
        while current is not None:
            if hasattr(current, "_ds_pin_buf") or hasattr(current, "ds_pin_base"):
                return True
            current = getattr(current, "_base", None)
        return False

    def is_pinned(self, tensor):
        pins = getattr(self, "_aclrt_pins", None)
        if pins is not None and pins.is_pinned(tensor):
            return True
        if self._is_aclrt_pin_tensor(tensor):
            return False
        if self._use_aclrt_mapped_pin():
            # Recognize tensors pinned directly through torch alongside the
            # native manager.
            return bool(self._torch_is_pinned(tensor))
        return super().is_pinned(tensor)

    def unpin_memory(self, tensor):
        pins = getattr(self, "_aclrt_pins", None)
        if pins is not None and pins.unpin(tensor):
            return True
        if self._use_aclrt_mapped_pin():
            return False
        return super().unpin_memory(tensor)

    # Host memory registration
    def pin_memory_alignment(self):
        # MAPPED registration requires 4K-aligned addresses (per the
        # aclrtHostRegisterV2 API reference cited on ACL_HOST_REG_MAPPED).
        # NativePinnedMemory rounds the range down to this alignment before
        # calling register_host_memory/unregister_host_memory.
        return 4096

    def register_host_memory(self, address, num_bytes):
        # Register natively pinned (posix_memalign + mlock) host memory with the
        # ACL runtime so torch's async copies can use the DMA engine. npurt
        # initializes the runtime itself, so no set_device ordering is needed.
        funcs, reason = _npu_host_copy_funcs()
        if funcs is None:
            from deepspeed.utils import logger
            logger.warning_once(f"Host-memory registration is unavailable ({reason}); "
                                "native pinned memory stays mlock-only.")
            return False
        register, _ = funcs
        rc = register(address, num_bytes, ACL_HOST_REG_MAPPED)
        if rc != ACL_SUCCESS:
            from deepspeed.utils import logger
            logger.warning_once(f"npuHostRegister failed with rc={rc}; native pinned memory stays mlock-only.")
            return False
        return True

    def unregister_host_memory(self, address):
        funcs, _ = _npu_host_copy_funcs()
        if funcs is None:
            return None
        _, unregister = funcs
        rc = unregister(address)
        if rc != ACL_SUCCESS:
            # Raise so NativePinnedMemory keeps the allocation alive: the driver
            # must never hold a registration for pages later reused by malloc.
            raise RuntimeError(f"npuHostUnregister failed with rc={rc}")

    # Data types
    def is_bf16_supported(self):
        return torch.npu.is_bf16_supported()

    def is_fp16_supported(self):
        return True

    def supported_dtypes(self):
        return [torch.float, torch.half, torch.bfloat16]

    # Misc
    def is_available(self):
        return torch.npu.is_available()

    def range_push(self, msg, domain=None, category=None):
        return

    def range_pop(self, domain=None):
        return

    def lazy_call(self, callback):
        return torch.npu._lazy_call(callback)

    def communication_backend_name(self):
        return self._communication_backend_name

    def is_triton_supported(self):
        return False

    # Graph operations
    def is_graph_capture_supported(self) -> bool:
        return True

    def is_current_stream_capturing(self) -> bool:
        return torch.npu.is_current_stream_capturing()

    def create_graph(self):
        return torch.npu.NPUGraph()

    def capture_to_graph(self, graph, pool=None, stream=None):
        return torch.npu.graph(graph, pool, stream)

    def replay_graph(self, graph):
        graph.replay()

    # Tensor operations

    @property
    def BFloat16Tensor(self):
        return torch.npu.BFloat16Tensor

    @property
    def ByteTensor(self):
        return torch.npu.ByteTensor

    @property
    def DoubleTensor(self):
        return torch.npu.DoubleTensor

    @property
    def FloatTensor(self):
        return torch.npu.FloatTensor

    @property
    def HalfTensor(self):
        return torch.npu.HalfTensor

    @property
    def IntTensor(self):
        return torch.npu.IntTensor

    @property
    def LongTensor(self):
        return torch.npu.LongTensor

    def on_accelerator(self, tensor):
        device_str = str(tensor.device)
        if device_str.startswith('npu:'):
            return True
        else:
            return False

    def op_builder_dir(self):
        # Use deepspeed.ops.op_builder at runtime to avoid split caches; setup.py uses top-level op_builder.
        if __name__.startswith("deepspeed."):
            return "deepspeed.ops.op_builder.npu"
        return "op_builder.npu"

    def _lazy_init_class_dict(self):
        if self.class_dict:
            return

        op_builder_module = importlib.import_module(self.op_builder_dir())

        # get op builder class from op_builder/npu/__init__.py
        self.class_dict = {}
        for class_name, class_obj in inspect.getmembers(op_builder_module, inspect.isclass):
            self.class_dict[class_name] = class_obj

    # create an instance of op builder and return, name specified by class_name
    def create_op_builder(self, class_name):
        builder_class = self.get_op_builder(class_name)
        return None if builder_class is None else builder_class()

    # return an op builder class, name specified by class_name
    def get_op_builder(self, class_name):
        self._lazy_init_class_dict()
        if class_name in self.class_dict:
            return self.class_dict[class_name]
        else:
            return self.class_dict['NotImplementedBuilder'] if 'NotImplementedBuilder' in self.class_dict else None

    def build_extension(self):
        from torch.utils.cpp_extension import BuildExtension
        return BuildExtension

    def export_envs(self):
        return ['ASCEND', 'HCCL', 'LD_LIBRARY', 'PATH']

    def visible_devices_envs(self):
        return ['ASCEND_RT_VISIBLE_DEVICES']

    def set_visible_devices_envs(self, current_env, local_accelerator_ids):
        for env in self.visible_devices_envs():
            current_env[env] = ",".join(map(str, local_accelerator_ids))

    def get_compile_backend(self):
        return self._compile_backend

    def set_compile_backend(self, backend):
        supported_backends = torch._dynamo.list_backends(exclude_tags=())
        if backend in supported_backends:
            self._compile_backend = backend
        else:
            raise ValueError(
                f"{backend} not supported by {self.device_name()}. Supported Backends are {supported_backends }")
