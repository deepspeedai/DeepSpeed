# Copyright (c) Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import functools
import os
import pkgutil
import importlib
import sys

from .abstract_accelerator import DeepSpeedAccelerator
# During setup stage torch may not be installed, pass on no torch will
# allow op builder related API to be executed.
try:
    import torch.cuda
except ImportError:
    pass


class HIP_Accelerator(DeepSpeedAccelerator):
    """Accelerator for AMD GPUs through the ROCm build of PyTorch.

    ROCm PyTorch exposes HIP devices through the ``torch.cuda`` namespace and the ``cuda`` device type, and uses
    RCCL behind the ``nccl`` backend name (``gloo`` on Windows, where neither NCCL nor RCCL is available), so the
    device strings below intentionally remain ``cuda``.
    """

    def __init__(self):
        self._name = 'cuda'
        self._communication_backend_name = 'nccl' if sys.platform != 'win32' else 'gloo'
        self._compile_backend = "inductor"

    def is_synchronized_device(self):
        return False

    def use_host_timers(self):
        return self.is_synchronized_device()

    def resolves_data_dependency(self):
        return self.is_synchronized_device()

    def handles_memory_backpressure(self):
        return self.is_synchronized_device()

    # Device APIs
    def device_name(self, device_index=None):
        if device_index is None:
            return 'cuda'
        return 'cuda:{}'.format(device_index)

    def communication_backend_version(self):
        return torch.cuda.nccl.version()

    def device(self, device_index=None):
        return torch.device('cuda', device_index)

    def set_device(self, device_index):
        torch.cuda.set_device(device_index)

    def current_device(self):
        return torch.cuda.current_device()

    def current_device_name(self):
        return 'cuda:{}'.format(torch.cuda.current_device())

    def device_count(self):
        return torch.cuda.device_count()

    def synchronize(self, device_index=None):
        if device_index is None:
            return torch.cuda.synchronize()
        return torch.cuda.synchronize(device_index)

    # RNG APIs
    def random(self):
        return torch.random

    def set_rng_state(self, new_state, device_index=None):
        if device_index is None:
            return torch.cuda.set_rng_state(new_state)

        return torch.cuda.set_rng_state(new_state, device_index)

    def get_rng_state(self, device_index=None):
        if device_index is None:
            return torch.cuda.get_rng_state()

        return torch.cuda.get_rng_state(device_index)

    def manual_seed(self, seed):
        return torch.cuda.manual_seed(seed)

    def manual_seed_all(self, seed):
        return torch.cuda.manual_seed_all(seed)

    def initial_seed(self):
        return torch.cuda.initial_seed()

    def default_generator(self, device_index):
        return torch.cuda.default_generators[device_index]

    # Streams/Events
    @property
    def Stream(self):
        return torch.cuda.Stream

    def stream(self, stream):
        return torch.cuda.stream(stream)

    def current_stream(self, device_index=None):
        return torch.cuda.current_stream(device_index)

    def default_stream(self, device_index=None):
        return torch.cuda.default_stream(device_index)

    @property
    def Event(self):
        return torch.cuda.Event

    # Memory management
    def empty_cache(self):
        return torch.cuda.empty_cache()

    def memory_allocated(self, device_index=None):
        return torch.cuda.memory_allocated(device_index)

    def max_memory_allocated(self, device_index=None):
        return torch.cuda.max_memory_allocated(device_index)

    def reset_max_memory_allocated(self, device_index=None):
        return torch.cuda.reset_max_memory_allocated(device_index)

    def memory_cached(self, device_index=None):
        return torch.cuda.memory_reserved(device_index)

    def max_memory_cached(self, device_index=None):
        return torch.cuda.max_memory_reserved(device_index)

    def reset_max_memory_cached(self, device_index=None):
        return torch.cuda.reset_peak_memory_stats(device_index)

    def memory_stats(self, device_index=None):
        return torch.cuda.memory_stats(device_index)

    def reset_peak_memory_stats(self, device_index=None):
        return torch.cuda.reset_peak_memory_stats(device_index)

    def memory_reserved(self, device_index=None):
        return torch.cuda.memory_reserved(device_index)

    def max_memory_reserved(self, device_index=None):
        return torch.cuda.max_memory_reserved(device_index)

    def total_memory(self, device_index=None):
        return torch.cuda.get_device_properties(device_index).total_memory

    def available_memory(self, device_index=None):
        # mem_get_info is backed by hipMemGetInfo and honors the *_VISIBLE_DEVICES remapping,
        # so no SMI library is needed here.
        if device_index is None:
            device_index = self.current_device()
        free, _ = torch.cuda.mem_get_info(device_index)
        return free

    # Data types
    def is_bf16_supported(self):
        if not torch.cuda.is_available():
            return True
        return torch.cuda.is_bf16_supported()

    def is_fp16_supported(self):
        # fp16 is supported on all GPU architectures that ROCm PyTorch runs on.
        return True

    def supported_dtypes(self):
        supported_dtypes = [torch.float, torch.half]
        if self.is_bf16_supported():
            supported_dtypes.append(torch.bfloat16)
        return supported_dtypes

    # Misc
    def is_available(self):
        return torch.cuda.is_available()

    def range_push(self, msg, domain=None, category=None):
        # On ROCm, torch.cuda.nvtx is backed by roctx.
        torch_nvtx = getattr(torch.cuda, 'nvtx', None)
        if torch_nvtx is not None and hasattr(torch_nvtx, 'range_push'):
            return torch_nvtx.range_push(msg)

    def range_pop(self, domain=None):
        torch_nvtx = getattr(torch.cuda, 'nvtx', None)
        if torch_nvtx is not None and hasattr(torch_nvtx, 'range_pop'):
            return torch_nvtx.range_pop()

    def lazy_call(self, callback):
        return torch.cuda._lazy_call(callback)

    def communication_backend_name(self):
        return self._communication_backend_name

    def is_triton_supported(self):
        if not self.is_available():
            return False
        # On ROCm, the compute capability reports the gfx major version (e.g. 9 for gfx90a/gfx942/gfx950).
        major, _ = torch.cuda.get_device_capability()
        return major >= 8

    def prefer_triton_grouped_mm(self):
        # On AMD GPUs the Triton grouped GEMM is correct but not uniformly faster than torch._grouped_mm (on MI300X
        # it wins for many small experts and loses for few large ones), so the native kernel stays the default.
        return False

    def supported_subchannel_quantization_formats(self):
        from deepspeed.ops.triton_ops import is_triton_available
        if not is_triton_available():
            return ()
        # Gate by AMD arch name; unlisted archs fall back to PyTorch.
        rocm_subchannel_formats = {
            "gfx942": ("int8", ),  # MI300X: native INT8 only (OCP FP8 is emulated)
            "gfx950": ("int8", "e4m3", "e5m2"),  # MI350X: native INT8 and OCP FP8
        }
        arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
        return rocm_subchannel_formats.get(arch, ())

    # Graph operations (HIP graphs, exposed through the CUDAGraph API)
    def is_graph_capture_supported(self) -> bool:
        return True

    def is_current_stream_capturing(self) -> bool:
        return torch.cuda.is_current_stream_capturing()

    def create_graph(self):
        return torch.cuda.CUDAGraph()

    def capture_to_graph(self, graph, pool=None, stream=None):
        return torch.cuda.graph(graph, pool, stream)

    def replay_graph(self, graph):
        graph.replay()
        return

    # Tensor operations

    @property
    def BFloat16Tensor(self):
        return functools.partial(torch.tensor, dtype=torch.bfloat16, device='cuda')

    @property
    def ByteTensor(self):
        return functools.partial(torch.tensor, dtype=torch.uint8, device='cuda')

    @property
    def DoubleTensor(self):
        return functools.partial(torch.tensor, dtype=torch.double, device='cuda')

    @property
    def FloatTensor(self):
        return functools.partial(torch.tensor, dtype=torch.float, device='cuda')

    @property
    def HalfTensor(self):
        return functools.partial(torch.tensor, dtype=torch.half, device='cuda')

    @property
    def IntTensor(self):
        return functools.partial(torch.tensor, dtype=torch.int, device='cuda')

    @property
    def LongTensor(self):
        return functools.partial(torch.tensor, dtype=torch.long, device='cuda')

    def on_accelerator(self, tensor):
        device_str = str(tensor.device)
        if device_str.startswith('cuda:'):
            return True
        else:
            return False

    def register_host_memory(self, address, num_bytes):
        # torch.cuda.cudart() is the hipified runtime on ROCm builds.
        result = int(torch.cuda.cudart().cudaHostRegister(address, num_bytes, 0))
        torch.cuda.check_error(result)
        return True

    def unregister_host_memory(self, address):
        result = int(torch.cuda.cudart().cudaHostUnregister(address))
        torch.cuda.check_error(result)

    def op_builder_dir(self):
        try:
            # is op_builder from deepspeed or a 3p version? this should only succeed if it's deepspeed
            # if successful this also means we're doing a local install and not JIT compile path
            from op_builder import __deepspeed__  # noqa: F401 # type: ignore
            return "op_builder"
        except ImportError:
            return "deepspeed.ops.op_builder"

    # dict that holds class name <--> class type mapping i.e.
    # 'FusedAdamBuilder': <class 'op_builder.fused_adam.FusedAdamBuilder'>
    # this dict will be filled at init stage
    class_dict = None

    def _lazy_init_class_dict(self):
        if self.class_dict is not None:
            return
        else:
            self.class_dict = {}
            # begin initialize for create_op_builder()
            # put all valid class name <--> class type mapping into class_dict
            op_builder_dir = self.op_builder_dir()
            op_builder_module = importlib.import_module(op_builder_dir)
            op_builder_absolute_path = os.path.dirname(op_builder_module.__file__)
            for _, module_name, _ in pkgutil.iter_modules([op_builder_absolute_path]):
                # avoid self references,
                # skip sub_directories which contains ops for other backend(cpu, npu, etc.).
                if module_name != 'all_ops' and module_name != 'builder' and not os.path.isdir(
                        os.path.join(op_builder_absolute_path, module_name)):
                    module = importlib.import_module("{}.{}".format(op_builder_dir, module_name))
                    for member_name in module.__dir__():
                        if member_name.endswith(
                                'Builder'
                        ) and member_name != "OpBuilder" and member_name != "CUDAOpBuilder":  # avoid abstract classes
                            if not member_name in self.class_dict:
                                self.class_dict[member_name] = getattr(module, member_name)
            # Host-side ops (the CPU optimizers, and async I/O, which stages device tensors through
            # host memory) need no GPU toolchain to build, so they share their builders with the CPU accelerator.
            cpu_op_builder_module = importlib.import_module("{}.cpu".format(op_builder_dir))
            for member_name in [
                    "CPUAdamBuilder",
                    "CPUAdagradBuilder",
                    "CPULionBuilder",
                    "ReflowCPUAdamBuilder",
                    "ReflowCPULionBuilder",
                    "AsyncIOBuilder",
            ]:
                self.class_dict[member_name] = getattr(cpu_op_builder_module, member_name)
            # end initialize for create_op_builder()

    # create an instance of op builder and return, name specified by class_name
    def create_op_builder(self, class_name):
        self._lazy_init_class_dict()
        if class_name in self.class_dict:
            return self.class_dict[class_name]()
        else:
            return None

    # return an op builder class, name specified by class_name
    def get_op_builder(self, class_name):
        self._lazy_init_class_dict()
        if class_name in self.class_dict:
            return self.class_dict[class_name]
        else:
            return None

    def build_extension(self):
        from torch.utils.cpp_extension import BuildExtension
        return BuildExtension

    def export_envs(self):
        # RCCL reads the same NCCL_* variables as NCCL, plus its own RCCL_* ones.
        return ['NCCL', 'RCCL']

    def visible_devices_envs(self):
        return ['HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES']

    def set_visible_devices_envs(self, current_env, local_accelerator_ids):
        inherited_env = next((env for env in self.visible_devices_envs() if current_env.get(env)), None)
        resolved_ids = local_accelerator_ids
        if inherited_env is not None:
            inherited_devices = [d.strip() for d in current_env[inherited_env].split(",") if d.strip()]
            if inherited_devices and all(
                    isinstance(i, int) and 0 <= i < len(inherited_devices) for i in local_accelerator_ids):
                resolved_ids = [inherited_devices[i] for i in local_accelerator_ids]
        for env in self.visible_devices_envs():
            current_env[env] = ",".join(map(str, resolved_ids))

    def get_compile_backend(self):
        return self._compile_backend

    def set_compile_backend(self, backend):
        supported_backends = torch._dynamo.list_backends(exclude_tags=())
        if backend in supported_backends:
            self._compile_backend = backend
        else:
            raise ValueError(
                f"{backend} not supported by {self.device_name()}. Supported Backends are {supported_backends}")
