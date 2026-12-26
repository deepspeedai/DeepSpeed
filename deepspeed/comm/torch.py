# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import deepspeed
from deepspeed import utils
from packaging import version
import inspect

from .utils import *
from .backend import *
from .comm import *
from ..runtime import compiler
from deepspeed.utils.torch import required_torch_version
import os

DS_COMM_ALL_GATHER_OFF = False
DS_COMM_REDUCE_SCATTER_OFF = False
DS_COMM_BROADCAST_OFF = False
DS_COMM_ALL_REDUCE_OFF = False
DS_COMM_REDUCE_OFF = False


def _ensure_gloo_subgroup_split():
    """Let a Gloo world create a subgroup that excludes some ranks.

    PyTorch 2.7 through 2.10 calls ``perform_nocolor_split`` on ranks that are
    not members of the new group whenever the default group can be split.
    ``ProcessGroupGloo`` does not implement that NCCL-only method, so those
    ranks raise ``AttributeError`` before group creation finishes. Gloo has no
    color split to perform, and non-members return ``NON_GROUP_MEMBER``.
    """
    import torch.distributed.distributed_c10d as c10d

    if getattr(c10d, "_deepspeed_gloo_subgroup_split", False):
        return
    original = c10d._new_process_group_helper

    def _new_process_group_helper(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except AttributeError as exc:
            if "perform_nocolor_split" not in str(exc):
                raise
            return c10d.GroupMember.NON_GROUP_MEMBER, None

    c10d._new_process_group_helper = _new_process_group_helper
    c10d._deepspeed_gloo_subgroup_split = True


def disable_compiler_collective(func):
    if required_torch_version(min_version=2.3):
        return func
    return compiler.disable(func)


def known_world_size(world_size):
    """The world size when it can be determined, otherwise None.

    ``init_distributed`` defaults its ``world_size`` argument to -1, and the value can also be
    carried in the ``init_method`` URL (``tcp://host:port?world_size=2``), where neither the
    argument nor ``WORLD_SIZE`` reflects it. Return None rather than a guess so that callers do
    not act on an assumed size.
    """
    if world_size is not None and world_size > 0:
        return world_size
    env_world_size = os.environ.get('WORLD_SIZE', '')
    if env_world_size.isdigit() and int(env_world_size) > 0:
        return int(env_world_size)
    return None


def build_shm_op():
    builder = get_accelerator().create_op_builder("ShareMemCommBuilder")
    if builder is None or not deepspeed.ops.__compatible_ops__.get(builder.NAME, False):
        return None
    shm_cpp_module = builder.load()
    print(f'DeepSpeed {builder.absolute_name()} built successfully')
    return shm_cpp_module


def has_coalescing_manager():
    has_c10d = hasattr(torch.distributed, 'distributed_c10d')
    return has_c10d and hasattr(torch.distributed.distributed_c10d, '_coalescing_manager')


def has_all_reduce_coalesced():
    return hasattr(torch.distributed, "all_reduce_coalesced") and required_torch_version(min_version=1.13)


def get_coalescing_manager(group, device, reqs, async_op):
    if required_torch_version(min_version=2.0, max_version=2.0):
        return torch.distributed.distributed_c10d._coalescing_manager(group, device=device, reqs=reqs)
    elif required_torch_version(min_version=2.1):
        return torch.distributed.distributed_c10d._coalescing_manager(group, device=device, async_ops=async_op)
    else:
        return torch.distributed.distributed_c10d._coalescing_manager(group, reqs)


def _is_non_group_member(group):
    """Whether `group` is the NON_GROUP_MEMBER sentinel instead of a ProcessGroup.

    Ranks that are not members of a subgroup receive
    ``torch.distributed.distributed_c10d.GroupMember.NON_GROUP_MEMBER``
    (an int) from ``new_group``; passing it to a collective crashes inside
    torch (``'int' object has no attribute ...``). Such ranks have nothing
    to gather, so callers should return early.
    """
    return (isinstance(group, int) and group == torch.distributed.distributed_c10d.GroupMember.NON_GROUP_MEMBER)


def _coalescing_supported(group):
    """Whether the coalescing manager can run a collective on `group`.

    ``torch.distributed.distributed_c10d._coalescing_manager`` is only
    implemented for the NCCL backend; on Gloo it raises
    ``RuntimeError: Backend gloo does not implement startCoalescing``.
    """
    if not has_coalescing_manager():
        return False
    try:
        return torch.distributed.get_backend(group) == 'nccl'
    except Exception:
        return False


class _CoalescedWork:
    """Work handle covering several independent all_gather ops.

    ``torch.distributed.Work`` has no join, so a single handle cannot
    represent several uncoalesced gathers; waiting on only the last one
    leaves the earlier gathers unchecked. This shim waits on all of them
    and exposes the ``wait``/``is_completed``/``is_success`` surface
    callers use on a work handle.
    """

    def __init__(self, works):
        self._works = list(works)

    def wait(self):
        # Native torch.distributed.Work.wait() returns a completion boolean.
        # Some shims return None; treat None as success so `if handle.wait()`
        # matches the native contract instead of seeing a falsy None.
        results = [work.wait() for work in self._works]
        return all(True if result is None else bool(result) for result in results)

    def is_completed(self):
        return all(work.is_completed() for work in self._works)

    def is_success(self):
        return all(work.is_success() for work in self._works)


##Utilities to turn comm off
##TODO: move to base comm (wrapper)
def all_gather_comm_off(flag=False):
    global DS_COMM_ALL_GATHER_OFF
    DS_COMM_ALL_GATHER_OFF = flag


def reduce_scatter_comm_off(flag=False):
    global DS_COMM_REDUCE_SCATTER_OFF
    DS_COMM_REDUCE_SCATTER_OFF = flag


def broadcast_comm_off(flag=False):
    global DS_COMM_BROADCAST_OFF
    DS_COMM_BROADCAST_OFF = flag


def all_reduce_comm_off(flag=False):
    global DS_COMM_ALL_REDUCE_OFF
    DS_COMM_ALL_REDUCE_OFF = flag


def reduce_comm_off(flag=False):
    global DS_COMM_REDUCE_OFF
    DS_COMM_REDUCE_OFF = flag


#assumption: all_gather and reduce scatter
## are what we care about
def backward_comm_off(flag=False):
    all_gather_comm_off(flag)
    reduce_scatter_comm_off(flag)


class Noop:

    def wait(self):
        return None


class StagedWork:
    """Completes a staged collective after the underlying work's bare ``wait()`` succeeds.

    The narrow signature is deliberate: unsupported timeout and polling APIs must fail loudly.
    """

    def __init__(self, work, copy_back):
        self.work = work
        self.copy_back = copy_back

    def wait(self):
        result = None
        if self.work is not None:
            result = self.work.wait()
        self.copy_back()
        return result


def _needs_cpu_staging(tensor, group=None):
    """Whether this tensor must be copied to CPU before a gloo collective.

    Gloo cannot operate on MPS tensors. It also faults (``writev`` EFAULT) when a
    CUDA pointer is handed to the host transport, which is what a CUDA pipeline
    stage hits when the process group itself is gloo.
    """
    if not isinstance(tensor, torch.Tensor):
        return False
    if tensor.device.type == 'mps':
        return True
    if tensor.device.type != 'cuda' or not torch.distributed.is_initialized():
        return False
    try:
        return torch.distributed.get_backend(group) == 'gloo'
    except Exception:
        return False


def stage_on_cpu(func=None, *, always_async=False, copy_to_cpu=True, copy_from_cpu=True):
    """Runs a collective on CPU copies of device tensors gloo cannot take, then copies results back.

    This lets DeepSpeed use gloo with MPS tensors on Apple Silicon, and with CUDA tensors when
    the process group itself is gloo. Unified memory keeps the MPS copies cheap.

    always_async is for ops like isend/irecv that are asynchronous by contract but have no
    async_op parameter: the copy back must wait until the returned work handle completes.

    copy_to_cpu=False allocates an output-only CPU target without reading the device tensor.
    copy_from_cpu=False retains an input-only CPU snapshot without copying it back.
    """
    if func is None:
        return lambda wrapped_func: stage_on_cpu(
            wrapped_func,
            always_async=always_async,
            copy_to_cpu=copy_to_cpu,
            copy_from_cpu=copy_from_cpu,
        )

    def _stage(arg, pairs, group):
        if _needs_cpu_staging(arg, group):
            cpu_tensor = arg.to('cpu') if copy_to_cpu else torch.empty_like(arg, device='cpu')
            pairs.append((arg, cpu_tensor))
            return cpu_tensor
        if isinstance(arg, list) and any(_needs_cpu_staging(t, group) for t in arg):
            return [_stage(t, pairs, group) for t in arg]
        return arg

    signature = inspect.signature(func)

    def wrapper(self, *args, **kwargs):
        bound_args = signature.bind(self, *args, **kwargs)
        group = bound_args.arguments.get('group')
        pairs = []
        args = [_stage(arg, pairs, group) for arg in args]
        kwargs = {key: _stage(arg, pairs, group) for key, arg in kwargs.items()}
        if not pairs:
            return func(self, *args, **kwargs)

        work = func(self, *args, **kwargs)

        def copy_back():
            if copy_from_cpu:
                for device_tensor, cpu_tensor in pairs:
                    device_tensor.copy_(cpu_tensor)

        # async_op is usually forwarded positionally, so resolve it against the real signature.
        if always_async or bound_args.arguments.get('async_op', False):
            # torch.distributed returns None for ranks outside the requested group. Without a
            # completion handle, an output-only staging buffer must never be published.
            if work is None:
                return None
            return StagedWork(work, copy_back)
        copy_back()
        return work

    return wrapper


class TorchBackend(Backend):
    """
        A light-weight wrapper class for torch.distributed API.
        Only a subset of functions are wrapped. Once the init_process_group
        is initialized, standard torch.distributed.* can be used directly
        so no need to wrap all the functions. We can keep adding wrappers as
        needed.
    """

    def __init__(self, backend, timeout, init_method, rank=-1, world_size=-1, name='torch'):
        super(TorchBackend, self).__init__()
        self.shm_comm_op = build_shm_op()
        self.has_all_reduce_coalesced = has_all_reduce_coalesced()
        self.has_coalescing_manager = has_coalescing_manager()
        self.all_gather_function = self.get_all_gather_function()
        self.reduce_scatter_function = self.get_reduce_scatter_function()
        self.initialized = True
        self.name = name
        # Future functionality to support ds.initialize() on a single GPU
        # The idea is to fake that dist backend is initialized even when
        # it is not so we can run on a single GPU without doing any init_process_group
        self.single_gpu_mode = True
        self.init_process_group(backend, timeout, init_method, rank, world_size)
        if self.shm_comm_op != None:
            self.shm_comm_op.initialize(self.get_world_size(), self.get_rank())
            # bf16/fp16 shm reduce kernels need avx512bw and fp32 needs avx2; without
            # the ISA the kernel faults and its peers hang on the shm flags.
            self.shm_vector_kernel_level = self.shm_comm_op.vector_kernel_level()
        # Best-effort SDMA (mori) backend acquisition.  Stays None on
        # non-AMD/ROCm or when mori is unavailable; in that case
        # all_gather_into_tensor below transparently falls through to
        # torch.distributed.all_gather_into_tensor.
        self._init_sdma_backend()

    def _init_sdma_backend(self):
        """Try to enable the mori SDMA path for ``all_gather_into_tensor``.

        Failure (non-AMD, mori not installed, shmem init error) leaves the
        handle unset and the standard torch.distributed allgather is used.
        """
        try:
            from . import mori as _mori
            _mori.init()
        except Exception:
            pass

    @classmethod
    @disable_compiler_collective
    def get_all_gather_function(self):
        if hasattr(torch.distributed, "all_gather_into_tensor"):
            return torch.distributed.all_gather_into_tensor
        elif hasattr(torch.distributed, "_all_gather_base"):
            return torch.distributed._all_gather_base
        return None

    @classmethod
    @disable_compiler_collective
    def get_reduce_scatter_function(self):
        if hasattr(torch.distributed, "reduce_scatter_tensor"):
            return torch.distributed.reduce_scatter_tensor
        elif hasattr(torch.distributed, "_reduce_scatter_base"):
            return torch.distributed._reduce_scatter_base
        return None

    def has_all_gather_into_tensor(self):
        return self.all_gather_function is not None

    def has_reduce_scatter_tensor(self):
        return self.reduce_scatter_function is not None

    def init_process_group(self, backend, timeout, init_method, rank, world_size):
        if not torch.distributed.is_initialized():
            kwargs = dict(timeout=timeout, init_method=init_method, rank=rank, world_size=world_size)

            # 1. device_id arg was added in torch==2.3
            # 2. setting device_id leads to hanging in 2.6.0<torch<2.7.1 https://github.com/pytorch/pytorch/issues/153960
            # 3. device_id works and is needed for `cuda`, other accelerators may have issues at the moment. Therefore only do it for the `cuda` accelerator.
            # 4. binding a device also makes torch build every later new_group() with ncclCommSplit;
            #    a single-rank job has no peer to reach, so skip it there (#8248). Only skip when the
            #    world size is actually known, never on an assumed one.
            if (known_world_size(world_size) != 1
                    and 'device_id' in inspect.signature(torch.distributed.init_process_group).parameters
                    and not (version.parse("2.6.0") < version.parse(torch.__version__) < version.parse("2.7.1"))
                    and get_accelerator().device_name() == 'cuda'):
                local_rank = int(os.environ.get('LOCAL_RANK', 0))
                kwargs.update(device_id=get_accelerator().device(local_rank))
            torch.distributed.init_process_group(backend, **kwargs)

        self.using_mpi = torch.distributed.get_backend() == 'mpi'

    @disable_compiler_collective
    @stage_on_cpu
    def all_reduce(self, tensor, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
        op = self._reduce_op(op)
        return torch.distributed.all_reduce(tensor=tensor, op=op, group=group, async_op=async_op)

    def inference_all_reduce(self, tensor, op, group=None):
        # Latency-optimized accelerator path: the one-shot P2P kernel fills the same
        # hook the CPU backend fills with shm+AVX (see deepspeed/comm/custom_collective.py).
        # Initialized lazily here (not in __init__): at this point the local device
        # is bound and the real TP group is in hand, so buffers are allocated on the
        # device the kernels will use, and topologies that can never use the fast
        # path never pay the JIT build.
        # The custom collective targets device accelerators for now; the CPU
        # accelerator's fast path stays with the shm op handled further below
        # (whose init would otherwise be preceded by this route's extra
        # build-verdict all_reduce). Temporary exclusion: once the CPU shm
        # backend implements the custom-collective contract, it joins this
        # same route and the special case below is removed.
        if get_accelerator().on_accelerator(tensor) and get_accelerator()._name != 'cpu':
            from deepspeed.comm import custom_collective
            world_sz = torch.distributed.get_world_size(group=group)
            try:
                custom_collective.initialize(group)
            except Exception:
                pass  # the comm library remains the answer; initialize() logs build failures
            # the kernel only implements sum over fp16/bf16/fp32; anything else
            # must take the standard backend, not raise from the fast path
            if (self._reduce_op(op) == torch.distributed.ReduceOp.SUM
                    and tensor.dtype in (torch.float16, torch.bfloat16, torch.float32)
                    and custom_collective.custom_collective_ready(world_sz, group=group) and tensor.is_contiguous()
                    and tensor.numel() * tensor.element_size() <= custom_collective.custom_collective_max_bytes()):
                return custom_collective.all_reduce(tensor)
        use_ds_op = hasattr(torch.ops, 'deepspeed') and hasattr(torch.ops.deepspeed, 'inference_all_reduce_')
        world_size = torch.distributed.get_world_size(group=group)
        if world_size <= 1:
            return tensor
        # The shm kernel's bf16/fp16 paths require avx512bw (level 2) and its fp32
        # path avx2 (level 1); fall back to the process-group all_reduce otherwise.
        if use_ds_op:
            required_level = 1 if tensor.dtype == torch.float32 else 2
            use_ds_op = getattr(self, 'shm_vector_kernel_level', 0) >= required_level
            # The shm kernel is bound to the WORLD topology and takes no group
            # argument, so it may only serve world-wide reduces; a proper TP
            # subgroup must fall through to the group-aware all_reduce below,
            # or sibling subgroups' partial sums get combined (a subgroup with
            # full world size is necessarily the world itself, hence the check).
            if use_ds_op:
                use_ds_op = torch.distributed.get_world_size(group=group) == torch.distributed.get_world_size()
        if not use_ds_op:
            op = self._reduce_op(op)
            return torch.distributed.all_reduce(tensor=tensor, op=op, group=group, async_op=False)
        else:
            return torch.ops.deepspeed.inference_all_reduce_(tensor)

    @disable_compiler_collective
    @stage_on_cpu
    def all_reduce_coalesced(self, tensors, op=torch.distributed.ReduceOp.SUM, group=None, async_op=False):
        """ proxy func to torch.distributed.all_reduce_coalesced,
        which is included in PyTorch 1.13 and above
        """
        if not self.has_all_reduce_coalesced:
            raise RuntimeError(f"Current torch version does not have all_reduce_coalesced "
                               f"api (torch.__version__: {torch.__version__})")
        op = self._reduce_op(op)
        return torch.distributed.all_reduce_coalesced(tensors=tensors, op=op, group=group, async_op=async_op)

    @disable_compiler_collective
    @stage_on_cpu
    def reduce(self, tensor, dst, op=ReduceOp.SUM, group=None, async_op=False):
        if DS_COMM_REDUCE_OFF:
            if int(os.getenv('RANK', '0')) == 0:
                utils.logger.warning("REDUCE is OFF")
            return Noop()
        return torch.distributed.reduce(tensor=tensor, dst=dst, op=self._reduce_op(op), group=group, async_op=async_op)

    @disable_compiler_collective
    @stage_on_cpu
    def reduce_scatter(self, output, input_list, op=ReduceOp.SUM, group=None, async_op=False):
        if DS_COMM_REDUCE_SCATTER_OFF:
            if int(os.getenv('RANK', '0')) == 0:
                utils.logger.warning("REDUCE SCATTER  is OFF")
            return Noop()
        else:
            return torch.distributed.reduce_scatter(output=output,
                                                    input_list=input_list,
                                                    op=self._reduce_op(op),
                                                    group=group,
                                                    async_op=async_op)

    @disable_compiler_collective
    @stage_on_cpu
    def broadcast(self, tensor, src, group=None, async_op=False):
        if DS_COMM_BROADCAST_OFF:
            if int(os.getenv('RANK', '0')) == 0:
                utils.logger.warning("BROADCAST  is OFF")
            return Noop()
        else:
            return torch.distributed.broadcast(tensor=tensor, src=src, group=group, async_op=async_op)

    @disable_compiler_collective
    def broadcast_object_list(self, object_list, src, group=None, device=None):
        return torch.distributed.broadcast_object_list(object_list=object_list, src=src, group=group, device=device)

    @disable_compiler_collective
    @stage_on_cpu
    def all_gather(self, tensor_list, tensor, group=None, async_op=False):
        if DS_COMM_ALL_GATHER_OFF:
            if int(os.getenv('RANK', '0')) == 0:
                utils.logger.warning("All Gather is OFF")
            return Noop()
        else:
            return torch.distributed.all_gather(tensor_list=tensor_list, tensor=tensor, group=group, async_op=async_op)

    @disable_compiler_collective
    @stage_on_cpu
    def all_gather_into_tensor(self, output_tensor, input_tensor, group=None, async_op=False):
        # Transparent SDMA fast-path on AMD/ROCm: when the mori backend is
        # available and the call is on the WORLD process group, route
        # through mori_cpp.AllGatherIntoTensor.  Any condition that makes
        # SDMA unsafe (non-WORLD group, oversized shard, unsupported dtype,
        # mori unavailable) yields None and we fall through to RCCL/NCCL.
        from . import mori as _mori
        sdma_work = _mori.allgather_into_tensor(input_tensor, output_tensor, group=group)
        if sdma_work is not None:
            return sdma_work
        if self.has_all_gather_into_tensor():
            return self.all_gather_function(output_tensor=output_tensor,
                                            input_tensor=input_tensor,
                                            group=group,
                                            async_op=async_op)

    @disable_compiler_collective
    @stage_on_cpu
    def all_gather_base(self, output_tensor, input_tensor, group=None, async_op=False):
        if DS_COMM_ALL_GATHER_OFF:
            if int(os.getenv('RANK', '0')) == 0:
                utils.logger.warning("All Gather is OFF")
            return Noop()
        else:
            if _is_non_group_member(group):
                return None
            if self.has_all_gather_into_tensor():
                return self.all_gather_function(output_tensor=output_tensor,
                                                input_tensor=input_tensor,
                                                group=group,
                                                async_op=async_op)
            else:
                utils.logger.warning("unable to find torch.distributed._all_gather_base. will fall back to "
                                     "torch.distributed.reduce_scatter which will result in suboptimal performance. "
                                     "please consider upgrading your pytorch installation.")
                pass

    @disable_compiler_collective
    @stage_on_cpu
    def all_gather_coalesced(self, output_tensors, input_tensors, group=None, async_op=False):
        """"""
        assert len(output_tensors) == len(input_tensors), ""
        if _is_non_group_member(group):
            return None
        if hasattr(torch.distributed.distributed_c10d, '_all_gather_base_coalesced'):
            # customized PyTorch
            return torch.distributed.distributed_c10d._all_gather_base_coalesced(output_tensors,
                                                                                 input_tensors,
                                                                                 group=group,
                                                                                 async_op=async_op)
        elif _coalescing_supported(group):
            # torch >= 2.1: each gather inside the coalescing context
            # returns an _IllegalWork placeholder (the single real
            # coalesced op is issued by the manager's exit), so the
            # per-op handles must never be waited on or returned.
            # Capture the yielded manager instead: its exit completes
            # synchronous calls, and for asynchronous calls it holds
            # the real coalesced work handle.
            # torch <= 2.0 is different: its _coalescing_manager yields
            # nothing, and its exit calls _end_coalescing(device, reqs),
            # whose NCCL implementation requires one request per
            # collective (ProcessGroupNCCL::endCoalescing raises
            # "Number of requests do not match number of collectives"
            # otherwise). The caller must therefore keep each per-op
            # handle in `reqs` itself; nothing is appended on exit.
            reqs = []
            keep_per_op_handles = not required_torch_version(min_version=2.1)
            with get_coalescing_manager(group, input_tensors[0].device, reqs, async_op) as manager:
                for output, input in zip(output_tensors, input_tensors):
                    handle = torch.distributed.distributed_c10d.all_gather_into_tensor(output,
                                                                                       input,
                                                                                       group=group,
                                                                                       async_op=True)
                    if keep_per_op_handles and handle is not None:
                        reqs.append(handle)
            if manager is not None and hasattr(manager, "works"):
                # torch >= 2.1: the manager's exit already completed the
                # coalesced op (or the backend synced at C++ level).
                return manager if async_op else None
            if async_op:
                if reqs:
                    return _CoalescedWork(reqs)
                return None
            for req in reqs:
                req.wait()
            return None
        else:
            # No coalescing support on this backend (e.g. Gloo): issue the
            # gathers one by one instead of crashing inside _coalescing_manager.
            if not self.has_all_gather_into_tensor():
                utils.logger.warning("unable to find torch.distributed.all_gather_into_tensor. "
                                     "all_gather_coalesced is a no-op on this install.")
                return None
            reqs = []
            for output, input in zip(output_tensors, input_tensors):
                reqs.append(
                    self.all_gather_function(output_tensor=output, input_tensor=input, group=group, async_op=True))
            if not reqs:
                return None
            if async_op:
                return _CoalescedWork(reqs)
            for req in reqs:
                req.wait()

    @disable_compiler_collective
    def all_gather_object(self, object_list, obj, group=None):
        return torch.distributed.all_gather_object(object_list=object_list, obj=obj, group=group)

    @disable_compiler_collective
    @stage_on_cpu
    def reduce_scatter_tensor(self, output_tensor, input_tensor, op=ReduceOp.SUM, group=None, async_op=False):
        if self.has_reduce_scatter_tensor():
            return self.reduce_scatter_function(output_tensor,
                                                input_tensor,
                                                op=self._reduce_op(op),
                                                group=group,
                                                async_op=async_op)
        else:
            utils.logger.warning("unable to find torch.distributed.reduce_scatter_tensor. will fall back to "
                                 "torch.distributed.reduce_scatter which will result in suboptimal performance. "
                                 "please consider upgrading your pytorch installation.")
            pass

    @disable_compiler_collective
    @stage_on_cpu
    def all_to_all_single(self,
                          output,
                          input,
                          output_split_sizes=None,
                          input_split_sizes=None,
                          group=None,
                          async_op=False):
        return torch.distributed.all_to_all_single(output=output,
                                                   input=input,
                                                   output_split_sizes=output_split_sizes,
                                                   input_split_sizes=input_split_sizes,
                                                   group=group,
                                                   async_op=async_op)

    @disable_compiler_collective
    @stage_on_cpu
    def all_to_all(self, output_tensor_list, input_tensor_list, group=None, async_op=False):
        return torch.distributed.all_to_all(output_tensor_list, input_tensor_list, group=group, async_op=async_op)

    @disable_compiler_collective
    @stage_on_cpu
    def send(self, tensor, dst, group=None, tag=0):
        return torch.distributed.send(tensor=tensor, dst=dst, group=group, tag=tag)

    @disable_compiler_collective
    @stage_on_cpu
    def recv(self, tensor, src=None, group=None, tag=0):
        return torch.distributed.recv(tensor=tensor, src=src, group=group, tag=tag)

    @disable_compiler_collective
    @stage_on_cpu(always_async=True, copy_from_cpu=False)
    def isend(self, tensor, dst, group=None, tag=0):
        return torch.distributed.isend(tensor=tensor, dst=dst, group=group, tag=tag)

    @disable_compiler_collective
    @stage_on_cpu(always_async=True, copy_to_cpu=False)
    def irecv(self, tensor, src=None, group=None, tag=0):
        return torch.distributed.irecv(tensor=tensor, src=src, group=group, tag=tag)

    @disable_compiler_collective
    def batch_isend_irecv(self, p2p_op_list):
        ops = [
            torch.distributed.P2POp(getattr(torch.distributed, op.op), op.tensor, op.peer, op.group, op.tag)
            for op in p2p_op_list
        ]
        return torch.distributed.batch_isend_irecv(ops)

    @disable_compiler_collective
    @stage_on_cpu
    def gather(self, tensor, gather_list=None, dst=0, group=None, async_op=False):
        return torch.distributed.gather(tensor=tensor,
                                        gather_list=gather_list,
                                        dst=dst,
                                        group=group,
                                        async_op=async_op)

    @disable_compiler_collective
    @stage_on_cpu
    def scatter(self, tensor, scatter_list=None, src=0, group=None, async_op=False):
        return torch.distributed.scatter(tensor=tensor,
                                         scatter_list=scatter_list,
                                         src=src,
                                         group=group,
                                         async_op=async_op)

    @disable_compiler_collective
    def barrier(self, group=torch.distributed.GroupMember.WORLD, async_op=False, device_ids=None):
        if group is None:
            group = torch.distributed.GroupMember.WORLD
        return torch.distributed.barrier(group=group, async_op=async_op, device_ids=device_ids)

    @disable_compiler_collective
    def monitored_barrier(self, group=torch.distributed.GroupMember.WORLD, timeout=None, wait_all_ranks=False):
        if group is None:
            group = torch.distributed.GroupMember.WORLD
        return torch.distributed.monitored_barrier(group=group, timeout=timeout, wait_all_ranks=wait_all_ranks)

    def get_rank(self, group=None):
        return torch.distributed.get_rank(group=group)

    def get_world_size(self, group=None):
        return torch.distributed.get_world_size(group=group)

    def is_initialized(self):
        return torch.distributed.is_initialized()

    def get_backend(self, group=None):
        return torch.distributed.get_backend(group=group)

    def new_group(self, ranks):
        _ensure_gloo_subgroup_split()
        return torch.distributed.new_group(ranks)

    def get_global_rank(self, group, group_rank):
        if hasattr(torch.distributed.distributed_c10d, "get_global_rank"):
            from torch.distributed.distributed_c10d import get_global_rank as _get_global_rank
        else:
            from torch.distributed.distributed_c10d import _get_global_rank
        return _get_global_rank(group, group_rank)

    def get_world_group(self):
        return torch.distributed.group.WORLD

    def destroy_process_group(self, group=None):
        return torch.distributed.destroy_process_group(group=group)

    def _reduce_op(self, op):
        '''
            Helper function. If the op provided is not a torch.dist.ReduceOp, convert it and return
        '''
        if not isinstance(op, torch.distributed.ReduceOp):
            if op == ReduceOp.SUM:
                op = torch.distributed.ReduceOp.SUM
            elif op == ReduceOp.PRODUCT:
                op = torch.distributed.ReduceOp.PRODUCT
            elif op == ReduceOp.AVG:
                op = torch.distributed.ReduceOp.AVG
            elif op == ReduceOp.MIN:
                op = torch.distributed.ReduceOp.MIN
            elif op == ReduceOp.MAX:
                op = torch.distributed.ReduceOp.MAX
            elif op == ReduceOp.BAND:
                op = torch.distributed.ReduceOp.BAND
            elif op == ReduceOp.BOR:
                op = torch.distributed.ReduceOp.BOR
            elif op == ReduceOp.BXOR:
                op = torch.distributed.ReduceOp.BXOR
        return op

    def init_device_mesh(self, mesh_shape, mesh_dim_names):
        if not required_torch_version(min_version=2.2):
            raise RuntimeError(f"Current torch version does not have device mesh"
                               f"api (torch.__version__: {torch.__version__})")
        if not required_torch_version(max_version=2.4):
            return torch.distributed.device_mesh.init_device_mesh(get_accelerator().device_name(),
                                                                  mesh_shape,
                                                                  mesh_dim_names=mesh_dim_names)
        else:
            return torch.distributed.device_mesh.init_device_mesh(get_accelerator().current_device_name(),
                                                                  mesh_shape,
                                                                  mesh_dim_names=mesh_dim_names)

    def enable_symm_mem_for_group(self, group_name):
        if not required_torch_version(min_version=2.5):
            raise RuntimeError(f"Torch version must be 2.5 or higher to use symmetric memory. "
                               f"Current version: {torch.__version__}")
        from torch.distributed._symmetric_memory import enable_symm_mem_for_group
        return enable_symm_mem_for_group(group_name)

    def symm_mem_empty(self, numel, dtype, backend=None):
        """Allocate ``numel`` elements that ``symm_mem_rendezvous`` can then share with a group.

        ``backend`` selects torch's symmetric-memory backend, which is process-wide and fixed by the first
        allocation in the process.
        """
        if not required_torch_version(min_version=2.5):
            raise RuntimeError(f"Torch version must be 2.5 or higher to use symmetric memory. "
                               f"Current version: {torch.__version__}")
        import torch.distributed._symmetric_memory as symm_mem
        if not (hasattr(symm_mem, 'empty') and hasattr(symm_mem, 'rendezvous')):
            raise RuntimeError(f"symmetric memory allocation is not available in torch {torch.__version__}")
        device = get_accelerator().current_device_name()
        if backend is not None and symm_mem.get_backend(device) != backend:
            symm_mem.set_backend(backend)
        return symm_mem.empty(numel, dtype=dtype, device=device)

    def symm_mem_rendezvous(self, buffer, group=None):
        """Exchange handles of ``buffer`` with every member of ``group``; collective."""
        import torch.distributed._symmetric_memory as symm_mem
        group = group if group is not None else torch.distributed.group.WORLD
        return symm_mem.rendezvous(buffer, group.group_name)

    def symm_mem_handle_at(self, buffer, byte_offset, nbytes, group=None):
        """A handle for ``nbytes`` at ``byte_offset`` of a rendezvoused ``buffer``, made by this process alone.

        A put lands at its handle's offset in the peer's buffer. Handles are cached by storage address, so a
        view would get the buffer's own handle at offset 0; a storage that starts at the offset gets its own.
        """
        import torch.distributed._symmetric_memory as symm_mem
        group = group if group is not None else torch.distributed.group.WORLD
        storage = torch._C._construct_storage_from_data_pointer(buffer.data_ptr() + byte_offset, buffer.device, nbytes)
        region = torch.empty(0, dtype=torch.uint8, device=buffer.device).set_(storage, 0, (nbytes, ))
        return symm_mem.rendezvous(region, group.group_name)

    def symm_mem_put_signals(self, puts, group=None):
        """For each ``(source, handle, peer)``, write ``source``, which lies in a rendezvoused buffer, to
        ``peer`` at ``handle``'s offset, then raise one signal at ``peer``; ordered on the current stream.

        The puts are issued in one *CCL group call, so *CCL sends them to all peers at once instead of
        one after another.
        """
        import torch.distributed._symmetric_memory as symm_mem
        group = group if group is not None else torch.distributed.group.WORLD
        ccl = group._get_backend(torch.device(get_accelerator().current_device_name()))
        ccl._group_start()
        try:
            for source, handle, peer in puts:
                symm_mem.put_signal(source, handle, peer)
        finally:
            ccl._group_end()

    def symm_mem_wait_signal(self, handle, peer):
        """Hold the current stream until one signal from ``peer`` arrives, and consume it."""
        import torch.distributed._symmetric_memory as symm_mem
        symm_mem.wait_signal(handle, peer)

    def symm_mem_mapped_peers(self, handle):
        """The group ranks, this process included, whose buffer of ``handle`` this process has mapped."""
        return [peer for peer, address in enumerate(handle.buffer_ptrs) if address]

    def symm_mem_peer_tensor(self, handle, peer, numel, dtype):
        """``peer``'s symmetric buffer as a tensor on this process's device."""
        device = torch.device(get_accelerator().current_device_name())
        if device.type == 'cuda':
            return handle.get_buffer(peer, (numel, ), dtype)
        # Other backends return a view without a device index, so rebuild it from the mapped address.
        address = handle.buffer_ptrs[peer]
        address = address - (1 << 64) if address >= 1 << 63 else address
        nbytes = numel * torch.empty((), dtype=dtype).element_size()
        storage = torch._C._construct_storage_from_data_pointer(address, device, nbytes)
        return torch.empty(0, dtype=dtype, device=device).set_(storage, 0, (numel, ))


# This will become a light-weight wrapper around torch.distributed functions
# TODO: create some example to show how this wrapper can help profile communication
# TODO: make sure there is no performance regression with this approach
# TODO: explore monkey-patching if this does not work
