# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import importlib
import os
import torch
import deepspeed.comm as dist
import deepspeed
from datetime import timedelta
from types import SimpleNamespace
from unittest import mock
from deepspeed.comm.torch import TorchBackend
from deepspeed.comm import pg_utils

from unit.common import DistributedTest, DistributedFixture, get_master_port
from unit.simple_model import SimpleModel
from deepspeed.accelerator import get_accelerator

import pytest
from deepspeed.ops.op_builder import FusedAdamBuilder

if not deepspeed.ops.__compatible_ops__[FusedAdamBuilder.NAME]:
    pytest.skip("This op had not been implemented on this system.", allow_module_level=True)


class TestInit(DistributedTest):
    world_size = 3

    def test(self):
        assert dist.is_initialized()
        assert dist.get_world_size() == 3
        assert dist.get_rank() < 3


# Demonstration of pytest's parameterization and fixtures
@pytest.fixture(params=["hello"])
def greeting(request):
    return request.param


@pytest.mark.parametrize("number,color", [(1138, "purple")])
class TestDistArgs(DistributedTest):
    world_size = 2
    """ Classes that use DistributedTest class must define a test* method """

    @pytest.mark.parametrize("shape", ["icosahedron"])
    def test(self, number, color, shape, greeting):
        """Ensure that we can parse args to DistributedTest methods. """
        assert dist.get_world_size() == 2
        assert number == 1138
        assert color == "purple"
        assert shape == "icosahedron"
        assert greeting == "hello"


# Demonstration of distributed tests grouped in single class
@pytest.mark.parametrize("number", [1138])
class TestGroupedDistTest(DistributedTest):
    world_size = 2

    def test_one(self, number):
        assert dist.get_world_size() == 2
        assert number == 1138

    def test_two(self, number, color="purple"):
        assert dist.get_world_size() == 2
        assert number == 1138
        assert color == "purple"


# Demonstration of world_size override
class TestWorldSizeOverrideDistTest(DistributedTest):
    world_size = 2

    def test_world_size_2(self):
        assert dist.get_world_size() == 2

    @pytest.mark.world_size(1)
    def test_world_size_1(self):
        assert dist.get_world_size() == 1


# Demonstration of the DistributedFixture class
@pytest.fixture(params=[2, 4])
def val1(request):
    return request.param


@pytest.fixture(params=[16, 32])
def val2(request):
    return request.param


class distributed_fixture(DistributedFixture):
    world_size = 2

    def run(self, class_tmpdir, val1, val2):
        assert int(os.environ["WORLD_SIZE"]) == self.world_size
        local_rank = os.environ["LOCAL_RANK"]
        file_path = os.path.join(class_tmpdir, f"checkpoint-{local_rank}.pt")
        with open(file_path, "w") as f:
            f.write(f"{local_rank},{val1},{val2}")


class TestDistributedFixture(DistributedTest):
    world_size = 1

    def test(self, distributed_fixture, class_tmpdir, val1, val2):
        for rank in range(2):
            file_path = os.path.join(class_tmpdir, f"checkpoint-{rank}.pt")
            with open(file_path, "r") as f:
                chkpt = f.read()
            assert chkpt == f"{rank},{val1},{val2}"
        assert int(os.environ["WORLD_SIZE"]) == 1


@pytest.mark.parametrize("num_elements", [128, 3])
class TestDistAllReduce(DistributedTest):
    device_count = get_accelerator().device_count()
    if device_count >= 4:
        world_size = [1, 2, 4]
    elif device_count >= 2:
        world_size = [1, 2]
    else:
        world_size = [1]

    def test(self, num_elements):
        x = torch.ones(1, num_elements).to(get_accelerator().device_name()) * (dist.get_rank() + 1)
        sum_of_ranks = (dist.get_world_size() * (dist.get_world_size() + 1)) // 2
        result = torch.ones(1, num_elements).to(get_accelerator().device_name()) * sum_of_ranks
        dist.all_reduce(x)
        assert torch.all(x == result)


class TestPgUtilsIsParallel(DistributedTest):
    world_size = 4

    def test(self):
        rank = dist.get_rank()
        pairs = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        singles = [dist.new_group([r]) for r in range(self.world_size)]

        assert pg_utils.is_parallel(pairs[rank // 2])
        assert pg_utils.is_parallel(dist.get_world_group())
        # None marks an absent parallel dimension; it must not be treated as the world group.
        assert not pg_utils.is_parallel(None)
        assert not pg_utils.is_parallel(singles[rank])


def test_pg_utils_without_process_group():
    # Single-device code paths pass group=None before any process group exists.
    assert not pg_utils.is_parallel(None)


def test_pg_utils_not_exported_from_comm():
    # group=None means "no parallelism" here but "world group" for deepspeed.comm collectives; keeping the
    # helper out of the deepspeed.comm namespace prevents mistaking one for the other.
    assert not hasattr(dist, "is_parallel")


class FakeP2PWork:
    """Stands in for a torch.distributed Work so the staging wrapper can be tested single-process."""

    def __init__(self, fill=None, error=None):
        self.fill = fill
        self.error = error

    def wait(self):
        if self.error is not None:
            raise self.error
        if self.fill is not None:
            self.fill()
        return True


@pytest.mark.parametrize(
    "default_backend, subgroup_backend, group_argument, expected_device",
    [
        ("gloo", None, "omitted", "cpu"),
        ("nccl", None, "omitted", "cuda"),
        ("nccl", "gloo", "keyword", "cpu"),
        ("gloo", "nccl", "positional", "cuda"),
    ],
)
def test_cpu_staging_uses_requested_group(monkeypatch, default_backend, subgroup_backend, group_argument,
                                          expected_device):
    from types import SimpleNamespace
    torch_backend = importlib.import_module("deepspeed.comm.torch")

    subgroup = object()
    backend_queries = []
    captured = {}

    class FakeTensor:

        def __init__(self, device_type):
            self.device = SimpleNamespace(type=device_type)

        def to(self, device):
            return FakeTensor(device)

        def copy_(self, source):
            return self

    def get_backend(group=None):
        backend_queries.append(group)
        return default_backend if group is None else subgroup_backend

    @torch_backend.stage_on_cpu
    def collective(self, tensor, marker=None, group=None):
        captured["tensor"] = tensor

    monkeypatch.setattr(torch_backend.torch, "Tensor", FakeTensor)
    monkeypatch.setattr(torch_backend.torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch_backend.torch.distributed, "get_backend", get_backend)
    tensor = FakeTensor("cuda")

    if group_argument == "keyword":
        collective(None, tensor, group=subgroup)
        expected_group = subgroup
    elif group_argument == "positional":
        collective(None, tensor, None, subgroup)
        expected_group = subgroup
    else:
        collective(None, tensor)
        expected_group = None

    assert captured["tensor"].device.type == expected_device
    assert backend_queries == [expected_group]


@pytest.mark.skipif(get_accelerator().device_name() != 'mps', reason="covers the MPS CPU-staging path")
class TestMpsStagedP2P:

    def test_irecv_defers_copy_back_to_wait(self, monkeypatch):
        from deepspeed.comm.torch import TorchBackend, StagedWork
        captured = {'device_reads': 0, 'publishes': 0}
        backend = TorchBackend.__new__(TorchBackend)
        received = torch.zeros(16, dtype=torch.float32, device='mps')
        real_to = torch.Tensor.to
        real_cpu = torch.Tensor.cpu
        real_copy = torch.Tensor.copy_

        def spy_to(tensor, *args, **kwargs):
            result = real_to(tensor, *args, **kwargs)
            if tensor is received and result.device.type == 'cpu':
                captured['device_reads'] += 1
            return result

        def spy_cpu(tensor, *args, **kwargs):
            result = real_cpu(tensor, *args, **kwargs)
            if tensor is received:
                captured['device_reads'] += 1
            return result

        def spy_copy(tensor, source, *args, **kwargs):
            result = real_copy(tensor, source, *args, **kwargs)
            if source is received and tensor.device.type == 'cpu':
                captured['device_reads'] += 1
            if tensor is received and source.device.type == 'cpu':
                captured['publishes'] += 1
            return result

        def fake_irecv(tensor, src=None, group=None, tag=0):
            captured['staged'] = tensor
            return FakeP2PWork(fill=lambda: tensor.copy_(torch.arange(16, dtype=torch.float32)))

        monkeypatch.setattr(torch.Tensor, 'to', spy_to)
        monkeypatch.setattr(torch.Tensor, 'cpu', spy_cpu)
        monkeypatch.setattr(torch.Tensor, 'copy_', spy_copy)
        monkeypatch.setattr(torch.distributed, 'irecv', fake_irecv)

        handle = backend.irecv(received, src=0)

        assert isinstance(handle, StagedWork)
        assert captured['staged'].device.type == 'cpu'
        assert captured['device_reads'] == 0
        assert captured['publishes'] == 0
        assert received.abs().sum().item() == 0
        assert handle.wait() is True
        assert captured['publishes'] == 1
        assert torch.equal(real_cpu(received), torch.arange(16, dtype=torch.float32))

    def test_isend_stages_payload_on_cpu(self, monkeypatch):
        from deepspeed.comm.torch import TorchBackend, StagedWork
        captured = {'payload_reads': 0, 'payload_copy_backs': 0}
        backend = TorchBackend.__new__(TorchBackend)
        payload = torch.arange(16, dtype=torch.float32, device='mps')
        real_to = torch.Tensor.to
        real_copy = torch.Tensor.copy_

        def spy_to(tensor, *args, **kwargs):
            result = real_to(tensor, *args, **kwargs)
            if tensor is payload and result.device.type == 'cpu':
                captured['payload_reads'] += 1
            return result

        def spy_copy(tensor, source, *args, **kwargs):
            result = real_copy(tensor, source, *args, **kwargs)
            if tensor is payload:
                captured['payload_copy_backs'] += 1
            return result

        def fake_isend(tensor, dst=None, group=None, tag=0):
            captured['staged'] = tensor
            return FakeP2PWork()

        monkeypatch.setattr(torch.Tensor, 'to', spy_to)
        monkeypatch.setattr(torch.Tensor, 'copy_', spy_copy)
        monkeypatch.setattr(torch.distributed, 'isend', fake_isend)

        handle = backend.isend(payload, dst=0)

        assert isinstance(handle, StagedWork)
        assert captured['staged'].device.type == 'cpu'
        assert torch.equal(captured['staged'], torch.arange(16, dtype=torch.float32))
        assert captured['payload_reads'] == 1
        assert handle.wait() is True
        assert captured['payload_reads'] == 1
        assert captured['payload_copy_backs'] == 0

    def test_irecv_failure_does_not_publish_uninitialized_staging(self, monkeypatch):
        from deepspeed.comm.torch import TorchBackend
        backend = TorchBackend.__new__(TorchBackend)
        received = torch.full((16, ), 7.0, dtype=torch.float32, device='mps')
        captured = {}

        def fake_irecv(tensor, src=None, group=None, tag=0):
            captured['staged'] = tensor
            return FakeP2PWork(error=RuntimeError("receive failed"))

        monkeypatch.setattr(torch.distributed, 'irecv', fake_irecv)
        handle = backend.irecv(received, src=0)

        assert captured['staged'].device.type == 'cpu'
        with pytest.raises(RuntimeError, match="receive failed"):
            handle.wait()
        assert torch.equal(received, torch.full_like(received, 7.0))

    def test_irecv_without_work_preserves_native_return_and_destination(self, monkeypatch):
        from deepspeed.comm.torch import TorchBackend
        backend = TorchBackend.__new__(TorchBackend)
        received = torch.full((16, ), 7.0, dtype=torch.float32, device='mps')

        monkeypatch.setattr(torch.distributed, 'irecv', lambda *args, **kwargs: None)
        handle = backend.irecv(received, src=0)

        assert handle is None
        assert torch.equal(received, torch.full_like(received, 7.0))


class GlooRanksWithoutDevices:

    def _launch_procs(self, num_procs, init_method):
        # Two gloo ranks do not need two devices, but the base class gates process count on
        # device_count(), which reports sockets on CPU and one physical device on MPS. Bypass
        # the gate for both; MPS still needs spawned processes so each rank gets a Metal context.
        device = get_accelerator().device_name()
        if device not in ['cpu', 'mps']:
            return super()._launch_procs(num_procs, init_method)
        self.backend = 'gloo'
        if device == 'mps':
            self.non_daemonic_procs = True
            self.reuse_dist_env = False
            return self._launch_non_daemonic_procs(num_procs, init_method)
        torch.multiprocessing.set_start_method('forkserver', force=True)
        self._launch_daemonic_procs(num_procs, init_method)


class TestDistIsendIrecv(GlooRanksWithoutDevices, DistributedTest):
    world_size = 2

    def test(self):
        rank = dist.get_rank()
        device = get_accelerator().device_name()
        length = 4096
        if rank == 0:
            payload = torch.arange(length, dtype=torch.float32).to(device)
            handle = dist.isend(payload, dst=1)
        else:
            received = torch.zeros(length, dtype=torch.float32).to(device)
            handle = dist.irecv(received, src=0)
        # isend/irecv are asynchronous by contract: they must hand back a waitable handle,
        # and the received buffer is only valid after wait() completes.
        assert hasattr(handle, 'wait')
        handle.wait()
        if rank == 1:
            expected = torch.arange(length, dtype=torch.float32).to(device)
            assert torch.equal(received, expected)

    def test_non_member_irecv_preserves_native_return(self):
        rank = dist.get_rank()
        device = get_accelerator().device_name()
        subgroup = dist.new_group(ranks=[0])

        if rank == 1:
            received = torch.full((4096, ), 7.0, dtype=torch.float32, device=device)
            handle = dist.irecv(received, src=0, group=subgroup)

            assert handle is None
            assert torch.equal(received, torch.full_like(received, 7.0))
        dist.barrier()


class TestSingleRankCollectivesRunLocally(DistributedTest):
    world_size = 1

    def test(self):
        import deepspeed.comm.comm as comm_module

        def reaches_backend(*args, **kwargs):
            raise AssertionError("a collective on a one-rank group reached the backend")

        names = ["broadcast", "all_reduce", "barrier", "all_gather_into_tensor", "reduce_scatter_tensor"]
        saved = {name: getattr(comm_module.cdb, name) for name in names}
        for name in names:
            setattr(comm_module.cdb, name, reaches_backend)
        try:
            device = get_accelerator().device_name()
            expected = torch.arange(6, dtype=torch.float32, device=device)
            x = expected.clone()
            dist.broadcast(x, src=0)
            dist.all_reduce(x)
            dist.all_reduce(x, op=dist.ReduceOp.MAX)
            dist.all_reduce(x, op=torch.distributed.ReduceOp.AVG, async_op=True).wait()
            dist.barrier()
            assert torch.equal(x, expected)

            gathered = torch.zeros(1, 6, device=device)
            handle = dist.all_gather_into_tensor(gathered, x, async_op=True)
            handle.wait()
            assert handle.get_future().done()
            get_accelerator().synchronize()
            assert handle.is_completed()
            assert torch.equal(gathered.view(-1), expected)

            scattered = torch.zeros(6, device=device)
            assert dist.reduce_scatter_tensor(scattered, x) is None
            assert torch.equal(scattered, expected)
        finally:
            for name, fn in saved.items():
                setattr(comm_module.cdb, name, fn)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("num_elements", [128, 3])
class TestDistInferenceAllReduce(DistributedTest):
    device_count = get_accelerator().device_count()
    if device_count >= 4:
        world_size = [1, 2, 4]
    elif device_count >= 2:
        world_size = [1, 2]
    else:
        world_size = [1]

    def test(self, dtype, num_elements):
        x = torch.ones(1, num_elements).to(get_accelerator().device_name()) * (dist.get_rank() + 1)
        sum_of_ranks = (dist.get_world_size() * (dist.get_world_size() + 1)) // 2
        result = torch.ones(1, num_elements).to(get_accelerator().device_name()) * sum_of_ranks
        result = result.to(dtype)
        x = x.to(dtype)
        dist.inference_all_reduce(x)
        assert torch.all(x == result)


@pytest.mark.skipif(get_accelerator().device_name() != 'cpu'
                    or not deepspeed.ops.__compatible_ops__.get('deepspeed_shm_comm', False),
                    reason='requires the native CPU SHM extension')
@pytest.mark.parametrize("local_size", [2, 1], ids=["local-world", "non-local-world"])
class TestNativeCPUInferenceAllReduce(DistributedTest):
    world_size = 2
    backend = 'gloo'
    init_distributed = False
    non_daemonic_procs = True

    def _launch_procs(self, num_procs, init_method):
        # The CPU device count reports sockets, not the number of Gloo ranks.
        torch.multiprocessing.set_start_method('forkserver', force=True)
        self._launch_non_daemonic_procs(num_procs, init_method)

    def test(self, local_size):
        # Both ranks run on one host; LOCAL_SIZE=1 describes a non-local world to SHM.
        os.environ['LOCAL_SIZE'] = str(local_size)
        dist.init_distributed(dist_backend=self.backend, auto_mpi_discovery=False, timeout=timedelta(seconds=30))
        try:
            assert dist.get_world_size() == 2
            assert hasattr(torch.ops.deepspeed, 'inference_all_reduce_')
            tensor = torch.full((128, ), dist.get_rank() + 1, dtype=torch.float32)
            dist.inference_all_reduce(tensor)
            torch.testing.assert_close(tensor, torch.full_like(tensor, 3))
        finally:
            dist.destroy_process_group()


@pytest.mark.skipif(get_accelerator().device_name() != 'cpu', reason="covers the CPU shm all-reduce")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
class TestDistInferenceAllReduceNaN(DistributedTest):
    world_size = 2

    def _launch_procs(self, num_procs, init_method):
        # device_count() is the NUMA node count on CPU and would skip these ranks on a one-node host.
        with mock.patch.dict(os.environ, {'LOCAL_SIZE': str(num_procs)}):
            super()._launch_procs(num_procs, init_method)

    def test(self, dtype):
        backend = dist.comm.cdb
        required_level = 1 if dtype == torch.float32 else 2
        if (backend.shm_comm_op is None or backend.shm_vector_kernel_level < required_level
                or 'inference_all_reduce' in getattr(backend, 'available_coll', ())):
            pytest.skip("inference_all_reduce does not take the CPU shm path for this dtype here")
        shm_op = torch.ops.deepspeed.inference_all_reduce_
        sum_of_ranks = (dist.get_world_size() * (dist.get_world_size() + 1)) // 2
        # One NaN on rank 0 must come out as exactly one NaN: the vectorized reduce kernels
        # convert four to sixteen elements at a time, and the NaN check has to stay per element.
        for nan_index in [0, 1, 2, 3, 5, 15]:
            x = torch.ones(1, 16) * (dist.get_rank() + 1)
            if dist.get_rank() == 0:
                x[0, nan_index] = float('nan')
            x = x.to(dtype)
            with mock.patch.object(torch.ops.deepspeed, 'inference_all_reduce_', wraps=shm_op) as shm_spy:
                dist.inference_all_reduce(x)
            shm_spy.assert_called_once()
            nan_positions = torch.isnan(x[0]).nonzero().flatten().tolist()
            assert nan_positions == [nan_index], f"NaN at elements {nan_positions}, expected only [{nan_index}]"
            assert torch.all(x[0][~torch.isnan(x[0])] == sum_of_ranks)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("forced_level", [0, 1, 2])
@pytest.mark.parametrize("shm_initialized", [True, False], ids=["local-world", "non-local-world"])
class TestInferenceAllReduceDispatch:

    def test(self, dtype, forced_level, shm_initialized, tmp_path, monkeypatch):
        # A registered SHM op can decline initialization for a non-local world.
        # Even when it initializes, the host ISA must cover the dtype's kernel.
        required_level = 1 if dtype == torch.float32 else 2
        expected_route = 'shm' if shm_initialized and forced_level >= required_level else 'process-group'

        routes = []

        def stubbed_shm_reduce(tensor):
            routes.append('shm')
            return tensor

        def stubbed_pg_all_reduce(*args, **kwargs):
            routes.append('process-group')
            return kwargs.get('tensor')

        def stubbed_world_size(group=None):
            return 2

        if not torch.distributed.is_initialized():
            torch.distributed.init_process_group('gloo',
                                                 init_method=f'file://{tmp_path}/dispatch_store',
                                                 rank=0,
                                                 world_size=1)
        init_calls = []

        def stubbed_shm_init(size, rank):
            init_calls.append((size, rank))
            return shm_initialized

        shm_op = SimpleNamespace(initialize=stubbed_shm_init, vector_kernel_level=lambda: forced_level)
        torch_comm = importlib.import_module("deepspeed.comm.torch")
        monkeypatch.setattr(torch_comm, "_shm_world_group", None, raising=False)
        monkeypatch.setattr(torch_comm, "build_shm_op", lambda: shm_op)
        backend = TorchBackend('gloo', timedelta(seconds=300), None)
        # A second wrapper around the active world may reuse its native mapping.
        rewrapped = TorchBackend('gloo', timedelta(seconds=300), None) if expected_route == 'shm' else None

        monkeypatch.setattr(torch.distributed, 'get_world_size', stubbed_world_size)
        monkeypatch.setattr(torch.distributed, 'all_reduce', stubbed_pg_all_reduce)
        monkeypatch.setattr(torch.ops.deepspeed, 'inference_all_reduce_', stubbed_shm_reduce, raising=False)

        backend.inference_all_reduce(torch.ones(1, 4, dtype=dtype), torch.distributed.ReduceOp.SUM)

        assert routes == [expected_route]
        if rewrapped is not None:
            rewrapped.inference_all_reduce(torch.ones(1, 4, dtype=dtype), torch.distributed.ReduceOp.SUM)
            assert routes == ['shm', 'shm']
            # Replacing the group without changing its size must not reuse that mapping.
            replacement = object()
            original_world = torch.distributed.group.WORLD
            try:
                torch.distributed.group.WORLD = replacement
                backend.inference_all_reduce(torch.ones(1, 4, dtype=dtype), torch.distributed.ReduceOp.SUM)
            finally:
                torch.distributed.group.WORLD = original_world
            assert routes == ['shm', 'shm', 'process-group']
            assert len(init_calls) == 1


@pytest.mark.parametrize("dist_init_required", [True, False, None])
class TestDistInit(DistributedTest):
    init_distributed = False

    def test_already_init(self, dist_init_required):
        torch.distributed.init_process_group(get_accelerator().communication_backend_name())
        deepspeed.init_distributed(get_accelerator().communication_backend_name(),
                                   dist_init_required=dist_init_required)

    def test_no_init(self, dist_init_required):
        if dist_init_required or dist_init_required is None:
            deepspeed.init_distributed(get_accelerator().communication_backend_name(),
                                       dist_init_required=dist_init_required)
        else:
            # torch.dist is not done and for some reason the user says they don't want it done
            with pytest.raises(Exception):
                deepspeed.init_distributed(get_accelerator().communication_backend_name(),
                                           dist_init_required=dist_init_required)


class TestDistInitNoEnv(DistributedTest):
    world_size = 1
    init_distributed = False
    set_dist_env = False

    def test(self):
        torch.distributed.init_process_group(backend=get_accelerator().communication_backend_name(),
                                             init_method=f"tcp://127.0.0.1:{get_master_port()}",
                                             world_size=1,
                                             rank=0)
        assert torch.distributed.is_initialized()
        deepspeed.init_distributed(get_accelerator().communication_backend_name(), auto_mpi_discovery=True)


@pytest.mark.parametrize("dist_init_required", [True, False])
class TestDistInitWithModel(DistributedTest):
    init_distributed = False

    def test_already_init(self, dist_init_required):
        torch.distributed.init_process_group(get_accelerator().communication_backend_name())
        model = SimpleModel(4)
        config_dict = {"train_micro_batch_size_per_gpu": 1, "optimizer": {"type": "Adam", "params": {}}}
        engine, *_ = deepspeed.initialize(model=model,
                                          config=config_dict,
                                          model_parameters=model.parameters(),
                                          dist_init_required=dist_init_required)

    def test_no_init(self, dist_init_required):
        model = SimpleModel(4)
        config_dict = {"train_micro_batch_size_per_gpu": 1, "optimizer": {"type": "Adam", "params": {}}}
        if dist_init_required:
            engine, *_ = deepspeed.initialize(model=model,
                                              config=config_dict,
                                              model_parameters=model.parameters(),
                                              dist_init_required=dist_init_required)
        else:
            # torch.dist is not done and for some reason the user says they don't want it done
            with pytest.raises(Exception):
                engine, *_ = deepspeed.initialize(model=model,
                                                  config=config_dict,
                                                  model_parameters=model.parameters(),
                                                  dist_init_required=dist_init_required)


class TestNewGroupTimeout(GlooRanksWithoutDevices, DistributedTest):
    world_size = 2
    init_distributed = False

    def test(self):
        # Only DeepSpeed gets the short timeout; the default group keeps a long one for coordinating the ranks.
        # Gloo raises when a collective times out, where NCCL would abort the process.
        torch.distributed.init_process_group(backend='gloo', timeout=timedelta(minutes=5))
        timeout = timedelta(seconds=3)
        deepspeed.init_distributed(dist_backend='gloo', timeout=timeout)
        group = dist.new_group(ranks=[0, 1])
        error = ''
        pending = torch.zeros(1)
        if dist.get_rank() == 0:
            # Probe the Gloo group through torch: a CCL backend would run dist.all_reduce natively.
            work = torch.distributed.all_reduce(torch.ones(1), group=group, async_op=True)
            try:
                # Rank 1 has not joined, so only the group's own timeout can end this wait early.
                work.wait(2 * timeout)
            except RuntimeError as e:
                error = str(e)
            pending[0] = not work.is_completed()
        # Rank 1 joins only to finish an all-reduce the group failed to time out: sending into a receive that
        # already timed out aborts the process on Gloo's libuv transport (macOS).
        dist.broadcast(pending, src=0)
        if pending.item():
            if dist.get_rank() == 0:
                work.wait()
            else:
                torch.distributed.all_reduce(torch.ones(1), group=group)
        if dist.get_rank() == 0:
            # Gloo names the timeout it waited for, which tells the 3 s group timeout apart from other failures.
            assert f'Timed out waiting {int(timeout.total_seconds() * 1000)}ms' in error, error


# `deepspeed.comm.torch` is shadowed by the real torch module in the `deepspeed.comm` namespace.
ds_comm_torch = importlib.import_module("deepspeed.comm.torch")


@pytest.mark.parametrize("world_size,env,expected", [
    (2, None, 2),
    (1, None, 1),
    (-1, "4", 4),
    (-1, None, None),
    (-1, "", None),
])
def test_known_world_size(monkeypatch, world_size, env, expected):
    # -1 with nothing in the environment means the size is genuinely unknown: it may be carried
    # in the init_method URL. Returning None keeps the caller from skipping the device binding
    # on an assumed size.
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    if env is not None:
        monkeypatch.setenv("WORLD_SIZE", env)
    assert ds_comm_torch.known_world_size(world_size) == expected


def assert_device_binding(expect_bound):
    """A device is bound for multi-rank jobs, and not for a single-rank one (#8248)."""
    if get_accelerator().communication_backend_name() != 'nccl':
        pytest.skip("device_id is only bound for the nccl backend")

    deepspeed.init_distributed(dist_backend='nccl', auto_mpi_discovery=False)
    default_pg = torch.distributed.distributed_c10d._get_default_group()
    assert (default_pg.bound_device_id is not None) == expect_bound

    # The eager split new_group() makes when a device is bound is the call that fails in #8248.
    device = get_accelerator().device(int(os.environ["LOCAL_RANK"]))
    default_backend = default_pg._get_backend(device)
    if hasattr(default_backend, "comm_split_count"):
        splits_before = default_backend.comm_split_count()
        torch.distributed.new_group(ranks=list(range(dist.get_world_size())))
        assert (default_backend.comm_split_count() > splits_before) == expect_bound


class TestSingleRankDeviceId(DistributedTest):
    world_size = 1
    init_distributed = False

    def test(self):
        assert_device_binding(expect_bound=False)


class TestMultiRankDeviceId(DistributedTest):
    world_size = 2
    init_distributed = False

    def test(self):
        assert_device_binding(expect_bound=True)


class TestEngineParallelLayout(DistributedTest):
    world_size = 4

    def test_group_rank_order(self):
        import inspect
        from unit.v1.autotp.test_autotp_multiple_models import ExplicitLayoutMPU, build_engine

        # An external MPU can opt out of the default rank sorting in PyTorch.
        if "sort_ranks" not in inspect.signature(torch.distributed.new_group).parameters:
            pytest.skip("This PyTorch version cannot create unsorted groups")

        rank = dist.get_rank()
        tp = ((1, 0), (3, 2))
        dp = ((2, 0), (3, 1))
        groups = [torch.distributed.new_group(ranks=list(ranks), sort_ranks=False) for ranks in tp + dp]
        mpu = ExplicitLayoutMPU(groups[rank // 2], groups[2 + rank % 2])
        engine = build_engine(tp_size=2, mpu=mpu)
        layout = engine.get_parallel_layout()
        for dimension, members in ((layout.tp, tp[rank // 2]), (layout.dp, dp[rank % 2])):
            assert dimension.ranks == members
            assert dimension.rank == members.index(rank)
            assert dimension.world_size == len(members)
