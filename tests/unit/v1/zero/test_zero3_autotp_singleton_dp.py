# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""Tests for unsharding pre-partitioned ZeRO-3 params when DP world size is 1 (#9278)."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import deepspeed
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.ops.op_builder import QuantizerBuilder
from deepspeed.runtime.engine import DeepSpeedEngine
from deepspeed.runtime.swap_tensor.partitioned_param_swapper import (
    AsyncPartitionedParameterSwapper,
    PartitionedParamStatus,
)
from deepspeed.runtime.zero.offload_config import OffloadDeviceEnum
from deepspeed.runtime.zero.partition_parameters import Init, ZeroParamStatus
from deepspeed.runtime.zero.utils import is_quantized_partition
from unit.common import DistributedTest


class _FakeProcessGroup:

    def __init__(self, ranks, rank=0):
        self.ranks = list(ranks)
        self.rank = rank


class _InMemoryParamSwapper:
    """Protocol double for AsyncPartitionedParameterSwapper without requiring libaio."""

    def __init__(self, dtype=torch.float32, buffer_count=2, buffer_size=64, min_aio_bytes=1):
        self.dtype = dtype
        self.swap_element_size = torch.tensor([], dtype=dtype).element_size()
        self.min_aio_bytes = min_aio_bytes
        self.elements_per_buffer = buffer_size
        self.available_buffer_ids = list(range(buffer_count))
        self.param_id_to_buffer_id = {}
        self.param_id_to_numel = {}
        self.disk_storage = {}
        self.invalid_buffer = torch.tensor(1, dtype=dtype)
        self.release_calls = []
        self.swap_out_calls = []
        self.ensure_buffer_size_calls = []

    def available_swap_in_buffers(self):
        return len(self.available_buffer_ids)

    def ensure_buffer_size(self, numel):
        self.ensure_buffer_size_calls.append(numel)
        if numel <= self.elements_per_buffer:
            return
        assert not self.param_id_to_buffer_id, "Cannot resize swap buffers while in use"
        self.elements_per_buffer = numel

    swappable_tensor = AsyncPartitionedParameterSwapper.swappable_tensor

    def get_buffer(self, param, numel):
        assert self.available_swap_in_buffers() > 0, "Swap buffer pool exhausted"
        assert param.ds_id not in self.param_id_to_buffer_id, "Swap buffer leaked before re-allocation"
        assert numel <= self.elements_per_buffer
        buffer_id = self.available_buffer_ids.pop()
        self.param_id_to_buffer_id[param.ds_id] = buffer_id
        self.param_id_to_numel[param.ds_id] = numel
        return torch.empty(numel, dtype=self.dtype)

    def swap_in(self, params, async_op=False):
        for param in params:
            buf = self.get_buffer(param, self.param_id_to_numel[param.ds_id])
            buf.copy_(self.disk_storage[param.ds_id])
            param.ds_tensor.data = buf.data
            param.ds_tensor.status = PartitionedParamStatus.AVAILABLE

    def swap_out_and_release(self, params, async_op=False):
        for param in params:
            self.swap_out_calls.append((param.ds_id, param.ds_tensor.ds_numel))
            self.disk_storage[param.ds_id] = param.ds_tensor.detach().clone()
        self.remove_partition_and_release_buffers(params)

    def remove_partition_and_release_buffers(self, params):
        for param in params:
            self.release_calls.append(param.ds_id)
            if param.ds_id in self.param_id_to_buffer_id:
                self.available_buffer_ids.append(self.param_id_to_buffer_id.pop(param.ds_id))
            param.ds_tensor.data = self.invalid_buffer.data
            param.ds_tensor.status = PartitionedParamStatus.NOT_AVAILABLE


def _patch_dist(monkeypatch):
    import deepspeed.runtime.engine as engine_mod
    import deepspeed.runtime.zero.partition_parameters as pp_mod

    for mod in (engine_mod, pp_mod):
        monkeypatch.setattr(mod.dist, "get_world_size", lambda group=None: len(group.ranks))
        monkeypatch.setattr(mod.dist, "get_rank", lambda group=None: 0 if group is None else group.rank)
        monkeypatch.setattr(mod.dist, "get_all_ranks_from_group", lambda group: group.ranks)


@pytest.mark.parametrize(
    "param_numel,buffer_size,min_aio_bytes,initially_nvme,target_nvme",
    [
        (16, 64, 1, True, True),
        (16, 8, 1, True, True),
        (393216, 300000, 1 << 20, False, True),
        (16, 8, 1 << 20, False, False),
    ],
    ids=["fits-initial", "grows-for-singleton", "cpu-to-nvme-grows", "stays-below-threshold"],
)
def test_unshard_param_for_singleton_dp_preserves_nvme_backing(monkeypatch, param_numel, buffer_size, min_aio_bytes,
                                                               initially_nvme, target_nvme):
    """Unsharding a param for singleton DP must release any pre-unshard NVMe swap-in buffer,
    grow the pool whenever the full singleton shard becomes swappable (including CPU-to-NVMe
    transitions), and swap the full singleton shard out to NVMe without leaking buffers."""
    _patch_dist(monkeypatch)

    world_group = _FakeProcessGroup(ranks=[0, 1], rank=0)
    singleton_dp_group = _FakeProcessGroup(ranks=[0], rank=0)
    swapper = _InMemoryParamSwapper(dtype=torch.float32,
                                    buffer_count=2,
                                    buffer_size=buffer_size,
                                    min_aio_bytes=min_aio_bytes)

    # Bind real Init._partition/_partition_param to a lightweight Init instance using the NVMe swapper.
    init_stub = object.__new__(Init)
    init_stub.zero_param_process_group = None
    init_stub.remote_device = OffloadDeviceEnum.nvme
    init_stub.local_device = torch.device("cpu")
    init_stub.pin_memory = False
    init_stub.quantized_nontrainable_weights = False
    init_stub.param_swapper = swapper

    full = torch.arange(param_numel, dtype=torch.float32)
    param = nn.Parameter(full.clone())
    param.ds_id = 7
    param.ds_numel = full.numel()
    param.ds_shape = full.shape
    param.ds_persist = False
    param.ds_active_sub_modules = set()
    param.ds_status = ZeroParamStatus.AVAILABLE
    param.ds_process_group = world_group
    param.ds_zero_placement_family = "replicated"
    param.ds_tensor = None
    param.nvme_swapper = swapper
    param.partition = lambda param_list=None, hierarchy=0, has_been_updated=False, free_data=True: init_stub._partition(
        [param] if param_list is None else param_list, has_been_updated=has_been_updated, free_data=free_data)

    # Initial partition over the 2-rank world group.
    param.partition()
    if initially_nvme:
        assert param.ds_tensor.final_location == OffloadDeviceEnum.nvme
        assert param.ds_tensor.status == PartitionedParamStatus.NOT_AVAILABLE
        assert swapper.swap_out_calls == [(7, param_numel // 2)]
    else:
        assert param.ds_tensor.final_location is None
        assert param.ds_tensor.device.type == "cpu"
        assert param.ds_tensor.status == PartitionedParamStatus.AVAILABLE
        assert swapper.swap_out_calls == []
    assert param.ds_tensor.ds_numel == param_numel // 2
    assert swapper.available_swap_in_buffers() == 2

    def _all_gather():
        if param.ds_tensor.status == PartitionedParamStatus.NOT_AVAILABLE:
            param.nvme_swapper.swap_in([param], async_op=False)
        param.data = full.clone()
        param.ds_status = ZeroParamStatus.AVAILABLE

    param.all_gather = _all_gather

    module = nn.Module()
    module.register_parameter("w", param)
    engine = SimpleNamespace(
        module=module,
        seq_data_parallel_group=singleton_dp_group,
        _is_same_process_group=DeepSpeedEngine._is_same_process_group,
        _unshard_param_for_singleton_dp=DeepSpeedEngine._unshard_param_for_singleton_dp,
    )

    DeepSpeedEngine._resolve_zero3_param_placement(engine)

    assert param.ds_process_group is singleton_dp_group
    assert param.ds_zero_partition_world_size == 1
    assert param.ds_status == ZeroParamStatus.NOT_AVAILABLE
    assert param.ds_tensor.ds_numel == param_numel
    assert param.ds_numel_aligned == param_numel
    assert swapper.available_swap_in_buffers() == 2
    if target_nvme:
        assert param.ds_tensor.final_location == OffloadDeviceEnum.nvme
        assert param.ds_tensor.status == PartitionedParamStatus.NOT_AVAILABLE
        assert swapper.elements_per_buffer >= param_numel
        assert swapper.ensure_buffer_size_calls == [param_numel]
        assert swapper.release_calls == ([7, 7, 7] if initially_nvme else [7])
        assert swapper.swap_out_calls == ([(7, param_numel // 2),
                                           (7, param_numel)] if initially_nvme else [(7, param_numel)])
        assert torch.equal(swapper.disk_storage[7], full)
    else:
        assert param.ds_tensor.final_location is None
        assert param.ds_tensor.device.type == "cpu"
        assert param.ds_tensor.status == PartitionedParamStatus.AVAILABLE
        assert swapper.elements_per_buffer == buffer_size
        assert swapper.ensure_buffer_size_calls == []
        assert swapper.release_calls == []
        assert swapper.swap_out_calls == []
        assert torch.equal(param.ds_tensor, full)


@pytest.mark.parametrize("use_gds", [False, True], ids=["cpu-aio", "gds"])
def test_async_param_swapper_ensure_buffer_size(monkeypatch, use_gds):
    """AsyncPartitionedParameterSwapper.ensure_buffer_size grows the pool cleanly and rejects in-use resizes."""
    events = []

    class _FakeAioHandle:

        def free_cpu_locked_tensor(self, tensor):
            events.append(("free_cpu", tensor.numel()))

        def new_cpu_locked_tensor(self, numel, template):
            events.append(("alloc_cpu", numel))
            return torch.empty(numel, dtype=template.dtype)

        def unpin_device_tensor(self, tensor):
            events.append(("unpin_gds", tensor.numel()))

        def pin_device_tensor(self, tensor):
            events.append(("pin_gds", tensor.numel()))

    swapper = object.__new__(AsyncPartitionedParameterSwapper)
    swapper.dtype = torch.float32
    swapper.use_gds = use_gds
    swapper.numel_alignment = 8
    swapper.elements_per_buffer = 8
    swapper.aligned_elements_per_buffer = 8
    swapper.param_buffer_count = 2
    swapper.param_id_to_buffer_id = {}
    swapper.reserved_buffer_ids = []
    swapper.aio_read_handle = _FakeAioHandle()
    swapper.buffers = torch.empty(16, dtype=torch.float32)
    swapper.synchronize_writes = lambda: events.append(("sync_w", 0))
    swapper.synchronize_reads = lambda: events.append(("sync_r", 0))
    if use_gds:
        monkeypatch.setattr(get_accelerator(), "device_name", lambda: "cpu")

    # No-op when the requested numel already fits.
    swapper.ensure_buffer_size(8)
    assert events == []

    # Growing releases the previous buffer and allocates an aligned larger pool.
    swapper.ensure_buffer_size(12)
    assert swapper.elements_per_buffer == 12
    assert swapper.aligned_elements_per_buffer == 16
    assert swapper.buffers.numel() == 32
    if use_gds:
        assert events == [("sync_w", 0), ("sync_r", 0), ("unpin_gds", 16), ("pin_gds", 32)]
    else:
        assert events == [("sync_w", 0), ("sync_r", 0), ("free_cpu", 16), ("alloc_cpu", 32)]

    # Rejects resizing while a buffer is checked out.
    swapper.param_id_to_buffer_id[1] = 0
    with pytest.raises(AssertionError, match="while swap buffers are in use"):
        swapper.ensure_buffer_size(24)


def test_resolve_zero3_param_placement_keeps_actual_group_when_dp_not_singleton(monkeypatch):
    """When DP world size > 1, pre-partitioned parameters keep their original actual_group."""
    _patch_dist(monkeypatch)

    world_group = _FakeProcessGroup(ranks=[0, 1, 2, 3], rank=1)
    dp_group = _FakeProcessGroup(ranks=[0, 2], rank=0)

    param = nn.Parameter(torch.empty(0, dtype=torch.float32))
    param.ds_id = 1
    param.ds_process_group = world_group
    param.ds_zero_placement_family = "replicated"
    called = []
    param.all_gather = lambda: called.append(True)
    module = nn.Module()
    module.register_parameter("w", param)

    engine = SimpleNamespace(
        module=module,
        seq_data_parallel_group=dp_group,
        _is_same_process_group=DeepSpeedEngine._is_same_process_group,
        _unshard_param_for_singleton_dp=DeepSpeedEngine._unshard_param_for_singleton_dp,
    )

    DeepSpeedEngine._resolve_zero3_param_placement(engine)

    assert called == []
    assert param.ds_process_group is world_group
    assert param.ds_zero_partition_process_group is world_group
    assert param.ds_zero_partition_world_size == 4


class _TinyAutoTpModel(nn.Module):
    """Minimal model mixing AutoTP-sharded linears with unmatched parameters."""

    def __init__(self, hidden_dim=32, include_frozen=False):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        if include_frozen:
            self.frozen_proj = nn.Parameter(torch.randn(hidden_dim, hidden_dim) * 0.1, requires_grad=False)
        else:
            self.frozen_proj = None

    def forward(self, x):
        h = self.norm(x)
        if self.frozen_proj is not None:
            h = h @ self.frozen_proj
        return self.fc2(self.fc1(h))


def _build_singleton_dp_config(mode):
    zero_config = {
        "stage": 3,
        "stage3_param_persistence_threshold": 0,
    }
    config = {
        "train_micro_batch_size_per_gpu": 2,
        "optimizer": {
            "type": "SGD",
            "params": {
                "lr": 0.1
            },
        },
        "zero_allow_untested_optimizer": True,
        "gradient_clipping": 0.0,
        "zero_optimization": zero_config,
        "tensor_parallel": {
            "autotp_size": 2,
            "partition_config": {
                "use_default_specs":
                False,
                "layer_specs": [
                    {
                        "patterns": [r".*fc1\.weight$"],
                        "partition_type": "column",
                    },
                    {
                        "patterns": [r".*fc2\.weight$"],
                        "partition_type": "row",
                    },
                ],
            },
        },
    }
    if mode == "cpu_offload":
        zero_config["offload_param"] = {"device": "cpu", "pin_memory": True}
    elif mode == "quantized_frozen":
        zero_config["zero_quantized_nontrainable_weights"] = True
        config["fp16"] = {"enabled": True, "initial_scale_power": 8}
    return config


class TestZeroInitAutoTpSingletonDp(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize("mode", ["default", "cpu_offload", "quantized_frozen"])
    def test_zero_init_autotp_singleton_dp_training_loop(self, mode):
        """End-to-end zero.Init + AutoTP (tp_size == world_size) + ZeRO-3 training loop."""
        if mode == "quantized_frozen":
            if not deepspeed.ops.__compatible_ops__[QuantizerBuilder.NAME]:
                pytest.skip("QuantizerBuilder is not compatible on this host")
            if not get_accelerator().is_fp16_supported():
                pytest.skip("requires fp16 support")

        rank = dist.get_rank()
        device = get_accelerator().current_device_name()
        config = _build_singleton_dp_config(mode)
        include_frozen = mode == "quantized_frozen"
        dtype = torch.float16 if include_frozen else torch.float32

        torch.manual_seed(0)
        reference = _TinyAutoTpModel(hidden_dim=32, include_frozen=include_frozen).to(device=device, dtype=dtype)
        ref_state = deepcopy(reference.state_dict())

        with deepspeed.zero.Init(config_dict_or_path=config):
            model = _TinyAutoTpModel(hidden_dim=32, include_frozen=include_frozen)
        with deepspeed.zero.GatheredParameters(list(model.parameters()), modifier_rank=0):
            if rank == 0:
                model.load_state_dict(ref_state)

        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        try:
            assert engine.dp_world_size == 1
            assert engine.mp_world_size == 2
            for name, param in engine.module.named_parameters():
                assert dist.get_world_size(param.ds_process_group) == 1, (
                    f"{name} remained partitioned over world_size={dist.get_world_size(param.ds_process_group)}")
                assert param.ds_tensor.ds_numel == param.ds_numel

            if mode == "cpu_offload":
                norm_w = engine.module.norm.weight
                assert norm_w.ds_tensor.device.type == "cpu"
                if get_accelerator().device_name() != "cpu":
                    assert get_accelerator().is_pinned(norm_w.ds_tensor)
            elif mode == "quantized_frozen":
                frozen = engine.module.frozen_proj
                assert is_quantized_partition(frozen.ds_tensor)
                assert frozen.ds_tensor.dtype == torch.int8

            ref_opt = torch.optim.SGD([p for p in reference.parameters() if p.requires_grad], lr=0.1)
            gen = torch.Generator().manual_seed(42)
            for _ in range(2):
                x = torch.randn(2, 4, 32, generator=gen).to(device=device, dtype=dtype)
                loss = engine(x).float().pow(2).mean()
                assert torch.isfinite(loss)
                engine.backward(loss)
                engine.step()

                ref_loss = reference(x).float().pow(2).mean()
                ref_loss.backward()
                ref_opt.step()
                ref_opt.zero_grad()
                if include_frozen:
                    torch.testing.assert_close(loss, ref_loss, rtol=5e-2, atol=5e-2)
                else:
                    torch.testing.assert_close(loss, ref_loss, rtol=1e-4, atol=1e-5)

            with deepspeed.zero.GatheredParameters([engine.module.norm.weight, engine.module.norm.bias]):
                if include_frozen:
                    torch.testing.assert_close(engine.module.norm.weight, reference.norm.weight, rtol=5e-2, atol=5e-2)
                    torch.testing.assert_close(engine.module.norm.bias, reference.norm.bias, rtol=5e-2, atol=5e-2)
                else:
                    torch.testing.assert_close(engine.module.norm.weight, reference.norm.weight, rtol=1e-4, atol=1e-5)
                    torch.testing.assert_close(engine.module.norm.bias, reference.norm.bias, rtol=1e-4, atol=1e-5)

            if include_frozen:
                frozen = engine.module.frozen_proj
                assert is_quantized_partition(frozen.ds_tensor)
                assert frozen.ds_tensor.dtype == torch.int8
                with deepspeed.zero.GatheredParameters([frozen]):
                    torch.testing.assert_close(frozen.data, reference.frozen_proj.data, rtol=5e-2, atol=5e-2)
        finally:
            engine.destroy()
