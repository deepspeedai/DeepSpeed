# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Live optimizer-state storage of engines with CPU-offloaded Adam states.

The offloaded shards are host tensors next to a transport on the device, and the ZeRO-3 partial
offload keeps some sub-groups' states on a device Adam, so these tests live under
``tests/unit/v1``: on a CPU-only runner there is no second device for the states to sit on.
"""

import pytest
import torch

import deepspeed
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.checkpoint.zero_affine import (zero_optimizer_storage_affine_maps, zero_optimizer_storage_shard,
                                              zero_param_storage_affine_map, zero_param_storage_shard)
from deepspeed.ops.op_builder import CPUAdamBuilder
from deepspeed.runtime.zero.offload_config import OffloadDeviceEnum
from deepspeed.utils import safe_get_full_fp32_param, safe_get_full_optimizer_state
from unit.common import DistributedTest
from unit.simple_model import random_dataloader


class StraddlingModel(torch.nn.Module):
    # 351 trainable elements split over two ranks put the boundary inside ``first.bias``, so one
    # parameter is held in part by each rank. ``frozen`` has no optimizer state.
    def __init__(self, hidden_dim):
        super().__init__()
        self.frozen = torch.nn.Linear(hidden_dim, hidden_dim)
        self.frozen.requires_grad_(False)
        self.first = torch.nn.Linear(hidden_dim, hidden_dim)
        self.second = torch.nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, x, y):
        return torch.nn.functional.cross_entropy(self.second(self.first(self.frozen(x))), y)


def _full_param(param):
    if hasattr(param, 'ds_id'):
        with deepspeed.zero.GatheredParameters([param]):
            return param.data.detach().clone().view(-1)
    return param.data.detach().clone().view(-1)


def _full_optimizer_value(param, key):
    if key is None:
        return safe_get_full_fp32_param(param).view(-1)
    return safe_get_full_optimizer_state(param, key).view(-1)


class TestZeroOptimizerStorageMaps(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize('zero_stage, bf16_optimizer, cpu_offload_optimizer',
                             [(1, False, False), (2, False, False), (3, False, False), (1, True, False),
                              (1, False, True), (2, False, True), (3, False, True)])
    def test_maps_describe_live_storage(self, zero_stage, bf16_optimizer, cpu_offload_optimizer):
        if not get_accelerator().is_bf16_supported():
            pytest.skip('requires bf16')
        hidden_dim = 13
        config = {
            'train_micro_batch_size_per_gpu': 1,
            'optimizer': {
                'type': 'Adam',
                'params': {
                    'lr': 1e-2,
                    'torch_adam': True
                }
            },
            'bf16': {
                'enabled': True
            },
            'zero_optimization': {
                'stage': zero_stage
            },
        }
        if cpu_offload_optimizer:
            # The offloaded optimizer state lives on the host, so the maps and shards must describe
            # CPU storage; zero_force_ds_cpu_optimizer keeps the plain Adam over it.
            config['zero_optimization']['offload_optimizer'] = {'device': OffloadDeviceEnum.cpu}
            config['zero_force_ds_cpu_optimizer'] = False
        if bf16_optimizer:
            # fp32 gradient accumulation under ZeRO-1 selects the bf16 optimizer.
            config['data_types'] = {'grad_accum_dtype': 'fp32'}
        if zero_stage == 3:
            with deepspeed.zero.Init(config_dict_or_path=config):
                model = StraddlingModel(hidden_dim)
        else:
            model = StraddlingModel(hidden_dim)
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        params = list(engine.module.parameters())
        rank = dist.get_rank()

        for x, y in random_dataloader(engine, 3, hidden_dim, engine.device, torch.bfloat16):
            engine.backward(engine(x, y))
            engine.step()

        if zero_stage == 3:
            # ZeRO-3 keeps small parameters gathered between steps; a write to the shard alone would be lost.
            with pytest.raises(RuntimeError, match='empty_partition_cache'):
                zero_param_storage_shard(engine.module.second.weight)
            engine.empty_partition_cache()

        maps = zero_optimizer_storage_affine_maps(params)
        assert maps[0] is None and maps[1] is None
        assert zero_optimizer_storage_shard(engine.module.frozen.weight) is None
        for param, affine_map in zip(params[2:], maps[2:]):
            affine_map.validate_coverage()

            # The low-precision parameter is the fp32 master copy rounded, which checks the master
            # copy's map against storage that does not come from the optimizer.
            full_param = _full_param(param)
            assert torch.equal(_full_optimizer_value(param, None).to(full_param.dtype), full_param)
            param_map = zero_param_storage_affine_map(param)
            assert torch.equal(zero_param_storage_shard(param), param_map.extract(full_param, rank))

            # A non-empty shard lives where its owner keeps the state: host CPU under offload, on
            # the accelerator otherwise. A rank without a local fragment gets an empty shard,
            # whose device says nothing about residency.
            expected_device = torch.device('cpu') if cpu_offload_optimizer else full_param.device
            for key in (None, 'exp_avg', 'exp_avg_sq'):
                full = _full_optimizer_value(param, key)
                shard = zero_optimizer_storage_shard(param, key)
                if shard.numel():
                    assert shard.device == expected_device
                assert torch.equal(shard, affine_map.extract(full, rank).to(shard.device))

            # The shard is ZeRO's storage: writing each rank's id into it must show up in the gathered
            # state exactly where the map places that rank's range.
            zero_optimizer_storage_shard(param, 'exp_avg').fill_(rank + 1)
            written = _full_optimizer_value(param, 'exp_avg')
            expected = torch.zeros_like(written)
            for holder, pieces in affine_map.pieces_by_rank.items():
                for piece in pieces:
                    expected[piece.source_offset:piece.source_offset + piece.shape[0]] = holder + 1
            assert torch.equal(written, expected)

        # A write to the parameter's shard must reach the next forward.
        zero_param_storage_shard(engine.module.second.weight).zero_()
        outputs = []
        hook = engine.module.second.register_forward_hook(lambda module, args, output: outputs.append(output))
        for x, y in random_dataloader(engine, 1, hidden_dim, engine.device, torch.bfloat16):
            engine(x, y)
        hook.remove()
        assert torch.all(outputs[0] == 0)

        engine.destroy()


def test_cpu_offloaded_shard_readiness_and_in_place_write():
    """An offloaded ZeRO-1/2 shard is a host view of the optimizer's own CPU storage.

    Master weights are readable before the first optimizer step; the Adam moments are linked at it,
    so reading one before is refused. Every shard write lands in the fragment it views."""
    from deepspeed.utils.tensor_fragment import fragment_address, tensor_fragment

    param = torch.nn.Parameter(torch.randn(12))
    param._dp_group = object()
    param._hp_mapping = tensor_fragment(lp_fragment=torch.randn(6),
                                        lp_fragment_address=fragment_address(numel=6, start=0),
                                        hp_fragment=torch.randn(6, device='cpu'),
                                        hp_fragment_address=fragment_address(numel=6, start=0),
                                        gradient_dict={},
                                        offload_gradient_dict={},
                                        use_offload=True,
                                        param_group_index=0,
                                        optim_fragment=None)

    master_shard = zero_optimizer_storage_shard(param)
    assert master_shard.device.type == 'cpu'
    assert torch.equal(master_shard, param._hp_mapping.hp_fragment)
    with pytest.raises(RuntimeError, match='first optimizer step'):
        zero_optimizer_storage_shard(param, 'exp_avg')
    with pytest.raises(RuntimeError, match='first optimizer step'):
        zero_optimizer_storage_shard(param, 'exp_avg_sq')

    exp_avg = torch.randn(6, device='cpu')
    exp_avg_sq = torch.randn(6, device='cpu')
    param._hp_mapping.optim_fragment = {'exp_avg': exp_avg, 'exp_avg_sq': exp_avg_sq}
    assert torch.equal(zero_optimizer_storage_shard(param, 'exp_avg'), exp_avg)
    assert torch.equal(zero_optimizer_storage_shard(param, 'exp_avg_sq'), exp_avg_sq)
    zero_optimizer_storage_shard(param, 'exp_avg').fill_(42.0)
    assert torch.all(exp_avg == 42.0)


class TestPartialOffloadShardReadiness(DistributedTest):
    """ZeRO-3 with ``offload_optimizer.ratio`` < 1: some sub-groups are stepped by a device Adam.

    A sub-group's Adam state lives on the optimizer that steps it, so the readiness check and the
    shard read must both go through ``_sub_group_optimizer``: on a sub-group kept on the device that
    is the backup optimizer, whose state the CPU Adam's own does not hold. With the CPU accelerator
    no sub-group is kept on another device, so this runs where one exists.
    """

    world_size = 1

    def test_moments_are_read_and_written_through_both_owners(self):
        if not get_accelerator().is_bf16_supported():
            pytest.skip('the engine trains in bf16')
        if not deepspeed.ops.__compatible_ops__[CPUAdamBuilder.NAME]:
            pytest.skip('cpu-adam is not compatible')
        if get_accelerator().device_name() == 'cpu':
            pytest.skip('with the CPU accelerator no sub-group is kept on another device')
        hidden_dim = 64
        # Two param groups at this size make two sub-groups; ratio 0.5 steps the first on the
        # device and the second on the host.
        config = {
            'train_micro_batch_size_per_gpu': 4,
            'optimizer': {
                'type': 'AdamW',
                'params': {
                    'lr': 3e-3,
                    'weight_decay': 0.01
                }
            },
            'zero_optimization': {
                'stage': 3,
                'sub_group_size': 4500,
                'offload_optimizer': {
                    'device': OffloadDeviceEnum.cpu,
                    'ratio': 0.5
                },
            },
            'bf16': {
                'enabled': True
            },
        }
        torch.manual_seed(0)
        model = StraddlingModel(hidden_dim)
        # Each param group stays one sub-group, and only trainable parameters form sub-groups: two
        # groups at this size give ratio 0.5 one sub-group stepped on the device by the backup
        # optimizer and one stepped on the host by the CPU Adam.
        named = dict(model.named_parameters())
        groups_for_init = [
            dict(params=[named['first.weight'], named['first.bias']]),
            dict(params=[named['second.weight']]),
        ]
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=groups_for_init, config=config)
        params = [param for param in engine.module.parameters() if param.requires_grad]
        rank = dist.get_rank()

        # The moments are linked at the first optimizer step, whichever optimizer holds them.
        with pytest.raises(RuntimeError, match='first optimizer step'):
            zero_optimizer_storage_shard(params[0], 'exp_avg')

        for x, y in random_dataloader(engine, 1, hidden_dim, engine.device, torch.bfloat16):
            engine.backward(engine(x, y))
            engine.step()

        # Every trainable parameter's state is readable through the optimizer that owns its
        # sub-group, and the shard write lands where the map places this rank's range.
        devices = set()
        for param in params:
            affine_map = zero_optimizer_storage_affine_maps([param])[0]
            for key in ('exp_avg', 'exp_avg_sq'):
                full = safe_get_full_optimizer_state(param, key).cpu().view(-1)
                shard = zero_optimizer_storage_shard(param, key)
                # A non-empty moment shard lives on the master partition of the sub-group that
                # steps it: the device Adam's on the accelerator, the CPU Adam's on the host.
                if shard.numel():
                    devices.add(shard.device.type)
                assert torch.equal(shard, affine_map.extract(full, rank).to(shard.device))
            zero_optimizer_storage_shard(param, 'exp_avg').fill_(rank + 1)
            written = safe_get_full_optimizer_state(param, 'exp_avg').view(-1)
            expected = torch.zeros_like(written)
            for holder, pieces in affine_map.pieces_by_rank.items():
                for piece in pieces:
                    expected[piece.source_offset:piece.source_offset + piece.shape[0]] = holder + 1
            assert torch.equal(written, expected)
        # The observed shard devices cover both storages; otherwise one owner's path went untested.
        assert devices == {'cpu', get_accelerator().device_name()}

        engine.destroy()


class TestSuperOffloadRefused(DistributedTest):
    """``super_offload`` keeps the Adam state with its worker-process optimizer.

    The moments of a SuperOffload sub-group live in ``superoffload_cpu_optimizer``, not in the
    state dict the live-state shard path reads through, so that path must refuse them instead of
    claiming, before or after the first optimizer step alike, that ZeRO has not linked them yet.
    """

    world_size = 1
    # SuperOffload starts its CPU worker process, which a daemonic test process cannot do.
    non_daemonic_procs = True

    def test_moments_are_refused_with_a_clear_error(self):
        if not get_accelerator().is_bf16_supported():
            pytest.skip('the engine trains in bf16')
        if not deepspeed.ops.__compatible_ops__[CPUAdamBuilder.NAME]:
            pytest.skip('cpu-adam is not compatible')
        if get_accelerator().device_name() != 'cuda':
            pytest.skip('SuperOffload supports only CUDA')
        hidden_dim = 64
        config = {
            'train_micro_batch_size_per_gpu': 4,
            'optimizer': {
                'type': 'AdamW',
                'params': {
                    'lr': 3e-3,
                    'weight_decay': 0.01
                }
            },
            'zero_optimization': {
                'stage': 3,
                'sub_group_size': 4500,
                'offload_optimizer': {
                    'device': OffloadDeviceEnum.cpu,
                    'super_offload': True
                },
            },
            'bf16': {
                'enabled': True
            },
        }
        torch.manual_seed(0)
        model = StraddlingModel(hidden_dim)
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        try:
            params = [param for param in engine.module.parameters() if param.requires_grad]

            # Before the first optimizer step, where the old path claimed the states were not
            # linked yet even though SuperOffload never links them into the state dict at all.
            with pytest.raises(NotImplementedError, match='SuperOffload ZeRO-3'):
                zero_optimizer_storage_shard(params[0], 'exp_avg')

            for x, y in random_dataloader(engine, 1, hidden_dim, engine.device, torch.bfloat16):
                engine.backward(engine(x, y))
                engine.step()

            # After the step the moments live with the worker-process optimizer, so the refusal
            # stands for every moment of every trainable parameter.
            for param in params:
                with pytest.raises(RuntimeError, match='SuperOffload ZeRO-3'):
                    zero_optimizer_storage_shard(param, 'exp_avg')
                with pytest.raises(RuntimeError, match='SuperOffload ZeRO-3'):
                    zero_optimizer_storage_shard(param, 'exp_avg_sq')
        finally:
            # The worker process must be shut down before the test process exits.
            if hasattr(engine.optimizer, 'superoffload_cpu_optimizer'):
                engine.optimizer.superoffload_cpu_optimizer.close()
            engine.destroy()
