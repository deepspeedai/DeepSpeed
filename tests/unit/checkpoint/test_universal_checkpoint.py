# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import os
import glob
import math
from contextlib import nullcontext

import deepspeed
from types import SimpleNamespace
from torch.utils._pytree import tree_map

from deepspeed.utils import fragment_address, safe_get_full_fp32_param, safe_get_full_optimizer_state
from deepspeed.utils.torch import required_torch_version
from deepspeed.checkpoint import UNIVERSAL_CHECKPOINT_INFO
from deepspeed.checkpoint.constants import (CHECKPOINT_PARALLEL_DIMS, DS_VERSION, FP32_FLAT_GROUPS,
                                            MIN_UNIVERSAL_CHECKPOINT_VERSION, OPTIMIZER_STATE_DICT, PARAM_GROUPS,
                                            PARAM_SHAPES, PARAM_SLICE_MAPPINGS, UNIVERSAL_CHECKPOINT_VERSION_KEY,
                                            UNIVERSAL_CHECKPOINT_VERSION_VALUE, ZERO_STAGE)
from deepspeed.checkpoint.ds_to_universal import _validate_zero12_shard_for_universal
from deepspeed.checkpoint.ds_to_universal import main as convert_to_universal
from deepspeed.checkpoint.universal_checkpoint import check_universal_checkpoint_version

from unit.common import DistributedTest, DistributedFixture
from unit.simple_model import *
from unit.util import bf16_required_version_check

from unit.checkpoint.common import compare_opt_state_dicts, compare_state_dicts

import pytest
import deepspeed.comm as dist


def get_expected_mismatch_keys():
    # torch 1.2.* stores raw tensor id numbers in checkpoint state which leads to
    # false positive mismatches in checkpoint state comparisons.
    # Newer torch versions store tensor ids as 0, 1, 2, ...
    return [] if required_torch_version(min_version=1.4) else ['params']


def maybe_step(t):
    return not torch.is_tensor(t) or (t.device.type == 'cpu' and t.numel() == 1)


def gather_opt_state(optimizer_state):

    def gather_tensor(t):

        if maybe_step(t):
            return t
        else:
            buffer = [torch.zeros_like(t.flatten()) for _ in range(dist.get_world_size())]
            dist.all_gather(buffer, t.flatten())
            return torch.cat(buffer)

    return tree_map(gather_tensor, optimizer_state)


def remove_pad_in_opt_state(optimizer_state, num_params):

    def remove_pad(t):
        if maybe_step(t):
            return t
        else:
            return t[:num_params]

    return tree_map(remove_pad, optimizer_state)


CP_TAG = "test_tag"


def init_ds_engine(model, ds_config, use_torch_adam):

    if use_torch_adam:
        ds_optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        del ds_config["optimizer"]
        model, _, _, _ = deepspeed.initialize(config=ds_config, model=model, optimizer=ds_optimizer)
    else:
        model, _, _, _ = deepspeed.initialize(config=ds_config, model=model, model_parameters=model.parameters())

    return model


def train_save_convert(ds_config, hidden_dim, load_optim, use_torch_adam, dtype, tmpdir, world_size):
    if dtype == torch.bfloat16 and not bf16_required_version_check():
        return

    test_step = 8

    model = SimpleModel(hidden_dim, nlayers=2)
    model = init_ds_engine(model, ds_config, use_torch_adam)
    data_loader = random_dataloader(model=model,
                                    total_samples=test_step,
                                    hidden_dim=hidden_dim,
                                    device=model.device,
                                    dtype=dtype)
    for batch in data_loader:
        loss = model(batch[0], batch[1])
        model.backward(loss)
        model.step()

    if ds_config["zero_optimization"]["stage"] == 3:
        model.optimizer._set_fp32_optimizer_param_groups()
        sd = model.optimizer.optimizer.state_dict() if load_optim else None
        model.optimizer._clear_fp32_optimizer_param_groups()
    else:
        sd = model.optimizer.optimizer.state_dict() if load_optim else None

    client_state = {}
    client_state[UNIVERSAL_CHECKPOINT_INFO] = {}
    client_state['iteration'] = test_step
    model.save_checkpoint(tmpdir, tag=CP_TAG, client_state=client_state)

    cp_dir = os.path.join(tmpdir, CP_TAG)
    univ_cp_dir = f"{cp_dir}_universal"

    args = SimpleNamespace(input_folder=cp_dir,
                           output_folder=univ_cp_dir,
                           num_extract_workers=1,
                           num_merge_workers=1,
                           keep_temp_folder=False,
                           strict=True,
                           inject_missing_state=False)

    dist.barrier()
    if dist.get_rank() == 0:
        convert_to_universal(args)

    model_state = model.state_dict()
    optimizer_state = None
    if load_optim:
        if ds_config["zero_optimization"]["stage"] == 3:
            model.optimizer._set_fp32_optimizer_param_groups()
            optimizer_state = gather_opt_state(model.optimizer.optimizer.state_dict())
            model.optimizer._clear_fp32_optimizer_param_groups()
            update_gathered_stage3_optimizer(optimizer_state, model._get_zero_param_shapes(), world_size)
        else:
            optimizer_state = gather_opt_state(model.optimizer.optimizer.state_dict())

    if dist.get_rank() == 0:
        torch.save((model_state, optimizer_state), os.path.join(tmpdir, "baseline_state.pt"))

    dist.barrier()
    model.destroy()


@pytest.fixture
def ds_config(zero_stage, dtype, sub_group_size):
    ds_config = {
        "train_batch_size": 8,
        "optimizer": {
            "type": 'Adam'
        },
        "zero_optimization": {
            "stage": zero_stage,
        }
    }
    if dtype == torch.float16:
        ds_config["fp16"] = {"enabled": True, "initial_scale_power": 8}
    elif dtype == torch.bfloat16:
        ds_config["bf16"] = {"enabled": True}
    if sub_group_size > 0:
        ds_config["zero_optimization"]["sub_group_size"] = sub_group_size
    return ds_config


class _baseline(DistributedFixture):
    world_size = None

    def run(self, tmpdir, ds_config, zero_stage, dtype, load_optim, use_torch_adam):
        # fp16 configs crash deepspeed.initialize's sanity check on accelerators
        # without fp16 support, surfacing as a setup error for every dependent
        # test instead of a skip.
        if dtype == torch.float16 and not get_accelerator().is_fp16_supported():
            pytest.skip("fp16 is not supported on this accelerator")
        hidden_dim = 10
        train_save_convert(ds_config, hidden_dim, load_optim, use_torch_adam, dtype, tmpdir, self.world_size)


class baseline_ws2(_baseline):
    world_size = 2


class baseline_ws4(_baseline):
    world_size = 4


# Stage3 use shard parameter, need to reorganize the optimizer parameters.
def update_gathered_stage3_optimizer(optimizer_state, param_shapes, world_size):
    for sub_group_id, group in enumerate(optimizer_state["param_groups"]):
        group["params"] = None

    new_state = {}
    for sub_group_id, sub_group_param_shape in enumerate(param_shapes):
        total_numel = optimizer_state['state'][sub_group_id]['exp_avg'].numel()
        assert total_numel % world_size == 0
        numel_per_rank = total_numel // world_size
        param_offset_in_current_rank = 0
        for param_name, param_shape in sub_group_param_shape.items():
            param_numel = param_shape.numel()
            param_partition_numel = math.ceil(param_numel / world_size)
            param_optimizer_tensor = {
                "exp_avg": torch.zeros(param_numel),
                "exp_avg_sq": torch.zeros(param_numel),
                "step": optimizer_state['state'][sub_group_id]['step'],
            }
            for key in ["exp_avg", "exp_avg_sq"]:
                write_offset = 0
                for rank in range(world_size):
                    offset = param_offset_in_current_rank + rank * numel_per_rank
                    length = min(param_partition_numel, param_numel - rank * param_partition_numel)
                    tmp = optimizer_state['state'][sub_group_id][key].narrow(0, offset, length)
                    param_optimizer_tensor[key].narrow(0, write_offset, length).copy_(tmp)
                    write_offset += length
            param_offset_in_current_rank += param_partition_numel
            new_state[param_name] = param_optimizer_tensor
    optimizer_state["state"] = new_state


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("zero_stage", [1, 3])
@pytest.mark.parametrize("use_torch_adam", [False, True])
@pytest.mark.parametrize("load_optim", [False, True])
@pytest.mark.parametrize("sub_group_size", [-1, 100])
class TestZeROUniversalCheckpointDP(DistributedTest):

    def _run_test(self, tmpdir, dtype, ds_config, load_optim, use_torch_adam, world_size):
        if dtype == torch.bfloat16 and not bf16_required_version_check():
            pytest.skip(
                " DeepSpeed BFloat16 tests need torch >= 1.10, NCCL >= 2.10.3, CUDA > =11.0 and HW support for BFloat16 to run correctly"
            )

        hidden_dim = 10
        loaded_model_state, loaded_optimizer_state = torch.load(f"{tmpdir}/baseline_state.pt", weights_only=False)

        ds_config["checkpoint"] = {"load_universal": True}
        univ_model = SimpleModel(hidden_dim, nlayers=2)
        univ_model = init_ds_engine(univ_model, ds_config, use_torch_adam)
        univ_model.load_checkpoint(tmpdir, tag=f"{CP_TAG}_universal", load_optimizer_states=load_optim)

        model_state = univ_model.state_dict()
        compare_state_dicts(model_state, loaded_model_state)

        if load_optim:
            if ds_config["zero_optimization"]["stage"] == 3:
                univ_model.optimizer._set_fp32_optimizer_param_groups()
                optimizer_state = gather_opt_state(univ_model.optimizer.optimizer.state_dict())
                univ_model.optimizer._clear_fp32_optimizer_param_groups()
                update_gathered_stage3_optimizer(optimizer_state, univ_model._get_zero_param_shapes(), world_size)
            else:
                optimizer_state = gather_opt_state(univ_model.optimizer.optimizer.state_dict())
            # padding sizes may differ when dp sizes are different
            param_count = sum(p.numel() for p in univ_model.parameters())
            optimizer_state = remove_pad_in_opt_state(optimizer_state, param_count)
            loaded_optimizer_state = remove_pad_in_opt_state(loaded_optimizer_state, param_count)

            compare_opt_state_dicts(optimizer_state, loaded_optimizer_state, get_expected_mismatch_keys())

        # Run training again to verify that the optimizer has necessary states
        test_step = 8
        data_loader = random_dataloader(model=univ_model,
                                        total_samples=test_step,
                                        hidden_dim=hidden_dim,
                                        device=univ_model.device,
                                        dtype=dtype)
        for batch in data_loader:
            loss = univ_model(batch[0], batch[1])
            univ_model.backward(loss)
            univ_model.step()

        univ_model.destroy()

    @pytest.mark.world_size(2)
    def test_dp_world_size_2to2(self, baseline_ws2, tmpdir, dtype, ds_config, load_optim, use_torch_adam):
        self._run_test(tmpdir, dtype, ds_config, load_optim, use_torch_adam, 2)

    @pytest.mark.world_size(2)
    def test_dp_world_size_4to2(self, baseline_ws4, tmpdir, dtype, ds_config, load_optim, use_torch_adam):
        self._run_test(tmpdir, dtype, ds_config, load_optim, use_torch_adam, 2)

    @pytest.mark.world_size(4)
    def test_dp_world_size_2to4(self, baseline_ws2, tmpdir, dtype, ds_config, load_optim, use_torch_adam):
        self._run_test(tmpdir, dtype, ds_config, load_optim, use_torch_adam, 4)


def _fused_torch_adamw(params):
    try:
        return torch.optim.AdamW(params, lr=0.1, fused=True)
    except RuntimeError as e:
        pytest.skip(f"fused torch AdamW is not available on this accelerator: {e}")


def _train(engine, hidden_dim, steps):
    data_loader = random_dataloader(model=engine,
                                    total_samples=steps,
                                    hidden_dim=hidden_dim,
                                    device=engine.device,
                                    dtype=torch.float32)
    for batch in data_loader:
        loss = engine(batch[0], batch[1])
        engine.backward(loss)
        engine.step()


@pytest.mark.parametrize("zero_stage", [1, 2, 3])
@pytest.mark.parametrize("int_step", [False, True])
class TestUniversalCheckpointFusedTorchAdamW(DistributedTest):
    world_size = 1

    def test_resume(self, tmpdir, zero_stage, int_step):
        hidden_dim = 10
        steps_before_save = 2
        ds_config = {"train_batch_size": 1, "zero_optimization": {"stage": zero_stage}}

        model = SimpleModel(hidden_dim, nlayers=2)
        engine, _, _, _ = deepspeed.initialize(config=ds_config,
                                               model=model,
                                               optimizer=_fused_torch_adamw(model.parameters()))
        _train(engine, hidden_dim, steps_before_save)
        engine.save_checkpoint(tmpdir, tag=CP_TAG, client_state={UNIVERSAL_CHECKPOINT_INFO: {}})
        engine.destroy()

        cp_dir = os.path.join(tmpdir, CP_TAG)
        univ_cp_dir = f"{cp_dir}_universal"
        convert_to_universal(
            SimpleNamespace(input_folder=cp_dir,
                            output_folder=univ_cp_dir,
                            num_extract_workers=1,
                            num_merge_workers=1,
                            keep_temp_folder=False,
                            strict=True,
                            inject_missing_state=False))
        if int_step:
            # DeepSpeed's FusedAdam and CPUAdam keep a Python int step, so universal checkpoints
            # converted from them carry one, while fused torch AdamW needs a tensor.
            for step_file in glob.glob(os.path.join(univ_cp_dir, "zero", "*", "step.pt")):
                torch.save(steps_before_save, step_file)
            # ZeRO-3 restores step from the common optimizer state instead of the per-parameter files.
            if zero_stage == 3:
                optim_state_file = os.path.join(univ_cp_dir, "zero", "optimizer_state.pt")
                optim_sd = torch.load(optim_state_file, weights_only=False)
                for state in optim_sd[OPTIMIZER_STATE_DICT]["state"].values():
                    state["step"] = steps_before_save
                torch.save(optim_sd, optim_state_file)

        ds_config["checkpoint"] = {"load_universal": True}
        model = SimpleModel(hidden_dim, nlayers=2)
        engine, _, _, _ = deepspeed.initialize(config=ds_config,
                                               model=model,
                                               optimizer=_fused_torch_adamw(model.parameters()))
        engine.load_checkpoint(tmpdir, tag=f"{CP_TAG}_universal")

        # A step left as loaded (CPU tensor on an accelerator, or an int) fails the first fused step.
        steps_after_load = 3
        _train(engine, hidden_dim, steps_after_load)

        optimizer_states = list(engine.optimizer.optimizer.state.values())
        assert optimizer_states
        for state in optimizer_states:
            assert state["step"].item() == steps_before_save + steps_after_load
        engine.destroy()


@pytest.mark.parametrize("zero_stage", [1, 2])
class TestUniversalCheckpointRoundRobin(DistributedTest):
    world_size = 2

    def test_round_trip_and_compatibility(self, tmpdir, zero_stage):
        # Round-robin order depends on the world size, so turning round_robin_gradients off on resume changes the
        # flat buffer layout without needing more ranks. Identical layer shapes ensure mislabelled fragments would
        # load silently unless offsets and version guards are right.
        hidden_dim, nlayers = 8, 5

        def initialize(round_robin_gradients, load_universal):
            model = torch.nn.Sequential(*[torch.nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(nlayers)])
            ds_config = {
                "train_micro_batch_size_per_gpu": 1,
                "zero_optimization": {
                    "stage": zero_stage,
                    "round_robin_gradients": round_robin_gradients
                },
                "checkpoint": {
                    "load_universal": load_universal
                }
            }
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=ds_config)
            return engine

        def full_states(engine):
            return {
                name: (
                    safe_get_full_fp32_param(param).cpu().clone(),
                    safe_get_full_optimizer_state(param, "exp_avg").cpu().clone(),
                    safe_get_full_optimizer_state(param, "exp_avg_sq").cpu().clone(),
                )
                for name, param in engine.module.named_parameters()
            }

        def convert(src_tag, dst_tag):
            dist.barrier()
            if dist.get_rank() == 0:
                convert_to_universal(
                    SimpleNamespace(input_folder=os.path.join(tmpdir, src_tag),
                                    output_folder=os.path.join(tmpdir, dst_tag),
                                    num_extract_workers=1,
                                    num_merge_workers=1,
                                    keep_temp_folder=False,
                                    strict=True,
                                    inject_missing_state=False))
            dist.barrier()

        engine = initialize(round_robin_gradients=True, load_universal=False)
        for step in range(2):
            x = torch.randn(1, hidden_dim, generator=torch.Generator().manual_seed(step)).to(engine.device)
            engine.backward(engine(x).square().mean())
            engine.step()
        saved = full_states(engine)

        # Forward stale client_state fields from an older non-round-robin run; conversion must use the ZeRO shards.
        stale_client_state = {
            UNIVERSAL_CHECKPOINT_INFO: {},
            DS_VERSION: "0.20.4",
            "ds_config": {
                "zero_optimization": {
                    "stage": zero_stage,
                    "round_robin_gradients": False
                }
            },
        }
        engine.save_checkpoint(tmpdir, tag=CP_TAG, client_state=stale_client_state)
        engine.destroy()

        univ_tag = f"{CP_TAG}_universal"
        convert(CP_TAG, univ_tag)
        if dist.get_rank() == 0:
            optim_sd = torch.load(os.path.join(tmpdir, univ_tag, "zero", "optimizer_state.pt"), weights_only=False)
            assert optim_sd[UNIVERSAL_CHECKPOINT_VERSION_KEY] == UNIVERSAL_CHECKPOINT_VERSION_VALUE
        dist.barrier()

        # Resume into a different flat layout (round_robin_gradients=False) and verify weights + optimizer states.
        resumed = initialize(round_robin_gradients=False, load_universal=True)
        resumed.load_checkpoint(tmpdir, tag=univ_tag)
        loaded = full_states(resumed)
        for name, (expected_fp32, expected_exp_avg, expected_exp_avg_sq) in saved.items():
            actual_fp32, actual_exp_avg, actual_exp_avg_sq = loaded[name]
            assert torch.equal(actual_fp32, expected_fp32), name
            assert torch.equal(actual_exp_avg, expected_exp_avg), name
            assert torch.equal(actual_exp_avg_sq, expected_exp_avg_sq), name
        for param, (expected_fp32, _, _) in zip(resumed.module.parameters(), saved.values()):
            assert torch.equal(param.detach().cpu(), expected_fp32)
        for state in resumed.optimizer.optimizer.state.values():
            assert int(state["step"]) == 2
        resumed.backward(resumed(torch.randn(1, hidden_dim, device=resumed.device)).square().mean())
        resumed.step()
        for state in resumed.optimizer.optimizer.state.values():
            assert int(state["step"]) == 3

        # Older UCPs (missing or < MIN_UNIVERSAL_CHECKPOINT_VERSION) must be rejected for all load modes.
        optim_state_path = os.path.join(tmpdir, univ_tag, "zero", "optimizer_state.pt")
        for stale_version in (None, 0.5):
            if dist.get_rank() == 0:
                optim_sd = torch.load(optim_state_path, weights_only=False)
                if stale_version is None:
                    optim_sd.pop(UNIVERSAL_CHECKPOINT_VERSION_KEY, None)
                else:
                    optim_sd[UNIVERSAL_CHECKPOINT_VERSION_KEY] = stale_version
                torch.save(optim_sd, optim_state_path)
            dist.barrier()
            with pytest.raises(ValueError, match="older than the minimum supported version"):
                resumed.load_checkpoint(tmpdir, tag=univ_tag)
            with pytest.raises(ValueError, match="older than the minimum supported version"):
                resumed.load_checkpoint(tmpdir, tag=univ_tag, load_optimizer_states=False)
            with pytest.raises(ValueError, match="older than the minimum supported version"):
                resumed.load_checkpoint(tmpdir, tag=univ_tag, load_module_only=True)
        resumed.destroy()

        # Simulate a pre-fix 0.20.4 native checkpoint (parameter-order mappings + ds_version=0.20.4): conversion
        # must reject it, and loading + resaving with the fixed version on the same layout must make it convert.
        legacy_mappings = [{
            "0.weight": fragment_address(start=0, numel=64),
            "1.weight": fragment_address(start=64, numel=64),
            "2.weight": fragment_address(start=128, numel=32)
        }, {
            "2.weight": fragment_address(start=0, numel=32),
            "3.weight": fragment_address(start=32, numel=64),
            "4.weight": fragment_address(start=96, numel=64)
        }]
        if dist.get_rank() == 0:
            for rank in range(self.world_size):
                shard_path = os.path.join(tmpdir, CP_TAG, f"zero_pp_rank_{rank}_mp_rank_00_optim_states.pt")
                shard = torch.load(shard_path, weights_only=False)
                shard[DS_VERSION] = "0.20.4"
                shard[OPTIMIZER_STATE_DICT][DS_VERSION] = "0.20.4"
                shard[OPTIMIZER_STATE_DICT][PARAM_SLICE_MAPPINGS] = [legacy_mappings[rank]]
                torch.save(shard, shard_path)
            rejected_dir = os.path.join(tmpdir, f"{CP_TAG}_rejected_universal")
            with pytest.raises(ValueError, match="Load and resave the native checkpoint"):
                convert_to_universal(
                    SimpleNamespace(input_folder=os.path.join(tmpdir, CP_TAG),
                                    output_folder=rejected_dir,
                                    num_extract_workers=1,
                                    num_merge_workers=1,
                                    keep_temp_folder=False,
                                    strict=True,
                                    inject_missing_state=False))
            assert not os.path.exists(os.path.join(rejected_dir, "zero", "optimizer_state.pt"))
        dist.barrier()

        resaver = initialize(round_robin_gradients=True, load_universal=False)
        _, loaded_client_state = resaver.load_checkpoint(tmpdir, tag=CP_TAG)
        loaded_client_state.pop(CHECKPOINT_PARALLEL_DIMS, None)
        resaved_tag = f"{CP_TAG}_resaved"
        resaver.save_checkpoint(tmpdir, tag=resaved_tag, client_state=loaded_client_state)
        resaver.destroy()

        resaved_univ_tag = f"{resaved_tag}_universal"
        convert(resaved_tag, resaved_univ_tag)
        recovered = initialize(round_robin_gradients=False, load_universal=True)
        recovered.load_checkpoint(tmpdir, tag=resaved_univ_tag)
        recovered_states = full_states(recovered)
        for name, (expected_fp32, expected_exp_avg, expected_exp_avg_sq) in saved.items():
            actual_fp32, actual_exp_avg, actual_exp_avg_sq = recovered_states[name]
            assert torch.equal(actual_fp32, expected_fp32), name
            assert torch.equal(actual_exp_avg, expected_exp_avg), name
            assert torch.equal(actual_exp_avg_sq, expected_exp_avg_sq), name
        recovered.destroy()


def _zero12_shard(zero_stage=2, optim_ver="0.20.4", top_ver="0.20.4", ds_config=None):
    optim_sd = {}
    if zero_stage is not None:
        optim_sd[ZERO_STAGE] = zero_stage
    if optim_ver is not None:
        optim_sd[DS_VERSION] = optim_ver
    sd = {OPTIMIZER_STATE_DICT: optim_sd}
    if top_ver is not None:
        sd[DS_VERSION] = top_ver
    if ds_config is not None:
        sd["ds_config"] = ds_config
    return sd


def _rr_config(stage=2, round_robin=True):
    return {"zero_optimization": {"stage": stage, "round_robin_gradients": round_robin}}


@pytest.mark.parametrize("sd, dp_degree, rejected", [
    (_zero12_shard(ds_config=_rr_config(2, True)), 2, True),
    (_zero12_shard(zero_stage=1, ds_config=_rr_config(1, "true")), 2, True),
    (_zero12_shard(ds_config=_rr_config(2, 1)), 2, True),
    (_zero12_shard(ds_config=_rr_config(2, False)), 2, False),
    (_zero12_shard(ds_config={"zero_optimization": {
        "stage": 2
    }}), 2, False),
    (_zero12_shard(ds_config=_rr_config(2, "false")), 2, False),
    (_zero12_shard(ds_config=_rr_config(2, "auto")), 2, False),
    (_zero12_shard(ds_config=_rr_config(2, 0)), 2, False),
    (_zero12_shard(optim_ver="0.18.5", top_ver="0.18.5", ds_config="ds_config.json"), 2, True),
    (_zero12_shard(ds_config=None), 2, True),
    (_zero12_shard(optim_ver=None, top_ver=None, ds_config=None), 2, True),
    (_zero12_shard(ds_config=_rr_config(2, "invalid")), 2, True),
    (_zero12_shard(ds_config=_rr_config(2, None)), 2, True),
    (_zero12_shard(optim_ver="0.20.5.dev20261224", top_ver="0.20.5.dev20261224", ds_config=_rr_config()), 2, True),
    (_zero12_shard(optim_ver="0.0.0", top_ver="0.0.0", ds_config=_rr_config()), 2, True),
    (_zero12_shard(optim_ver="0.20.4", top_ver="0.20.5", ds_config=_rr_config()), 2, True),
    (_zero12_shard(optim_ver="0.20.5", top_ver="0.20.5", ds_config=_rr_config()), 2, False),
    (_zero12_shard(optim_ver="0.20.5+abcd1234", top_ver="0.20.5+abcd1234", ds_config=_rr_config()), 2, False),
    (_zero12_shard(optim_ver="0.20.6", top_ver="0.20.6", ds_config=_rr_config()), 2, False),
    (_zero12_shard(zero_stage=None, ds_config=_rr_config(1, True)), 2, False),
    (_zero12_shard(ds_config=_rr_config(2, True)), 1, False),
])
def test_validate_zero12_shard_for_universal(sd, dp_degree, rejected):
    with pytest.raises(ValueError, match="Load and resave the native checkpoint") if rejected else nullcontext():
        _validate_zero12_shard_for_universal(sd, dp_degree)


@pytest.mark.parametrize("optim_state, rejected", [
    (None, True),
    ({}, True),
    ({
        UNIVERSAL_CHECKPOINT_VERSION_KEY: 0.5
    }, True),
    ({
        UNIVERSAL_CHECKPOINT_VERSION_KEY: 0.0
    }, True),
    ({
        UNIVERSAL_CHECKPOINT_VERSION_KEY: True
    }, True),
    ({
        UNIVERSAL_CHECKPOINT_VERSION_KEY: "0.6"
    }, True),
    ({
        UNIVERSAL_CHECKPOINT_VERSION_KEY: float("nan")
    }, True),
    ({
        UNIVERSAL_CHECKPOINT_VERSION_KEY: MIN_UNIVERSAL_CHECKPOINT_VERSION
    }, False),
    ({
        UNIVERSAL_CHECKPOINT_VERSION_KEY: 0.7
    }, False),
])
def test_check_universal_checkpoint_version(tmpdir, optim_state, rejected):
    if optim_state is not None:
        os.makedirs(os.path.join(tmpdir, "zero"))
        torch.save(optim_state, os.path.join(tmpdir, "zero", "optimizer_state.pt"))
    with pytest.raises(ValueError) if rejected else nullcontext():
        check_universal_checkpoint_version(str(tmpdir))


def test_check_universal_checkpoint_version_uses_mmap(tmp_path, monkeypatch):
    zero_dir = tmp_path / "zero"
    zero_dir.mkdir()
    torch.save({
        UNIVERSAL_CHECKPOINT_VERSION_KEY: UNIVERSAL_CHECKPOINT_VERSION_VALUE,
        "tensor": torch.zeros(4),
    }, zero_dir / "optimizer_state.pt")
    calls = []
    real_load = torch.load

    def spy_load(*args, **kwargs):
        calls.append((args, kwargs))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", spy_load)
    check_universal_checkpoint_version(str(tmp_path))
    assert len(calls) == 1
    assert calls[0][1].get("mmap") is True
    assert calls[0][1].get("map_location") == torch.device("cpu")
    assert calls[0][1].get("weights_only") is False


def test_stage3_conversion_records_ucp_version_and_preserves_source_metadata(tmp_path):
    # A ZeRO-3 checkpoint may carry a stale stage-2 round-robin ds_config from forwarded client_state and an
    # older source UNIVERSAL_CHECKPOINT_INFO schema version. Conversion must record the new UCP version in
    # zero/optimizer_state.pt without altering the source model metadata version.
    src_dir, dst_dir = tmp_path / "src", tmp_path / "dst"
    src_dir.mkdir()
    weight = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    torch.save(
        {
            PARAM_SHAPES: [{
                "w": weight.shape
            }],
            UNIVERSAL_CHECKPOINT_INFO: {
                UNIVERSAL_CHECKPOINT_VERSION_KEY: 0.3
            },
            "ds_config": {
                "zero_optimization": {
                    "stage": 2,
                    "round_robin_gradients": True
                }
            },
        }, src_dir / "zero_pp_rank_0_mp_rank_00_model_states.pt")
    torch.save(
        {
            DS_VERSION: "0.20.4",
            OPTIMIZER_STATE_DICT: {
                ZERO_STAGE: 3,
                FP32_FLAT_GROUPS: [weight.flatten()],
                OPTIMIZER_STATE_DICT: {
                    "state": {
                        0: {
                            "step": torch.tensor(1.0),
                            "exp_avg": torch.zeros(8),
                            "exp_avg_sq": torch.zeros(8)
                        }
                    },
                    PARAM_GROUPS: [{}],
                },
            },
        }, src_dir / "zero_pp_rank_0_mp_rank_00_optim_states.pt")
    convert_to_universal(
        SimpleNamespace(input_folder=str(src_dir),
                        output_folder=str(dst_dir),
                        num_extract_workers=1,
                        num_merge_workers=1,
                        keep_temp_folder=False,
                        strict=True,
                        inject_missing_state=False))
    check_universal_checkpoint_version(str(dst_dir))
    optim_sd = torch.load(dst_dir / "zero" / "optimizer_state.pt", weights_only=False)
    assert optim_sd[UNIVERSAL_CHECKPOINT_VERSION_KEY] == UNIVERSAL_CHECKPOINT_VERSION_VALUE
    model_sd = torch.load(dst_dir / "zero_pp_rank_0_mp_rank_00_model_states.pt", weights_only=False)
    assert model_sd[UNIVERSAL_CHECKPOINT_INFO][UNIVERSAL_CHECKPOINT_VERSION_KEY] == 0.3


@pytest.mark.parametrize("zero_stage", [1, 3])
class TestUniversalCheckpointClientState(DistributedTest):
    world_size = 1
    # A regression kills the worker with SIGBUS, which a process pool would wait out until the hang timeout.
    non_daemonic_procs = True

    def test_client_state_survives_save_to_loaded_tag(self, tmpdir, zero_stage):
        # The client state a universal load returns must not depend on the loaded files: saving it back to the
        # same tag rewrites them.
        hidden_dim = 10
        ds_config = {"train_batch_size": 1, "zero_optimization": {"stage": zero_stage}}
        client_tensor = torch.arange(1 << 16, dtype=torch.float32)

        model = SimpleModel(hidden_dim)
        engine, _, _, _ = deepspeed.initialize(config=ds_config,
                                               model=model,
                                               optimizer=torch.optim.Adam(model.parameters(), lr=0.1))
        _train(engine, hidden_dim, 1)
        engine.save_checkpoint(tmpdir,
                               tag=CP_TAG,
                               client_state={
                                   UNIVERSAL_CHECKPOINT_INFO: {},
                                   "client_tensor": client_tensor
                               })
        engine.destroy()

        univ_tag = f"{CP_TAG}_universal"
        convert_to_universal(
            SimpleNamespace(input_folder=os.path.join(tmpdir, CP_TAG),
                            output_folder=os.path.join(tmpdir, univ_tag),
                            num_extract_workers=1,
                            num_merge_workers=1,
                            keep_temp_folder=False,
                            strict=True,
                            inject_missing_state=False))

        ds_config["checkpoint"] = {"load_universal": True}
        model = SimpleModel(hidden_dim)
        engine, _, _, _ = deepspeed.initialize(config=ds_config,
                                               model=model,
                                               optimizer=torch.optim.Adam(model.parameters(), lr=0.1))
        _, client_state = engine.load_checkpoint(tmpdir, tag=univ_tag)
        engine.save_checkpoint(tmpdir, tag=univ_tag, client_state={"client_tensor": client_state["client_tensor"]})
        assert torch.equal(client_state["client_tensor"], client_tensor)
        engine.destroy()
