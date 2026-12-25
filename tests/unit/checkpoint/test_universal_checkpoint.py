# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import os
import glob
import math
from contextlib import nullcontext
from unittest.mock import patch

import deepspeed
from types import SimpleNamespace
from torch.utils._pytree import tree_map

from deepspeed.utils.torch import required_torch_version
from deepspeed.checkpoint import UNIVERSAL_CHECKPOINT_INFO
from deepspeed.checkpoint import ds_to_universal
from deepspeed.checkpoint.constants import (OPTIMIZER_STATE_DICT, PARAM_SHAPES, PARTITION_COUNT,
                                            ROUND_ROBIN_FLAT_ORDER, SLICE_MAPPINGS_FOLLOW_FLAT_BUFFER)
from deepspeed.checkpoint.ds_to_universal import main as convert_to_universal
from deepspeed.checkpoint.universal_checkpoint import check_round_robin_conversion
from deepspeed.checkpoint.utils import uses_round_robin_flat_order
from deepspeed.runtime.zero import stage_1_and_2
from deepspeed.runtime.zero.config import ZeroStageEnum
from deepspeed.utils import fragment_address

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


@pytest.mark.parametrize("parameter_order_mapping", [False, True])
class TestUniversalCheckpointRoundRobin(DistributedTest):
    world_size = 2

    def test_resume_with_another_flat_layout(self, tmpdir, parameter_order_mapping):
        # Round-robin order depends on the world size, so a resume on another number of ranks changes the flat
        # layout. Turning round robin off does the same without needing more devices. The layers all have the
        # same shape: a fragment saved under another parameter's name raises nothing, it loads the wrong weights.
        hidden_dim, nlayers = 8, 5

        def initialize(round_robin_gradients, load_universal):
            model = torch.nn.Sequential(*[torch.nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(nlayers)])
            zero_config = {"stage": 2, "round_robin_gradients": round_robin_gradients}
            ds_config = {
                "train_micro_batch_size_per_gpu": 1,
                "zero_optimization": zero_config,
                "checkpoint": {
                    "load_universal": load_universal
                }
            }
            optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
            engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=ds_config)
            return engine

        engine = initialize(round_robin_gradients=True, load_universal=False)
        for _ in range(2):
            engine.backward(engine(torch.randn(1, hidden_dim, device=engine.device)).square().mean())
            engine.step()
        saved = [param.detach().cpu().clone() for param in engine.module.parameters()]
        client_state = {UNIVERSAL_CHECKPOINT_INFO: {}}
        marker = SLICE_MAPPINGS_FOLLOW_FLAT_BUFFER
        if parameter_order_mapping:
            # Checkpoints saved before the offsets followed the round-robin order hold this mapping:
            # 5 layers of 64 elements, cut into two partitions of 160.
            mappings = [{
                "0.weight": fragment_address(start=0, numel=64),
                "1.weight": fragment_address(start=64, numel=64),
                "2.weight": fragment_address(start=128, numel=32)
            }, {
                "2.weight": fragment_address(start=0, numel=32),
                "3.weight": fragment_address(start=32, numel=64),
                "4.weight": fragment_address(start=96, numel=64)
            }]
            engine.optimizer._param_slice_mappings = [mappings[dist.get_rank()]]
            marker = "unknown_to_earlier_versions"
        else:
            # The order of another run, which is saved if the script passes on the client state that a load returned.
            client_state[PARAM_SHAPES] = [{
                f"{i}.weight": torch.Size([hidden_dim, hidden_dim])
                for i in range(nlayers)
            }]
        with patch.object(stage_1_and_2, "SLICE_MAPPINGS_FOLLOW_FLAT_BUFFER", marker):
            engine.save_checkpoint(tmpdir, tag=CP_TAG, client_state=client_state)
        engine.destroy()

        univ_tag = f"{CP_TAG}_universal"
        if dist.get_rank() == 0:
            convert_to_universal(
                SimpleNamespace(input_folder=os.path.join(tmpdir, CP_TAG),
                                output_folder=os.path.join(tmpdir, univ_tag),
                                num_extract_workers=1,
                                num_merge_workers=1,
                                keep_temp_folder=False,
                                strict=True,
                                inject_missing_state=False))
        dist.barrier()

        engine = initialize(round_robin_gradients=False, load_universal=True)
        engine.load_checkpoint(tmpdir, tag=univ_tag)
        for param, expected in zip(engine.module.parameters(), saved):
            assert torch.equal(param.detach().cpu(), expected)

        # Earlier converters stored the fragments under wrong names.
        if dist.get_rank() == 0:
            optim_state_path = os.path.join(tmpdir, univ_tag, "zero", "optimizer_state.pt")
            optim_state = torch.load(optim_state_path, weights_only=False)
            del optim_state[SLICE_MAPPINGS_FOLLOW_FLAT_BUFFER]
            torch.save(optim_state, optim_state_path)
        dist.barrier()
        with pytest.raises(ValueError, match="Convert the source checkpoint again"):
            engine.load_checkpoint(tmpdir, tag=univ_tag)
        engine.destroy()


ROUND_ROBIN_CONFIG = {"zero_optimization": {"stage": 2, "round_robin_gradients": True}}


@pytest.mark.parametrize("ds_config, model_file, round_robin_gradients, dp_world_size, refused", [
    (ROUND_ROBIN_CONFIG, "mp_rank_00_model_states.pt", False, 2, True),
    (ROUND_ROBIN_CONFIG, "mp_rank_00_model_states.pt", True, 1, False),
    ({
        "zero_optimization": {
            "stage": 2
        }
    }, "mp_rank_00_model_states.pt", True, 2, False),
    ({
        "zero_optimization": {
            "stage": 3,
            "round_robin_gradients": True
        }
    }, "zero_pp_rank_0_mp_rank_00_model_states.pt", True, 2, False),
    ("ds_config.json", "mp_rank_00_model_states.pt", True, 2, True),
    ("ds_config.json", "mp_rank_00_model_states.pt", False, 2, False),
    ("ds_config.json", "zero_pp_rank_0_mp_rank_00_model_states.pt", True, 2, False),
])
@pytest.mark.parametrize("optim_state_saved", [False, True])
def test_conversions_of_earlier_versions(tmpdir, ds_config, model_file, round_robin_gradients, dp_world_size, refused,
                                         optim_state_saved):
    if optim_state_saved:
        os.makedirs(os.path.join(tmpdir, "zero"))
        torch.save({}, os.path.join(tmpdir, "zero", "optimizer_state.pt"))
    model_state = {"ds_config": ds_config, "dp_world_size": dp_world_size}
    with pytest.raises(ValueError, match="under the names of other parameters") if refused else nullcontext():
        check_round_robin_conversion(model_state, os.path.join(tmpdir, model_file), tmpdir, round_robin_gradients)


@pytest.mark.parametrize("stage, uses", [(1, True), (2, True), ("2", True), (2.0, True),
                                         (ZeroStageEnum.gradients, True), (0, False), (3, False)])
def test_round_robin_flat_order_applies_to_zero12(stage, uses):
    # A checkpoint keeps the config as the user wrote it, before it is validated.
    config = {"zero_optimization": {"stage": stage, "round_robin_gradients": True}}
    assert uses_round_robin_flat_order(config) == uses


def test_round_robin_flat_orders_follow_rank_numbers(monkeypatch):
    # The model files are listed as text, where rank 100 comes before rank 11.
    files = sorted(f"mp_rank_{rank:02d}_model_states.pt" for rank in range(101))
    metadata = [(name, {ROUND_ROBIN_FLAT_ORDER: int(name.split("_")[2])}) for name in files]
    checkpoint = SimpleNamespace(pp_degree=101, tp_degree=1, dp_degree=1, model_state_metadata=metadata)
    monkeypatch.setattr(ds_to_universal, "_do_parallel_work", lambda do_work, *_: do_work.keywords)
    keywords = ds_to_universal._extract_zero_shard_files(SimpleNamespace(num_extract_workers=1), checkpoint, "")
    assert keywords["round_robin_flat_orders"] == list(range(101))


def test_round_robin_flat_order_of_another_run_is_refused():
    # Five parameters of the same size in the order of a run on 3 ranks, in a checkpoint saved on 2.
    flat_order = [(f"{i}.weight", 64) for i in (0, 3, 1, 4, 2)]
    saved = {
        "0.weight": fragment_address(start=0, numel=64),
        "1.weight": fragment_address(start=64, numel=64),
        "2.weight": fragment_address(start=128, numel=32)
    }
    with pytest.raises(RuntimeError, match="the order of the flat buffer is unknown"):
        ds_to_universal._round_robin_slice_mappings([saved], [flat_order], {PARTITION_COUNT: [2]}, 0, 2, False)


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
