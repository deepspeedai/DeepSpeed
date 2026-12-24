# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""A zero-element trainable parameter is not owned by any optimizer wrapper.

Every wrapper that flattens the parameters used to bind them to slices of the flat buffer.
torch's `unflatten_dense_tensors` special-cases a zero-element tensor and returns a freshly
allocated 1-D `zeros({0})` rather than a view of the requested shape, so a `(0, 8)` parameter
came back as `(0,)` and the module's own forward dispatched `F.linear` to `addmv`:

    RuntimeError: size mismatch, got input (1), mat (1x8), vec (0)

Such parameters are now left out of the optimizer groups the way frozen ones are, and
checkpointing records them with the frozen parameters so they are rebuilt with their shape.
"""

import importlib

import pytest
import torch

from unit.common import DistributedTest

import deepspeed
from deepspeed import comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.checkpoint.constants import ZERO3_EMPTY_PARAM_METADATA
from deepspeed.runtime.zero.offload_config import OffloadStateTypeEnum
from deepspeed.runtime.zero.offload_states import get_state_devices
from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint

HIDDEN = 8

# One case per wrapper that binds parameters to a flat buffer.
CONFIGS = {
    "fp16_stage0": ({
        "fp16": {
            "enabled": True,
            "loss_scale": 1.0
        },
        "zero_optimization": {
            "stage": 0
        }
    }, torch.float16),
    "bf16_stage0": ({
        "bf16": {
            "enabled": True
        },
        "zero_optimization": {
            "stage": 0
        }
    }, torch.bfloat16),
    "bf16_stage1_fp32_accum": ({
        "bf16": {
            "enabled": True
        },
        "zero_optimization": {
            "stage": 1
        },
        "data_types": {
            "grad_accum_dtype": "fp32"
        }
    }, torch.bfloat16),
    "zero1": ({
        "bf16": {
            "enabled": True
        },
        "zero_optimization": {
            "stage": 1
        }
    }, torch.bfloat16),
    "zero2": ({
        "bf16": {
            "enabled": True
        },
        "zero_optimization": {
            "stage": 2
        }
    }, torch.bfloat16),
}


class EmptyTailModel(torch.nn.Module):
    """A trainable parameter with no elements, kept in the autograd graph by the loss."""

    def __init__(self, hidden=HIDDEN):
        super().__init__()
        self.dense = torch.nn.Linear(hidden, hidden, bias=False)
        self.empty = torch.nn.Linear(hidden, 0, bias=False)

    def forward(self, x):
        hidden = self.dense(x)
        # `empty(hidden)` is (batch, 0); summing it keeps the parameter in the graph.
        return hidden.sum() + self.empty(hidden).sum()


def _engine(case):
    extra, dtype = CONFIGS[case]
    if dtype not in get_accelerator().supported_dtypes():
        pytest.skip(f"{dtype} is not supported by {get_accelerator().device_name()}")
    config = {
        "train_micro_batch_size_per_gpu": 1,
        "optimizer": {
            "type": "Adam",
            "params": {
                "lr": 1e-3
            }
        },
        **extra,
    }
    model = EmptyTailModel()
    engine, *_ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
    return engine


def _step(engine, case):
    _, dtype = CONFIGS[case]
    loss = engine(torch.randn(1, HIDDEN, device=engine.device, dtype=dtype))
    engine.backward(loss)
    engine.step()


@pytest.mark.parametrize("case", list(CONFIGS))
class TestZeroNumelParameterShape(DistributedTest):
    world_size = 1

    def test_shape_survives_initialize(self, case):
        engine = _engine(case)

        assert engine.module.empty.weight.shape == torch.Size([0, HIDDEN])
        # The sized parameter shares the flat buffer, which is what makes the
        # zero-element one the special case rather than the rule.
        assert engine.module.dense.weight.shape == torch.Size([HIDDEN, HIDDEN])

    def test_shape_survives_a_step(self, case):
        engine = _engine(case)

        _step(engine, case)

        assert engine.global_steps == 1
        assert engine.module.empty.weight.shape == torch.Size([0, HIDDEN])

    def test_a_second_step_still_runs(self, case):
        # step() rebuilds the parameters from the flat buffer, so a shape lost there
        # only shows up on the forward of the iteration after it.
        engine = _engine(case)

        _step(engine, case)
        _step(engine, case)

        assert engine.global_steps == 2


class _BlockWithEmptyParam(torch.nn.Module):
    """A zero-element parameter next to a sized one in the same module.

    Keeping them together avoids the separate ZeRO-3 gather issue for a module whose only
    parameters are zero-sized (#8375), so this exercises checkpointing alone.
    """

    def __init__(self, hidden=HIDDEN):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(hidden, hidden))
        self.extra = torch.nn.Parameter(torch.zeros(0, hidden))

    def forward(self, x):
        return (x @ self.weight.t()).sum() + (x @ self.extra.t()).sum()


@pytest.mark.parametrize("zero_stage", [2, 3])
class TestZeroNumelParameterCheckpoint(DistributedTest):
    world_size = 1

    def test_consolidated_state_dict_keeps_the_empty_parameter(self, tmpdir, zero_stage):
        if torch.bfloat16 not in get_accelerator().supported_dtypes():
            pytest.skip(f"bf16 is not supported by {get_accelerator().device_name()}")
        config = {
            "train_micro_batch_size_per_gpu": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3
                }
            },
            "bf16": {
                "enabled": True
            },
            "zero_optimization": {
                "stage": zero_stage
            },
        }
        model = _BlockWithEmptyParam()
        engine, *_ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        loss = engine(torch.randn(1, HIDDEN, device=engine.device, dtype=torch.bfloat16))
        engine.backward(loss)
        engine.step()
        engine.save_checkpoint(tmpdir)

        state_dict = get_fp32_state_dict_from_zero_checkpoint(tmpdir)

        assert state_dict["extra"].shape == torch.Size([0, HIDDEN])
        assert state_dict["weight"].shape == torch.Size([HIDDEN, HIDDEN])
        _BlockWithEmptyParam().load_state_dict(state_dict, strict=True)


@pytest.mark.parametrize("use_zero_init", [False, True])
class TestZero3EmptyParameter(DistributedTest):
    world_size = [1, 2]

    def test_empty_parameter_does_not_need_a_partition(self, use_zero_init):
        config = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 3,
                "reduce_bucket_size": 256,
                "stage3_prefetch_bucket_size": 256,
                "enable_sanity_checks": True,
                "stage3_module_granularity_threshold": 1,
            },
            "zero_allow_untested_optimizer": True,
        }
        if use_zero_init:
            with deepspeed.zero.Init(config_dict_or_path=config):
                model = EmptyTailModel()
        else:
            model = EmptyTailModel()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        engine, *_ = deepspeed.initialize(model=model,
                                          model_parameters=model.parameters(),
                                          optimizer=optimizer,
                                          config=config)
        for _ in range(2):
            loss = engine(torch.randn(1, HIDDEN, device=engine.device, dtype=engine.module.empty.weight.dtype))
            engine.backward(loss)
            engine.step()
        assert engine.global_steps == 2
        assert engine.module.empty.weight.shape == torch.Size([0, HIDDEN])
        assert not deepspeed.runtime.zero.utils.is_zero_param(engine.module.empty.weight)
        engine.destroy()


class TestZero3EmptyParameterOffload(DistributedTest):
    world_size = 1

    def test_lp_params_offload_and_reload(self):
        if get_accelerator().device_name() == "cpu":
            pytest.skip("requires an accelerator distinct from CPU")
        config = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 3,
                "reduce_bucket_size": 256,
                "stage3_prefetch_bucket_size": 256,
            },
            "zero_allow_untested_optimizer": True,
        }
        model = EmptyTailModel()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        engine = deepspeed.initialize(model=model,
                                      model_parameters=model.parameters(),
                                      optimizer=optimizer,
                                      config=config)[0]
        device = engine.device
        state = OffloadStateTypeEnum.lp_params
        assert get_state_devices(engine, state) == {device}
        engine.offload_states(include=[state], pin_memory=False)
        assert get_state_devices(engine, state) == {torch.device("cpu")}
        engine.reload_states()
        assert get_state_devices(engine, state) == {device}
        loss = engine(torch.randn(1, HIDDEN, device=device, dtype=model.empty.weight.dtype))
        engine.backward(loss)
        engine.step()
        assert engine.global_steps == 1
        assert model.empty.weight.shape == torch.Size([0, HIDDEN])
        engine.destroy()


class TestZero3EmptyParameterDeepCompileRegistration(DistributedTest):
    world_size = 1

    def test_register_only_partitioned_parameters(self, monkeypatch):
        from deepspeed.compile.config import CompileConfig
        from deepspeed.compile.util import is_deepcompile_supported
        if not is_deepcompile_supported():
            pytest.skip("DeepCompile requires CUDA and supported PyTorch")

        config = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 3,
                "reduce_bucket_size": 256,
                "stage3_prefetch_bucket_size": 256,
            },
            "compile": {
                "deepcompile": True
            },
            "zero_allow_untested_optimizer": True,
        }
        model = EmptyTailModel()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        engine = deepspeed.initialize(model=model,
                                      model_parameters=model.parameters(),
                                      optimizer=optimizer,
                                      config=config)[0]
        registrations = {}

        class NativeRegistry:
            # The native registry consumes a partition and its logical shape.
            def register_z3_param(self, param_id, shape, partition, grad_buffer, persist, grad_dtype):
                registrations[param_id] = (shape, partition, grad_buffer, persist, grad_dtype)

        # Exercise the real registration entry point with the native extension
        # and process-global compile hooks replaced by their documented interfaces.
        init_z3_module = importlib.import_module("deepspeed.compile.init_z3")
        backend = object()
        monkeypatch.setattr(engine, "_initialize_deepcompile_native", lambda _: NativeRegistry())
        monkeypatch.setattr(init_z3_module, "make_backend", lambda *args, **kwargs: backend)
        monkeypatch.setattr(init_z3_module, "init_schedule", lambda _: None)
        monkeypatch.setattr(init_z3_module, "add_pre_backward_hook", lambda _: None)
        monkeypatch.setattr(init_z3_module, "add_post_backward_hook", lambda _: None)
        monkeypatch.setattr(init_z3_module, "patch_fake_tensor", lambda: None)
        monkeypatch.setattr(torch._inductor.config, "size_asserts", torch._inductor.config.size_asserts)
        try:
            assert init_z3_module.init_z3(engine, "inductor", CompileConfig(deepcompile=True), {}, []) is backend
            assert registrations.keys() == {model.dense.weight.ds_id}
            shape, partition, grad_buffer, persist, grad_dtype = registrations[model.dense.weight.ds_id]
            assert shape == model.dense.weight.ds_shape
            assert partition is model.dense.weight.ds_tensor
            assert grad_buffer.numel() == partition.numel()
            assert grad_dtype == model.dense.weight.dtype
        finally:
            engine.destroy()


@pytest.mark.parametrize("exclude_frozen", [False, True])
class TestZero3EmptyParameterNativeCheckpoint(DistributedTest):
    world_size = [1, 2]

    def test_native_resume_preserves_empty_shape(self, tmpdir, exclude_frozen):
        config = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 3,
                "reduce_bucket_size": 256,
                "stage3_prefetch_bucket_size": 256
            },
            "zero_allow_untested_optimizer": True
        }

        def create_engine(empty_width=HIDDEN):
            model = EmptyTailModel()
            model.empty = torch.nn.Linear(empty_width, 0, bias=False)
            model.empty.register_parameter("alias_weight", model.empty.weight)
            model.alias_empty = model.empty

            def add_user_metadata(module, state_dict, prefix, local_metadata):
                local_metadata["user_marker"] = "kept"

            model.register_state_dict_post_hook(add_user_metadata)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            return deepspeed.initialize(model=model,
                                        model_parameters=model.parameters(),
                                        optimizer=optimizer,
                                        config=config)[0]

        def train_step(engine):
            loss = engine(torch.randn(1, HIDDEN, device=engine.device, dtype=engine.module.empty.weight.dtype))
            engine.backward(loss)
            engine.step()

        engine = create_engine()
        train_step(engine)
        consolidated = engine._zero3_consolidated_16bit_state_dict()
        if dist.get_rank() == 0:
            assert consolidated["empty.weight"].shape == torch.Size([0, HIDDEN])
            assert consolidated["empty.alias_weight"] is consolidated["empty.weight"]
            assert consolidated["alias_empty.weight"] is consolidated["empty.weight"]
            assert consolidated["alias_empty.alias_weight"] is consolidated["empty.weight"]
        assert engine.save_checkpoint(tmpdir,
                                      tag="initial",
                                      client_state={
                                          "user_epoch": 1,
                                          "zero3_empty_param_shapes": "user-defined"
                                      },
                                      exclude_frozen_parameters=exclude_frozen)
        checkpoint = torch.load(engine._get_ckpt_name(tmpdir, "initial"), map_location="cpu", weights_only=False)
        metadata = checkpoint["module"]._metadata[""][ZERO3_EMPTY_PARAM_METADATA]
        for name in ("empty.weight", "empty.alias_weight", "alias_empty.weight", "alias_empty.alias_weight"):
            assert metadata["shapes"][name] == torch.Size([0, HIDDEN])
        if dist.get_rank() == 0:
            for convert_exclude in (False, True):
                state_dict = get_fp32_state_dict_from_zero_checkpoint(tmpdir,
                                                                      tag="initial",
                                                                      exclude_frozen_parameters=convert_exclude)
                model = EmptyTailModel()
                model.empty.register_parameter("alias_weight", model.empty.weight)
                model.alias_empty = model.empty
                model.load_state_dict(state_dict, strict=True)
                assert state_dict["empty.alias_weight"] is state_dict["empty.weight"]
                missing_key = dict(state_dict)
                del missing_key["empty.alias_weight"]
                with pytest.raises(RuntimeError, match="Missing key"):
                    model.load_state_dict(missing_key, strict=True)
        # Recreate both legacy schemas with arbitrary legacy client_state:
        # explicit saved aliases and repeated registrations without alias metadata.
        for tag in ("legacy_recorded", "legacy"):
            assert engine.save_checkpoint(tmpdir,
                                          tag=tag,
                                          client_state={"zero3_empty_param_shapes": {
                                              "user": 1
                                          }},
                                          exclude_frozen_parameters=exclude_frozen)
            path = engine._get_ckpt_name(tmpdir, tag)
            legacy = torch.load(path, map_location="cpu", weights_only=False)
            legacy["module"]._metadata[""].pop(ZERO3_EMPTY_PARAM_METADATA)
            if tag == "legacy":
                for alias in ("empty.alias_weight", "alias_empty.weight", "alias_empty.alias_weight"):
                    legacy["shared_params"].pop(alias, None)
            torch.save(legacy, path)
        dist.barrier()
        engine.destroy()

        resumed = create_engine()

        def custom_load_fn(src, dst):
            assert src._metadata[""]["user_marker"] == "kept"
            assert src["empty.weight"].shape == torch.Size([0, HIDDEN])
            assert src["empty.alias_weight"].shape == torch.Size([0, HIDDEN])
            assert src["alias_empty.weight"].shape == torch.Size([0, HIDDEN])
            assert src["alias_empty.alias_weight"].shape == torch.Size([0, HIDDEN])
            dst.load_state_dict(src, strict=True)

        path, client_state = resumed.load_checkpoint(tmpdir, tag="initial", custom_load_fn=custom_load_fn)
        assert path is not None
        assert client_state["user_epoch"] == 1
        assert client_state["zero3_empty_param_shapes"] == "user-defined"
        # Older checkpoint metadata is already returned as client state. Remove
        # the pre-existing reserved dimension key to isolate this regression.
        client_state.pop("checkpoint_parallel_dimensions", None)
        train_step(resumed)
        assert resumed.global_steps == 2
        assert resumed.module.empty.weight.shape == torch.Size([0, HIDDEN])
        assert resumed.module.empty.alias_weight is resumed.module.empty.weight
        assert resumed.save_checkpoint(tmpdir,
                                       tag="resaved",
                                       client_state=client_state,
                                       exclude_frozen_parameters=exclude_frozen)
        resumed.destroy()

        resaved = create_engine()
        path, resaved_state = resaved.load_checkpoint(tmpdir, tag="resaved")
        assert path is not None
        assert resaved_state["zero3_empty_param_shapes"] == "user-defined"
        assert resaved_state["user_epoch"] == 1
        assert resaved.module.empty.weight.shape == torch.Size([0, HIDDEN])
        resaved.destroy()

        different_model = create_engine(empty_width=HIDDEN // 2)
        with pytest.raises(RuntimeError, match="size mismatch"):
            different_model.load_checkpoint(tmpdir, tag="initial", load_module_strict=True)
        different_model.destroy()

        adapted = create_engine(empty_width=HIDDEN // 2)

        def adapt_shape(src, dst):
            for name in ("empty.weight", "empty.alias_weight", "alias_empty.weight", "alias_empty.alias_weight"):
                assert src[name].shape == torch.Size([0, HIDDEN])
                src[name] = src[name].reshape(0, HIDDEN // 2)
            dst.load_state_dict(src, strict=True)

        assert adapted.load_checkpoint(tmpdir, tag="initial", custom_load_fn=adapt_shape)[0] is not None
        assert adapted.module.empty.weight.shape == torch.Size([0, HIDDEN // 2])
        adapted.destroy()

        for tag in ("legacy_recorded", "legacy"):
            if tag == "legacy_recorded" and not exclude_frozen:
                legacy_model = create_engine()
                path, client_state = legacy_model.load_checkpoint(tmpdir, tag=tag)
                assert path is not None
                assert client_state["zero3_empty_param_shapes"] == {"user": 1}
                assert legacy_model.module.empty.weight.shape == torch.Size([0, HIDDEN])
                legacy_model.destroy()
                continue

            # With no saved logical shape or source alias identity, a strict
            # load must not guess from the destination model's tied weights.
            legacy_model = create_engine()
            with pytest.raises(RuntimeError, match="size mismatch"):
                legacy_model.load_checkpoint(tmpdir, tag=tag, load_module_strict=True)
            legacy_model.destroy()

            def adapt_legacy(src, dst):
                for name in ("empty.weight", "empty.alias_weight", "alias_empty.weight", "alias_empty.alias_weight"):
                    expected = [0, HIDDEN] if name == "empty.weight" and not exclude_frozen else [0]
                    assert src[name].shape == torch.Size(expected)
                    src[name] = src[name].reshape(0, HIDDEN)
                dst.load_state_dict(src, strict=True)

            legacy_model = create_engine()
            path, client_state = legacy_model.load_checkpoint(tmpdir, tag=tag, custom_load_fn=adapt_legacy)
            assert path is not None
            assert client_state["zero3_empty_param_shapes"] == {"user": 1}
            assert legacy_model.module.empty.weight.shape == torch.Size([0, HIDDEN])
            legacy_model.destroy()

    @pytest.mark.parametrize("source_kind", ["partitioned", "buffer", "frozen"])
    def test_native_source_shape_does_not_follow_destination_alias(self, tmpdir, exclude_frozen, source_kind):
        config = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 3,
                "reduce_bucket_size": 256,
                "stage3_prefetch_bucket_size": 256,
            },
            "zero_allow_untested_optimizer": True,
        }

        class AliasModel(EmptyTailModel):

            def __init__(self, tied):
                super().__init__()
                self.a = torch.nn.Parameter(torch.empty(0, HIDDEN))
                if tied:
                    self.b = self.a
                elif source_kind == "buffer":
                    self.register_buffer("b", torch.empty(0))
                else:
                    self.b = torch.nn.Parameter(torch.ones(HIDDEN, HIDDEN), requires_grad=source_kind == "partitioned")
                if source_kind == "partitioned":
                    self.shared = torch.nn.Module()
                    self.shared.register_parameter("value", self.b)
                elif source_kind == "buffer":
                    self.shared_buffer = torch.nn.Module()
                    if tied:
                        self.b_alias = self.a
                        self.shared_buffer.register_parameter("value", self.a)
                    else:
                        self.register_buffer("b_alias", self.b)
                        self.shared_buffer.register_buffer("value", self.b)
                    self.alias_buffer = self.shared_buffer

            def forward(self, x):
                return super().forward(x) + self.b.sum() * 0

        def create_engine(tied):
            model = AliasModel(tied)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            return deepspeed.initialize(model=model,
                                        model_parameters=model.parameters(),
                                        optimizer=optimizer,
                                        config=config)[0]

        source = create_engine(False)
        if source_kind == "buffer":
            # Module.to() can create independent buffer objects on a device
            # transfer. Re-establish the source alias on the actual device.
            source.module.b_alias = source.module.b
            source.module.shared_buffer.value = source.module.b
        loss = source(torch.randn(1, HIDDEN, device=source.device, dtype=source.module.empty.weight.dtype))
        source.backward(loss)
        source.step()
        source_alias_recorded = {}
        for tag in ("source", "legacy_source"):
            assert source.save_checkpoint(tmpdir, tag=tag, exclude_frozen_parameters=exclude_frozen)
            path = source._get_ckpt_name(tmpdir, tag)
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            if source_kind == "partitioned":
                assert any(group.get("b") == torch.Size([HIDDEN, HIDDEN]) for group in checkpoint["param_shapes"])
                source_alias_recorded[tag] = checkpoint["shared_params"].get("shared.value") == "b"
                if dist.get_rank() == 0:
                    assert source_alias_recorded[tag]
            elif source_kind == "buffer":
                assert "b" in checkpoint["buffer_names"]
                assert "shared_buffer.value" in checkpoint["buffer_names"]
                assert "b_alias" not in checkpoint["buffer_names"]
                assert "alias_buffer.value" not in checkpoint["buffer_names"]
            elif not exclude_frozen:
                assert checkpoint["frozen_param_shapes"]["b"] == torch.Size([HIDDEN, HIDDEN])
            if source_kind == "frozen" and exclude_frozen:
                assert "b" not in checkpoint["module"]
            else:
                assert checkpoint["module"]["b"].shape == torch.Size([0])
            if tag == "legacy_source":
                checkpoint["module"]._metadata[""].pop(ZERO3_EMPTY_PARAM_METADATA)
                torch.save(checkpoint, path)
        dist.barrier()
        source.destroy()

        class SourceInspected(Exception):
            pass

        def inspect_source(src, dst):
            assert dst.a is dst.b
            expected_a_shape = [0] if tag == "legacy_source" and exclude_frozen else [0, HIDDEN]
            assert src["a"].shape == torch.Size(expected_a_shape)
            # An actual source buffer, nonempty parameter placeholder, or
            # omitted frozen weight cannot acquire the destination alias's shape.
            if source_kind == "frozen" and exclude_frozen:
                assert "b" not in src
            else:
                assert src["b"].shape == torch.Size([0])
                if source_kind == "partitioned":
                    assert src["shared.value"].shape == torch.Size([0])
                elif source_kind == "buffer":
                    assert src["b_alias"].shape == torch.Size([0])
                    assert src["shared_buffer.value"].shape == torch.Size([0])
                    assert src["alias_buffer.value"].shape == torch.Size([0])
            raise SourceInspected

        for tag in ("source", "legacy_source"):
            target = create_engine(True)
            with pytest.raises(SourceInspected):
                target.load_checkpoint(tmpdir, tag=tag, custom_load_fn=inspect_source)
            target.destroy()

            target = create_engine(True)
            error = "Missing key.*b" if source_kind == "frozen" and exclude_frozen else "size mismatch for b"
            with pytest.raises(RuntimeError, match=error):
                target.load_checkpoint(tmpdir, tag=tag, load_module_strict=True)
            target.destroy()

    def test_native_resume_with_frozen_empty_alias(self, tmpdir, exclude_frozen):
        config = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 3,
                "reduce_bucket_size": 256,
                "stage3_prefetch_bucket_size": 256
            },
            "zero_allow_untested_optimizer": True
        }

        def create_engine():
            model = EmptyTailModel()
            model.frozen_empty = torch.nn.Linear(HIDDEN, 0, bias=False)
            model.frozen_empty.weight.requires_grad_(False)
            model.frozen_empty.register_parameter("alias_weight", model.frozen_empty.weight)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            return deepspeed.initialize(model=model,
                                        model_parameters=model.parameters(),
                                        optimizer=optimizer,
                                        config=config)[0]

        engine = create_engine()
        loss = engine(torch.randn(1, HIDDEN, device=engine.device, dtype=engine.module.empty.weight.dtype))
        engine.backward(loss)
        engine.step()
        assert engine.save_checkpoint(tmpdir, tag="mixed", exclude_frozen_parameters=exclude_frozen)
        if dist.get_rank() == 0:
            for convert_exclude in (False, True):
                state_dict = get_fp32_state_dict_from_zero_checkpoint(tmpdir,
                                                                      tag="mixed",
                                                                      exclude_frozen_parameters=convert_exclude)
                assert state_dict["empty.weight"].shape == torch.Size([0, HIDDEN])
                assert ("frozen_empty.weight" in state_dict) == (not exclude_frozen and not convert_exclude)
                assert ("frozen_empty.alias_weight" in state_dict) == (not exclude_frozen and not convert_exclude)
        engine.destroy()
        resumed = create_engine()
        assert resumed.load_checkpoint(tmpdir, tag="mixed", load_module_strict=not exclude_frozen)[0] is not None
        assert resumed.module.frozen_empty.weight.shape == torch.Size([0, HIDDEN])
        assert resumed.module.frozen_empty.alias_weight is resumed.module.frozen_empty.weight
        resumed.destroy()


@pytest.mark.parametrize("stage", [0, 1, 2, 3])
class TestCheckpointClientState(DistributedTest):
    world_size = 1

    def test_client_state_key_is_unchanged(self, tmpdir, stage):
        config = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": stage
            },
            "zero_allow_untested_optimizer": True
        }

        def create_engine():
            model = torch.nn.Linear(HIDDEN, HIDDEN)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            return deepspeed.initialize(model=model,
                                        model_parameters=model.parameters(),
                                        optimizer=optimizer,
                                        config=config)[0]

        engine = create_engine()
        loss = engine(torch.randn(1, HIDDEN, device=engine.device)).sum()
        engine.backward(loss)
        engine.step()
        assert engine.save_checkpoint(tmpdir, client_state={"zero3_empty_param_shapes": "user-defined"})
        if stage == 3:
            checkpoint = torch.load(engine._get_ckpt_name(tmpdir, f"global_step{engine.global_steps}"),
                                    map_location="cpu",
                                    weights_only=False)
            assert checkpoint["module"]._metadata[""][ZERO3_EMPTY_PARAM_METADATA] == {"shapes": {}, "trainable": []}
        engine.destroy()
        resumed = create_engine()
        path, client_state = resumed.load_checkpoint(tmpdir)
        assert path is not None
        assert client_state["zero3_empty_param_shapes"] == "user-defined"
        resumed.destroy()
