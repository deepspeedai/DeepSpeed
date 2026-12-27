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


@pytest.mark.parametrize("use_zero_init", [False, True])
class TestZero3EmptyParameterMultidimensionalTraining(DistributedTest):
    world_size = [1, 2]

    def test_multidimensional_empty_linear_training(self, use_zero_init):

        class Model(EmptyTailModel):

            def __init__(self):
                super().__init__()
                self.empty_input = torch.nn.Linear(0, HIDDEN, bias=False)

            def forward(self, x):
                hidden = self.dense(x)
                return hidden.sum() + self.empty(hidden).sum() + self.empty_input(hidden[..., :0]).sum()

        config = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 3,
                "reduce_bucket_size": 256,
                "stage3_prefetch_bucket_size": 256,
                "enable_sanity_checks": True,
            },
            "zero_allow_untested_optimizer": True,
        }
        if use_zero_init:
            with deepspeed.zero.Init(config_dict_or_path=config):
                model = Model()
        else:
            model = Model()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        engine = deepspeed.initialize(model=model, optimizer=optimizer, config=config)[0]
        try:
            before = model.dense.weight.ds_tensor.detach().clone()
            for _ in range(2):
                x = torch.randn(2, 3, HIDDEN, device=engine.device)
                loss = engine(x)
                assert torch.isfinite(loss)
                engine.backward(loss)
                engine.step()
            assert engine.global_steps == 2
            assert model.empty.weight.shape == (0, HIDDEN)
            assert model.empty_input.weight.shape == (HIDDEN, 0)
            assert not torch.equal(model.dense.weight.ds_tensor, before)
        finally:
            engine.destroy()


@pytest.mark.parametrize("batch_shape,in_features,out_features", [
    ((2, 3), 8, 0),
    ((2, 3), 0, 8),
    ((0, 3), 8, 0),
    ((2, 3), 8, 4),
])
def test_zero3_linear_multidimensional_backward(batch_shape, in_features, out_features):
    from deepspeed.runtime.zero.linear import zero3_linear_wrap

    x = torch.randn((*batch_shape, in_features), requires_grad=True)
    w = torch.randn(out_features, in_features, requires_grad=True)
    x_ref = x.detach().clone().requires_grad_()
    w_ref = w.detach().clone().requires_grad_()
    zero3_linear_wrap(x, w).sum().backward()
    torch.nn.functional.linear(x_ref, w_ref).sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad)
    torch.testing.assert_close(w.grad, w_ref.grad)


def test_empty_parameter_checkpoint_clone_metadata():
    from deepspeed.checkpoint.utils import clone_tensors_for_torch_save

    source = EmptyTailModel().state_dict()
    source._metadata[""][ZERO3_EMPTY_PARAM_METADATA] = {
        "shapes": {
            "empty.weight": torch.Size([0, HIDDEN])
        },
        "trainable": ["empty.weight"],
    }
    cloned = clone_tensors_for_torch_save({"module": source})["module"]
    assert cloned._metadata == source._metadata
    assert cloned._metadata is not source._metadata


class TestZero3EmptyParameterOffload(DistributedTest):
    world_size = 1

    @pytest.mark.parametrize("pin_memory", [False, True])
    def test_lp_params_offload_and_reload(self, pin_memory):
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
        model.frozen = torch.nn.Parameter(torch.randn(2, HIDDEN), requires_grad=False)
        model.excluded = torch.nn.Parameter(torch.randn(2, HIDDEN))
        params = [p for name, p in model.named_parameters() if name != "excluded"]
        optimizer = torch.optim.Adam(params, lr=1e-3)
        engine = deepspeed.initialize(model=model, model_parameters=params, optimizer=optimizer, config=config)[0]
        device = engine.device
        state = OffloadStateTypeEnum.lp_params
        saved = {name: p.ds_tensor.clone() for name, p in model.named_parameters() if hasattr(p, "ds_id")}
        assert get_state_devices(engine, state) == {device}
        engine.offload_states(include=[state], pin_memory=pin_memory)
        assert get_state_devices(engine, state) == {torch.device("cpu")}
        engine.reload_states()
        assert get_state_devices(engine, state) == {device}
        for name, p in model.named_parameters():
            if name in saved:
                torch.testing.assert_close(p.ds_tensor, saved[name])
        loss = engine(torch.randn(1, HIDDEN, device=device, dtype=model.empty.weight.dtype))
        engine.backward(loss)
        engine.step()
        assert engine.global_steps == 1
        assert model.empty.weight.shape == torch.Size([0, HIDDEN])
        assert get_state_devices(engine, OffloadStateTypeEnum.hp_params) == {device}
        assert get_state_devices(engine, OffloadStateTypeEnum.optim_states) == {device}
        engine.destroy()


class TestZero3IndependentPartitionOffload(DistributedTest):
    world_size = 1

    @pytest.mark.parametrize("quantized", [False, True])
    def test_hpz_secondary_partition_offload_and_reload(self, quantized):
        from deepspeed.runtime.zero.utils import QUANT_SCALE_ATTR, is_quantized_partition

        if get_accelerator().device_name() == "cpu":
            pytest.skip("requires an accelerator distinct from CPU")
        if quantized:
            from deepspeed.ops.op_builder import QuantizerBuilder
            if (get_accelerator().device_name() != "cuda"
                    or not deepspeed.ops.__compatible_ops__[QuantizerBuilder.NAME]):
                pytest.skip("requires native CUDA weight quantization")

        class Model(EmptyTailModel):

            def __init__(self):
                super().__init__()
                self.frozen = torch.nn.Linear(HIDDEN, HIDDEN, bias=False)
                self.frozen.requires_grad_(False)
                self.excluded = torch.nn.Parameter(torch.randn(2, HIDDEN))

            def forward(self, x):
                return super().forward(x) + self.frozen(x).sum()

        model = Model()
        params = [p for name, p in model.named_parameters() if name != "excluded"]
        config = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_allow_untested_optimizer": True,
            "zero_optimization": {
                "stage": 3,
                "reduce_bucket_size": 256,
                "stage3_prefetch_bucket_size": 256,
                # The one-rank group still allocates real secondary partitions.
                "zero_hpz_partition_size": 2,
                "zero_quantized_nontrainable_weights": quantized,
            },
        }
        optimizer = torch.optim.Adam(params, lr=1e-3)
        engine = deepspeed.initialize(model=model, model_parameters=params, optimizer=optimizer, config=config)[0]
        frozen = model.frozen.weight

        def active_storage():
            tensors = {}
            for name, param in [("owned", model.dense.weight), ("excluded", model.excluded), ("frozen", frozen)]:
                for kind, tensor in [("primary", param.ds_tensor), ("secondary", param.ds_secondary_tensor)]:
                    if tensor is not None:
                        tensors[name, kind] = tensor
                        if is_quantized_partition(tensor):
                            assert tensor.dtype == torch.int8
                            tensors[name, kind, "scale"] = getattr(tensor, QUANT_SCALE_ATTR)
            return tensors

        try:
            assert all(p.ds_secondary_tensor is not None for p in (model.dense.weight, model.excluded, frozen))
            if quantized:
                assert is_quantized_partition(frozen.ds_tensor)
                assert is_quantized_partition(frozen.ds_secondary_tensor)

            # Alternate pinning while also exercising both blocking modes.
            for pin_memory, non_blocking in [(False, False), (True, False), (False, True), (True, True),
                                             (False, False)]:
                with deepspeed.zero.GatheredParameters([frozen]):
                    gathered_before = frozen.detach().clone()
                # Training invalidates trainable secondary partitions; read
                # the currently active storage rather than retaining stale views.
                tensors = active_storage()
                assert all(t.device == engine.device for t in tensors.values())
                saved = {name: tensor.clone() for name, tensor in tensors.items()}

                engine.offload_states(include=[OffloadStateTypeEnum.lp_params],
                                      pin_memory=pin_memory,
                                      non_blocking=non_blocking)
                get_accelerator().synchronize()
                assert all(t.device.type == "cpu" for t in tensors.values())
                for name, tensor in tensors.items():
                    torch.testing.assert_close(tensor, saved[name].cpu(), rtol=0, atol=0)

                engine.reload_states(non_blocking=non_blocking)
                assert all(t.device == engine.device for t in tensors.values())
                for name, tensor in tensors.items():
                    torch.testing.assert_close(tensor, saved[name], rtol=0, atol=0)
                with deepspeed.zero.GatheredParameters([frozen]):
                    torch.testing.assert_close(frozen, gathered_before, rtol=0, atol=0)

                loss = engine(torch.randn(1, HIDDEN, device=engine.device))
                engine.backward(loss)
                engine.step()
            assert engine.global_steps == 5
        finally:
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

            from deepspeed.compile.backend import _graph_parameter_indices
            dense = model.dense.weight
            empty = model.empty.weight
            z3_partition, indices, parameters = _graph_parameter_indices([dense, empty], zero3=True)
            assert z3_partition
            assert indices == [(0, dense.ds_id, dense.ds_shape)]
            assert parameters.keys() == {dense.ds_id}
            assert _graph_parameter_indices([empty], zero3=True) == (False, [], {})
            stage2_param = torch.nn.Parameter(torch.randn(2, HIDDEN))
            stage2_param.param_id = 42
            assert _graph_parameter_indices([stage2_param]) == (False, [(0, 42, stage2_param.shape)], {})
            with pytest.raises(AssertionError, match="All param inputs"):
                _graph_parameter_indices([empty])
        finally:
            engine.destroy()


class TestZero3EmptyParameterEagerBackend(DistributedTest):
    world_size = 1

    @pytest.mark.parametrize("mixed", [False, True])
    def test_eager_backend_input_gradient(self, monkeypatch, mixed):
        from deepspeed.compile import backend as backend_module
        from deepspeed.compile import util as compile_util
        from deepspeed.compile.config import CompileConfig

        # This regression tests Dynamo/AOTAutograd parameter classification
        # with no communication passes. Native ops are not executed.
        monkeypatch.setattr(backend_module, "register_custom_ops", lambda: None)
        monkeypatch.setattr(compile_util, "get_deepcompile_handle", lambda: None)
        monkeypatch.setattr(backend_module, "next_passes", [])
        native_schema = None
        if not hasattr(torch.ops.dc, "wait_allgather"):
            native_schema = torch.library.Library("dc", "FRAGMENT")
            native_schema.define("wait_allgather(Tensor(a) a, int graph_id, int id) -> Tensor(a)")

        config = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 3,
                "reduce_bucket_size": 256
            },
            "zero_allow_untested_optimizer": True,
        }
        model = EmptyTailModel()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        engine = deepspeed.initialize(model=model, optimizer=optimizer, config=config)[0]

        def empty_only(x, empty):
            return torch.nn.functional.linear(x, empty).sum() + x.square().sum()

        def mixed_parameters(x, empty, dense):
            return torch.nn.functional.linear(x, dense).sum() + torch.nn.functional.linear(x, empty).sum()

        try:
            with deepspeed.zero.GatheredParameters([model.dense.weight]):
                fn = mixed_parameters if mixed else empty_only
                args = [torch.randn(2, HIDDEN, device=engine.device, requires_grad=True), model.empty.weight]
                if mixed:
                    args.append(model.dense.weight)
                refs = [arg.detach().clone().requires_grad_() for arg in args]
                expected = fn(*refs)
                expected.backward()
                backend = backend_module.make_backend("eager", CompileConfig(free_activation=False), zero3=True)
                actual = torch.compile(fn, backend=backend, fullgraph=True)(*args)
                actual.backward()
                torch.testing.assert_close(actual, expected)
                for arg, ref in zip(args, refs):
                    torch.testing.assert_close(arg.grad, ref.grad)
        finally:
            torch._dynamo.reset()
            backend_module.cleanup_compiled_backward_state()
            backend_module.graph_order_with_frame_id.clear()
            backend_module.frames_partitioned.clear()
            backend_module.profiling_results.clear()
            backend_module.param_manager.clear()
            engine.destroy()
            del native_schema


class TestZero3EmptyParameterNativeDeepCompile(DistributedTest):
    world_size = 1

    @pytest.mark.parametrize("split", [False, True])
    def test_native_gather_release_and_step(self, split):
        from deepspeed.compile.backend import profiling_results
        from deepspeed.compile.util import is_deepcompile_supported

        if not is_deepcompile_supported() or not torch.distributed.is_nccl_available():
            pytest.skip("requires CUDA and NCCL for native DeepCompile")

        class Model(EmptyTailModel):

            def forward(self, x):
                hidden = self.dense(x)
                if split:
                    # Capture the ordinary unpartitioned empty parameter in
                    # a separate graph without any ZeRO parameter indices.
                    torch._dynamo.graph_break()
                return hidden.sum() + self.empty(hidden).sum()

        config = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_allow_untested_optimizer": True,
            "zero_optimization": {
                "stage": 3,
                "reduce_bucket_size": 256,
                "stage3_prefetch_bucket_size": 256,
            },
            "compile": {
                "deepcompile": True
            },
        }
        torch.manual_seed(123)
        x = torch.randn(2, HIDDEN, device=get_accelerator().current_device_name())

        def train(compiled):
            torch.manual_seed(456)
            model = Model()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            engine = deepspeed.initialize(model=model, optimizer=optimizer, config=config)[0]
            try:
                if compiled:
                    # Executes the real native register/gather/release/reduce
                    # path while avoiding an additional Inductor kernel build.
                    engine.compile(backend="eager", schedule=[(0, ["zero3_compile"])])
                    assert engine.is_deepcompile_active()
                losses = []
                for _ in range(2):
                    loss = engine(x)
                    losses.append(loss.detach().clone())
                    engine.backward(loss)
                    engine.step()
                assert engine.global_steps == 2
                assert model.empty.weight.shape == (0, HIDDEN)
                assert not hasattr(model.empty.weight, "ds_id")
                if compiled:
                    assert any(model.dense.weight.ds_id in [ds_id for _, ds_id, _ in result.param_indices]
                               for result in profiling_results.values())
                    if split:
                        assert any(not result.param_indices for result in profiling_results.values())
                return losses, model.dense.weight.ds_tensor.detach().clone()
            finally:
                engine.destroy()

        eager_losses, eager_weight = train(False)
        compiled_losses, compiled_weight = train(True)
        torch.testing.assert_close(compiled_losses, eager_losses)
        torch.testing.assert_close(compiled_weight, eager_weight)


class TestZero3LegacyRecordedOptimizerShape(DistributedTest):
    world_size = 1

    def test_legacy_trainable_empty_checkpoint_source_shape(self, tmpdir):
        config = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 3,
                "reduce_bucket_size": 256
            },
            "zero_allow_untested_optimizer": True,
        }

        def create(width):
            model = EmptyTailModel()
            model.empty = torch.nn.Linear(width, 0, bias=False)
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            return deepspeed.initialize(model=model, optimizer=optimizer, config=config)[0]

        source = create(HIDDEN // 2)
        try:
            assert source.save_checkpoint(tmpdir, tag="legacy", exclude_frozen_parameters=True)
            path = source._get_ckpt_name(tmpdir, "legacy")
            legacy = torch.load(path, map_location="cpu", weights_only=False)
            legacy["module"]._metadata[""].pop(ZERO3_EMPTY_PARAM_METADATA)
            legacy["param_shapes"][0]["empty.weight"] = torch.Size([0, HIDDEN // 2])
            torch.save(legacy, path)
        finally:
            source.destroy()

        target = create(HIDDEN)
        try:
            for strict in (True, False):
                with pytest.raises(RuntimeError, match="size mismatch"):
                    target.load_checkpoint(tmpdir, tag="legacy", load_module_only=True, load_module_strict=strict)

            def adapt_shape(src, dst):
                assert src["empty.weight"].shape == (0, HIDDEN // 2)
                src["empty.weight"] = src["empty.weight"].reshape(0, HIDDEN)
                dst.load_state_dict(src)

            assert target.load_checkpoint(tmpdir, tag="legacy", load_module_only=True, custom_load_fn=adapt_shape)[0]
            assert target.module.empty.weight.shape == (0, HIDDEN)
        finally:
            target.destroy()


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
            for strict in (True, False):
                legacy_model = create_engine()
                path, client_state = legacy_model.load_checkpoint(tmpdir, tag=tag, load_module_strict=strict)
                assert path is not None
                assert client_state["zero3_empty_param_shapes"] == {"user": 1}
                assert legacy_model.module.empty.weight.shape == torch.Size([0, HIDDEN])
                train_step(legacy_model)
                assert legacy_model.global_steps == 2
                legacy_model.destroy()

            def adapt_legacy(src, dst):
                for name in ("empty.weight", "empty.alias_weight", "alias_empty.weight", "alias_empty.alias_weight"):
                    expected = [
                        0, HIDDEN
                    ] if not exclude_frozen and (tag == "legacy_recorded" or name == "empty.weight") else [0]
                    assert src[name].shape == torch.Size(expected)
                    src[name] = src[name].reshape(0, HIDDEN)
                dst.load_state_dict(src, strict=True)

            legacy_model = create_engine()
            path, client_state = legacy_model.load_checkpoint(tmpdir, tag=tag, custom_load_fn=adapt_legacy)
            assert path is not None
            assert client_state["zero3_empty_param_shapes"] == {"user": 1}
            assert legacy_model.module.empty.weight.shape == torch.Size([0, HIDDEN])
            legacy_model.destroy()

    def test_native_resume_with_raw_stage_config(self, tmpdir, exclude_frozen):
        config = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": "3"
            },
            "zero_allow_untested_optimizer": True,
        }

        def create_engine():
            model = EmptyTailModel()
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            return deepspeed.initialize(model=model, optimizer=optimizer, config=config)[0]

        engine = create_engine()
        try:
            assert engine.save_checkpoint(tmpdir, tag="quoted", exclude_frozen_parameters=exclude_frozen)
            path = engine._get_ckpt_name(tmpdir, "quoted")
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            assert checkpoint["ds_config"]["zero_optimization"]["stage"] == "3"
            assert engine.save_checkpoint(tmpdir, tag="legacy_path", exclude_frozen_parameters=exclude_frozen)
            legacy_path = engine._get_ckpt_name(tmpdir, "legacy_path")
            legacy = torch.load(legacy_path, map_location="cpu", weights_only=False)
            legacy["module"]._metadata[""].pop(ZERO3_EMPTY_PARAM_METADATA)
            # Old writers could persist a JSON path rather than the parsed configuration.
            legacy["ds_config"] = "old-config.json"
            legacy["module"]["empty.weight"] = legacy["module"]["empty.weight"].reshape(0)
            torch.save(legacy, legacy_path)
        finally:
            engine.destroy()
        dist.barrier()

        for tag in ("quoted", "legacy_path"):
            for strict in (True, False):
                restored = create_engine()
                try:
                    assert restored.load_checkpoint(tmpdir, tag=tag, load_module_strict=strict)[0] is not None
                    assert restored.module.empty.weight.shape == torch.Size([0, HIDDEN])
                finally:
                    restored.destroy()

        def custom_load_fn(src, dst):
            assert src["empty.weight"].shape == torch.Size([0, HIDDEN])
            dst.load_state_dict(src, strict=True)

        restored = create_engine()
        try:
            assert restored.load_checkpoint(tmpdir, tag="quoted", custom_load_fn=custom_load_fn)[0] is not None
        finally:
            restored.destroy()

    def test_native_legacy_zenflow_empty_shape(self, tmpdir, exclude_frozen):
        if exclude_frozen:
            pytest.skip("This regression requires saved frozen parameter shapes")

        class Model(torch.nn.Module):

            def __init__(self, width, reverse):
                super().__init__()
                self.dense = torch.nn.Linear(HIDDEN, HIDDEN, bias=False)
                self.empty = torch.nn.Linear(width, 0, bias=False) if reverse else torch.nn.Linear(
                    0, width, bias=False)

            def forward(self, x):
                return self.dense(x).sum()

        def create_engine(width=HIDDEN, reverse=False, zenflow=True):
            config = {
                "train_micro_batch_size_per_gpu": 1,
                "zero_allow_untested_optimizer": True,
                "zero_optimization": {
                    "stage": 3,
                    "zenflow": {
                        "select_strategy": "step",
                        "select_interval": 1,
                        "update_interval": 1,
                        "full_warm_up_rounds": 5,
                        "topk_ratio": 0.5,
                    },
                },
            }
            if not zenflow:
                config["zero_optimization"].pop("zenflow")
            model = Model(width, reverse)
            return deepspeed.initialize(model=model, optimizer=torch.optim.Adam(model.parameters()), config=config)[0]

        source = create_engine()
        try:
            for tag in ("modern", "modern_path", "legacy", "legacy_path", "legacy_missing_config", "non_zenflow",
                        "non_zenflow_false"):
                assert source.save_checkpoint(tmpdir, tag=tag)
                if tag == "modern":
                    continue
                path = source._get_ckpt_name(tmpdir, tag)
                legacy = torch.load(path, map_location="cpu", weights_only=False)
                if tag == "modern_path":
                    legacy["ds_config"] = "historical-config.json"
                    torch.save(legacy, path)
                    continue
                legacy["module"]._metadata[""].pop(ZERO3_EMPTY_PARAM_METADATA)
                legacy["module"]["empty.weight"] = legacy["module"]["empty.weight"].reshape(0)
                # Historical ZenFlow outside zero.Init recorded the transposed physical shape.
                legacy["frozen_param_shapes"]["empty.weight"] = torch.Size([0, HIDDEN])
                if tag == "non_zenflow":
                    legacy["ds_config"]["zero_optimization"].pop("zenflow")
                elif tag == "non_zenflow_false":
                    legacy["ds_config"]["zero_optimization"]["zenflow"] = False
                elif tag == "legacy_path":
                    legacy["ds_config"] = "historical-config.json"
                elif tag == "legacy_missing_config":
                    legacy.pop("ds_config")
                torch.save(legacy, path)
        finally:
            source.destroy()
        dist.barrier()

        for tag in ("legacy", "legacy_path", "legacy_missing_config", "modern", "modern_path"):
            for strict in (True, False):
                target = create_engine()
                try:
                    assert target.load_checkpoint(tmpdir, tag=tag, load_module_strict=strict)[0] is not None
                    assert target.module.empty.weight.shape == torch.Size([HIDDEN, 0])
                finally:
                    target.destroy()

        for tag, width, reverse, zenflow in (("legacy", HIDDEN // 2, False, True), ("modern", HIDDEN, True, True),
                                             ("non_zenflow", HIDDEN, False,
                                              True), ("non_zenflow_false", HIDDEN, False,
                                                      True), ("legacy", HIDDEN, False,
                                                              False), ("legacy_path", HIDDEN // 2, False, True),
                                             ("legacy_path", HIDDEN, False, False), ("modern_path", HIDDEN, True,
                                                                                     True)):
            target = create_engine(width, reverse, zenflow)
            try:
                with pytest.raises(RuntimeError, match="size mismatch for empty.weight"):
                    target.load_checkpoint(tmpdir, tag=tag)
            finally:
                target.destroy()

        def adapt(src, dst):
            assert src["empty.weight"].shape == torch.Size([0, HIDDEN])
            src["empty.weight"] = src["empty.weight"].reshape(HIDDEN, 0)
            dst.load_state_dict(src, strict=True)

        for tag in ("legacy", "legacy_path", "legacy_missing_config"):
            target = create_engine()
            try:
                assert target.load_checkpoint(tmpdir, tag=tag, custom_load_fn=adapt)[0] is not None
            finally:
                target.destroy()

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

            def __init__(self, tied, tie_unknown_buffer_alias=False):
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
                    if tied or tie_unknown_buffer_alias:
                        self.b_alias = self.a
                    else:
                        self.register_buffer("b_alias", self.b)
                    if tied:
                        self.shared_buffer.register_parameter("value", self.a)
                    else:
                        self.shared_buffer.register_buffer("value", self.b)
                    self.alias_buffer = self.shared_buffer

            def forward(self, x):
                return super().forward(x) + self.b.sum() * 0

        def create_engine(tied, tie_unknown_buffer_alias=False):
            model = AliasModel(tied, tie_unknown_buffer_alias)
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

        if source_kind == "buffer":
            # A legacy checkpoint omits same-module buffer aliases. The old
            # native load accepted these indistinguishable flat placeholders.
            # Modern metadata must not infer the alias shape from the target.
            target = create_engine(False, tie_unknown_buffer_alias=True)
            with pytest.raises(RuntimeError, match="size mismatch for b_alias"):
                target.load_checkpoint(tmpdir, tag="source")
            target.destroy()

            target = create_engine(False, tie_unknown_buffer_alias=True)
            assert target.load_checkpoint(tmpdir, tag="legacy_source")[0] is not None
            assert target.module.b_alias is target.module.a
            assert target.module.b_alias.shape == torch.Size([0, HIDDEN])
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
