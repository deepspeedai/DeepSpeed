# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Regression test for issue #9219.

torch_autocast used to stash enabled/dtype in process-wide globals
(TORCH_AUTOCAST_INITIALIZED / TORCH_AUTOCAST_DTYPE). Once one engine enabled
torch_autocast, other engines created in the same process with torch_autocast
disabled picked up a torch.amp.GradScaler (silently scaling their losses by
65536) and their get_param_comm_dtype flipped from communication_data_type to
per-parameter comm dtypes.

Engines are created in both orders — autocast engine first, then disabled
engines, and the reverse — and the disabled engines must stay clean both at
construction time and while an alternating forward/backward/step loop runs
with the enabled engine alive. During the loop each fp32 disabled engine must
track an independent plain-autograd reference (same seed initialization, same
inputs, Adam with identical hyperparameters): a leaked GradScaler changes the
effective gradient scale by 65536 and a leaked per-param comm dtype changes
the precision of the reduced gradients, so either leak breaks the loss
trajectory comparison.
"""

import pytest
import torch

import deepspeed
from deepspeed.accelerator import get_accelerator
from unit.common import DistributedTest

_STEPS = 3
_PROBE_SEED = 777
# Same seed for every engine model and its plain-torch reference, so the
# reference starts on identical weights without reading any state back out of
# the (possibly partitioned) engine module.
_ENGINE_SEED = 424242


class Tiny(torch.nn.Module):

    def __init__(self, seed=None):
        super().__init__()
        if seed is not None:
            prev = torch.random.get_rng_state()
            torch.manual_seed(seed)
            self.fc = torch.nn.Linear(8, 8)
            torch.random.set_rng_state(prev)
        else:
            self.fc = torch.nn.Linear(8, 8)

    def forward(self, x):
        return self.fc(x).square().mean()


def _autoconfig(**extra):
    config = {
        "train_micro_batch_size_per_gpu": 2,
        "optimizer": {
            "type": "Adam",
            "params": {
                "lr": 1e-3,
                "torch_adam": True,
                # The fp32 references train with torch.optim.Adam
                "adam_w_mode": False
            }
        },
    }
    config.update(extra)
    # The default 5e8-element reduce bucket would allocate ~1.86 GiB of buffer for
    # this 72-element model; size the fixtures to the model.
    config["zero_optimization"]["reduce_bucket_size"] = 1024
    return config


def _autocast_config():
    return {
        "zero_optimization": {
            "stage": 1
        },
        "torch_autocast": {
            "enabled": True,
            "dtype": "float16"
        },
    }


def _make_engine(config):
    model = Tiny(seed=_ENGINE_SEED)
    engine, _, _, _ = deepspeed.initialize(model=model,
                                           model_parameters=model.parameters(),
                                           config=_autoconfig(**config))
    return engine


def _disabled_engine_configs():
    configs = [
        {
            "zero_optimization": {
                "stage": 1
            },
            # fp16 comm on fp32 params: the two branches of get_param_comm_dtype then
            # differ, so a leaked autocast global flipping branches fails the
            # dtype assertion (without it, both branches report fp32).
            "communication_data_type": "fp16"
        },
        {
            "zero_optimization": {
                "stage": 3
            }
        },
    ]
    # bf16 engine init raises on accelerators without bf16 support (pre-Ampere CUDA)
    if get_accelerator().is_bf16_supported():
        configs.append({
            "zero_optimization": {
                "stage": 1
            },
            "bf16": {
                "enabled": True
            },
        })
    return configs


def _step_input(step, engine_idx):
    # Deterministic per (step, engine), so both creation orders and the reference
    # see exactly the same inputs in the same order.
    gen = torch.Generator().manual_seed(step * 1000 + engine_idx)
    return torch.randn(2, 8, generator=gen)


def _train_step(engines, step):
    """One forward/backward/step round for every engine.

    All backwards complete before any step, so every engine's optimizer update
    runs with every other engine (enabled and disabled) alive.
    """
    device = next(engines[0].module.parameters()).device
    for idx, eng in enumerate(engines):
        # bf16 engines hold bf16 parameters; feed each engine inputs in its own dtype
        x = _step_input(step, idx).to(device=device, dtype=next(eng.module.parameters()).dtype)
        eng.backward(eng(x))
    for eng in engines:
        eng.step()


class TestTorchAutocastEngineIsolation(DistributedTest):
    world_size = 1

    @pytest.fixture(autouse=True)
    def _require_fp16(self):
        # The autocast engine and the fp16-communication fixture both need fp16
        if not get_accelerator().is_fp16_supported():
            pytest.skip("fp16 is not supported on this accelerator")

    @staticmethod
    def _check_disabled_engines(engines):
        for eng in engines:
            assert not eng.torch_autocast_enabled()
            # The leak from #9219: gradscaler attached based on process-wide state
            assert eng.optimizer.torch_autocast_gradscaler is None
            assert not eng.optimizer.needs_scaler()
            # A non-autocast engine reduces gradients in communication_data_type for all params
            for p in eng.module.parameters():
                assert eng.optimizer.get_param_comm_dtype(p) == eng.optimizer.communication_data_type
            # The reported silent-leak symptom: disabled engines' losses must pass through
            # unscaled, not be amplified by 65536 by a leaked GradScaler (issue #9219).
            # Derive the loss from a param so it carries autograd history — scale_if_loss only
            # consults the scaler for real losses (maybe_loss_for_backward requires grad_fn).
            p = next(eng.module.parameters())
            loss = p.sum()
            scaled = eng.optimizer.scale_if_loss(loss)
            assert torch.equal(scaled, loss)

    def _train_and_compare(self, enabled, disabled):
        """Alternating training loop with the enabled engine alive.

        The reference is a plain module built from the same seed plus a plain
        torch.optim.Adam with the test config's hyperparameters — the engine
        wraps exactly this optimizer. A leaked GradScaler scales the disabled
        engine's gradients by 65536 for one step and a leaked per-param comm
        dtype changes the reduction precision, so either one pulls the
        engine's trajectory off the reference. Probes read the module forward
        on a fixed input rather than the weights, so partitioned engines
        (ZeRO-3) compare without the test itself gathering any state. bf16
        engines still run every iteration — exercising the real
        backward/step interaction with autograd graphs that are alive — but
        are exempt from the comparison: BF16_Optimizer keeps fp32 master
        weights, which has no plain-torch counterpart to serve as an
        independent reference.
        """
        probe = torch.randn(2, 8, generator=torch.Generator().manual_seed(_PROBE_SEED))
        device = next(enabled.module.parameters()).device

        def engine_probe(eng):
            return eng.module(probe.to(device)).cpu()

        refs = []
        for eng in disabled:
            if next(eng.module.parameters()).dtype != torch.float32:
                continue
            ref_model = Tiny(seed=_ENGINE_SEED)
            ref_opt = torch.optim.Adam(list(ref_model.parameters()), lr=1e-3)
            refs.append((eng, ref_model, ref_opt))

        all_engines = [enabled] + disabled
        # References must start on the same weights as the engines; any drift after
        # this point is attributable to the training path, not construction.
        with torch.no_grad():
            for ref_eng, ref_model, _ in refs:
                assert torch.allclose(engine_probe(ref_eng), ref_model(probe)), "pre-step reference mismatch"
        for step in range(_STEPS):
            _train_step(all_engines, step)
            for ref_eng, ref_model, ref_opt in refs:
                # Mirror the engine's step on the same inputs with plain autograd
                ref_x = _step_input(step, all_engines.index(ref_eng))
                ref_opt.zero_grad()
                ref_model(ref_x).backward()
                ref_opt.step()
            # The engine took this step with the enabled engine alive; it must land
            # where the isolated reference lands.
            with torch.no_grad():
                for ref_eng, ref_model, _ in refs:
                    torch.testing.assert_close(engine_probe(ref_eng), ref_model(probe), rtol=1e-3, atol=1e-5)

    def test_disabled_engines_after_autocast_engine(self):
        enabled = _make_engine(_autocast_config())
        disabled = [_make_engine(config) for config in _disabled_engine_configs()]
        engines = [enabled] + disabled
        try:
            assert enabled.torch_autocast_enabled()
            assert enabled.optimizer.torch_autocast_gradscaler is not None
            self._check_disabled_engines(disabled)
            self._train_and_compare(enabled, disabled)
        finally:
            for eng in engines:
                eng.destroy()

    def test_disabled_engines_before_autocast_engine(self):
        disabled = [_make_engine(config) for config in _disabled_engine_configs()]
        try:
            # Construction-time isolation before any autocast engine exists
            self._check_disabled_engines(disabled)
            enabled = _make_engine(_autocast_config())
            try:
                assert enabled.torch_autocast_enabled()
                assert enabled.optimizer.torch_autocast_gradscaler is not None
                # Construction-time isolation must survive the autocast engine being
                # created later in the process
                self._check_disabled_engines(disabled)
                # Runtime isolation for engines created before the autocast one
                self._train_and_compare(enabled, disabled)
            finally:
                enabled.destroy()
        finally:
            for eng in disabled:
                eng.destroy()


class TestTorchAutocastBF16Optimizer(DistributedTest):
    world_size = 1

    def test_param_comm_dtype_follows_autocast(self):
        # ZeRO-1 with bf16 parameters and fp32 gradient accumulation runs on BF16_Optimizer,
        # which must still see its engine's torch_autocast setting.
        if not get_accelerator().is_bf16_supported():
            pytest.skip("bf16 is not supported on this accelerator")
        engine = _make_engine({
            "zero_optimization": {
                "stage": 1
            },
            "bf16": {
                "enabled": True
            },
            "data_types": {
                "grad_accum_dtype": "fp32"
            },
            "torch_autocast": {
                "enabled": True,
                "dtype": "bfloat16"
            },
        })
        try:
            assert type(engine.optimizer).__name__ == "BF16_Optimizer"
            for p in engine.module.parameters():
                assert engine.optimizer.get_param_comm_dtype(p) == torch.bfloat16
        finally:
            engine.destroy()

    @pytest.mark.parametrize("enabled_first", [True, False])
    def test_disabled_peer_keeps_its_comm_dtype(self, enabled_first):
        # Two BF16_Optimizer engines, autocast on one only: the other must answer with its own
        # communication dtype, in either creation order.
        if not get_accelerator().is_bf16_supported():
            pytest.skip("bf16 is not supported on this accelerator")

        def config(autocast):
            return {
                "zero_optimization": {
                    "stage": 1
                },
                "bf16": {
                    "enabled": True
                },
                "data_types": {
                    "grad_accum_dtype": "fp32"
                },
                # Differs from the bf16 parameters, so a leaked per-parameter dtype cannot pass.
                "communication_data_type": "fp32",
                "torch_autocast": {
                    "enabled": autocast,
                    "dtype": "bfloat16"
                },
            }

        order = [True, False] if enabled_first else [False, True]
        engines = {autocast: _make_engine(config(autocast)) for autocast in order}
        try:
            for autocast, engine in engines.items():
                assert type(engine.optimizer).__name__ == "BF16_Optimizer"
                expected = torch.bfloat16 if autocast else torch.float32
                for p in engine.module.parameters():
                    assert engine.optimizer.get_param_comm_dtype(p) == expected
        finally:
            for engine in engines.values():
                engine.destroy()
