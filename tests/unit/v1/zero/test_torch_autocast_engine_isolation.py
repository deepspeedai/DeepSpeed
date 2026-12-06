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

This test creates an engine in both orders — autocast engine first, then
disabled engines — and asserts the disabled engines' optimizers stay clean.
"""

import torch

import deepspeed
from deepspeed.accelerator import get_accelerator
from unit.common import DistributedTest


class Tiny(torch.nn.Module):

    def __init__(self):
        super().__init__()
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
                "torch_adam": True
            }
        },
    }
    config.update(extra)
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
    model = Tiny()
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
            # differ, so a leaked autocast global flipping to the param dtype fails the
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


class TestTorchAutocastEngineIsolation(DistributedTest):
    world_size = 1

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

    def test_disabled_engines_after_autocast_engine(self):
        enabled = _make_engine(_autocast_config())
        disabled = [_make_engine(config) for config in _disabled_engine_configs()]
        engines = [enabled] + disabled
        try:
            assert enabled.torch_autocast_enabled()
            assert enabled.optimizer.torch_autocast_gradscaler is not None
            self._check_disabled_engines(disabled)
        finally:
            for eng in engines:
                eng.destroy()

    def test_disabled_engines_before_autocast_engine(self):
        disabled = [_make_engine(config) for config in _disabled_engine_configs()]
        enabled = _make_engine(_autocast_config())
        engines = disabled + [enabled]
        try:
            assert enabled.torch_autocast_enabled()
            assert enabled.optimizer.torch_autocast_gradscaler is not None
            # Engine ordering must not flip get_param_comm_dtype on engines created earlier
            self._check_disabled_engines(disabled)
        finally:
            for eng in engines:
                eng.destroy()
