# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""Tensor-parallel GDN weight refresh and training after SegKI rollout."""

import copy
import inspect
from unittest.mock import patch

import pytest
import torch

import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from unit.common import DistributedTest


class TestGdnWeightRefresh(DistributedTest):
    world_size = 2
    requires_cuda_env = False

    def _blocks(self):
        hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
        from deepspeed.module_inject.layers import LinearAllreduce
        from deepspeed.module_inject.segment_ki import apply_segment_ki

        cfg = Qwen3_5TextConfig(hidden_size=32,
                                linear_num_key_heads=4,
                                linear_num_value_heads=4,
                                linear_key_head_dim=8,
                                linear_value_head_dim=8,
                                linear_conv_kernel_dim=4)
        torch.manual_seed(0)
        device = get_accelerator().current_device_name()
        block = hf.Qwen3_5GatedDeltaNet(cfg, layer_idx=0).to(device).eval()
        block.chunk_gated_delta_rule = hf.torch_chunk_gated_delta_rule
        reference = copy.deepcopy(block)
        block.out_proj = LinearAllreduce(block.out_proj, mp_group=dist.get_world_group())

        def causal_conv(x, weight, bias, activation, seq_idx=None):
            y = torch.nn.functional.conv1d(x, weight.unsqueeze(1), bias, padding=weight.size(1) - 1, groups=x.size(1))
            return torch.nn.functional.silu(y[..., :x.size(2)])

        # Exercise the real TP forward using a PyTorch implementation of the optional causal convolution.
        with patch.object(hf, "causal_conv1d_fn", causal_conv), patch.object(hf,
                                                                             "causal_conv1d_update") as decode_conv:
            assert apply_segment_ki(block)["fused_gdn"]["segments_replaced"] == 1
        return block, reference, decode_conv

    def test_refresh_rebuilds_local_convolution_and_projection(self):
        from deepspeed.module_inject.segment_ki import segki_refresh
        block, _, decode_conv = self._blocks()
        x = torch.ones(1, 4, block.in_proj_qkv.in_features, device=block.in_proj_qkv.weight.device)
        with torch.no_grad():
            block.conv1d.weight.fill_(1)
            before = block(x)
            assert torch.count_nonzero(before) > 0
            block.conv1d.weight.zero_()
            segki_refresh(block)
            torch.testing.assert_close(block(x), torch.zeros_like(before), atol=0, rtol=0)

            # Rebuild a nonzero projection cache before changing only the QKV weights.
            block.conv1d.weight.fill_(1)
            segki_refresh(block)
            torch.testing.assert_close(block(x), before)
            block.in_proj_qkv.weight.zero_()
            segki_refresh(block)
            torch.testing.assert_close(block(x), torch.zeros_like(before), atol=0, rtol=0)
        decode_conv.assert_not_called()

    def test_training_after_rollout_matches_uninjected_gdn(self):
        hf = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
        # Newer Transformers wraps the torch reference with optional lower-precision kernels.
        with patch.object(hf, "torch_chunk_gated_delta_rule", inspect.unwrap(hf.torch_chunk_gated_delta_rule)), \
                patch.object(hf, "causal_conv1d_fn", inspect.unwrap(hf.causal_conv1d_fn)):
            self._check_training_after_rollout()

    def _check_training_after_rollout(self):
        from deepspeed.module_inject.segment_ki import segki_refresh
        block, reference, _ = self._blocks()
        x = torch.randn(2, 8, block.in_proj_qkv.in_features, device=block.in_proj_qkv.weight.device)
        names = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "conv1d")
        weights = [getattr(block, name).weight for name in names]
        expected = [getattr(reference, name).weight for name in names]
        optimizer = torch.optim.SGD(weights, lr=0.01)
        baseline = torch.optim.SGD(expected, lr=0.01)

        with torch.no_grad():
            torch.testing.assert_close(block(x), reference(x))
        block.train()
        reference.train()
        for _ in range(2):
            optimizer.zero_grad()
            baseline.zero_grad()
            grad = torch.randn_like(x)
            block(x).backward(grad)
            reference(x).backward(grad)
            # Each TP rank differentiates only its local heads of the replicated weights.
            for name, weight, ref in zip(names, weights, expected):
                assert weight.grad is not None, name
                dist.all_reduce(weight.grad)
                torch.testing.assert_close(weight.grad, ref.grad, atol=1e-5, rtol=1e-4)
            optimizer.step()
            baseline.step()

        segki_refresh(block)
        with torch.no_grad():
            torch.testing.assert_close(block.eval()(x), reference.eval()(x))
