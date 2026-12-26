# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Device-backed regression for the ZeRO-3 IPG bucket stream ordering.

A two-branch model runs the forward of its branches on two CUDA streams, so the gradient hooks of
the backward fill the IPG buckets from two producer streams. The buckets are smaller than the model,
so a backward reduces a full bucket and fills it again; the reduction is delayed, so a fill that
overwrote the buffer before the reduction read it would corrupt the gradients. The resulting
gradient partitions are compared with a plain-torch reference computed from the same weights and
batches.
"""

import pytest
import torch

import deepspeed
from deepspeed.accelerator import get_accelerator
from unit.common import DistributedTest

_HIDDEN_DIM = 32
_NLAYERS = 3
_GAS = 2
_SEED = 1234
_DELAY_CYCLES = 50_000_000


class _TwoBranchModel(torch.nn.Module):

    def __init__(self, hidden_dim, nlayers):
        super().__init__()
        self.branch_a = torch.nn.ModuleList([torch.nn.Linear(hidden_dim, hidden_dim) for _ in range(nlayers)])
        self.branch_b = torch.nn.ModuleList([torch.nn.Linear(hidden_dim, hidden_dim) for _ in range(nlayers)])
        self.stream_a = None
        self.stream_b = None

    @staticmethod
    def _run(layers, x):
        for layer in layers:
            x = torch.relu(layer(x))
        return x

    @classmethod
    def _loss(cls, layers, x, y):
        return ((cls._run(layers, x) - y)**2).mean()

    def forward(self, x, y):
        if self.stream_a is None:
            return self._loss(self.branch_a, x, y) + self._loss(self.branch_b, x, y)
        accelerator = get_accelerator()
        current = accelerator.current_stream()
        self.stream_a.wait_stream(current)
        self.stream_b.wait_stream(current)
        with accelerator.stream(self.stream_a):
            loss_a = self._loss(self.branch_a, x, y)
        with accelerator.stream(self.stream_b):
            loss_b = self._loss(self.branch_b, x, y)
        current.wait_stream(self.stream_a)
        current.wait_stream(self.stream_b)
        return loss_a + loss_b


def _config():
    return {
        "train_batch_size": 2 * _GAS,
        "train_micro_batch_size_per_gpu": 2,
        "gradient_accumulation_steps": _GAS,
        "steps_per_print": 100000,
        "optimizer": {
            "type": "Adam",
            "params": {
                "lr": 1e-3,
                "torch_adam": True
            }
        },
        "zero_force_ds_cpu_optimizer": False,
        "zero_optimization": {
            "stage": 3,
            "contiguous_gradients": True,
            "overlap_comm": True,
            # Below the model's total gradient size (6336 elements): a backward reduces a full
            # bucket and fills it again while the reduction may still be reading it.
            "reduce_bucket_size": 3400,
        },
    }


def _batches(device):
    generator = torch.Generator().manual_seed(99)
    return [(torch.randn(2, _HIDDEN_DIM,
                         generator=generator).to(device), torch.randn(2, _HIDDEN_DIM, generator=generator).to(device))
            for _ in range(_GAS)]


class TestZero3IpgBucketTwoProducerStreams(DistributedTest):
    world_size = 1

    def test_ordered_fills_match_a_plain_reference(self):
        if get_accelerator().device_name() != "cuda":
            pytest.skip("the two-stream delayed-reader regression needs CUDA")

        device = torch.device(get_accelerator().current_device_name())
        batches = _batches(device)

        torch.manual_seed(_SEED)
        reference = _TwoBranchModel(_HIDDEN_DIM, _NLAYERS).to(device)
        for x, y in batches:
            (reference(x, y) / _GAS).backward()
        reference_grads = [p.grad.detach().reshape(-1).clone() for p in reference.parameters()]
        reference.zero_grad(set_to_none=True)

        config = _config()
        with deepspeed.zero.Init(config_dict_or_path=config):
            model = _TwoBranchModel(_HIDDEN_DIM, _NLAYERS)
        stream_a, stream_b = torch.cuda.Stream(), torch.cuda.Stream()
        model.stream_a, model.stream_b = stream_a, stream_b
        engine, optimizer, _, _ = deepspeed.initialize(args=None,
                                                       model=model,
                                                       config=config,
                                                       model_parameters=model.parameters())
        # Both arms must start from the same weights.
        with deepspeed.zero.GatheredParameters(list(model.parameters()), modifier_rank=0):
            with torch.no_grad():
                for source, target in zip(reference.parameters(), model.parameters()):
                    target.data.copy_(source.data)

        # Delay the reduction on the reduce stream, so a fill that does not wait for the reduction
        # to read the bucket is very likely to overwrite the buffer first.
        original_reduce = optimizer._DeepSpeedZeroOptimizer_Stage3__avg_scatter_grads

        def delayed_reduce(params_to_reduce, communication_data_type):
            torch.cuda._sleep(_DELAY_CYCLES)
            return original_reduce(params_to_reduce, communication_data_type)

        optimizer._DeepSpeedZeroOptimizer_Stage3__avg_scatter_grads = delayed_reduce

        producer_streams = []
        original_add = optimizer._add_grad_to_ipg_bucket

        def record_add(param):
            producer_streams.append(torch.cuda.current_stream().cuda_stream)
            return original_add(param)

        optimizer._add_grad_to_ipg_bucket = record_add

        for x, y in batches:
            loss = engine(x, y)
            engine.backward(loss)

        assert {stream_a.cuda_stream, stream_b.cuda_stream} <= set(producer_streams), \
            "the gradient hooks did not run on both producer streams"

        partitions = optimizer.get_fp32_grad_partitions()
        assert set(partitions.keys()) == {0}
        ds_grads = [partitions[0][idx].detach().reshape(-1).cpu() for idx in sorted(partitions[0].keys())]
        assert len(ds_grads) == len(reference_grads)
        for idx, (got, want) in enumerate(zip(ds_grads, reference_grads)):
            torch.testing.assert_close(got,
                                       want.cpu(),
                                       rtol=1e-5,
                                       atol=1e-6,
                                       msg=f"gradient partition {idx} differs from the reference")
        engine.destroy()
