# Copyright (c) The DeepSpeed Contributors
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
Arctic Long Sequence Training (ALST) Tiled compute component tests
"""

from deepspeed.runtime.sequence_parallel.ulysses_sp import TiledMLP, sequence_tiled_compute, TiledFusedLogitsLoss
from deepspeed.accelerator import get_accelerator
from deepspeed.utils import safe_get_full_grad
from torch.nn import Linear, Module
from unit.common import DistributedTest, preferred_dtype
from unit.util import torch_assert_equal, torch_assert_close, CaptureStderr
import deepspeed
import pytest
import torch


def get_grad(param, zero_stage):
    return safe_get_full_grad(param)
    # z1 now has contiguous_gradients enabled by default so `param.grad is None` even under z1
    # if zero_stage == 1:
    #     return param.grad
    # else:
    #     return safe_get_full_grad(param)


class SimpleMLP(Module):

    def __init__(self, hidden_dim):
        super().__init__()
        self.up_proj = Linear(hidden_dim, hidden_dim * 2, bias=False)
        self.down_proj = Linear(hidden_dim * 2, hidden_dim, bias=False)
        self.act = torch.nn.ReLU()

    def forward(self, x):
        return self.down_proj(self.act(self.up_proj(x)))


# save the original implementation to pass through to the tiled computation wrapper
mlp_forward_orig = SimpleMLP.forward


class MyModel(Module):

    def __init__(self, hidden_dim, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size
        # Critical - need to use a stack of at least 2 mlps to validate that the backward of the last mlp sends the correct gradients to the previous mlp in the stack
        self.mlp1 = SimpleMLP(hidden_dim)
        self.mlp2 = SimpleMLP(hidden_dim)
        self.lm_head = torch.nn.Linear(hidden_dim, vocab_size, bias=False)
        self.cross_entropy_loss = torch.nn.CrossEntropyLoss()

    def forward(self, x, y):
        x = self.mlp1(x)
        x = self.mlp2(x)
        logits = self.lm_head(x)
        return self.cross_entropy_loss(logits.view(-1, self.vocab_size), y.view(-1))


def mlp_forward_tiled_mlp(self, x):
    # this tests TiledMLP
    compute_params = [self.down_proj.weight, self.up_proj.weight]
    num_shards = 4

    return TiledMLP.apply(
        mlp_forward_orig,
        self,
        x,
        num_shards,
        compute_params,
    )


def mlp_forward_sequence_tiled_compute(self, x):
    # this tests: sequence_tiled_compute + SequenceTiledCompute - same as TiledMLP but a-non-MLP
    # specific generic implementation of tiled compute

    kwargs_to_shard = dict(x=x)
    kwargs_to_pass = dict(self=self)
    grad_requiring_tensor_key = "x"
    compute_params = [self.down_proj.weight, self.up_proj.weight]
    seqlen = x.shape[1]
    num_shards = 4

    return sequence_tiled_compute(
        mlp_forward_orig,
        seqlen,
        num_shards,
        kwargs_to_shard,
        kwargs_to_pass,
        grad_requiring_tensor_key,
        compute_params,
        output_unshard_dimension=1,  # x
        output_reduction=None,
    )


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("zero_stage", [2, 3])
class TestTiledCompute(DistributedTest):
    world_size = 1

    def test_tiled_mlp(self, zero_stage, batch_size):

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": zero_stage
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3
                }
            },
        }
        dtype = preferred_dtype()
        if dtype == torch.bfloat16:
            config_dict["bf16"] = {"enabled": True}
        elif dtype == torch.float16:
            config_dict["fp16"] = {"enabled": True, "loss_scale": 1.0}

        vocab_size = 10
        seed = 42
        hidden_dim = 128
        bs = batch_size
        seqlen = 125  # use a non 2**n length to test varlen shards (last short)
        torch.manual_seed(seed)
        x = torch.rand((bs, seqlen, hidden_dim), dtype=dtype, requires_grad=True)
        y = torch.empty((bs, seqlen), dtype=torch.long, requires_grad=False).random_(vocab_size)

        # A. Baseline: model with normal MLP
        torch.manual_seed(seed)
        model_a = MyModel(hidden_dim=hidden_dim, vocab_size=vocab_size).to(dtype)
        model_a, _, _, _ = deepspeed.initialize(config=config_dict,
                                                model=model_a,
                                                model_parameters=model_a.parameters())

        x = x.to(model_a.device)
        y = y.to(model_a.device)

        x_a = x.clone().detach().requires_grad_(True)
        y_a = y.clone().detach()

        loss_a = model_a(x_a, y_a)
        model_a.backward(loss_a)
        param_grad_a1 = get_grad(model_a.module.mlp1.up_proj.weight, zero_stage)
        param_grad_a2 = get_grad(model_a.module.mlp2.up_proj.weight, zero_stage)
        x_grad_a = x_a.grad
        assert param_grad_a1 is not None
        assert param_grad_a2 is not None
        assert x_grad_a is not None

        # B. model with tiled MLP using TiledMLP
        torch.manual_seed(seed)
        SimpleMLP.forward = mlp_forward_tiled_mlp
        model_b = MyModel(hidden_dim=hidden_dim, vocab_size=vocab_size).to(dtype)
        model_b, _, _, _ = deepspeed.initialize(config=config_dict,
                                                model=model_b,
                                                model_parameters=model_b.parameters())

        x_b = x.clone().detach().requires_grad_(True)
        y_b = y.clone().detach()
        loss_b = model_b(x_b, y_b)

        with CaptureStderr() as cs:
            model_b.backward(loss_b)
        # see the explanation inside TiledMLP.backward
        assert "grad and param do not obey the gradient layout contract" not in cs.err, f"stride issue: {cs.err}"

        param_grad_b1 = get_grad(model_b.module.mlp1.up_proj.weight, zero_stage)
        param_grad_b2 = get_grad(model_b.module.mlp2.up_proj.weight, zero_stage)
        x_grad_b = x_b.grad
        assert param_grad_b1 is not None
        assert param_grad_b2 is not None
        assert x_grad_b is not None

        torch_assert_equal(loss_a, loss_b)

        # Gradient will not be exactly the same, especially under half-precision. And bf16 is
        # particularly lossy so need to lower tolerance a bit more than the default. Switch to
        # dtype torch.float or even torch.double to see that the diff is tiny - so the math is
        # correct, but accumulation error adds up. Alternatively making hidden_dim bigger makes the
        # divergence much smaller as well.
        torch_assert_close(param_grad_a1, param_grad_b1)  #, rtol=1e-03, atol=1e-04)
        torch_assert_close(param_grad_a2, param_grad_b2)  #, rtol=1e-03, atol=1e-04)
        torch_assert_close(x_grad_a, x_grad_b)

        # C. model with tiled MLP using the generic version of the same via sequence_tiled_compute + SequenceTiledCompute
        torch.manual_seed(seed)
        SimpleMLP.forward = mlp_forward_sequence_tiled_compute
        model_c = MyModel(hidden_dim=hidden_dim, vocab_size=vocab_size).to(dtype)
        model_c, _, _, _ = deepspeed.initialize(config=config_dict,
                                                model=model_c,
                                                model_parameters=model_c.parameters())

        x_c = x.clone().detach().requires_grad_(True)
        y_c = y.clone().detach()
        loss_c = model_c(x_c, y_c)
        with CaptureStderr() as cs:
            model_c.backward(loss_c)

        assert "grad and param do not obey the gradient layout contract" not in cs.err, f"stride issue: {cs.err}"

        param_grad_c1 = get_grad(model_c.module.mlp1.up_proj.weight, zero_stage)
        param_grad_c2 = get_grad(model_c.module.mlp2.up_proj.weight, zero_stage)
        x_grad_c = x_c.grad
        assert param_grad_c1 is not None
        assert param_grad_c2 is not None
        assert x_grad_c is not None

        # see notes for B
        torch_assert_equal(loss_a, loss_c)
        torch_assert_close(param_grad_a1, param_grad_c1)  #, rtol=1e-03, atol=1e-04)
        torch_assert_close(param_grad_a2, param_grad_c2)  #, rtol=1e-03, atol=1e-04)
        torch_assert_close(x_grad_a, x_grad_c)


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("seqlen,shards", [(5, 4), (2, 4), (7, 4), (8, 4)])
@pytest.mark.parametrize("output_reduction", [None, "sum", "mean"])
def test_sequence_tiled_compute_shard_boundaries(batch_size, seqlen, shards, output_reduction):
    # Empty trailing tiles must preserve both gradients and updates relative to untiled computation.
    device = get_accelerator().device_name()
    dtype = torch.float32
    hidden_dim = 8
    torch.manual_seed(42)
    tiled_model = SimpleMLP(hidden_dim).to(device=device, dtype=dtype)
    reference_model = SimpleMLP(hidden_dim).to(device=device, dtype=dtype)
    reference_model.load_state_dict(tiled_model.state_dict())
    tiled_optimizer = torch.optim.SGD(tiled_model.parameters(), lr=0.01)
    reference_optimizer = torch.optim.SGD(reference_model.parameters(), lr=0.01)

    def compute(x, scale, model):
        output = mlp_forward_orig(model, x) * scale
        return output if output_reduction is None else output.sum()

    for _ in range(2):
        tiled_optimizer.zero_grad()
        reference_optimizer.zero_grad()
        x = torch.rand((batch_size, seqlen, hidden_dim), device=device, dtype=dtype, requires_grad=True)
        x_reference = x.detach().clone().requires_grad_(True)
        scale = torch.rand_like(x)

        output = sequence_tiled_compute(
            compute,
            seqlen,
            shards,
            kwargs_to_shard={
                "x": x,
                "scale": scale
            },
            kwargs_to_pass={"model": tiled_model},
            grad_requiring_tensor_key="x",
            compute_params=list(tiled_model.parameters()),
            output_unshard_dimension=1 if output_reduction is None else 0,
            output_reduction=output_reduction,
        )
        expected = mlp_forward_orig(reference_model, x_reference) * scale
        if output_reduction is not None:
            expected = expected.sum()
            if output_reduction == "mean":
                # Averaging per-tile sums divides the full sum by the requested tile count.
                expected = expected / shards

        torch.testing.assert_close(output, expected)
        output.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(x.grad, x_reference.grad)
        for param, reference_param in zip(tiled_model.parameters(), reference_model.parameters()):
            torch.testing.assert_close(param.grad, reference_param.grad)

        tiled_optimizer.step()
        reference_optimizer.step()
        for param, reference_param in zip(tiled_model.parameters(), reference_model.parameters()):
            torch.testing.assert_close(param, reference_param)


@pytest.mark.parametrize("shards", [2, 4])
@pytest.mark.parametrize("layout", ["transposed", "channel_slice"])
class TestTiledMLPInputLayout:
    """
    A caller may hand TiledMLP an activation that is not contiguous: a transposed tensor, or a slice along the
    hidden dimension of a wider one. The backward flattens batch and sequence into one axis, and for these
    layouts that flattening needs a copy, so it must not be expressed as a view.
    """

    def make_input(self, layout, batch_size, seqlen, hidden_dim, dtype):
        if layout == "transposed":
            # [bs, hidden, seqlen] transposed into [bs, seqlen, hidden] keeps the original strides
            source = torch.rand((batch_size, hidden_dim, seqlen), dtype=dtype)
            x = source.transpose(1, 2)
        else:
            # a hidden-dimension slice of a wider activation keeps the wider row stride
            source = torch.rand((batch_size, seqlen, hidden_dim * 2), dtype=dtype)
            x = source[..., :hidden_dim]
        assert not x.is_contiguous(), f"{layout} input is contiguous, so it does not exercise the flattening"
        # detach preserves the strides and makes this a leaf, so x.grad is populated with the same layout
        return x.detach().requires_grad_(True)

    def test_tiled_mlp_accepts_a_non_contiguous_input(self, layout, shards, batch_size=2, seqlen=12, hidden_dim=16):
        dtype = torch.float32
        torch.manual_seed(42)
        mlp = SimpleMLP(hidden_dim).to(dtype)
        compute_params = [mlp.down_proj.weight, mlp.up_proj.weight]

        x_tiled = self.make_input(layout, batch_size, seqlen, hidden_dim, dtype)
        x_reference = x_tiled.clone().detach().requires_grad_(True)

        output_tiled = TiledMLP.apply(mlp_forward_orig, mlp, x_tiled, shards, compute_params)
        output_tiled.sum().backward()
        grads_tiled = [p.grad.clone() for p in compute_params]
        for p in compute_params:
            p.grad = None

        output_reference = mlp_forward_orig(mlp, x_reference)
        output_reference.sum().backward()

        torch_assert_close(output_tiled, output_reference)
        torch_assert_close(x_tiled.grad, x_reference.grad)
        for grad_tiled, param in zip(grads_tiled, compute_params):
            torch_assert_close(grad_tiled, param.grad)


@pytest.mark.parametrize("seqlen,shards,expected_ready", [
    (5, 4, [False, False, True]),
    (8, 4, [False, False, False, True]),
])
def test_tiled_mlp_grad_ready_on_last_chunk(seqlen, shards, expected_ready):
    dtype = torch.float32
    hidden_dim = 8
    torch.manual_seed(42)
    mlp = SimpleMLP(hidden_dim).to(dtype)
    compute_params = [mlp.down_proj.weight, mlp.up_proj.weight]

    # Pin the ds_grad_is_ready contract ZeRO reads in its grad hooks (#9321): when torch.chunk
    # produces fewer than `shards` pieces, the flag must still flip to True on the final piece.
    seen_ready = {p: [] for p in compute_params}
    handles = [
        p.register_hook(lambda _grad, p=p: seen_ready[p].append(getattr(p, "ds_grad_is_ready", None)))
        for p in compute_params
    ]
    try:
        x_tiled = torch.rand((1, seqlen, hidden_dim), dtype=dtype, requires_grad=True)
        x_reference = x_tiled.detach().clone().requires_grad_(True)

        output_tiled = TiledMLP.apply(mlp_forward_orig, mlp, x_tiled, shards, compute_params)
        output_tiled.sum().backward()
        grads_tiled = [p.grad.clone() for p in compute_params]
    finally:
        for handle in handles:
            handle.remove()

    for p in compute_params:
        assert seen_ready[p] == expected_ready
        assert p.ds_grad_is_ready is True
        p.grad = None

    output_reference = mlp_forward_orig(mlp, x_reference)
    output_reference.sum().backward()

    torch_assert_close(output_tiled, output_reference)
    torch_assert_close(x_tiled.grad, x_reference.grad)
    for grad_tiled, param in zip(grads_tiled, compute_params):
        torch_assert_close(grad_tiled, param.grad)


class TestTiledMLPFewerChunksZeRO3(DistributedTest):
    # Regression test for #9321: with batch_size=1 and seqlen=5, TiledMLP asks torch.chunk for
    # 4 shards of 5 rows and gets only 3 pieces ([2, 2, 1]). The ds_grad_is_ready flag must still
    # flip on the final piece or ZeRO never buckets the MLP gradients, so the optimizer step
    # silently leaves those weights stale. Comparing post-step weights against the untiled
    # baseline catches that end to end, which gradient-only checks can mask.
    world_size = 1

    def test_tiled_mlp_fewer_chunks_than_shards(self):
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 3
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-2
                }
            },
        }
        dtype = preferred_dtype()
        if dtype == torch.bfloat16:
            config_dict["bf16"] = {"enabled": True}
        elif dtype == torch.float16:
            config_dict["fp16"] = {"enabled": True, "loss_scale": 1.0}

        vocab_size = 10
        seed = 42
        hidden_dim = 32
        seqlen = 5  # fewer rows than the 4 shards mlp_forward_tiled_mlp requests
        torch.manual_seed(seed)
        x = torch.rand((1, seqlen, hidden_dim), dtype=dtype, requires_grad=True)
        y = torch.empty((1, seqlen), dtype=torch.long, requires_grad=False).random_(vocab_size)

        def run_one_step(tiled):
            torch.manual_seed(seed)
            if tiled:
                SimpleMLP.forward = mlp_forward_tiled_mlp
            try:
                model = MyModel(hidden_dim=hidden_dim, vocab_size=vocab_size).to(dtype)
                model, _, _, _ = deepspeed.initialize(config=config_dict,
                                                      model=model,
                                                      model_parameters=model.parameters())
                x_in = x.to(model.device).clone().detach().requires_grad_(True)
                y_in = y.to(model.device).clone().detach()
                loss = model(x_in, y_in)
                model.backward(loss)
                model.step()
                with deepspeed.zero.GatheredParameters(list(model.module.parameters())):
                    weights = [p.detach().clone() for p in model.module.parameters()]
                return loss, weights
            finally:
                SimpleMLP.forward = mlp_forward_orig

        loss_a, weights_a = run_one_step(tiled=False)
        loss_b, weights_b = run_one_step(tiled=True)

        torch_assert_close(loss_a, loss_b)
        for weight_a, weight_b in zip(weights_a, weights_b):
            torch_assert_close(weight_a, weight_b)


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("zero_stage", [2, 3])
class TestTiledFusedLogitsLoss(DistributedTest):
    world_size = 1

    def test_tiled_fused_logits_loss(self, zero_stage, batch_size):

        def tiled_forward(self, x, y):
            x = self.mlp1(x)
            x = self.mlp2(x)

            def loss_fn(self, x, y):
                logits = self.lm_head(x)
                return self.cross_entropy_loss(logits.view(-1, self.vocab_size), y.view(-1))

            mask = None
            shards = 2
            compute_params = [self.lm_head.weight]
            output_reduction = "mean"
            loss = TiledFusedLogitsLoss.apply(
                loss_fn,
                self,
                x,
                y,
                mask,
                shards,
                compute_params,
                output_reduction,
            )
            return loss

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": zero_stage
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3
                }
            },
        }
        dtype = preferred_dtype()
        if dtype == torch.bfloat16:
            config_dict["bf16"] = {"enabled": True}
        elif dtype == torch.float16:
            config_dict["fp16"] = {"enabled": True, "loss_scale": 1.0}

        vocab_size = 100
        seed = 42
        hidden_dim = 64
        bs = batch_size
        seqlen = 425  # use a non 2**n length to test varlen shards (last short)
        torch.manual_seed(seed)
        x = torch.rand((bs, seqlen, hidden_dim), dtype=dtype, requires_grad=True)
        y = torch.empty((bs, seqlen), dtype=torch.long, requires_grad=False).random_(vocab_size)

        # A. Baseline: model with normal loss
        torch.manual_seed(seed)
        model_a = MyModel(hidden_dim=hidden_dim, vocab_size=vocab_size).to(dtype)
        model_a, _, _, _ = deepspeed.initialize(config=config_dict,
                                                model=model_a,
                                                model_parameters=model_a.parameters())

        x = x.to(model_a.device)
        y = y.to(model_a.device)

        x_a = x.clone().detach().requires_grad_(True)
        y_a = y.clone().detach()

        loss_a = model_a(x_a, y_a)
        model_a.backward(loss_a)
        param_grad_a = get_grad(model_a.module.lm_head.weight, zero_stage)
        x_grad_a = x_a.grad
        assert param_grad_a is not None
        assert x_grad_a is not None

        # B. model with fused tiled logits loss
        torch.manual_seed(seed)
        MyModel.forward_orig = MyModel.forward
        MyModel.forward = tiled_forward
        model_b = MyModel(hidden_dim=hidden_dim, vocab_size=vocab_size).to(dtype)
        model_b, _, _, _ = deepspeed.initialize(config=config_dict,
                                                model=model_b,
                                                model_parameters=model_b.parameters())

        x_b = x.clone().detach().requires_grad_(True)
        y_b = y.clone().detach()
        loss_b = model_b(x_b, y_b)

        with CaptureStderr() as cs:
            model_b.backward(loss_b)
        # see the explanation inside TiledMLP.backward
        assert "grad and param do not obey the gradient layout contract" not in cs.err, f"stride issue: {cs.err}"

        param_grad_b = get_grad(model_b.module.lm_head.weight, zero_stage)
        x_grad_b = x_b.grad
        assert param_grad_b is not None
        assert x_grad_b is not None

        # usually this is an exact match, but on cpu CI this fails.
        torch_assert_close(loss_a, loss_b)

        # Gradient will not be exactly the same, especially under half-precision. And bf16 is
        # particularly lossy so need to lower tolerance a bit more than the default. Switch to
        # dtype torch.float or even torch.double to see that the diff is tiny - so the math is
        # correct, but accumulation error adds up. Alternatively making hidden_dim bigger makes the
        # divergence much smaller as well.
        torch_assert_close(x_grad_a, x_grad_b)
        torch_assert_close(param_grad_a, param_grad_b)  #, rtol=1e-03, atol=1e-04)

        # restore
        MyModel.forward = MyModel.forward_orig


@pytest.mark.parametrize("shards", [2, 4])
class TestTiledFusedLogitsLossInputLayout:
    """
    Same caller contract as TestTiledMLPInputLayout, on the loss. TiledFusedLogitsLoss flattens batch and
    sequence into one axis before sharding, and a transposed activation cannot be flattened by a view.
    """

    def make_model(self, hidden_dim, vocab_size, dtype):
        model = Linear(hidden_dim, vocab_size, bias=False, dtype=dtype)
        torch.nn.init.normal_(model.weight, std=0.02)
        return model

    @staticmethod
    def loss_fn(model, x_shard, y_shard):
        return torch.nn.functional.cross_entropy(model(x_shard), y_shard, reduction="sum")

    def test_transposed_input_matches_a_contiguous_copy(self,
                                                        shards,
                                                        batch_size=2,
                                                        seqlen=12,
                                                        hidden_dim=16,
                                                        vocab_size=32):
        dtype = torch.float32
        torch.manual_seed(0)
        # [bs, hidden, seqlen] transposed into [bs, seqlen, hidden] keeps the original strides
        source = torch.rand((batch_size, hidden_dim, seqlen), dtype=dtype)
        strided = source.transpose(1, 2).detach().requires_grad_(True)
        assert not strided.is_contiguous(), "input is contiguous, so it does not exercise the flattening"
        contiguous = strided.detach().clone().contiguous().requires_grad_(True)
        y = torch.randint(0, vocab_size, (batch_size, seqlen))

        model = self.make_model(hidden_dim, vocab_size, dtype)
        losses, param_grads = [], []
        for x in (strided, contiguous):
            model.zero_grad()
            loss = TiledFusedLogitsLoss.apply(self.loss_fn, model, x, y, None, shards, list(model.parameters()), "sum")
            # The backward scatters into a zeros_like of the same flattened activation, so the
            # gradient path runs through the flatten under test as well as the forward.
            loss.backward()
            losses.append(loss)
            param_grads.append([p.grad.detach().clone() for p in model.parameters()])

        torch_assert_close(losses[0], losses[1])
        torch_assert_close(strided.grad, contiguous.grad)
        for grad_a, grad_b in zip(*param_grads):
            torch_assert_close(grad_a, grad_b)
