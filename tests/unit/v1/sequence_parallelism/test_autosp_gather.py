# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import importlib

import pytest
import torch
import torch.nn as nn

import deepspeed.comm as dist
from deepspeed.sequence.autosp_fusion import InternVLFusionAdapter, LlavaFusionAdapter, Qwen2VLFusionAdapter
from deepspeed.sequence.autosp_vit import UlyssesSPViTAttention

_IMAGE_ID = -200
_CONTEXT_ID = 92546
_START_ID = 92545
_END_ID = 92547
_VIS_START_ID = 151652
_VIS_END_ID = 151653


class _IdentityAttn(nn.Module):

    def forward(self, hidden_states, **kwargs):
        return hidden_states


def _mock_sequence_collectives(monkeypatch, shards, rank, peer_grad, dim=1):
    process_group = object()
    calls = []

    def all_gather(outputs, tensor, group=None):
        assert group is process_group
        if tensor.dtype == torch.long:
            assert tensor.item() == shards[rank].shape[1]
            for out, shard in zip(outputs, shards):
                out.fill_(shard.shape[1])
            return

        # A real collective copies data without recording an autograd edge.
        outputs[rank].copy_(tensor.detach())
        for peer, shard in enumerate(shards):
            if peer != rank:
                outputs[peer].zero_()
                slices = [slice(None)] * shard.dim()
                slices[dim] = slice(0, shard.shape[dim])
                outputs[peer][tuple(slices)].copy_(shard.detach())

    def all_reduce(tensor, op=dist.ReduceOp.SUM, group=None):
        assert group is process_group
        assert op == dist.ReduceOp.SUM
        assert peer_grad is not None
        assert tensor.is_contiguous()
        assert tensor.dtype == peer_grad.dtype
        tensor.add_(peer_grad)
        calls.append("all_reduce")

    def reduce_scatter_tensor(output, tensor, op=dist.ReduceOp.SUM, group=None):
        assert group is process_group
        assert op == dist.ReduceOp.SUM
        assert peer_grad is not None
        assert tensor.is_contiguous()
        assert output.is_contiguous()
        assert tensor.dtype == peer_grad.dtype
        assert output.dtype == tensor.dtype
        peer_moved = peer_grad.movedim(dim, 0).contiguous()
        assert tensor.shape == peer_moved.shape
        summed = (tensor + peer_moved).chunk(len(shards), dim=0)[rank]
        assert output.shape == summed.shape
        output.copy_(summed)
        calls.append("reduce_scatter_tensor")

    monkeypatch.setattr(dist, "get_world_size", lambda group=None: len(shards))
    monkeypatch.setattr(dist, "get_rank", lambda group=None: rank)
    monkeypatch.setattr(dist, "all_gather", all_gather)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(dist, "reduce_scatter_tensor", reduce_scatter_tensor)
    return process_group, calls


class TestUlyssesSPViTAttentionGather:

    @pytest.mark.parametrize("lengths", [(3, ), (3, 3), (3, 2)], ids=["single", "even", "uneven"])
    @pytest.mark.parametrize("has_cls_token", [False, True])
    def test_patch_gradients_match_unsharded_attention(self, monkeypatch, lengths, has_cls_token):

        class _MixingAttention(nn.Module):

            def __init__(self):
                super().__init__()
                self.scale = nn.Parameter(torch.tensor(2.0))

            def forward(self, hidden_states):
                context = hidden_states.sum(dim=1, keepdim=True)
                flat = hidden_states.view(-1, hidden_states.size(-1))
                return (self.scale * flat).view_as(hidden_states) + context, context

        cls_len = int(has_cls_token)
        full_input = torch.arange(4 * (sum(lengths) + cls_len), dtype=torch.float32).reshape(2, -1, 2).requires_grad_()
        cls_token = full_input[:, :cls_len]
        input_shards = full_input[:, cls_len:].split(lengths, dim=1)
        reference_attention = _MixingAttention()
        full_output, context = reference_attention(full_input)
        output_shards = full_output[:, cls_len:].split(lengths, dim=1)
        ref_outputs = [torch.cat((full_output[:, :cls_len], shard), dim=1) for shard in output_shards]
        losses = [(rank + 1) * output.sum() for rank, output in enumerate(ref_outputs)]
        local_grads = [
            torch.autograd.grad(loss, (full_input, reference_attention.scale), retain_graph=True) for loss in losses
        ]
        full_grad, = torch.autograd.grad(sum(losses), full_input)
        patch_grads = full_grad[:, cls_len:].split(lengths, dim=1)

        for rank, patches in enumerate(input_shards):
            peer_grad = local_grads[1 - rank][0][:, cls_len:] if len(lengths) == 2 else None
            process_group, calls = _mock_sequence_collectives(monkeypatch, input_shards, rank, peer_grad)
            attention = _MixingAttention()
            wrapper = UlyssesSPViTAttention(attention, process_group, has_cls_token)
            local_input = torch.cat((cls_token.detach(), patches.detach()), dim=1)
            local_input = local_input.transpose(1, 2).contiguous().transpose(1, 2).requires_grad_()
            output, extra = wrapper(local_input)
            torch.testing.assert_close(output, ref_outputs[rank], rtol=0, atol=0)
            torch.testing.assert_close(extra, context, rtol=0, atol=0)
            ((rank + 1) * output.sum()).backward()

            local_input_grad, scale_grad = local_grads[rank]
            assert local_input.grad is not None
            torch.testing.assert_close(local_input.grad[:, cls_len:], patch_grads[rank], rtol=0, atol=0)
            # Each CLS replica is used directly by its rank's attention.
            torch.testing.assert_close(local_input.grad[:, :cls_len], local_input_grad[:, :cls_len], rtol=0, atol=0)
            torch.testing.assert_close(attention.scale.grad, scale_grad, rtol=0, atol=0)
            if len(lengths) == 1:
                assert calls == []
            elif len(set(lengths)) == 1:
                assert calls == ["reduce_scatter_tensor"]
            else:
                assert calls == ["all_reduce"]

    @pytest.mark.parametrize("lengths", [(2, 2), (3, 2)], ids=["even", "uneven"])
    @pytest.mark.parametrize("batch_size", [1, 2])
    @pytest.mark.parametrize("dtype,transpose", [(torch.float32, False), (torch.float16, True),
                                                 (torch.bfloat16, True)])
    def test_backward_preserves_incoming_gradient_and_releases_full_storage(self, monkeypatch, lengths, batch_size,
                                                                            dtype, transpose):

        class _AttentionWithExtra(nn.Module):

            def forward(self, hidden_states):
                extra = hidden_states.transpose(1, 2) if transpose else hidden_states
                return hidden_states, extra

        shards = tuple(torch.zeros(batch_size, length, 3, dtype=dtype) for length in lengths)
        patches = shards[1].clone().requires_grad_()
        peer_grad = torch.full((batch_size, sum(lengths), 3), 2, dtype=dtype)
        process_group, _ = _mock_sequence_collectives(monkeypatch, (shards[0], patches), 1, peer_grad)
        wrapper = UlyssesSPViTAttention(_AttentionWithExtra(), process_group, has_cls_token=False)
        _, extra = wrapper(patches)
        seed = torch.ones(extra.shape, dtype=dtype)
        extra.backward(seed)
        torch.testing.assert_close(seed, torch.ones_like(seed), rtol=0, atol=0)
        torch.testing.assert_close(patches.grad, torch.full_like(patches, 3), rtol=0, atol=0)
        assert patches.grad.untyped_storage().nbytes() == patches.grad.numel() * patches.grad.element_size()

    @pytest.mark.parametrize("lengths", [(2, 2), (3, 2)], ids=["even", "uneven"])
    def test_double_backward_is_rejected(self, monkeypatch, lengths):
        shards = tuple(torch.ones(2, length, 3, dtype=torch.float32) for length in lengths)
        patches = shards[0].clone().requires_grad_()
        peer_grad = torch.ones(2, sum(lengths), 3, dtype=torch.float32)
        process_group, _ = _mock_sequence_collectives(monkeypatch, (patches, shards[1]), 0, peer_grad)
        wrapper = UlyssesSPViTAttention(_IdentityAttn(), process_group, has_cls_token=False)
        output = wrapper(patches)
        first_grad, = torch.autograd.grad((output * output).sum(), patches, create_graph=True)
        with pytest.raises(RuntimeError, match="once_differentiable"):
            first_grad.sum().backward()


@pytest.mark.parametrize(
    "adapter_cls,adapter_kwargs,token_ids",
    [
        (LlavaFusionAdapter, {
            "image_token_id": _IMAGE_ID
        }, [1, _IMAGE_ID, 2, 3]),
        (InternVLFusionAdapter, {
            "image_token_id": _CONTEXT_ID
        }, [_START_ID] + [_CONTEXT_ID] * 4 + [_END_ID, 3]),
        (Qwen2VLFusionAdapter, {
            "vision_start_token_id": _VIS_START_ID,
            "vision_end_token_id": _VIS_END_ID
        }, [_VIS_START_ID, 2, 2, 2, 2, _VIS_END_ID, 3]),
    ],
    ids=["llava", "internvl", "qwen2vl"],
)
@pytest.mark.parametrize("world_size", [1, 2])
def test_fusion_shards_match_unsharded_gradients(monkeypatch, adapter_cls, adapter_kwargs, token_ids, world_size):
    generator = torch.Generator().manual_seed(42)
    visual_features = torch.randint(-4, 5, (2, 4, 3), generator=generator).float().requires_grad_()
    text_embeds = torch.randint(-4, 5, (2, len(token_ids), 2), generator=generator).float().requires_grad_()
    input_ids = torch.tensor([token_ids, token_ids])
    reference_projection = nn.Linear(3, 2)
    with torch.no_grad():
        reference_projection.weight.copy_(torch.tensor([[1.0, 0.5, -0.5], [0.5, -1.0, 2.0]]))
        reference_projection.bias.fill_(0.5)
    projected = reference_projection(visual_features)
    # In the two-rank case, the four visual tokens cross the fused-shard boundary.
    reference = torch.cat((text_embeds[:, :1], projected, text_embeds[:, -2:]), dim=1)
    if world_size == 2:
        reference = torch.cat((reference, torch.zeros_like(text_embeds[:, :1])), dim=1)
    reference_shards = reference.chunk(world_size, dim=1)
    loss_weights = torch.randint(1, 7, reference.shape, generator=generator).chunk(world_size, dim=1)
    reference_losses = [(shard * weights).sum() for shard, weights in zip(reference_shards, loss_weights)]
    visual_grad, *parameter_grads = torch.autograd.grad(sum(reference_losses),
                                                        (visual_features, *reference_projection.parameters()),
                                                        retain_graph=True)
    summed_parameter_grads = [torch.zeros_like(grad) for grad in parameter_grads]
    projected_shards = projected.detach().chunk(world_size, dim=1)

    for rank, visual_shard in enumerate(visual_features.detach().chunk(world_size, dim=1)):
        peer_grad = None
        if world_size == 2:
            peer_grad, = torch.autograd.grad(reference_losses[1 - rank], projected, retain_graph=True)
        text_grad, = torch.autograd.grad(reference_losses[rank], text_embeds, retain_graph=True)
        process_group, calls = _mock_sequence_collectives(monkeypatch, projected_shards, rank, peer_grad)
        projection = nn.Linear(3, 2)
        projection.load_state_dict(reference_projection.state_dict())
        adapter = adapter_cls(projection, process_group, **adapter_kwargs)
        local_visual = visual_shard.clone().requires_grad_()
        local_text = text_embeds.detach().clone().requires_grad_()
        output = adapter(local_visual, local_text, input_ids)
        torch.testing.assert_close(output, reference_shards[rank], rtol=0, atol=0)
        (output * loss_weights[rank]).sum().backward()

        assert local_visual.grad is not None
        torch.testing.assert_close(local_visual.grad, visual_grad.chunk(world_size, dim=1)[rank], rtol=0, atol=0)
        torch.testing.assert_close(local_text.grad, text_grad, rtol=0, atol=0)
        assert calls == (["reduce_scatter_tensor"] if world_size == 2 else [])
        for grad, parameter in zip(summed_parameter_grads, projection.parameters()):
            assert parameter.grad is not None
            grad.add_(parameter.grad)

    for actual, expected in zip(summed_parameter_grads, parameter_grads):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dim", [1, -2])
def test_compiled_all_gather_sequence_reuses_shared_collectives(monkeypatch, dim):
    compiled_ops = importlib.import_module("deepspeed.compile.custom_ops.all_to_all")
    full = torch.arange(24, dtype=torch.float32).reshape(2, 4, 3)
    shards = full.chunk(2, dim=dim)
    peer_grad = torch.full_like(full, 2.0)
    process_group, calls = _mock_sequence_collectives(monkeypatch, shards, 1, peer_grad, dim=dim)
    monkeypatch.setattr(compiled_ops, "is_setup", lambda: True)
    monkeypatch.setattr(compiled_ops, "sp_size", lambda: 2)
    monkeypatch.setattr(compiled_ops, "get_group", lambda gid: process_group)

    local = shards[1].clone().requires_grad_()
    gathered = compiled_ops.all_gather_sequence(local, dim)
    torch.testing.assert_close(gathered, full, rtol=0, atol=0)
    gathered.sum().backward()
    torch.testing.assert_close(local.grad, torch.full_like(local, 3.0), rtol=0, atol=0)
    assert calls == ["reduce_scatter_tensor"]
