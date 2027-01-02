# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed import initialize
import deepspeed.runtime.sequence_parallel.parallel_state_sp as sp_mpu
from deepspeed.runtime.sequence_parallel.ulysses_sp import UlyssesSPAttentionHF
from transformers import AutoModel
from unit.common import DistributedTest, preferred_dtype
from deepspeed.sequence.layer import (DistributedAttention, _SeqAllToAll, _dim_zero_all_to_all_coalesced,
                                      _generate_layout_params, post_all2all, pre_all2all_fun,
                                      register_all_to_all_group, single_all_to_all)
from deepspeed.sequence.fpdt_layer import (_FPDTGPUAttentionImpl_, _FPDTGPUOffloadingAttentionImpl_,
                                           FPDT_InputConstruct, FPDT_Attention, FPDT_LogitsLoss)
from unit.util import skip_on_arch, torch_assert_close
from unit.simple_model import *
from deepspeed.utils import groups
from deepspeed.module_inject.tp_shard import AutoTPMeta, get_shard_size_list
#Use mesh device to create data and sequence parallel group


class TestUlyssesCheckpointLoad(DistributedTest):
    world_size = 2

    def test_load_non_sequence_parallel_checkpoint(self, tmpdir):
        config = {
            "train_batch_size": self.world_size,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3
                }
            },
            "zero_optimization": {
                "stage": 1
            }
        }
        hidden_dim = 4
        source_model = SimpleModel(hidden_dim)
        with torch.no_grad():
            for parameter in source_model.parameters():
                parameter.fill_(1.5)
        expected = {name: tensor.detach().cpu().clone() for name, tensor in source_model.state_dict().items()}
        source_engine, _, _, _ = initialize(model=source_model,
                                            model_parameters=source_model.parameters(),
                                            config=config)

        checkpoint_dir = str(tmpdir)
        tag = "no_sp"
        source_engine.save_checkpoint(checkpoint_dir, tag=tag)
        dist.barrier()

        sp_mpu.initialize_sequence_parallel(self.world_size)
        target_model = SimpleModel(hidden_dim)
        target_engine, _, _, _ = initialize(model=target_model,
                                            model_parameters=target_model.parameters(),
                                            config=config,
                                            mpu=sp_mpu)
        assert target_engine.mp_world_size == 1
        assert target_engine.checkpoint_mp_rank == 0
        assert sp_mpu.get_model_parallel_rank() == dist.get_rank()

        target_engine.load_checkpoint(checkpoint_dir,
                                      tag=tag,
                                      load_module_only=True,
                                      load_optimizer_states=False,
                                      load_lr_scheduler_states=False)

        for name, tensor in target_engine.module.state_dict().items():
            assert torch.equal(tensor.detach().cpu(), expected[name])

        sp_tag = "with_sp"
        target_engine.save_checkpoint(checkpoint_dir, tag=sp_tag)
        dist.barrier()

        resumed_model = SimpleModel(hidden_dim)
        resumed_engine, _, _, _ = initialize(model=resumed_model,
                                             model_parameters=resumed_model.parameters(),
                                             config=config,
                                             mpu=sp_mpu)
        resumed_engine.load_checkpoint(checkpoint_dir, tag=sp_tag)

        for name, tensor in resumed_engine.module.state_dict().items():
            assert torch.equal(tensor.detach().cpu(), expected[name])


class TestUlyssesUtils(DistributedTest):
    world_size = 4

    def test_mesh_device_creation(self) -> None:
        skip_on_arch(min_arch=8)
        model = AutoModel.from_pretrained('bert-base-uncased')
        sp_size = 2
        dp_size = 2
        ds_engine, _, _, _ = initialize(
            model=model,
            config_params={
                "train_batch_size": 8,
                "data_parallel_size": dp_size,
                "sequence_parallel_size": sp_size
            },
        )
        assert ds_engine.seq_parallel_group is not None
        assert ds_engine.data_parallel_group is not None
        assert dist.get_world_size(group=ds_engine.seq_parallel_group) == sp_size
        assert dist.get_world_size(group=ds_engine.data_parallel_group) == dp_size
        assert dist.get_world_size() == sp_size * dp_size


#Sweep b,s,h,d to test all2all consistency
@pytest.mark.parametrize("d0", [2, 4])  #batch or sequence dimension
@pytest.mark.parametrize("d1", [4, 8])  #batch or sequence dimension
@pytest.mark.parametrize("num_heads", [4, 8])
@pytest.mark.parametrize("head_dim", [16, 32])
class TestUlyssesAll2All(DistributedTest):
    world_size = 4

    def test_alltoall_output_consistency(self, d0: int, d1: int, head_dim: int, num_heads: int) -> None:
        skip_on_arch(min_arch=8)
        model = AutoModel.from_pretrained('bert-base-uncased')
        ds_engine, _, _, _ = initialize(model=model, config_params={"train_batch_size": 8}, mesh_param=(2, 2))
        #4D tensor : b,s,h,d or s,b,h,d
        input_tensor = torch.randn(d0, d1, num_heads, head_dim, device=ds_engine.device)
        scatter_idx = 2
        batch_dim_idx = 0
        outputs = []
        seq_dims = [0]  #seq first API
        #TODO: Add support for batch first (that seq_dims=[0,1]) after PR for bs>1 issue with batch first is fixed
        ## See discussion in : https://github.com/deepspeedai/DeepSpeed/issues/5808
        for seq_dim in seq_dims:
            gather_idx = seq_dim
            #first all2all: sequence parallel to head parallel
            s2h_tensor = _SeqAllToAll.apply(ds_engine.seq_parallel_group, input_tensor, scatter_idx, gather_idx,
                                            batch_dim_idx)

            #No op
            # second all2all: head parallel to sequence parallel
            h2s_tensor = _SeqAllToAll.apply(ds_engine.seq_parallel_group, s2h_tensor, gather_idx, scatter_idx,
                                            batch_dim_idx)
            print(
                f'[{dist.get_rank()}] s={seq_dim} input: {input_tensor.shape} s2h: {s2h_tensor.shape} h2s_tensor: {h2s_tensor.shape}'
            )
            outputs.append(h2s_tensor)

        # Check outputs are the same as input
        for i in range(1, len(outputs)):
            assert torch.allclose(input_tensor, outputs[i]), f"Outputs differ for sequence dim {seq_dims[i]}"


def _emulate_all_to_all(shards):
    """CPU stand-in for dist.all_to_all_single: rank i sends chunk j of dim 0 to rank j."""
    seq_world_size = len(shards)
    return [
        torch.cat([shards[src][dst:dst + 1] for src in range(seq_world_size)], dim=0) for dst in range(seq_world_size)
    ]


def _run_layout_all_to_all(scatter_idx, batch_dim_idx, seq_world_size, shards):
    """single_all_to_all's layout math, driven by the emulated all2all above."""
    pre_permute_idx, pre_inp_shape, post_permute_idx, post_res_shape = _generate_layout_params(
        scatter_idx, batch_dim_idx, seq_world_size, shards[0])
    sent = [pre_all2all_fun(pre_permute_idx, pre_inp_shape, shard) for shard in shards]
    post_fun = post_all2all(post_permute_idx, post_res_shape)
    return [post_fun(received) for received in _emulate_all_to_all(sent)]


@pytest.mark.parametrize("batch_dim_idx", [0, 1])
@pytest.mark.parametrize("seq_world_size", [2, 4])
class TestUlyssesAll2AllLayout:
    """_generate_layout_params is a pure function, so the shapes it hands to reshape can be
    checked on CPU without a process group. TestUlyssesAll2All above only runs batch_dim_idx=0
    and TestUlyssesAll2All_odd takes the uneven-head path, so the seq-first (s, b, n, h) layout
    is otherwise never exercised."""

    def _shards(self, batch_dim_idx, seq_world_size):
        local_seq_len, bs, local_num_heads, head_dim = 3, 2, 2, 4
        seq_len = local_seq_len * seq_world_size
        num_heads = local_num_heads * seq_world_size
        seq_dim = 1 if batch_dim_idx == 0 else 0
        full = torch.arange(seq_len * bs * num_heads * head_dim, dtype=torch.float32)
        full = full.reshape(seq_len, bs, num_heads, head_dim)
        if batch_dim_idx == 0:
            full = full.transpose(0, 1).contiguous()
        # sequence parallel: every head, a slice of the sequence.
        seq_parallel = [
            full.narrow(seq_dim, r * local_seq_len, local_seq_len).contiguous() for r in range(seq_world_size)
        ]
        # head parallel: every position, a slice of the heads.
        head_parallel = [
            full.narrow(2, r * local_num_heads, local_num_heads).contiguous() for r in range(seq_world_size)
        ]
        return seq_dim, seq_parallel, head_parallel

    def test_seq_to_head_parallel(self, batch_dim_idx, seq_world_size):
        _, seq_parallel, head_parallel = self._shards(batch_dim_idx, seq_world_size)
        got = _run_layout_all_to_all(2, batch_dim_idx, seq_world_size, seq_parallel)
        for rank, (actual, expected) in enumerate(zip(got, head_parallel)):
            assert torch.equal(actual, expected), f"rank {rank} got {actual.shape}, expected {expected.shape}"

    def test_head_to_seq_parallel(self, batch_dim_idx, seq_world_size):
        seq_dim, seq_parallel, head_parallel = self._shards(batch_dim_idx, seq_world_size)
        got = _run_layout_all_to_all(seq_dim, batch_dim_idx, seq_world_size, head_parallel)
        for rank, (actual, expected) in enumerate(zip(got, seq_parallel)):
            assert torch.equal(actual, expected), f"rank {rank} got {actual.shape}, expected {expected.shape}"


@pytest.mark.parametrize("d0", [2, 4])  #batch or sequence dimension
@pytest.mark.parametrize("d1", [4, 8])  #batch or sequence dimension
@pytest.mark.parametrize("num_heads", [3, 7])
@pytest.mark.parametrize("head_dim", [16])
class TestUlyssesAll2All_odd(DistributedTest):
    world_size = 4

    def test_alltoall_output_consistency(self, d0: int, d1: int, head_dim: int, num_heads: int) -> None:

        data_parallel_size = 2
        seq_parallel_size = self.world_size // data_parallel_size
        skip_on_arch(min_arch=8)

        def seq_batch_heads_hash(d0, d1, h, offset_d0=0, offset_d1=0, offset_h=0):
            d0 += offset_d0
            d1 += offset_d1
            h += offset_h
            return d0 * 10 + h + d1 * 0.1

        hidden_dim = 10
        model = SimpleModel(hidden_dim)
        ds_engine, _, _, _ = initialize(model=model,
                                        config_params={"train_batch_size": 8},
                                        mesh_param=(data_parallel_size, seq_parallel_size))

        scatter_idx = 2
        outputs = []
        inputs = []
        batch_dims = [0, 1]
        seq_dims = [1, 0]

        for idx, seq_dim in enumerate(seq_dims):
            gather_idx = seq_dim
            batch_dim_idx = batch_dims[idx]

            #4D tensor : b,s,h,d or s,b,h,d
            #create a hash tensor from pos_id, head_id, and batch_id
            d0_indices = torch.arange(d0).reshape(-1, 1, 1, 1)
            d1_indices = torch.arange(d1).reshape(1, -1, 1, 1)
            h_indices = torch.arange(num_heads).reshape(1, 1, -1, 1)
            input_tensor = torch.randn(d0, d1, num_heads, head_dim, device=ds_engine.device)
            if batch_dim_idx == 1:  #seq_len_dim : 0(d0)
                input_tensor[:] = seq_batch_heads_hash(d0_indices, d1_indices, h_indices,
                                                       d0 * groups._get_sequence_parallel_rank(), 0)
            elif batch_dim_idx == 0:  #seq_len_dim : 1(d1)
                input_tensor[:] = seq_batch_heads_hash(d0_indices, d1_indices, h_indices, 0,
                                                       d1 * groups._get_sequence_parallel_rank())
            inputs.append(input_tensor)

            ### first all2all: sequence parallel to head parallel
            s2h_tensor = _SeqAllToAll.apply(ds_engine.seq_parallel_group, input_tensor, scatter_idx, gather_idx,
                                            batch_dim_idx, None, None, None, True, num_heads)

            # s2h_tensor check for the first all2all: compare with the expected ground truth
            d0_indices = torch.arange(s2h_tensor.shape[0]).reshape(-1, 1, 1, 1)
            d1_indices = torch.arange(s2h_tensor.shape[1]).reshape(1, -1, 1, 1)
            h_indices = torch.arange(s2h_tensor.shape[2]).reshape(1, 1, -1, 1)
            shard_list = get_shard_size_list(num_heads, groups._get_sequence_parallel_world_size(), AutoTPMeta())
            head_offset = sum(shard_list[:groups._get_sequence_parallel_rank()])
            s2h_truth = torch.zeros_like(s2h_tensor)
            s2h_truth[:] = seq_batch_heads_hash(d0_indices, d1_indices, h_indices, 0, 0, head_offset)

            assert torch.allclose(s2h_truth,
                                  s2h_tensor), f"s2h_tensor differs from the expected for sequence dim: {seq_dim}"
            #No op
            ### second all2all: head parallel to sequence parallel
            # The gather direction cannot read an uneven count off an already-sharded tensor,
            # so this call site supplies it too.
            h2s_tensor = _SeqAllToAll.apply(ds_engine.seq_parallel_group, s2h_tensor, gather_idx, scatter_idx,
                                            batch_dim_idx, None, None, None, True, num_heads)
            print(
                f'[{dist.get_rank()}] s={seq_dim} input: {input_tensor.shape} s2h: {s2h_tensor.shape} h2s_tensor: {h2s_tensor.shape}'
            )
            outputs.append(h2s_tensor)

        # Check outputs for the second all2all
        for i in range(0, len(outputs)):
            assert torch.allclose(inputs[i],
                                  outputs[i]), f"[{dist.get_rank()}]Outputs differ for sequence dim {seq_dims[i]}"


@pytest.mark.parametrize("d0", [4, 1])  #batch dimension
@pytest.mark.parametrize("d1", [2048, 8192])  #sequence dimension
@pytest.mark.parametrize("chunk_size", [128, 256])  #size of chunk
@pytest.mark.parametrize("num_heads", [8, 4])
@pytest.mark.parametrize("head_dim", [32])
class TestFPDTAttention(DistributedTest):

    def test_FPDT_attention_offloading_output_consistency(self, d0: int, d1: int, chunk_size: int, head_dim: int,
                                                          num_heads: int) -> None:
        skip_on_arch(min_arch=8)
        world_size = 2

        try:
            from flash_attn.flash_attn_interface import _flash_attn_forward, _flash_attn_backward
        except ImportError:
            _flash_attn_forward = None
            _flash_attn_backward = None

        if _flash_attn_forward is None or _flash_attn_backward is None:
            pytest.skip("Flash Attention is not available.")

        model = AutoModel.from_pretrained('bert-base-uncased')
        ds_engine, _, _, _ = initialize(
            model=model,
            config_params={
                "train_batch_size": 8,
                "data_parallel_size": 1,
                "sequence_parallel_size": world_size
            },
        )
        #3D tensor : l, b, d
        dim = head_dim * num_heads

        seed = 42
        torch.manual_seed(seed)
        get_accelerator().manual_seed_all(seed)

        input_tensor = torch.randn(d1, d0, dim, device=ds_engine.device, dtype=torch.half)  # l, b, d
        spg = ds_engine.seq_parallel_group

        dist.broadcast(input_tensor, src=0, group=spg)

        class args:

            def __init__(self):
                self.ds_sequence_parallel_fpdt_chunk_size = chunk_size

        fpdt_input_tensor = FPDT_InputConstruct(input_tensor.permute(1, 0, 2), None, None, None, None, args(),
                                                world_size, dist.get_rank()).generate()[0].permute(1, 0, 2)

        if dist.get_rank() == 0:
            qkv_linear_weight = torch.nn.Parameter(
                torch.empty(dim + 2 * dim, dim, device=dist.get_rank(), dtype=torch.half))
            torch.nn.init.normal_(qkv_linear_weight, mean=0.0, std=0.02)

            qkv_linear_bias = torch.nn.Parameter(torch.empty(dim + 2 * dim, device=dist.get_rank(), dtype=torch.half))
            torch.nn.init.normal_(qkv_linear_bias, mean=0.0, std=0.02)
        else:
            qkv_linear_weight = torch.nn.Parameter(
                torch.empty(dim + 2 * dim, dim, device=dist.get_rank(), dtype=torch.half))
            qkv_linear_bias = torch.nn.Parameter(torch.empty(dim + 2 * dim, device=dist.get_rank(), dtype=torch.half))

        dist.broadcast(qkv_linear_weight, src=0, group=spg)
        dist.broadcast(qkv_linear_bias, src=0, group=spg)

        num_chunks_attn = fpdt_input_tensor.shape[0] * dist.get_world_size(spg) // chunk_size
        fpdt_output = _FPDTGPUOffloadingAttentionImpl_.apply(fpdt_input_tensor, None, None, None, spg, 2, 0, dim, dim,
                                                             head_dim, dim, qkv_linear_weight, qkv_linear_bias, 0,
                                                             num_chunks_attn, True)

        # baseline
        qkv = torch.matmul(input_tensor, qkv_linear_weight.t()) + qkv_linear_bias
        q = qkv[:, :, :dim].contiguous().reshape(qkv.shape[0], qkv.shape[1], -1, head_dim).permute(1, 2, 0,
                                                                                                   3).contiguous()
        k = qkv[:, :, dim:dim * 2].contiguous().reshape(qkv.shape[0], qkv.shape[1], -1,
                                                        head_dim).permute(1, 2, 0, 3).contiguous()
        v = qkv[:, :, dim * 2:dim * 3].contiguous().reshape(qkv.shape[0], qkv.shape[1], -1,
                                                            head_dim).permute(1, 2, 0,
                                                                              3).contiguous()  # b, nhead, l, d

        scores = torch.matmul(q, k.transpose(-2, -1)) / torch.sqrt(torch.tensor(dim, dtype=torch.half))

        causal_mask = torch.triu(torch.ones(d1, d1, device=ds_engine.device), diagonal=1).bool()
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
        scores = scores.masked_fill(causal_mask, float('-inf'))
        attn_weights = F.softmax(scores, dim=-1)
        output = torch.matmul(attn_weights, v).permute(0, 2, 1, 3)

        baseline_output_shuffled = FPDT_InputConstruct(output, None, None, None, None, args(), world_size,
                                                       dist.get_rank()).generate()[0]  # b, l, n, d

        assert torch.allclose(
            fpdt_output, baseline_output_shuffled, rtol=0.01, atol=0.1
        ), f"rank {dist.get_rank()}, sp size: {dist.get_world_size(spg)}, input_tensor: {input_tensor.shape}, fpdt_input_tensor: {fpdt_input_tensor.shape}, fpdt_output: {fpdt_output.shape},            baseline_output_shuffled: {baseline_output_shuffled.shape},{torch.max(torch.abs(fpdt_output - baseline_output_shuffled))}"


@pytest.mark.parametrize('length', [24, 19, 3])
@pytest.mark.parametrize('offload', [False, True])
class TestFPDTPadding(DistributedTest):
    world_size = 2

    def test_padding_matches_unpadded_reference(self, length, offload):
        skip_on_arch(min_arch=8)
        try:
            from flash_attn.flash_attn_interface import _flash_attn_forward, _flash_attn_backward
        except ImportError:
            _flash_attn_forward = None
            _flash_attn_backward = None
        if _flash_attn_forward is None or _flash_attn_backward is None:
            pytest.skip("Flash Attention is not available.")

        chunk, width, heads, head_dim, vocab = 8, 64, 2, 32, 23
        device = get_accelerator().current_device_name()
        group = dist.get_world_group()
        size, rank = dist.get_world_size(group), dist.get_rank(group)
        generator = torch.Generator().manual_seed(41)

        def random_tensor(shape, scale):
            return (torch.randn(shape, generator=generator) * scale).to(device=device, dtype=torch.half)

        inputs = random_tensor((2, length, width), 0.3)
        weight = random_tensor((3 * width, width), 0.5 / width**0.5)
        bias = random_tensor((3 * width, ), 0.02)
        head = random_tensor((vocab, width), 0.5 / width**0.5)
        labels = torch.randint(vocab, (2, length), generator=generator).to(device)
        weights = (torch.arange(2 * length, device=device).reshape(2, length) % 5).float() / 4
        config = SimpleNamespace(ds_sequence_parallel_fpdt_chunk_size=chunk,
                                 kv_channels=head_dim,
                                 num_attention_heads=heads,
                                 num_key_value_heads=heads,
                                 hidden_size=width,
                                 attention_dropout=0.0)

        # Independent ordinary global causal attention; the head/loss rounding
        # follows FPDT's legitimate fp16 matmul -> float softmax().log() recipe.
        ref_x, ref_w, ref_b, ref_head = (t.clone().requires_grad_() for t in (inputs, weight, bias, head))
        q, k, v = (ref_x @ ref_w.t() + ref_b).chunk(3, dim=-1)
        q, k, v = (t.reshape(2, length, heads, head_dim).transpose(1, 2).float() for t in (q, k, v))
        scores = (q @ k.transpose(-2, -1)) / head_dim**0.5
        causal = torch.ones(length, length, device=device, dtype=torch.bool).tril()
        probabilities = scores.masked_fill(~causal, float('-inf')).softmax(-1)
        ref_output = (probabilities @ v).transpose(1, 2).reshape(2, length, width).half()
        logits = (ref_output @ ref_head.t()).float()
        losses = F.nll_loss(logits.softmax(-1).log().reshape(-1, vocab), labels.reshape(-1), reduction='none')
        ref_loss = (losses.reshape_as(weights) * weights).sum() / weights.sum()
        ref_loss.backward()

        def compare(actual, expected):
            # Normalize small gradients so a broad absolute tolerance cannot
            # hide their loss; the floor covers fp16 noise in the zero key bias.
            actual, expected = actual.detach().float(), expected.detach().float()
            if expected.numel():
                scale = expected.abs().max().clamp_min(2e-4)
                torch.testing.assert_close(actual / scale, expected / scale, atol=0.01, rtol=0.01)

        # Verify these tolerances reject lost or doubled meaningful parameter gradients.
        for grad in (*ref_w.grad.chunk(3), ref_head.grad):
            for incorrect in (torch.zeros_like(grad), 2 * grad):
                with pytest.raises(AssertionError):
                    compare(incorrect, grad)

        padded_length = ((length + chunk - 1) // chunk) * chunk
        padding = padded_length - length
        indices = torch.tensor([i for i in range(padded_length) if (i % chunk) // (chunk // size) == rank],
                               device=device)
        valid = indices < length
        expected = (ref_output[:, indices[valid]], ref_x.grad[:, indices[valid]], *ref_w.grad.chunk(3),
                    *ref_b.grad.chunk(3), ref_head.grad)
        baseline = None
        modes = ('aligned', ) if padding == 0 else ('auto', 'explicit', 'perturbed')
        for mode in modes:
            x, y, mask = inputs, labels, weights
            if mode in ('explicit', 'perturbed'):
                pad_x = inputs.new_full((2, padding, width), 0.75 if mode == 'perturbed' else 0)
                pad_y = labels.new_full((2, padding), vocab - 1 if mode == 'perturbed' else 0)
                x = torch.cat((inputs, pad_x), dim=1)
                y = torch.cat((labels, pad_y), dim=1)
                mask = torch.cat((weights, weights.new_zeros((2, padding))), dim=1)
            local, local_labels, global_weights, _, _ = FPDT_InputConstruct(x, y, mask, None, None, config, size,
                                                                            rank).generate()
            local = local.transpose(0, 1).contiguous().detach().requires_grad_()
            w, b, h = (t.clone().requires_grad_() for t in (weight, bias, head))
            attention = FPDT_Attention(config,
                                       w,
                                       b,
                                       torch.eye(width, device=device, dtype=torch.half),
                                       inputs.new_zeros(width),
                                       group,
                                       gather_idx=1,
                                       scatter_idx=2,
                                       return_bias=False,
                                       chunk_size=chunk)
            output, _ = attention(local, None, None, None, cpu_offloading=offload)
            pending = [output.grad_fn]
            while pending:
                backend = pending.pop()
                if type(backend).__name__.startswith('_FPDTGPU'):
                    break
                if backend is not None:
                    pending.extend(child for child, _ in backend.next_functions)
            else:
                pytest.fail('FPDT attention backend was not selected')
            uses_offload = offload and padded_length > chunk
            implementation = _FPDTGPUOffloadingAttentionImpl_ if uses_offload else _FPDTGPUAttentionImpl_
            assert type(backend).__name__ == implementation.__name__ + 'Backward'
            if uses_offload:
                assert all(t.cpu_chunk.device.type == 'cpu' for t in backend.global_q)
                assert any(t.gpu_chunk is None for t in backend.global_q)
            losses = FPDT_LogitsLoss.apply(output, local_labels, h, rank, size, group, padded_length // chunk)
            # A rank can own no real tokens. Normalize by SP-global weight, never local weight.
            loss = (losses * global_weights.t()).sum() / global_weights.sum()
            loss.backward()
            grads = [t.grad.float() for t in (w, b, h)]
            for grad in grads:
                dist.all_reduce(grad, op=dist.ReduceOp.SUM, group=group)
            actual = (output.transpose(0, 1)[:, valid], local.grad.transpose(0, 1)[:, valid], *grads[0].chunk(3),
                      *grads[1].chunk(3), grads[2])
            for value, reference in zip(actual, expected):
                assert value.shape == reference.shape
                compare(value, reference)
            torch.testing.assert_close(loss, ref_loss, atol=1e-5, rtol=1e-4)
            assert torch.count_nonzero(local.grad[~valid]) == 0
            values = tuple(t.detach().float() for t in (*actual, loss))
            if baseline is not None:
                for value, previous in zip(values, baseline):
                    torch.testing.assert_close(value, previous, atol=2e-7, rtol=1e-3)
            baseline = values


@pytest.mark.parametrize("num_kv_heads", [2, 4, 8])
class TestFPDTAttentionGQABackward(DistributedTest):
    """The non-offloading FPDT attention must produce K/V gradients shaped like K/V, not Q, under GQA."""
    world_size = 2

    def test_gqa_backward_matches_reference(self, num_kv_heads: int) -> None:
        skip_on_arch(min_arch=8)

        try:
            from flash_attn.flash_attn_interface import _flash_attn_forward, _flash_attn_backward
        except ImportError:
            _flash_attn_forward = None
            _flash_attn_backward = None

        if _flash_attn_forward is None or _flash_attn_backward is None:
            pytest.skip("Flash Attention is not available.")

        batch_size, seq_len, chunk_size = 2, 512, 128
        num_heads, head_dim = 8, 32
        dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        qkv_dim = dim + 2 * kv_dim

        ds_engine, _, _, _ = initialize(
            model=SimpleModel(4),
            config_params={
                "train_batch_size": 8,
                "data_parallel_size": 1,
                "sequence_parallel_size": self.world_size
            },
        )
        spg = ds_engine.seq_parallel_group
        sp_size = dist.get_world_size(spg)
        device = ds_engine.device

        torch.manual_seed(42)
        get_accelerator().manual_seed_all(42)
        input_tensor = torch.randn(seq_len, batch_size, dim, device=device, dtype=torch.half)  # l, b, d
        qkv_linear_weight = torch.randn(qkv_dim, dim, device=device, dtype=torch.half) * 0.02
        qkv_linear_bias = torch.randn(qkv_dim, device=device, dtype=torch.half) * 0.02
        grad_output = torch.randn(batch_size, seq_len, num_heads, head_dim, device=device, dtype=torch.half)
        for tensor in (input_tensor, qkv_linear_weight, qkv_linear_bias, grad_output):
            dist.broadcast(tensor, src=0, group=spg)

        class args:
            ds_sequence_parallel_fpdt_chunk_size = chunk_size

        def shard(tensor_bld):
            return FPDT_InputConstruct(tensor_bld, None, None, None, None, args(), sp_size,
                                       dist.get_rank(spg)).generate()[0]

        fpdt_input = shard(input_tensor.permute(1, 0, 2)).permute(1, 0, 2).contiguous().requires_grad_()
        fpdt_weight = qkv_linear_weight.clone().requires_grad_()
        fpdt_bias = qkv_linear_bias.clone().requires_grad_()
        num_chunks = fpdt_input.shape[0] * sp_size // chunk_size

        fpdt_output = _FPDTGPUAttentionImpl_.apply(fpdt_input, None, None, None, spg, 2, 0, dim, dim, head_dim, kv_dim,
                                                   fpdt_weight, fpdt_bias, 0, num_chunks, False)
        fpdt_output.backward(shard(grad_output))
        dist.all_reduce(fpdt_weight.grad, group=spg)
        dist.all_reduce(fpdt_bias.grad, group=spg)

        # Reference: full-sequence causal GQA attention in fp32.
        ref_input = input_tensor.float().requires_grad_()
        ref_weight = qkv_linear_weight.float().requires_grad_()
        ref_bias = qkv_linear_bias.float().requires_grad_()
        qkv = torch.matmul(ref_input, ref_weight.t()) + ref_bias

        def heads(x):
            return x.reshape(seq_len, batch_size, -1, head_dim).permute(1, 2, 0, 3)  # b, n, l, d

        q = heads(qkv[:, :, :dim])
        k = heads(qkv[:, :, dim:dim + kv_dim]).repeat_interleave(num_heads // num_kv_heads, dim=1)
        v = heads(qkv[:, :, dim + kv_dim:]).repeat_interleave(num_heads // num_kv_heads, dim=1)
        ref_output = F.scaled_dot_product_attention(q, k, v, is_causal=True).permute(0, 2, 1, 3)  # b, l, n, d
        ref_output.backward(grad_output.float())

        def assert_close(actual, expected, name):
            actual, expected = actual.float(), expected.float()
            assert torch.allclose(actual, expected, rtol=0.05, atol=0.05), (
                f"rank {dist.get_rank()} {name} mismatch: max diff {torch.max(torch.abs(actual - expected))}")

        assert_close(fpdt_output, shard(ref_output), "output")
        assert_close(fpdt_input.grad, shard(ref_input.grad.permute(1, 0, 2)).permute(1, 0, 2), "input grad")
        assert_close(fpdt_weight.grad, ref_weight.grad, "qkv weight grad")
        assert_close(fpdt_bias.grad, ref_bias.grad, "qkv bias grad")


@pytest.mark.parametrize("sp_size", [2])
class TestUlyssesLossBackward(DistributedTest):
    world_size = 4

    def test_sp_loss_backward_stability(self, sp_size: int) -> None:
        """
        Regression test for Issue #7672.
        Verifies that using all_reduce for loss aggregation is stable
        when sequence_parallel_size < world_size, preventing IndexError.
        """
        skip_on_arch(min_arch=8)

        # Setup
        dp_size = self.world_size // sp_size
        model = SimpleModel(4)
        ds_engine, _, _, _ = initialize(
            model=model,
            config_params={
                "train_batch_size": 8,
                "data_parallel_size": dp_size,
                "sequence_parallel_size": sp_size
            },
        )

        sp_group = ds_engine.seq_parallel_group

        # Simulate Loss on each rank
        rank = dist.get_rank()
        local_loss = torch.tensor(float(rank + 1), device=ds_engine.device, requires_grad=True)
        local_weight = torch.tensor(1.0, device=ds_engine.device)

        # Numerator: Weighted Loss summation
        weighted_loss = local_loss * local_weight
        dist.all_reduce(weighted_loss, op=dist.ReduceOp.SUM, group=sp_group)

        # B. Denominator: Sum of total weights
        total_weight = local_weight.clone()
        dist.all_reduce(total_weight, op=dist.ReduceOp.SUM, group=sp_group)

        # C. Calculate the final loss
        dist_loss = weighted_loss / total_weight

        # Backward Pass verification
        try:
            dist_loss.backward()
        except IndexError as e:
            pytest.fail(f"Backward crashed with IndexError: {e}")

        # Verify Gradients
        # Loss = (L1*1 + L2*1) / 2 = 0.5*L1 + 0.5*L2
        expected_grad = 0.5
        assert torch.allclose(local_loss.grad, torch.tensor(expected_grad, device=ds_engine.device)), \
            f"Gradient mismatch! Expected {expected_grad}, got {local_loss.grad}"


class _RecordingAttention(torch.nn.Module):
    """Stands in for the local attention and records the head shard it was handed."""

    def __init__(self):
        super().__init__()
        self.head_ids = None

    def forward(self, query, key, value, *args, **kwargs):
        # Each head carries its own global index, so the shard is readable off the tensor.
        self.head_ids = sorted({int(v) for v in query[0, 0, :, 0].tolist()})
        # Fold the query heads onto the kv width the way GQA groups them, so the output is the
        # shape the reverse all-to-all expects and all three inputs carry a gradient.
        group_size = query.shape[2] // value.shape[2]
        grouped_query = query.view(*query.shape[:2], value.shape[2], group_size, query.shape[3]).mean(dim=3)
        return grouped_query + key + value


class TestUlyssesKVHeadCount(DistributedTest):
    """The count the uneven all-to-all splits against is threaded per call (#8291).

    It used to sit in a process-wide slot memoized on the first uneven all-to-all, so the first
    model to take that path decided how every later one was sharded.
    """
    world_size = 2
    LOCAL_SEQ = 4
    HEAD_DIM = 8

    def _sequence_parallel_group(self):
        groups.mesh_device = dist.initialize_mesh_device((1, self.world_size), ("data_parallel", "sequence_parallel"))
        return groups.mesh_device.get_group(mesh_dim="sequence_parallel")

    def _tagged(self, num_heads, batch_dim_idx=0):
        device = get_accelerator().current_device_name()
        shape = (1, self.LOCAL_SEQ) if batch_dim_idx == 0 else (self.LOCAL_SEQ, 1)
        tensor = torch.zeros(*shape, num_heads, self.HEAD_DIM, device=device, requires_grad=True)
        with torch.no_grad():
            tensor[:] = torch.arange(num_heads, device=device).view(1, 1, -1, 1).float()
        return tensor

    def _run(self, attn, num_heads, num_kv_heads=None):
        """One forward + backward; returns the query head ids this rank received."""
        query = self._tagged(num_heads)
        key = self._tagged(num_kv_heads if num_kv_heads is not None else num_heads)
        output = attn(query, key, key.clone(), 0)
        output.sum().backward()
        return attn.local_attn.head_ids

    def test_second_model_does_not_reshard_the_first(self):
        # 3 heads over 2 ranks is uneven ([2, 1]) and so is 5 ([3, 2]). The two splits are
        # distinguishable, so a shared count shows up as one model taking the other's.
        sp_group = self._sequence_parallel_group()
        rank = dist.get_rank(group=sp_group)

        teacher = DistributedAttention(_RecordingAttention(), sp_group, scatter_idx=2, gather_idx=1)
        student = DistributedAttention(_RecordingAttention(), sp_group, scatter_idx=2, gather_idx=1)
        expected_teacher = [[0, 1], [2]][rank]

        assert self._run(teacher, 3) == expected_teacher
        assert self._run(student, 5) == [[0, 1, 2], [3, 4]][rank]
        assert self._run(teacher, 3) == expected_teacher

    @pytest.mark.parametrize("batch_dim_idx", [0, 1])
    def test_gqa_partitions_by_kv_groups(self, batch_dim_idx):
        # Q=6 / KV=3 over 2 ranks. 6 divides evenly, but a query head has to stay on the rank
        # holding its KV head, so the split follows the KV groups [2, 1] and Q becomes [4, 2].
        sp_group = self._sequence_parallel_group()
        rank = dist.get_rank(group=sp_group)

        gather_idx = 1 if batch_dim_idx == 0 else 0
        attn = DistributedAttention(_RecordingAttention(), sp_group, scatter_idx=2, gather_idx=gather_idx)
        query = self._tagged(6, batch_dim_idx)
        key = self._tagged(3, batch_dim_idx)
        value = self._tagged(3, batch_dim_idx)

        output = attn(query, key, value, batch_dim_idx)
        output.sum().backward()

        assert attn.local_attn.head_ids == [[0, 1, 2, 3], [4, 5]][rank]
        for tensor in (query, key, value):
            assert tensor.grad is not None and torch.isfinite(tensor.grad).all()

    def test_fewer_kv_heads_than_ranks_is_rejected_before_the_collective(self):
        # 1 KV head over 2 ranks leaves rank 1 with nothing to attend over. Both ranks have to
        # reject it together: one of them raising inside the all-to-all hangs the other.
        sp_group = self._sequence_parallel_group()

        attn = DistributedAttention(_RecordingAttention(), sp_group, scatter_idx=2, gather_idx=1)
        query = self._tagged(2)
        key = self._tagged(1)

        with pytest.raises(AssertionError, match="at least the sequence parallel size"):
            attn(query, key, key.clone(), 0)

    def test_even_count_keeps_the_fast_path_and_its_async_op(self):
        # An explicit count that divides the world size must not be routed to the uneven
        # implementation, which rejects async_op and so would disable the overlapped q/k path.
        sp_group = self._sequence_parallel_group()
        handle = {}

        output = single_all_to_all(self._tagged(4), 2, 1, 0, sp_group, True, handle, 'dq', num_kv_heads=4)

        assert output.shape[2] == 4 // self.world_size

    def test_uneven_count_still_takes_the_uneven_path(self):
        sp_group = self._sequence_parallel_group()
        rank = dist.get_rank(group=sp_group)

        output = single_all_to_all(self._tagged(3), 2, 1, 0, sp_group, num_kv_heads=3)

        assert output.shape[2] == [2, 1][rank]

    def test_uneven_heads_with_explicit_process_group(self, monkeypatch):
        monkeypatch.setattr(groups, 'mpu', None)
        monkeypatch.setattr(groups, 'mesh_device', None)
        sp_group = dist.new_group(ranks=[0, 1])
        all_to_all = dist.all_to_all_single

        def checked_all_to_all(output, tensor, output_split_sizes, input_split_sizes, group):
            # Report mismatched splits on both ranks before passing them to the backend.
            splits = torch.tensor([input_split_sizes, output_split_sizes], device=tensor.device)
            gathered = [torch.empty_like(splits) for _ in range(self.world_size)]
            dist.all_gather(gathered, splits, group=group)
            matrix = torch.stack(gathered)
            torch.testing.assert_close(matrix[:, 0, :], matrix[:, 1, :].T)
            return all_to_all(output, tensor, output_split_sizes, input_split_sizes, group=group)

        monkeypatch.setattr(dist, 'all_to_all_single', checked_all_to_all)
        device = get_accelerator().current_device_name()
        rank = dist.get_rank(group=sp_group)
        query = (torch.arange(24, device=device, dtype=torch.float32) + 24 * rank).reshape(1, 4, 3, 2)
        query.requires_grad_()
        attention = DistributedAttention(lambda q, k, v: q + k + v, sp_group, gather_idx=1)

        output = attention(query, query, query, 0)
        torch.testing.assert_close(output, 3 * query)
        output.sum().backward()
        torch.testing.assert_close(query.grad, torch.full_like(query, 3))


@pytest.mark.parametrize('batch_dim_idx', [0, 1])
@pytest.mark.parametrize('case', ['divisible4', 'padded6_masked', 'padded6_unmasked'])
class TestDistributedAttentionSDPA(DistributedTest):
    world_size = 2

    def test_output_and_qkv_gradients(self, batch_dim_idx, case):
        """Catch layout corruption and lost QKV gradients, including caller-owned padding.

        Masked padding must retain five-token semantics. Unmasked padding is checked
        against its own six-token oracle because zero keys still enter softmax.
        """
        from torch.nn.attention import SDPBackend, sdpa_kernel

        device = get_accelerator().current_device_name()
        generator = torch.Generator().manual_seed(7384)
        source = [torch.randn(2, 5, 4, 8, generator=generator).to(device) for _ in range(3)]
        if case == 'divisible4':
            source = [t[:, :4].contiguous() for t in source]
        masked = case == 'padded6_masked'
        inputs = [F.pad(t, (0, 0, 0, 0, 0, 1)) for t in source] if case != 'divisible4' else source
        valid = torch.ones(2, inputs[0].shape[1], device=device, dtype=torch.bool)
        if masked:
            valid[:, -1] = False
        if batch_dim_idx == 1:
            source = [t.transpose(0, 1).contiguous() for t in source]
            inputs = [t.transpose(0, 1).contiguous() for t in inputs]
        seq_dim = 1 - batch_dim_idx
        weight = torch.randn(inputs[0].shape, generator=generator).to(device)

        def local_attention(q, k, v):
            if batch_dim_idx == 1:
                q, k, v = [t.transpose(0, 1) for t in (q, k, v)]
            with sdpa_kernel(SDPBackend.MATH):
                output = F.scaled_dot_product_attention(q.transpose(1, 2),
                                                        k.transpose(1, 2),
                                                        v.transpose(1, 2),
                                                        attn_mask=valid[:, None, None, :] if masked else None,
                                                        dropout_p=0.0).transpose(1, 2)
            if masked:
                output = output * valid[:, :, None, None]
            return output.transpose(0, 1).contiguous() if batch_dim_idx == 1 else output.contiguous()

        # The masked control uses five unpadded tokens as its independent oracle.
        reference_inputs = source if masked else inputs
        leaves = [t.detach().clone().requires_grad_() for t in reference_inputs]
        outputs = []
        for start in (0, 2):
            q, k, v = [t.narrow(2, start, 2).contiguous() for t in leaves]
            if batch_dim_idx == 1:
                q, k, v = [t.transpose(0, 1) for t in (q, k, v)]
            with sdpa_kernel(SDPBackend.MATH):
                output = F.scaled_dot_product_attention(q.transpose(1, 2),
                                                        k.transpose(1, 2),
                                                        v.transpose(1, 2),
                                                        dropout_p=0.0).transpose(1, 2)
            outputs.append(output.transpose(0, 1).contiguous() if batch_dim_idx == 1 else output.contiguous())
        expected_output = torch.cat(outputs, dim=2)
        reference_weight = weight.narrow(seq_dim, 0, expected_output.shape[seq_dim])
        expected_gradients = torch.autograd.grad((expected_output * reference_weight).sum(), leaves)
        expected = (expected_output, *expected_gradients)
        if masked:
            expected = tuple(torch.cat((t, torch.zeros_like(t.narrow(seq_dim, 0, 1))), dim=seq_dim) for t in expected)

        rank = dist.get_rank()
        group = dist.new_group(ranks=list(range(self.world_size)))

        def shard(tensor):
            return tensor.chunk(self.world_size, dim=seq_dim)[rank].contiguous()

        local = [shard(t).detach().requires_grad_() for t in inputs]
        distributed = DistributedAttention(local_attention, group, scatter_idx=2, gather_idx=seq_dim)
        actual = distributed(*local, batch_dim_idx=batch_dim_idx)
        gradients = torch.autograd.grad((actual * shard(weight)).sum(), local)
        for observed, target in zip((actual, *gradients), expected):
            torch.testing.assert_close(observed, shard(target), atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize('batch_dim_idx', [0, 1])
class TestDistributedAttentionShardValidation(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize('local_lengths', [(2, 2), (3, 3), (3, 2)])
    def test_equal_shards_match_sdpa(self, batch_dim_idx, local_lengths):
        """Catch rejection of odd equal shards and changes to outputs or any QKV gradient.

        Different Q and KV lengths remain valid cross-attention inputs.
        """
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from deepspeed.sequence import DistributedAttention

        seq_dim = 1 - batch_dim_idx
        group = dist.new_group(ranks=list(range(self.world_size)))
        rank = dist.get_rank(group)
        generator = torch.Generator().manual_seed(7384)
        device = get_accelerator().current_device_name()
        q_len, kv_len = local_lengths
        inputs = [
            torch.randn(2, length * self.world_size, 4, 8, generator=generator).to(device)
            for length in (q_len, kv_len, kv_len)
        ]
        if batch_dim_idx == 1:
            inputs = [tensor.transpose(0, 1).contiguous() for tensor in inputs]
        weight = torch.randn(inputs[0].shape, generator=generator).to(device)

        def attention(q, k, v):
            if batch_dim_idx == 1:
                q, k, v = [tensor.transpose(0, 1) for tensor in (q, k, v)]
            with sdpa_kernel(SDPBackend.MATH):
                output = F.scaled_dot_product_attention(q.transpose(1, 2),
                                                        k.transpose(1, 2),
                                                        v.transpose(1, 2),
                                                        dropout_p=0.0).transpose(1, 2)
            return output.transpose(0, 1).contiguous() if batch_dim_idx == 1 else output.contiguous()

        reference = [tensor.detach().clone().requires_grad_() for tensor in inputs]
        expected_output = attention(*reference)
        expected_gradients = torch.autograd.grad((expected_output * weight).sum(), reference)

        def shard(tensor):
            return tensor.chunk(self.world_size, dim=seq_dim)[rank].contiguous()

        local = [shard(tensor).detach().requires_grad_() for tensor in inputs]
        distributed = DistributedAttention(attention, group, gather_idx=seq_dim, validate_shards=True)
        actual = distributed(*local, batch_dim_idx=batch_dim_idx)
        gradients = torch.autograd.grad((actual * shard(weight)).sum(), local)
        for observed, target in zip((actual, *gradients), (expected_output, *expected_gradients)):
            torch.testing.assert_close(observed, shard(target), atol=2e-5, rtol=2e-5)

    @pytest.mark.parametrize('mismatched_tensor', ['query', 'key', 'value'])
    def test_unequal_shards_fail_before_data_exchange(self, batch_dim_idx, mismatched_tensor, monkeypatch):
        """A mismatch in just one rank's Q, K or V must stop every rank before data exchange."""
        seq_dim = 1 - batch_dim_idx
        group = dist.new_group(ranks=list(range(self.world_size)))
        rank = dist.get_rank(group)
        device = get_accelerator().current_device_name()

        def attention(*args):
            pytest.fail('local attention must not run with unequal shards')

        def data_exchange(*args, **kwargs):
            # Keep a regression from entering an unsafe unequal-size backend collective.
            pytest.fail('attention data collective must not run with unequal shards')

        distributed = DistributedAttention(attention, group, gather_idx=seq_dim, validate_shards=True)
        monkeypatch.setattr(dist, 'all_to_all_single', data_exchange)
        # Reuse the module with changed metadata to catch validation cached after one forward.
        for sizes in ((3, 2), (2, 3)):
            inputs = []
            for name in ('query', 'key', 'value'):
                length = sizes[rank] if name == mismatched_tensor else 3
                shape = (2, length, 4, 8) if batch_dim_idx == 0 else (length, 2, 4, 8)
                inputs.append(torch.zeros(shape, device=device))
            with pytest.raises(ValueError) as error:
                distributed(*inputs, batch_dim_idx=batch_dim_idx)
            message = str(error.value)
            assert f'{mismatched_tensor} sequence lengths' in message
            for group_rank, length in enumerate(sizes):
                assert f'group rank {group_rank}: {length}' in message

    def test_default_does_not_exchange_metadata(self, batch_dim_idx, monkeypatch):
        """The default path must retain its collective participation and latency contract."""
        group = dist.new_group(ranks=list(range(self.world_size)))
        shape = (2, 3, 4, 8) if batch_dim_idx == 0 else (3, 2, 4, 8)
        query = torch.randn(shape, device=get_accelerator().current_device_name(), requires_grad=True)

        def metadata_exchange(*args, **kwargs):
            pytest.fail('default attention must not add a metadata all-gather')

        monkeypatch.setattr(dist, 'all_gather', metadata_exchange)
        distributed = DistributedAttention(lambda q, k, v: q + k + v, group, gather_idx=1 - batch_dim_idx)
        output = distributed(query, query, query, batch_dim_idx)
        torch.testing.assert_close(output, 3 * query)
        output.sum().backward()
        torch.testing.assert_close(query.grad, torch.full_like(query, 3))


@pytest.mark.parametrize('batch_dim_idx', [0, 1])
def test_sequence_scatter_rejects_indivisible_length(batch_dim_idx):
    """Pin the local layout guard: fail clearly before a reshape can obscure the error."""
    shape = (2, 5, 2, 8) if batch_dim_idx == 0 else (5, 2, 2, 8)
    with pytest.raises(AssertionError, match=r'Sequence length \(5\) must be divisible.*\(2\)'):
        _generate_layout_params(1 - batch_dim_idx, batch_dim_idx, 2, torch.empty(shape))


class TestDistributedAttentionShardSubgroups(DistributedTest):
    world_size = 4

    @pytest.mark.parametrize('batch_dim_idx', [0, 1])
    def test_validation_uses_sequence_group_ranks(self, batch_dim_idx, monkeypatch):
        """Independent noncontiguous groups may use different lengths and report their own ranks."""
        world_rank = dist.get_rank()
        for ranks in ([0, 2], [1, 3]):
            candidate = dist.new_group(ranks=ranks)
            if world_rank in ranks:
                group = candidate
        group_rank = dist.get_rank(group)
        length = 2 + world_rank % 2
        device = get_accelerator().current_device_name()
        shape = (2, length, 4, 8) if batch_dim_idx == 0 else (length, 2, 4, 8)
        query = torch.randn(shape, device=device)
        distributed = DistributedAttention(lambda q, k, v: q + k + v,
                                           group,
                                           gather_idx=1 - batch_dim_idx,
                                           validate_shards=True)
        torch.testing.assert_close(distributed(query, query, query, batch_dim_idx), 3 * query)

        def data_exchange(*args, **kwargs):
            pytest.fail('unequal subgroup shards must not reach data exchange')

        monkeypatch.setattr(dist, 'all_to_all_single', data_exchange)
        query = query.narrow(1 - batch_dim_idx, 0, length - group_rank)
        with pytest.raises(ValueError) as error:
            distributed(query, query, query, batch_dim_idx)
        message = str(error.value)
        assert f'group rank 0: {length}' in message
        assert f'group rank 1: {length - 1}' in message


class TestUlyssesSPHFGroupedQuery(DistributedTest):
    """Verify UlyssesSPAttentionHF forward and backward parity for MHA, GQA, and KV-replicated MQA,
    including under torch.compile."""
    world_size = 2
    non_daemonic_procs = True

    @pytest.mark.parametrize("kv_heads", [4, 2, 1])
    @pytest.mark.parametrize("compile_attn", [False, True])
    def test_qkv_exchange_matches_non_sp_sdpa(self, kv_heads, compile_attn):
        group = dist.new_group(ranks=list(range(self.world_size)))
        rank = dist.get_rank(group)
        device = get_accelerator().current_device_name()

        batch_size, seq_len, q_heads, head_dim = 2, 16, 4, 16
        local_seq = seq_len // self.world_size
        sl = slice(rank * local_seq, (rank + 1) * local_seq)

        def sdpa_core(module, query, key, value, attention_mask, **_kwargs):
            out = F.scaled_dot_product_attention(
                query,
                key,
                value,
                is_causal=True,
                enable_gqa=(query.shape[1] != key.shape[1]),
            )
            return out.transpose(1, 2).contiguous(), None

        torch.manual_seed(1234 + kv_heads)
        q_full = torch.randn(batch_size,
                             q_heads,
                             seq_len,
                             head_dim,
                             device=device,
                             dtype=torch.float32,
                             requires_grad=True)
        k_full = torch.randn(batch_size,
                             kv_heads,
                             seq_len,
                             head_dim,
                             device=device,
                             dtype=torch.float32,
                             requires_grad=True)
        v_full = torch.randn(batch_size,
                             kv_heads,
                             seq_len,
                             head_dim,
                             device=device,
                             dtype=torch.float32,
                             requires_grad=True)
        grad_full = torch.randn(batch_size, seq_len, q_heads * head_dim, device=device, dtype=torch.float32)

        ref_out, _ = sdpa_core(None, q_full, k_full, v_full, None)
        ref_out = ref_out.reshape(batch_size, seq_len, q_heads * head_dim)
        ref_out.backward(grad_full)

        uattn = UlyssesSPAttentionHF(
            attn=sdpa_core,
            batch_size=batch_size,
            attn_head_count=q_heads,
            attn_head_size=head_dim,
            kv_head_count=kv_heads,
            num_hidden_layers=1,
            process_group=group,
            seq_length_is_variable=False,
            local_seq_length=local_seq,
            global_seq_length=seq_len,
        )
        dummy_module = SimpleNamespace(training=True, num_key_value_groups=q_heads // kv_heads)
        pos_ids = torch.arange(rank * local_seq, (rank + 1) * local_seq,
                               device=device).unsqueeze(0).repeat(batch_size, 1)

        q_local = q_full.detach()[:, :, sl, :].contiguous().requires_grad_(True)
        k_local = k_full.detach()[:, :, sl, :].contiguous().requires_grad_(True)
        v_local = v_full.detach()[:, :, sl, :].contiguous().requires_grad_(True)

        def run_attn(q, k, v):
            return uattn(dummy_module, q, k, v, None, position_ids=pos_ids)[0]

        fn = torch.compile(run_attn) if compile_attn else run_attn
        sp_out = fn(q_local, k_local, v_local)
        sp_out.backward(grad_full[:, sl, :].contiguous())

        torch_assert_close(sp_out, ref_out.detach()[:, sl, :], rtol=1e-5, atol=1e-5)
        torch_assert_close(q_local.grad, q_full.grad[:, :, sl, :], rtol=1e-5, atol=1e-5)
        torch_assert_close(k_local.grad, k_full.grad[:, :, sl, :], rtol=1e-5, atol=1e-5)
        torch_assert_close(v_local.grad, v_full.grad[:, :, sl, :], rtol=1e-5, atol=1e-5)

    def test_non_contiguous_projection_layout_mixed_dtype_and_variable_seq_length(self):
        """Verify non-contiguous HF projection-transposed inputs, mixed dtypes, and variable seqlen updates."""
        group = dist.new_group(ranks=list(range(self.world_size)))
        rank = dist.get_rank(group)
        device = get_accelerator().current_device_name()
        batch_size, q_heads, kv_heads, head_dim = 2, 4, 2, 16

        def sdpa_core(module, query, key, value, attention_mask, **_kwargs):
            assert query.is_contiguous() and key.is_contiguous() and value.is_contiguous()
            out = F.scaled_dot_product_attention(
                query.float(),
                key.float(),
                value.float(),
                is_causal=True,
                enable_gqa=(query.shape[1] != key.shape[1]),
            )
            return out.transpose(1, 2).contiguous(), None

        uattn = UlyssesSPAttentionHF(
            attn=sdpa_core,
            batch_size=batch_size,
            attn_head_count=q_heads,
            attn_head_size=head_dim,
            kv_head_count=kv_heads,
            num_hidden_layers=1,
            process_group=group,
            seq_length_is_variable=True,
        )
        dummy_module = SimpleNamespace(training=True, num_key_value_groups=q_heads // kv_heads)

        # 1. Non-contiguous [bs, sl_l, hc, hs].transpose(1, 2) inputs across two sequence lengths.
        for seq_len in (16, 24):
            local_seq = seq_len // self.world_size
            sl = slice(rank * local_seq, (rank + 1) * local_seq)
            torch.manual_seed(100 + seq_len)
            q_proj_full = torch.randn(batch_size,
                                      seq_len,
                                      q_heads,
                                      head_dim,
                                      device=device,
                                      dtype=torch.float32,
                                      requires_grad=True)
            k_proj_full = torch.randn(batch_size,
                                      seq_len,
                                      kv_heads,
                                      head_dim,
                                      device=device,
                                      dtype=torch.float32,
                                      requires_grad=True)
            v_proj_full = torch.randn(batch_size,
                                      seq_len,
                                      kv_heads,
                                      head_dim,
                                      device=device,
                                      dtype=torch.float32,
                                      requires_grad=True)
            grad_full = torch.randn(batch_size, seq_len, q_heads * head_dim, device=device, dtype=torch.float32)

            ref_out = sdpa_core(None,
                                q_proj_full.transpose(1, 2).contiguous(),
                                k_proj_full.transpose(1, 2).contiguous(),
                                v_proj_full.transpose(1, 2).contiguous(),
                                None)[0].reshape(batch_size, seq_len, q_heads * head_dim)
            ref_out.backward(grad_full)

            pos_ids = torch.arange(rank * local_seq, (rank + 1) * local_seq,
                                   device=device).unsqueeze(0).repeat(batch_size, 1)
            q_proj_local = q_proj_full.detach()[:, sl, :, :].contiguous().requires_grad_(True)
            k_proj_local = k_proj_full.detach()[:, sl, :, :].contiguous().requires_grad_(True)
            v_proj_local = v_proj_full.detach()[:, sl, :, :].contiguous().requires_grad_(True)
            q_local = q_proj_local.transpose(1, 2)
            k_local = k_proj_local.transpose(1, 2)
            v_local = v_proj_local.transpose(1, 2)
            assert not q_local.is_contiguous()

            sp_out = uattn(dummy_module, q_local, k_local, v_local, None, position_ids=pos_ids)[0]
            sp_out.backward(grad_full[:, sl, :].contiguous())

            torch_assert_close(sp_out, ref_out.detach()[:, sl, :], rtol=1e-5, atol=1e-5)
            torch_assert_close(q_proj_local.grad, q_proj_full.grad[:, sl, :, :], rtol=1e-5, atol=1e-5)
            torch_assert_close(k_proj_local.grad, k_proj_full.grad[:, sl, :, :], rtol=1e-5, atol=1e-5)
            torch_assert_close(v_proj_local.grad, v_proj_full.grad[:, sl, :, :], rtol=1e-5, atol=1e-5)

        # 2. Mixed dtypes (Q in low precision, K/V in fp32) preserve parity.
        seq_len = 16
        local_seq = seq_len // self.world_size
        sl = slice(rank * local_seq, (rank + 1) * local_seq)
        low_dtype = preferred_dtype()
        if low_dtype == torch.float32:
            low_dtype = torch.bfloat16
        torch.manual_seed(200)
        q_full = torch.randn(batch_size,
                             q_heads,
                             seq_len,
                             head_dim,
                             device=device,
                             dtype=low_dtype,
                             requires_grad=True)
        k_full = torch.randn(batch_size,
                             kv_heads,
                             seq_len,
                             head_dim,
                             device=device,
                             dtype=torch.float32,
                             requires_grad=True)
        v_full = torch.randn(batch_size,
                             kv_heads,
                             seq_len,
                             head_dim,
                             device=device,
                             dtype=torch.float32,
                             requires_grad=True)
        grad_full = torch.randn(batch_size, seq_len, q_heads * head_dim, device=device, dtype=torch.float32)

        ref_out = sdpa_core(None, q_full, k_full, v_full, None)[0].reshape(batch_size, seq_len, q_heads * head_dim)
        ref_out.backward(grad_full)

        pos_ids = torch.arange(rank * local_seq, (rank + 1) * local_seq,
                               device=device).unsqueeze(0).repeat(batch_size, 1)
        q_local = q_full.detach()[:, :, sl, :].contiguous().requires_grad_(True)
        k_local = k_full.detach()[:, :, sl, :].contiguous().requires_grad_(True)
        v_local = v_full.detach()[:, :, sl, :].contiguous().requires_grad_(True)

        sp_out = uattn(dummy_module, q_local, k_local, v_local, None, position_ids=pos_ids)[0]
        sp_out.backward(grad_full[:, sl, :].contiguous())

        torch_assert_close(sp_out, ref_out.detach()[:, sl, :], rtol=1e-5, atol=1e-5)
        torch_assert_close(q_local.grad, q_full.grad[:, :, sl, :], rtol=1e-2, atol=1e-2)
        torch_assert_close(k_local.grad, k_full.grad[:, :, sl, :], rtol=1e-5, atol=1e-5)
        torch_assert_close(v_local.grad, v_full.grad[:, :, sl, :], rtol=1e-5, atol=1e-5)


class TestDimZeroAllToAllCoalesced(DistributedTest):
    world_size = 2
    non_daemonic_procs = True

    @pytest.mark.parametrize('compile_op', [False, True])
    def test_forward_and_backward_mixed_dtype_and_none_grad(self, compile_op):
        group = dist.new_group(ranks=list(range(self.world_size)))
        register_all_to_all_group(group)
        rank = dist.get_rank(group)
        device = get_accelerator().current_device_name()

        t0 = torch.tensor([[10.0 * rank + 1.0, 10.0 * rank + 2.0], [10.0 * rank + 3.0, 10.0 * rank + 4.0]],
                          device=device,
                          dtype=torch.bfloat16,
                          requires_grad=True)
        t1 = torch.tensor([[100.0 * rank + 1.0], [100.0 * rank + 2.0]],
                          device=device,
                          dtype=torch.float32,
                          requires_grad=False)
        t2 = torch.tensor([[1000.0 * rank + 1.0, 1000.0 * rank + 2.0, 1000.0 * rank + 3.0],
                           [1000.0 * rank + 4.0, 1000.0 * rank + 5.0, 1000.0 * rank + 6.0]],
                          device=device,
                          dtype=torch.float32,
                          requires_grad=True)

        def run(a, b, c):
            oa, ob, oc = _dim_zero_all_to_all_coalesced(group, (a, b, c))
            return oa, ob, oc

        fn = torch.compile(run) if compile_op else run
        oa, ob, oc = fn(t0, t1, t2)

        expected_a = torch.tensor([[1.0 + 2.0 * rank, 2.0 + 2.0 * rank], [11.0 + 2.0 * rank, 12.0 + 2.0 * rank]],
                                  device=device,
                                  dtype=torch.bfloat16)
        expected_b = torch.tensor([[1.0 + rank], [101.0 + rank]], device=device, dtype=torch.float32)
        expected_c = torch.tensor([[1.0 + 3.0 * rank, 2.0 + 3.0 * rank, 3.0 + 3.0 * rank],
                                   [1001.0 + 3.0 * rank, 1002.0 + 3.0 * rank, 1003.0 + 3.0 * rank]],
                                  device=device,
                                  dtype=torch.float32)
        assert torch.equal(oa, expected_a)
        assert torch.equal(ob, expected_b)
        assert torch.equal(oc, expected_c)

        # Differentiate only t0 and t2 so t1 exercises the grad=None backward path.
        weight = float(rank + 1)
        loss = (oa.float() * weight).sum() + (oc * (2.0 * weight)).sum()
        loss.backward()

        expected_grad_a = torch.tensor([[1.0, 1.0], [2.0, 2.0]], device=device, dtype=torch.bfloat16)
        expected_grad_c = torch.tensor([[2.0, 2.0, 2.0], [4.0, 4.0, 4.0]], device=device, dtype=torch.float32)
        assert torch.equal(t0.grad, expected_grad_a)
        assert t1.grad is None
        assert torch.equal(t2.grad, expected_grad_c)


class TestUlyssesSPHFCoalescedQKV(DistributedTest):
    """Verify UlyssesSPAttentionHF coalesced QKV All-to-All dispatch counts and parity in tests/unit/v1 CI scope."""
    world_size = 2
    non_daemonic_procs = True

    @pytest.mark.parametrize('kv_heads', [4, 2, 1])
    @pytest.mark.parametrize('compile_attn', [False, True])
    def test_coalesced_qkv_parity_and_dispatch_counts(self, kv_heads, compile_attn, monkeypatch):
        group = dist.new_group(ranks=list(range(self.world_size)))
        rank = dist.get_rank(group)
        device = get_accelerator().current_device_name()
        batch_size, seq_len, q_heads, head_dim = 2, 16, 4, 16
        local_seq = seq_len // self.world_size
        sl = slice(rank * local_seq, (rank + 1) * local_seq)

        def sdpa_core(module, query, key, value, attention_mask, **_kwargs):
            out = F.scaled_dot_product_attention(
                query.float(),
                key.float(),
                value.float(),
                is_causal=True,
                enable_gqa=(query.shape[1] != key.shape[1]),
            )
            return out.transpose(1, 2).contiguous(), None

        uattn = UlyssesSPAttentionHF(
            attn=sdpa_core,
            batch_size=batch_size,
            attn_head_count=q_heads,
            attn_head_size=head_dim,
            kv_head_count=kv_heads,
            num_hidden_layers=1,
            process_group=group,
            seq_length_is_variable=False,
            local_seq_length=local_seq,
            global_seq_length=seq_len,
        )
        dummy_module = SimpleNamespace(training=True, num_key_value_groups=q_heads // kv_heads)
        pos_ids = torch.arange(rank * local_seq, (rank + 1) * local_seq,
                               device=device).unsqueeze(0).repeat(batch_size, 1)

        counts = {'coalesced': 0, 'single': 0}
        orig_coalesced = dist.all_to_all_single_coalesced
        orig_single = dist.all_to_all_single

        def counting_coalesced(*args, **kwargs):
            counts['coalesced'] += 1
            return orig_coalesced(*args, **kwargs)

        def counting_single(*args, **kwargs):
            counts['single'] += 1
            return orig_single(*args, **kwargs)

        if not compile_attn:
            monkeypatch.setattr(dist, 'all_to_all_single_coalesced', counting_coalesced)
            monkeypatch.setattr(dist, 'all_to_all_single', counting_single)

        # Mixed-dtype Q (bf16) + K/V (fp32) with non-contiguous projection-transposed V still coalesces.
        torch.manual_seed(700 + kv_heads)
        q_full = torch.randn(batch_size,
                             q_heads,
                             seq_len,
                             head_dim,
                             device=device,
                             dtype=torch.bfloat16,
                             requires_grad=True)
        k_full = torch.randn(batch_size,
                             kv_heads,
                             seq_len,
                             head_dim,
                             device=device,
                             dtype=torch.float32,
                             requires_grad=True)
        v_proj_full = torch.randn(batch_size,
                                  seq_len,
                                  kv_heads,
                                  head_dim,
                                  device=device,
                                  dtype=torch.float32,
                                  requires_grad=True)
        grad_full = torch.randn(batch_size, seq_len, q_heads * head_dim, device=device, dtype=torch.float32)

        ref_out = sdpa_core(None, q_full, k_full,
                            v_proj_full.transpose(1, 2).contiguous(),
                            None)[0].reshape(batch_size, seq_len, q_heads * head_dim)
        ref_out.backward(grad_full)

        q_local = q_full.detach()[:, :, sl, :].contiguous().requires_grad_(True)
        k_local = k_full.detach()[:, :, sl, :].contiguous().requires_grad_(True)
        v_proj_local = v_proj_full.detach()[:, sl, :, :].contiguous().requires_grad_(True)
        v_local = v_proj_local.transpose(1, 2)

        def run_attn(q, k, v):
            return uattn(dummy_module, q, k, v, None, position_ids=pos_ids)[0]

        fn = torch.compile(run_attn) if compile_attn else run_attn
        sp_out = fn(q_local, k_local, v_local)
        sp_out.backward(grad_full[:, sl, :].contiguous())

        if not compile_attn:
            assert counts['coalesced'] == 2, f"Expected 2 coalesced QKV calls (fwd+bwd), got {counts['coalesced']}"
            assert counts['single'] == 2, f"Expected 2 single output calls (fwd+bwd), got {counts['single']}"

        torch.testing.assert_close(sp_out, ref_out.detach()[:, sl, :], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(q_local.grad, q_full.grad[:, :, sl, :], rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(k_local.grad, k_full.grad[:, :, sl, :], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(v_proj_local.grad, v_proj_full.grad[:, sl, :, :], rtol=1e-5, atol=1e-5)
