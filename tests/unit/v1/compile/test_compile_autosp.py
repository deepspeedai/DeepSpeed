# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import copy
import operator
import re
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch.fx import Graph, GraphModule

from deepspeed.utils.torch import required_torch_version
from deepspeed.accelerator import get_accelerator
from deepspeed.compile import constants

from unit.v1.compile.util import compare_sp_loss, create_gm_nodes, find_sym_seq_node
from unit.common import DistributedTest
from unit.util import bf16_required_version_check, skip_on_arch

pytestmark = pytest.mark.skipif(not required_torch_version(min_version=2.9),
                                reason="AutoSP tests require PyTorch >= 2.9")

# Fixed sp_size injected into mocks.
_SP_SIZE = 2


def _create_sdpa_graph(seq_len, num_heads=2, num_kv_heads=None):
    num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
    graph = Graph()
    inputs = []
    for name, heads in (("query", num_heads), ("key", num_kv_heads), ("value", num_kv_heads)):
        node = graph.placeholder(name)
        node.meta["example_value"] = torch.empty(1, heads, seq_len, 8)
        inputs.append(node)
    sdpa = graph.call_function(F.scaled_dot_product_attention, args=tuple(inputs))
    graph.output(sdpa)
    return GraphModule({}, graph)


class TestAutoSPCompile(DistributedTest):
    world_size = 4
    non_daemonic_procs = True

    @pytest.mark.sequential
    @pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize('zero_stage', [0, 1])
    @pytest.mark.parametrize('sp_size', [2, 4])
    def test(self, zero_stage, dtype, sp_size):
        if dtype == torch.bfloat16:
            skip_on_arch(min_arch=8)
        if dtype == torch.bfloat16 and not bf16_required_version_check():
            pytest.skip(
                "DeepSpeed BFloat16 tests need NCCL >= 2.10.3, CUDA >=11.0, and HW support for BFloat16 to run correctly"
            )
        if get_accelerator().device_name() == "cpu":
            pytest.skip("CPU does not support this test yet")

        dp_size = self.world_size // sp_size

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "train_batch_size": dp_size,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-4
                }
            },
            "zero_optimization": {
                "stage": zero_stage,
            },
            "compile": {
                "deepcompile": True,
                "passes": ["autosp"]
            },
            "sequence_parallel_size": sp_size,
            "gradient_clipping": 1.0,
        }

        if dtype == torch.bfloat16:
            config_dict["bf16"] = {"enabled": True}

        compare_sp_loss(self, config_dict, sp_size)


class _SeqDimModel(torch.nn.Module):
    """Causal single-layer transformer whose inputs carry the sequence on `seq_dim` of a 2-D [seq, batch] layout."""

    def __init__(self, seq_dim, vocab_size=64, hidden=32, num_heads=2):
        super().__init__()
        self.seq_dim = seq_dim
        self.num_heads = num_heads
        self.embed = torch.nn.Embedding(vocab_size, hidden)
        self.pos_embed = torch.nn.Embedding(1024, hidden)
        self.qkv = torch.nn.Linear(hidden, 3 * hidden)
        self.out = torch.nn.Linear(hidden, hidden)
        self.head = torch.nn.Linear(hidden, vocab_size)

    def forward(self, input_ids, labels, position_ids):
        if self.seq_dim == 1:
            input_ids, labels, position_ids = input_ids.t(), labels.t(), position_ids.t()
        seq_len, batch = input_ids.shape
        x = self.embed(input_ids) + self.pos_embed(position_ids)
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def to_heads(t):
            return t.view(seq_len, batch, self.num_heads, -1).permute(1, 2, 0, 3)

        attn = F.scaled_dot_product_attention(to_heads(q), to_heads(k), to_heads(v), is_causal=True)
        x = x + self.out(attn.permute(2, 0, 1, 3).reshape(seq_len, batch, -1))
        logits = self.head(x)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))


class TestAutoSPDebugLog(DistributedTest):
    world_size = 2

    @pytest.mark.sequential
    @pytest.mark.parametrize("debug_log", [False, True])
    def test_debug_log_dumps_graph_before_failing_pass(self, debug_log):
        import deepspeed.comm as dist
        from deepspeed.compile.init_sp import init_autosp
        from deepspeed.runtime.config import DeepSpeedConfig

        config = DeepSpeedConfig({
            "train_micro_batch_size_per_gpu": 1,
            "sequence_parallel_size": self.world_size,
            "compile": {
                "debug_log": debug_log
            },
        })
        graph = torch.fx.symbolic_trace(torch.nn.ReLU())
        dump = graph.print_readable(print_output=False)
        output = StringIO()
        with redirect_stdout(output), pytest.raises(RuntimeError,
                                                    match="Failed to find a node for the input sequence"):
            init_autosp(config)(graph, [])

        assert (dump in output.getvalue()) == (debug_log and dist.get_rank() == 0)


class TestAutoSPSeqDim(DistributedTest):
    world_size = 2
    non_daemonic_procs = True

    @pytest.mark.sequential
    @pytest.mark.parametrize("seq_dim", [0, 1])
    def test_matches_full_sequence_reference(self, seq_dim):
        import deepspeed
        import deepspeed.comm as dist
        from deepspeed.compile.passes.sp_compile import prepare_autosp_inputs

        if get_accelerator().device_name() == "cpu":
            pytest.skip("CPU does not support this test yet")

        sp_size = self.world_size
        seq_len, batch, vocab_size = 16, 2, 64
        device = get_accelerator().current_device_name()

        torch.manual_seed(0)
        reference = _SeqDimModel(seq_dim, vocab_size=vocab_size).to(device)
        config = {
            "train_micro_batch_size_per_gpu": batch,
            "train_batch_size": batch,
            "zero_optimization": {
                "stage": 0
            },
            "compile": {
                "deepcompile": True,
                "passes": ["autosp"]
            },
            "sequence_parallel_size": sp_size,
        }
        engine, _, _, _ = deepspeed.initialize(config=config, model=copy.deepcopy(reference))
        engine.compile()

        # Only forward losses are compared: they pin which dimension is sharded without
        # depending on how gradients are reduced across the SP group.
        for step in range(3):
            torch.manual_seed(100 + step)
            input_ids = torch.randint(0, vocab_size, (seq_len, batch), device=device)
            labels = torch.randint(0, vocab_size, (seq_len, batch), device=device)
            position_ids = torch.arange(seq_len, device=device).unsqueeze(1).expand(seq_len, batch)
            if seq_dim == 1:
                input_ids, labels, position_ids = input_ids.t(), labels.t(), position_ids.t()
            input_ids, labels, position_ids = (t.contiguous() for t in (input_ids, labels, position_ids))

            with torch.no_grad():
                reference_loss = reference(input_ids, labels, position_ids)

            autosp_inputs = prepare_autosp_inputs(input_ids.clone(),
                                                  labels.clone(),
                                                  position_ids.clone(),
                                                  seq_dim=seq_dim)
            loss = engine(*autosp_inputs[:3])

            # The SP group is the whole world. Every rank holds the mean over an equally sized
            # shard of the sequence, so their average is the full-sequence mean.
            global_loss = loss.detach().clone()
            dist.all_reduce(global_loss)
            global_loss /= sp_size
            torch.testing.assert_close(global_loss, reference_loss, rtol=1e-4, atol=1e-5)

        engine.destroy()


class _CausalLMModel(torch.nn.Module):
    """
    Single-layer causal LM. With ``label_shift="none"`` the labels are already shifted to the next token,
    like ``shift_labels``; the other modes shift them inside the model.
    ``reduction`` is either a reduction name or the reduction keyword arguments of the cross entropy.
    """

    def __init__(self,
                 reduction,
                 vocab_size=64,
                 hidden=32,
                 num_heads=2,
                 keyword_args=False,
                 logit_scale=1.0,
                 probability_targets=False,
                 autocast_dtype=None,
                 label_shift="none"):
        super().__init__()
        self.reduction_kwargs = {"reduction": reduction} if isinstance(reduction, str) else reduction
        self.label_shift = label_shift
        self.keyword_args = keyword_args
        self.probability_targets = probability_targets
        self.autocast_dtype = autocast_dtype
        self.logit_scale = logit_scale
        self.num_heads = num_heads
        self.embed = torch.nn.Embedding(vocab_size, hidden)
        self.pos_embed = torch.nn.Embedding(1024, hidden)
        self.qkv = torch.nn.Linear(hidden, 3 * hidden)
        self.out = torch.nn.Linear(hidden, hidden)
        self.head = torch.nn.Linear(hidden, vocab_size)

    def forward(self, input_ids, labels, position_ids):
        batch, seq_len = input_ids.shape
        x = self.embed(input_ids) + self.pos_embed(position_ids)
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def to_heads(t):
            return t.view(batch, seq_len, self.num_heads, -1).transpose(1, 2)

        attn = F.scaled_dot_product_attention(to_heads(q), to_heads(k), to_heads(v), is_causal=True)
        x = x + self.out(attn.transpose(1, 2).reshape(batch, seq_len, -1))
        if self.autocast_dtype is None:
            return self.loss(x, labels, input_ids)
        with torch.autocast(device_type=x.device.type, dtype=self.autocast_dtype):
            return self.loss(x, labels, input_ids)

    def loss(self, x, labels, input_ids):
        logits = self.head(x) * self.logit_scale
        if self.label_shift == "slice":
            # Shift used by Megatron-style and older Hugging Face losses.
            logits, labels = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()
        elif self.label_shift == "pad":
            # Shift used by the Hugging Face ForCausalLMLoss.
            labels = F.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()
        elif self.label_shift == "large_shift":
            # A shift wider than the part of the labels that remains after it.
            logits, labels = logits[..., :-9, :].contiguous(), labels[..., 9:].contiguous()
        elif self.label_shift == "explicit_logits_view":
            logits, labels = logits[..., :-1, :], labels[..., 1:]
            logits = logits.reshape(logits.size(0) * logits.size(1), logits.size(2))
        elif self.label_shift == "roll":
            logits = logits.roll(1, dims=1)
        elif self.label_shift == "strided":
            logits, labels = logits[:, ::2].contiguous(), labels[:, ::2].contiguous()
        elif self.label_shift == "mask_input":
            labels = labels.masked_fill(input_ids == 0, -100)
        elif self.label_shift == "explicit_view":
            labels = labels.view(labels.size(0), labels.size(1))
        if self.probability_targets:
            labels = F.one_hot(labels, logits.size(-1)).float().view(-1, logits.size(-1))
        else:
            labels = labels.reshape(-1)
        if self.label_shift == "two_losses":
            # Both losses share the flattened labels.
            flat_logits = logits.view(-1, logits.size(-1))
            first = F.cross_entropy(flat_logits, labels, ignore_index=-100, **self.reduction_kwargs)
            second = F.cross_entropy(flat_logits, labels, ignore_index=-100, **self.reduction_kwargs)
            return first + 0.5 * second
        if self.keyword_args:
            return F.cross_entropy(input=logits.view(-1, logits.size(-1)),
                                   target=labels,
                                   ignore_index=-100,
                                   **self.reduction_kwargs)
        return F.cross_entropy(logits.view(-1, logits.size(-1)), labels, ignore_index=-100, **self.reduction_kwargs)


class TestAutoSPCausalLoss(DistributedTest):
    """The loss and parameter updates of AutoSP match training on the full, unsharded sequence."""
    world_size = 4
    non_daemonic_procs = True

    @pytest.mark.sequential
    @pytest.mark.parametrize(
        "zero_stage, reduction, keyword_args, explicit_mesh, empty_shard, label_shift",
        [
            (0, "mean", False, False, False, "none"),
            (1, "mean", False, False, False, "none"),
            (0, "sum", False, False, False, "none"),
            (1, "sum", False, False, False, "none"),
            (0, "mean", True, False, False, "none"),
            (0, "mean", False, False, True, "none"),
            (0, "mean", False, True, False, "none"),
            (1, "sum", False, True, False, "none"),
            (0, "mean", False, False, False, "slice"),
            (1, "sum", False, False, False, "slice"),
            (0, "mean", True, False, True, "slice"),
            (0, "mean", False, False, False, "pad"),
            (1, "sum", False, True, False, "pad"),
            (0, "mean", False, False, False, "large_shift"),
            (1, "sum", False, True, False, "large_shift"),
            (0, "mean", False, False, False, "two_losses"),
            (1, "sum", False, False, False, "two_losses"),
            # The deprecated argument overrides the default mean reduction.
            (0, {
                "size_average": False
            }, True, False, False, "none"),
        ])
    def test_matches_full_sequence_reference(self, zero_stage, reduction, keyword_args, explicit_mesh, empty_shard,
                                             label_shift):
        import copy
        import deepspeed
        import deepspeed.comm as dist
        from deepspeed.compile.passes.sp_compile import prepare_autosp_inputs

        if get_accelerator().device_name() == "cpu":
            pytest.skip("CPU does not support this test yet")

        sp_size = 2
        dp_size = self.world_size // sp_size
        dp_rank = dist.get_rank() // sp_size
        seq_len, batch, vocab_size, lr = 16, 2, 64, 0.1
        device = get_accelerator().current_device_name()

        def make_batch(step, rank):
            generator = torch.Generator().manual_seed(1000 * step + rank)
            input_ids = torch.randint(0, vocab_size, (batch, seq_len), generator=generator)
            labels = torch.randint(0, vocab_size, (batch, seq_len), generator=generator)
            # Ignore most of the second half so the two shards hold different numbers of valid tokens.
            labels[:, seq_len // 2 + 2:] = -100
            if empty_shard:
                labels[:, seq_len // 2:] = -100
            else:
                labels[0, -1] = 7
            position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch, seq_len)
            return [t.to(device).contiguous() for t in (input_ids, labels, position_ids)]

        torch.manual_seed(0)
        reference = _CausalLMModel(reduction,
                                   vocab_size=vocab_size,
                                   keyword_args=keyword_args,
                                   label_shift=label_shift).to(device)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=lr)
        model = copy.deepcopy(reference)
        config = {
            "train_micro_batch_size_per_gpu": batch,
            "zero_optimization": {
                "stage": zero_stage
            },
            "zero_allow_untested_optimizer": True,
            # Clipping would hide a wrongly scaled gradient.
            "gradient_clipping": 0.0,
            "compile": {
                "deepcompile": True,
                "passes": ["autosp"]
            },
            "sequence_parallel_size": sp_size,
        }
        if explicit_mesh:
            config["data_parallel_size"] = dp_size
        engine, _, _, _ = deepspeed.initialize(config=config,
                                               model=model,
                                               optimizer=torch.optim.SGD(model.parameters(), lr=lr))
        engine.compile()

        for step in range(2):
            # The reference trains on the full sequences of every DP group and averages over DP.
            reference_optimizer.zero_grad()
            for rank in range(dp_size):
                reference_loss = reference(*make_batch(step, rank))
                (reference_loss / dp_size).backward()
                if rank == dp_rank:
                    expected_loss = reference_loss.detach()
            reference_optimizer.step()

            loss = engine(*prepare_autosp_inputs(*make_batch(step, dp_rank))[:3])
            engine.backward(loss)
            engine.step()

            torch.testing.assert_close(loss.detach(), expected_loss, rtol=1e-4, atol=1e-5)
            for (name, param), expected in zip(engine.module.named_parameters(), reference.parameters()):
                torch.testing.assert_close(param.detach(),
                                           expected.detach(),
                                           rtol=1e-4,
                                           atol=1e-5,
                                           msg=lambda m, name=name: f"{name}: {m}")

        engine.destroy()

    def test_rejects_mesh_with_different_sequence_parallel_size(self):
        import deepspeed

        if get_accelerator().device_name() == "cpu":
            pytest.skip("CPU does not support this test yet")

        model = _CausalLMModel("mean").to(get_accelerator().current_device_name())
        config = {
            "train_micro_batch_size_per_gpu": 2,
            "compile": {
                "deepcompile": True,
                "passes": ["autosp"]
            },
            "sequence_parallel_size": 2,
        }
        # The engine would sum gradients over 4 SP ranks while AutoSP shards the sequence over 2.
        engine, _, _, _ = deepspeed.initialize(config=config, model=model, mesh_param=(1, self.world_size))
        with pytest.raises(ValueError, match="sequence_parallel_size=2"):
            engine.compile()
        engine.destroy()

    @pytest.mark.parametrize("zero_stage", [2, 3])
    def test_rejects_zero_stages_without_autosp(self, zero_stage):
        import deepspeed

        if get_accelerator().device_name() == "cpu":
            pytest.skip("CPU does not support this test yet")

        model = _CausalLMModel("mean").to(get_accelerator().current_device_name())
        config = {
            "train_micro_batch_size_per_gpu": 2,
            "zero_optimization": {
                "stage": zero_stage
            },
            "compile": {
                "deepcompile": True,
                "passes": ["autosp"]
            },
            "sequence_parallel_size": 2,
        }
        # These stages compile without AutoSP, so each rank would train on its full sequence while the
        # engine summed gradients over the sequence parallel ranks.
        with pytest.raises(ValueError, match="AutoSP does not support ZeRO stage"):
            deepspeed.initialize(config=config, model=model, optimizer=torch.optim.SGD(model.parameters(), lr=0.1))

    def test_rejects_autosp_without_deepcompile(self):
        import deepspeed

        model = _CausalLMModel("mean").to(get_accelerator().current_device_name())
        config = {
            "train_micro_batch_size_per_gpu": 2,
            "compile": {
                "passes": ["autosp"]
            },
            "sequence_parallel_size": 2,
        }
        # Only DeepCompile runs the AutoSP backend, so each rank would train on its full sequence while the
        # engine summed gradients over the sequence parallel ranks.
        with pytest.raises(ValueError, match="AutoSP requires DeepCompile"):
            deepspeed.initialize(config=config, model=model, optimizer=torch.optim.SGD(model.parameters(), lr=0.1))

    def test_accepts_boolean_zero_config(self):
        import deepspeed

        model = _CausalLMModel("mean").to(get_accelerator().current_device_name())
        config = {
            "train_micro_batch_size_per_gpu": 2,
            "zero_optimization": True,
            "zero_allow_untested_optimizer": True,
            "compile": {
                "deepcompile": True,
                "passes": ["autosp"]
            },
            "sequence_parallel_size": 2,
        }
        engine, _, _, _ = deepspeed.initialize(config=config,
                                               model=model,
                                               optimizer=torch.optim.SGD(model.parameters(), lr=0.1))
        assert engine.zero_optimization_stage() == 1
        engine.destroy()

    def test_dataloader_gives_a_sequence_parallel_group_the_same_samples(self):
        import deepspeed
        import deepspeed.comm as dist

        sp_size = 2
        model = _CausalLMModel("mean").to(get_accelerator().current_device_name())
        config = {
            "train_micro_batch_size_per_gpu": 2,
            "compile": {
                "deepcompile": True,
                "passes": ["autosp"]
            },
            "sequence_parallel_size": sp_size,
        }
        dataset = torch.utils.data.TensorDataset(torch.arange(16))
        engine, _, dataloader, _ = deepspeed.initialize(config=config,
                                                        model=model,
                                                        optimizer=torch.optim.SGD(model.parameters(), lr=0.1),
                                                        training_data=dataset)
        samples = torch.cat([batch[0] for batch in dataloader]).to(get_accelerator().current_device_name())
        gathered = [torch.empty_like(samples) for _ in range(self.world_size)]
        dist.all_gather(gathered, samples)

        # AutoSP shards one full sequence over the ranks of an SP group, while the DP groups split the data.
        dp_rank = dist.get_rank() // sp_size
        for rank, other in enumerate(gathered):
            if rank // sp_size == dp_rank:
                assert torch.equal(other, samples)
        dp_samples = [set(gathered[rank].tolist()) for rank in range(0, self.world_size, sp_size)]
        assert set().union(*dp_samples) == set(range(16))
        assert sum(len(s) for s in dp_samples) == 16
        engine.destroy()

    @pytest.mark.sequential
    @pytest.mark.parametrize("reduction, probability_targets, error", [
        ({
            "reduce": False
        }, False, "reduction 'mean' or 'sum'"),
        ("mean", True, "class index targets only"),
    ])
    def test_rejects_unsupported_cross_entropy(self, reduction, probability_targets, error):
        import deepspeed
        from deepspeed.compile.passes.sp_compile import prepare_autosp_inputs

        if get_accelerator().device_name() == "cpu":
            pytest.skip("CPU does not support this test yet")

        seq_len, batch, vocab_size = 16, 2, 64
        device = get_accelerator().current_device_name()
        config = {
            "train_micro_batch_size_per_gpu": batch,
            "compile": {
                "deepcompile": True,
                "passes": ["autosp"]
            },
            "sequence_parallel_size": 2,
        }
        model = _CausalLMModel(reduction, vocab_size=vocab_size, probability_targets=probability_targets)
        engine, _, _, _ = deepspeed.initialize(config=config, model=model)
        engine.compile()

        # A per-token loss cannot be combined over the shards, and probability targets have no ignored
        # tokens to count, so the full-sequence loss would be wrong.
        input_ids = torch.randint(0, vocab_size, (batch, seq_len), device=device)
        labels = torch.randint(0, vocab_size, (batch, seq_len), device=device)
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch, seq_len).contiguous()
        with pytest.raises(Exception, match=error):
            engine(*prepare_autosp_inputs(input_ids, labels, position_ids)[:3])
        engine.destroy()

    @pytest.mark.sequential
    @pytest.mark.parametrize("label_shift, error", [
        ("strided", "only static slices of the sequence dimension"),
        ("mask_input", "labels cannot be combined with sequence-sharded tensors"),
        ("explicit_view", "explicit symbolic sizes"),
        ("explicit_logits_view", "sizes derived from the sequence length"),
        ("roll", "reordered by"),
    ])
    def test_rejects_labels_it_cannot_align(self, label_shift, error):
        import deepspeed
        from deepspeed.compile.passes.sp_compile import prepare_autosp_inputs

        if get_accelerator().device_name() == "cpu":
            pytest.skip("CPU does not support this test yet")

        seq_len, batch, vocab_size = 16, 2, 64
        device = get_accelerator().current_device_name()
        config = {
            "train_micro_batch_size_per_gpu": batch,
            "compile": {
                "deepcompile": True,
                "passes": ["autosp"]
            },
            "sequence_parallel_size": 2,
        }
        model = _CausalLMModel("mean", vocab_size=vocab_size, label_shift=label_shift)
        engine, _, _, _ = deepspeed.initialize(config=config, model=model)
        engine.compile()

        # Each rank would otherwise pair its logits with labels from other positions of the sequence.
        input_ids = torch.randint(0, vocab_size, (batch, seq_len), device=device)
        labels = torch.randint(0, vocab_size, (batch, seq_len), device=device)
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch, seq_len).contiguous()
        with pytest.raises(Exception, match=error):
            engine(*prepare_autosp_inputs(input_ids, labels, position_ids)[:3])
        engine.destroy()


class TestAutoSPHalfPrecisionLoss(DistributedTest):
    world_size = 2
    non_daemonic_procs = True

    @pytest.mark.sequential
    def test_mean_loss_does_not_overflow_in_shard_sum(self):
        import deepspeed
        import deepspeed.comm as dist
        from deepspeed.compile.passes.sp_compile import prepare_autosp_inputs

        if get_accelerator().device_name() == "cpu":
            pytest.skip("CPU does not support this test yet")

        seq_len, batch, vocab_size = 64, 2, 64
        device = get_accelerator().current_device_name()

        # Scaled logits make every token's loss large, so a shard's summed loss exceeds the FP16
        # maximum (65504) while the mean the model returns stays well within range.
        torch.manual_seed(0)
        model = _CausalLMModel("mean", vocab_size=vocab_size, logit_scale=1e4).to(device).half()
        reference = copy.deepcopy(model).float()
        config = {
            "train_micro_batch_size_per_gpu": batch,
            "train_batch_size": batch,
            "zero_optimization": {
                "stage": 0
            },
            "compile": {
                "deepcompile": True,
                "passes": ["autosp"]
            },
            "sequence_parallel_size": self.world_size,
        }
        engine, _, _, _ = deepspeed.initialize(config=config, model=model)
        engine.compile()

        torch.manual_seed(100)
        input_ids = torch.randint(0, vocab_size, (batch, seq_len), device=device)
        labels = torch.randint(0, vocab_size, (batch, seq_len), device=device)
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch, seq_len).contiguous()

        with torch.no_grad():
            reference_loss = reference(input_ids, labels, position_ids)
            loss = engine(*prepare_autosp_inputs(input_ids.clone(), labels.clone(), position_ids.clone())[:3])

        local_tokens = batch * seq_len // self.world_size
        assert reference_loss.item() * local_tokens > torch.finfo(torch.float16).max
        assert loss.dtype == torch.float16
        torch.testing.assert_close(loss.float(), reference_loss, rtol=1e-2, atol=0)
        # Each rank returns the full-sequence loss, so the ranks agree.
        losses = [torch.empty_like(loss) for _ in range(self.world_size)]
        dist.all_gather(losses, loss)
        assert all(torch.equal(other, loss) for other in losses)

        engine.destroy()

    @pytest.mark.sequential
    def test_autocast_loss_keeps_cross_entropy_dtype(self):
        import deepspeed
        from deepspeed.compile.passes.sp_compile import prepare_autosp_inputs

        skip_on_arch(min_arch=8)
        if not bf16_required_version_check():
            pytest.skip("BFloat16 is not supported")
        if get_accelerator().device_name() == "cpu":
            pytest.skip("CPU does not support this test yet")

        seq_len, batch, vocab_size = 16, 2, 64
        device = get_accelerator().current_device_name()
        torch.manual_seed(0)
        model = _CausalLMModel("mean", vocab_size=vocab_size, autocast_dtype=torch.bfloat16).to(device)
        reference = copy.deepcopy(model)
        config = {
            "train_micro_batch_size_per_gpu": batch,
            "train_batch_size": batch,
            "compile": {
                "deepcompile": True,
                "passes": ["autosp"]
            },
            "sequence_parallel_size": self.world_size,
        }
        engine, _, _, _ = deepspeed.initialize(config=config, model=model)
        engine.compile()

        torch.manual_seed(100)
        input_ids = torch.randint(0, vocab_size, (batch, seq_len), device=device)
        labels = torch.randint(0, vocab_size, (batch, seq_len), device=device)
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch, seq_len).contiguous()

        with torch.no_grad():
            reference_loss = reference(input_ids, labels, position_ids)
            loss = engine(*prepare_autosp_inputs(input_ids.clone(), labels.clone(), position_ids.clone())[:3])

        # Autocast runs cross entropy in FP32, so the loss must not be rounded to the BF16 logits.
        assert reference_loss.dtype == torch.float32
        assert loss.dtype == reference_loss.dtype
        torch.testing.assert_close(loss, reference_loss, rtol=1e-2, atol=1e-2)

        engine.destroy()


class TestAutoSPDoublePrecisionLoss(DistributedTest):
    world_size = 2
    non_daemonic_procs = True

    @pytest.mark.sequential
    def test_double_loss_is_summed_in_double(self):
        import deepspeed
        from deepspeed.compile.passes.sp_compile import prepare_autosp_inputs

        if get_accelerator().device_name() == "cpu":
            pytest.skip("CPU does not support this test yet")

        seq_len, batch, vocab_size = 16, 2, 64
        device = get_accelerator().current_device_name()
        torch.manual_seed(0)
        model = _CausalLMModel("mean", vocab_size=vocab_size).to(device).double()
        reference = copy.deepcopy(model)
        config = {
            "train_micro_batch_size_per_gpu": batch,
            "train_batch_size": batch,
            "compile": {
                "deepcompile": True,
                "passes": ["autosp"]
            },
            "sequence_parallel_size": self.world_size,
        }
        engine, _, _, _ = deepspeed.initialize(config=config, model=model)
        engine.compile()

        torch.manual_seed(100)
        input_ids = torch.randint(0, vocab_size, (batch, seq_len), device=device)
        labels = torch.randint(0, vocab_size, (batch, seq_len), device=device)
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch, seq_len).contiguous()

        with torch.no_grad():
            reference_loss = reference(input_ids, labels, position_ids)
            loss = engine(*prepare_autosp_inputs(input_ids.clone(), labels.clone(), position_ids.clone())[:3])

        # Rounding the per-token losses to FP32 would leave an error of about 1e-7.
        assert loss.dtype == torch.float64
        torch.testing.assert_close(loss, reference_loss, rtol=1e-12, atol=0)

        engine.destroy()


class TestAutoSPMeshRegistry(DistributedTest):
    """Re-registering the mesh an engine already uses keeps the existing process groups."""
    world_size = 4

    def test_same_mesh_is_reused(self, monkeypatch):
        import deepspeed.comm as dist
        from deepspeed.compile.custom_ops import sp_dp_registry

        monkeypatch.setattr(sp_dp_registry, "GROUP_REGISTRY", {})
        sp_dp_registry.populate_registry(2, 2)
        group = sp_dp_registry.get_group(dist.get_rank() // 2)
        sp_dp_registry.populate_registry(2, 2)

        assert sp_dp_registry.get_group(dist.get_rank() // 2) is group
        assert dist.get_world_size(group) == 2


# Plain pytest classes — distributed state is mocked where needed, and the remaining
# tests perform pure IR-level graph rewrites.


class TestAutoSPMeshValidation:
    """The SP/DP registry is process-global and read by compiled graphs at runtime."""

    def test_rejects_changed_mesh(self, monkeypatch):
        from deepspeed.compile.custom_ops import sp_dp_registry

        registry = {"SP_SIZE": 2, "DP_SIZE": 2, "is_reg": True}
        monkeypatch.setattr(sp_dp_registry, "GROUP_REGISTRY", registry)
        monkeypatch.setattr(sp_dp_registry.dist, "get_world_size", lambda *args, **kwargs: 4)

        with pytest.raises(RuntimeError, match="already initialized"):
            sp_dp_registry.populate_registry(4, 1)
        assert (sp_dp_registry.sp_size(), sp_dp_registry.dp_size()) == (2, 2)

    @pytest.mark.parametrize("sp_size, dp_size", [(2, 1), (1, 2)])
    def test_rejects_mesh_not_covering_world(self, monkeypatch, sp_size, dp_size):
        from deepspeed.compile.custom_ops import sp_dp_registry

        monkeypatch.setattr(sp_dp_registry, "GROUP_REGISTRY", {})
        monkeypatch.setattr(sp_dp_registry.dist, "get_world_size", lambda *args, **kwargs: 4)

        def fail_new_group(ranks):
            raise AssertionError(f"process group {ranks} created for an invalid mesh")

        monkeypatch.setattr(sp_dp_registry.dist, "new_group", fail_new_group)

        with pytest.raises(ValueError, match="must cover"):
            sp_dp_registry.populate_registry(sp_size, dp_size)
        assert not sp_dp_registry.is_setup()

    @pytest.mark.parametrize("sp_size, dp_size", [(0, 4), (-2, -2)])
    def test_rejects_non_positive_mesh_dimensions(self, monkeypatch, sp_size, dp_size):
        from deepspeed.compile.custom_ops import sp_dp_registry

        monkeypatch.setattr(sp_dp_registry, "GROUP_REGISTRY", {})
        monkeypatch.setattr(sp_dp_registry.dist, "get_world_size", lambda *args, **kwargs: 4)

        with pytest.raises(ValueError, match="must be positive"):
            sp_dp_registry.populate_registry(sp_size, dp_size)
        assert not sp_dp_registry.is_setup()


class TestAutoSPEngineBackward(DistributedTest):
    """AutoSP never initializes the ZeRO DeepCompile runtime, so backward must not enter its hooks."""
    world_size = 1

    def test_backward_skips_zero_deepcompile_hooks(self, monkeypatch):
        import deepspeed
        import deepspeed.compile.util as dc_util
        from unit.simple_model import SimpleModel, random_dataloader

        config = {
            "train_micro_batch_size_per_gpu": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3
                }
            },
            "zero_optimization": {
                "stage": 0
            },
            "compile": {
                "deepcompile": True,
                "passes": ["autosp"]
            },
        }
        model = SimpleModel(hidden_dim=8)
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        # Emulate the state after engine.compile() installed the AutoSP backend, without compiling.
        engine._set_deepcompile_active(True)
        assert engine.is_deepcompile_active()

        def fail_native_handle():
            raise RuntimeError("AutoSP backward must not load the ZeRO DeepCompile runtime")

        monkeypatch.setattr(dc_util, "get_deepcompile_handle", fail_native_handle)
        monkeypatch.setattr(dc_util, "post_backward_hooks", [fail_native_handle])

        batch = next(
            iter(
                random_dataloader(model=engine, total_samples=1, hidden_dim=8, device=engine.device,
                                  dtype=torch.float)))
        loss = engine(batch[0], batch[1])
        engine.backward(loss)
        engine.step()


class _MaskedAttentionModel(torch.nn.Module):
    """Single-layer transformer that builds its causal + padding mask inside the compiled graph.

    Query rows come from the sharded position ids and key columns from the unsharded padding
    mask, so under AutoSP each rank sees a [B, 1, S/P, S] mask.
    """

    def __init__(self, vocab_size=64, hidden=32, num_heads=2, bias=None):
        super().__init__()
        self.num_heads = num_heads
        # Optional learnable distance bias added to the mask: shared by all heads, per head on the
        # local query rows (as a 4D or a batch-free 3D mask), or per head over the full query sequence.
        self.bias = bias
        self.embed = torch.nn.Embedding(vocab_size, hidden)
        self.pos_embed = torch.nn.Embedding(1024, hidden)
        self.qkv = torch.nn.Linear(hidden, 3 * hidden)
        self.out = torch.nn.Linear(hidden, hidden)
        self.head = torch.nn.Linear(hidden, vocab_size)
        if bias is not None:
            bias_heads = 1 if bias == "shared" else num_heads
            self.slopes = torch.nn.Parameter(torch.linspace(-0.5, -0.1, bias_heads))

    def biased_mask(self, position_ids, attention_mask):
        batch = position_ids.shape[0]
        key_positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
        if self.bias == "full_query_per_head":
            query_positions = key_positions[None, :].expand(batch, -1)
        else:
            query_positions = position_ids
        allowed = (query_positions[:, :, None] >= key_positions[None, None, :]) & attention_mask[:, None, :].bool()
        distance = (query_positions[:, :, None] - key_positions[None, None, :]).float()
        bias = self.slopes.view(1, -1, 1, 1) * distance[:, None]
        return bias.masked_fill(~allowed[:, None], float("-inf"))

    def forward(self, input_ids, labels, position_ids, attention_mask, mask_as_kwarg=True, local_keys=False):
        batch, seq_len = input_ids.shape
        x = self.embed(input_ids) + self.pos_embed(position_ids)
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def to_heads(t):
            return t.view(batch, seq_len, self.num_heads, -1).transpose(1, 2)

        if self.bias == "per_head_3d":
            # SDPA reads a 3D mask as [heads, queries, keys] and broadcasts it over the batch.
            mask = self.biased_mask(position_ids, attention_mask)[0]
        elif self.bias is not None:
            mask = self.biased_mask(position_ids, attention_mask)
        elif local_keys:
            # Keys taken from the sharded position ids only cover this rank's own shard.
            mask = (position_ids[:, :, None] >= position_ids[:, None, :])[:, None]
        else:
            key_positions = torch.arange(attention_mask.shape[1], device=attention_mask.device)
            causal = position_ids[:, :, None] >= key_positions[None, None, :]
            mask = (causal & attention_mask[:, None, :].bool())[:, None]
        if mask_as_kwarg:
            attn = F.scaled_dot_product_attention(to_heads(q), to_heads(k), to_heads(v), attn_mask=mask)
        else:
            attn = F.scaled_dot_product_attention(to_heads(q), to_heads(k), to_heads(v), mask)
        x = x + self.out(attn.transpose(1, 2).reshape(batch, seq_len, -1))
        logits = self.head(x)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))


class TestAutoSPAttentionMask(DistributedTest):
    world_size = 2
    non_daemonic_procs = True

    @pytest.mark.sequential
    @pytest.mark.parametrize("mask_as_kwarg", [True, False])
    def test_query_sharded_mask_matches_full_sequence_reference(self, mask_as_kwarg):
        import copy
        import deepspeed
        from deepspeed.compile.passes.sp_compile import prepare_autosp_inputs

        if get_accelerator().device_name() == "cpu":
            pytest.skip("CPU does not support this test yet")

        sp_size = self.world_size
        seq_len, batch, vocab_size = 16, 2, 64
        device = get_accelerator().current_device_name()

        torch.manual_seed(0)
        reference = _MaskedAttentionModel(vocab_size=vocab_size).to(device)
        config = {
            "train_micro_batch_size_per_gpu": batch,
            "train_batch_size": batch,
            "zero_optimization": {
                "stage": 0
            },
            "compile": {
                "deepcompile": True,
                "passes": ["autosp"]
            },
            "sequence_parallel_size": sp_size,
        }
        engine, _, _, _ = deepspeed.initialize(config=config, model=copy.deepcopy(reference))
        engine.compile()

        for step in range(3):
            torch.manual_seed(100 + step)
            input_ids = torch.randint(0, vocab_size, (batch, seq_len), device=device)
            labels = torch.randint(0, vocab_size, (batch, seq_len), device=device)
            position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch, seq_len).contiguous()
            # Pad the tail of one sample so the mask differs from a plain causal mask.
            attention_mask = torch.ones(batch, seq_len, dtype=torch.long, device=device)
            attention_mask[0, seq_len - 3 - step:] = 0

            with torch.no_grad():
                reference_loss = reference(input_ids, labels, position_ids, attention_mask, mask_as_kwarg)

            autosp_inputs = prepare_autosp_inputs(input_ids.clone(), labels.clone(), position_ids.clone(),
                                                  attention_mask.clone())
            loss = engine(*autosp_inputs, mask_as_kwarg)

            torch.testing.assert_close(loss.detach(), reference_loss, rtol=1e-4, atol=1e-5)

        engine.destroy()

    @pytest.mark.sequential
    @pytest.mark.parametrize("bias", ["shared", "per_head", "per_head_3d", "full_query_per_head"])
    def test_learnable_mask_matches_full_sequence_gradients(self, bias):
        import copy
        import deepspeed
        import deepspeed.comm as dist
        from deepspeed.compile.passes.sp_compile import prepare_autosp_inputs

        if get_accelerator().device_name() == "cpu":
            pytest.skip("CPU does not support this test yet")

        sp_size = self.world_size
        seq_len, batch, vocab_size = 16, 2, 64
        device = get_accelerator().current_device_name()

        torch.manual_seed(0)
        reference = _MaskedAttentionModel(vocab_size=vocab_size, bias=bias).to(device)
        config = {
            "train_micro_batch_size_per_gpu": batch,
            "train_batch_size": batch,
            "zero_optimization": {
                "stage": 0
            },
            "compile": {
                "deepcompile": True,
                "passes": ["autosp"]
            },
            "sequence_parallel_size": sp_size,
        }
        model = copy.deepcopy(reference)
        engine, _, _, _ = deepspeed.initialize(config=config,
                                               model=model,
                                               optimizer=torch.optim.SGD(model.parameters(), lr=0.1))
        engine.compile()

        torch.manual_seed(100)
        input_ids = torch.randint(0, vocab_size, (batch, seq_len), device=device)
        labels = torch.randint(0, vocab_size, (batch, seq_len), device=device)
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch, seq_len).contiguous()
        attention_mask = torch.ones(batch, seq_len, dtype=torch.long, device=device)
        attention_mask[0, seq_len - 3:] = 0

        reference_loss = reference(input_ids, labels, position_ids, attention_mask)
        reference_loss.backward()

        autosp_inputs = prepare_autosp_inputs(input_ids.clone(), labels.clone(), position_ids.clone(),
                                              attention_mask.clone())
        loss = engine(*autosp_inputs)
        # Keep the local gradients and reduce them by hand below, so the check does not depend on
        # how the engine reduces gradients across the SP group.
        with engine.no_sync():
            engine.backward(loss)

        # Every rank returns the full-sequence loss, and each shard's gradient is its contribution to
        # it, so the full-sequence gradients are the sums over the SP group (the whole world here).
        torch.testing.assert_close(loss.detach(), reference_loss.detach(), rtol=1e-4, atol=1e-5)
        for (name, param), expected in zip(engine.module.named_parameters(), reference.parameters()):
            grad = param.grad.clone()
            dist.all_reduce(grad)
            torch.testing.assert_close(grad,
                                       expected.grad,
                                       rtol=1e-4,
                                       atol=1e-5,
                                       msg=lambda m, name=name: f"{name}: {m}")

        engine.destroy()

    @pytest.mark.sequential
    def test_rejects_mask_with_sharded_key_dimension(self):
        import deepspeed
        from deepspeed.compile.passes.sp_compile import prepare_autosp_inputs

        if get_accelerator().device_name() == "cpu":
            pytest.skip("CPU does not support this test yet")

        seq_len, batch, vocab_size = 16, 2, 64
        device = get_accelerator().current_device_name()
        config = {
            "train_micro_batch_size_per_gpu": batch,
            "train_batch_size": batch,
            "zero_optimization": {
                "stage": 0
            },
            "compile": {
                "deepcompile": True,
                "passes": ["autosp"]
            },
            "sequence_parallel_size": self.world_size,
        }
        engine, _, _, _ = deepspeed.initialize(config=config, model=_MaskedAttentionModel(vocab_size=vocab_size))
        engine.compile()

        input_ids = torch.randint(0, vocab_size, (batch, seq_len), device=device)
        labels = torch.randint(0, vocab_size, (batch, seq_len), device=device)
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch, seq_len).contiguous()
        attention_mask = torch.ones(batch, seq_len, dtype=torch.long, device=device)
        autosp_inputs = prepare_autosp_inputs(input_ids, labels, position_ids, attention_mask)

        with pytest.raises(Exception, match="key dimension is sharded"):
            engine(*autosp_inputs, local_keys=True)

        engine.destroy()


# Plain pytest classes — distributed state is mocked where needed, and the remaining
# tests perform pure IR-level graph rewrites.


class TestAutoSPAttentionMaskWithoutSharding(DistributedTest):
    world_size = 1
    non_daemonic_procs = True

    @pytest.mark.sequential
    def test_full_mask_matches_reference(self):
        import copy
        import deepspeed
        from deepspeed.compile.passes.sp_compile import prepare_autosp_inputs

        if get_accelerator().device_name() == "cpu":
            pytest.skip("CPU does not support this test yet")

        seq_len, batch, vocab_size = 16, 2, 64
        device = get_accelerator().current_device_name()

        torch.manual_seed(0)
        reference = _MaskedAttentionModel(vocab_size=vocab_size).to(device)
        config = {
            "train_micro_batch_size_per_gpu": batch,
            "train_batch_size": batch,
            "zero_optimization": {
                "stage": 0
            },
            "compile": {
                "deepcompile": True,
                "passes": ["autosp"]
            },
            "sequence_parallel_size": 1,
        }
        engine, _, _, _ = deepspeed.initialize(config=config, model=copy.deepcopy(reference))
        engine.compile()

        input_ids = torch.randint(0, vocab_size, (batch, seq_len), device=device)
        labels = torch.randint(0, vocab_size, (batch, seq_len), device=device)
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch, seq_len).contiguous()
        attention_mask = torch.ones(batch, seq_len, dtype=torch.long, device=device)
        attention_mask[0, seq_len - 3:] = 0

        with torch.no_grad():
            reference_loss = reference(input_ids, labels, position_ids, attention_mask)
        autosp_inputs = prepare_autosp_inputs(input_ids.clone(), labels.clone(), position_ids.clone(),
                                              attention_mask.clone())
        # With one rank the mask's full key dimension equals the local sequence length; it must
        # not be mistaken for a sharded one.
        loss = engine(*autosp_inputs)
        torch.testing.assert_close(loss.detach(), reference_loss, rtol=1e-4, atol=1e-5)

        engine.destroy()


class TestSDPANodesCompile:

    @pytest.mark.parametrize('seq_len', [64, 128, 256])
    def test(self, seq_len):
        from deepspeed.compile.util import get_sdpa_nodes

        # This DeepSpeed 0.19.3 patch was historically validated with Transformers 4.51.3, 5.13.0,
        # and main@e9c987a3eceb1cd130f30cb5e1f1fac542e4fcfe (5.15.0.dev0); future revisions are not guaranteed.
        gm = _create_sdpa_graph(seq_len)
        sdpa_nodes = get_sdpa_nodes(gm)

        assert len(sdpa_nodes) >= 1, f"Expected at least 1 SDPA node, got {len(sdpa_nodes)}"
        for node in sdpa_nodes:
            assert node.target == F.scaled_dot_product_attention


class TestNodeShapeMeta:

    # Shape propagation stores real tensors in meta["val"]; reading them must not depend on their truthiness.
    @pytest.mark.parametrize("value", [torch.empty(2, 3), torch.zeros(())], ids=["multi_element", "zero_scalar"])
    def test_prefers_val_over_example_value(self, value):
        from deepspeed.compile.fx import get_node_shape_meta

        node = Graph().placeholder("input")
        node.meta["val"] = value
        node.meta["example_value"] = torch.empty(4)

        assert get_node_shape_meta(node) is value

    def test_falls_back_to_example_value(self):
        from deepspeed.compile.fx import get_node_shape_meta

        node = Graph().placeholder("input")
        example_value = torch.empty(4)
        node.meta["example_value"] = example_value

        assert get_node_shape_meta(node) is example_value


class TestVmapCanonicalization:

    def test_preserves_vmap_nesting_markers(self):
        import deepspeed.compile.fx as dc_fx

        if not dc_fx._VMAP_NESTING_OPS:
            pytest.skip("torch does not expose predispatch vmap nesting operations")

        graph = Graph()
        value = graph.placeholder("value")
        graph.call_function(torch.neg, args=(value, ))
        markers = [graph.call_function(target, args=()) for target in dc_fx._VMAP_NESTING_OPS]
        graph.output(value)

        graph.eliminate_dead_code(is_impure_node=dc_fx.is_impure_for_dce)

        assert all(marker in graph.nodes for marker in markers)
        assert not any(node.target is torch.neg for node in graph.nodes)


class TestInputIdCompile:

    @pytest.mark.sequential
    @pytest.mark.parametrize('seq_len', [64, 128, 256])
    def test(self, seq_len):
        from deepspeed.compile.util import get_input_id_node

        gm, _ = create_gm_nodes(seq_len=seq_len)
        node = get_input_id_node(gm)

        assert node.op == "placeholder"
        tensor_dict = node.meta.get("tensor_dict", {})
        assert tensor_dict.get("tag") == constants.AUTOSP_INPUT_ID_KEY


class TestLabelIdCompile:

    @pytest.mark.sequential
    @pytest.mark.parametrize('seq_len', [64, 128, 256])
    def test(self, seq_len):
        from deepspeed.compile.util import get_label_id_node

        gm, _ = create_gm_nodes(seq_len=seq_len)
        node = get_label_id_node(gm)

        assert node.op == "placeholder"
        tensor_dict = node.meta.get("tensor_dict", {})
        assert tensor_dict.get("tag") == constants.AUTOSP_LABEL_ID_KEY


class TestPositionIdCompile:

    @pytest.mark.sequential
    @pytest.mark.parametrize('seq_len', [64, 128, 256])
    def test(self, seq_len):
        from deepspeed.compile.util import get_position_id_node

        gm, _ = create_gm_nodes(seq_len=seq_len)
        node = get_position_id_node(gm)

        assert node is not None, "position_id node not found in graph"
        assert node.op == "placeholder"
        tensor_dict = node.meta.get("tensor_dict", {})
        assert tensor_dict.get("tag") == constants.AUTOSP_POSITION_ID_KEY


class TestShardOffsetsCompile:

    @pytest.mark.sequential
    @pytest.mark.parametrize('seq_len', [64, 128, 256])
    def test(self, seq_len):
        import deepspeed.comm as _dist
        from deepspeed.compile.custom_ops import sp_dp_registry as _registry
        from deepspeed.compile.util import create_shard_offsets

        gm, _ = create_gm_nodes(seq_len=seq_len)
        sym_seq_node = find_sym_seq_node(gm)
        assert sym_seq_node is not None, "Symbolic sequence-length node not found in graph"

        with patch.object(_registry, 'sp_size', return_value=_SP_SIZE), \
             patch.object(_dist, 'get_rank', return_value=0):
            start_node, end_node = create_shard_offsets(gm, sym_seq_node)

        # create_shard_offsets emits: chunk = seq // sp_size; start = rank * chunk; end = start + chunk.
        # Verify the three-node chain has the right operators and wiring.
        chunk_size_node = start_node.args[1]  # start = rank * chunk  →  chunk is arg[1]

        assert chunk_size_node.target == operator.floordiv
        assert chunk_size_node.args[0] is sym_seq_node
        assert chunk_size_node.args[1] == _SP_SIZE

        assert start_node.target == operator.mul
        assert start_node.args[0] == 0  # rank 0 baked in at transform time
        assert start_node.args[1] is chunk_size_node

        assert end_node.target == operator.add
        assert end_node.args[0] is start_node
        assert end_node.args[1] is chunk_size_node


class TestSymSliceCompile:

    @pytest.mark.sequential
    @pytest.mark.parametrize('seq_len', [64, 128, 256])
    def test(self, seq_len):
        import deepspeed.comm as _dist
        from deepspeed.compile.custom_ops import sp_dp_registry as _registry
        from deepspeed.compile.util import create_symbolic_slice_indices

        gm, _ = create_gm_nodes(seq_len=seq_len)
        sym_seq_node = find_sym_seq_node(gm)
        assert sym_seq_node is not None, "Symbolic sequence-length node not found in graph"

        with patch.object(_registry, 'sp_size', return_value=_SP_SIZE), \
             patch.object(_dist, 'get_rank', return_value=0):
            slice_all, slice_range = create_symbolic_slice_indices(gm, sym_seq_node)

        # slice_all = slice(None, None, None) — selects the batch dimension unchanged
        assert slice_all.target == slice
        assert slice_all.args == (None, None, None)

        # slice_range selects [start, end) along the sequence dim, where start and
        # end come from create_shard_offsets (mul and add nodes respectively).
        assert slice_range.target == slice
        start_arg, end_arg, step_arg = slice_range.args
        assert step_arg is None

        # start = rank * chunk  →  verify the full shard-offset wiring
        chunk_size_node = start_arg.args[1]
        assert start_arg.target == operator.mul
        assert start_arg.args[0] == 0  # rank 0 baked in at transform time
        assert chunk_size_node.target == operator.floordiv
        assert chunk_size_node.args[0] is sym_seq_node
        assert chunk_size_node.args[1] == _SP_SIZE

        # end = start + chunk
        assert end_arg.target == operator.add
        assert end_arg.args[0] is start_arg
        assert end_arg.args[1] is chunk_size_node


class TestShardTensorCompile:

    @pytest.mark.sequential
    @pytest.mark.parametrize('seq_len', [64, 128, 256])
    def test(self, seq_len):
        import deepspeed.comm as _dist
        from deepspeed.compile.custom_ops import sp_dp_registry as _registry
        from deepspeed.compile.util import shard_tensor_node, get_input_id_node

        gm, _ = create_gm_nodes(seq_len=seq_len)
        input_ids_node = get_input_id_node(gm)
        original_users = set(input_ids_node.users.keys())
        assert len(original_users) > 0, "input_ids_node must have users before sharding"

        with patch.object(_registry, 'sp_size', return_value=_SP_SIZE), \
             patch.object(_dist, 'get_rank', return_value=0):
            shard_tensor_node(gm, input_ids_node)

        getitem_nodes = [n for n in gm.graph.nodes if n.target == operator.getitem and n.args[0] is input_ids_node]
        assert len(getitem_nodes) == 1, f"Expected 1 slice node after sharding, got {len(getitem_nodes)}"
        sliced_node = getitem_nodes[0]

        # After sharding, the raw node must only feed the slice; all downstream
        # consumers are rewired to sliced_node by replace_node_users.
        assert set(input_ids_node.users.keys()) == {sliced_node}

        for user in original_users:
            assert input_ids_node not in user.all_input_nodes, \
                f"User '{user.name}' still references the unsharded input_ids_node"
            assert sliced_node in user.all_input_nodes, \
                f"User '{user.name}' does not reference the sliced node"

    @pytest.mark.sequential
    def test_preserves_topological_order_when_sym_placeholder_follows_input(self):
        import deepspeed.comm as _dist
        from deepspeed.compile.custom_ops import sp_dp_registry as _registry
        from deepspeed.compile.fx import find_node_by_name, get_node_shape_meta
        from deepspeed.compile.util import shard_tensor_node, get_input_id_node

        # Regression test for the torch 2.9 bf16 trace where the SymInt
        # placeholder can appear after input_ids. shard_tensor_node must still
        # produce a lint-clean graph instead of inserting getitem before its
        # symbolic slice dependencies.
        gm, _ = create_gm_nodes(seq_len=64)
        input_ids_node = get_input_id_node(gm)
        seq_symint = get_node_shape_meta(input_ids_node).shape[1]
        sym_seq_node = find_node_by_name(gm, str(seq_symint))
        assert sym_seq_node is not None, "Symbolic sequence-length node not found in graph"

        nodes = list(gm.graph.nodes)
        input_idx = nodes.index(input_ids_node)
        sym_idx = nodes.index(sym_seq_node)
        assert sym_idx < input_idx, "Expected source graph to place the symbolic placeholder before input_ids"

        # Reorder placeholders to mirror the torch 2.9 bf16 trace where the symbolic
        # sequence placeholder can appear after input_ids.
        reordered_nodes = nodes[:]
        reordered_nodes.pop(input_idx)
        reordered_nodes.insert(sym_idx, input_ids_node)
        reordered_nodes.pop(sym_idx + 1)
        reordered_nodes.insert(input_idx, sym_seq_node)

        reordered_graph = Graph()
        env = {}
        for node in reordered_nodes:
            new_node = reordered_graph.node_copy(node, lambda n: env[n])
            new_node.meta = node.meta.copy()
            env[node] = new_node
        reordered_graph.lint()

        reordered_gm = GraphModule(gm, reordered_graph)
        reordered_input_ids = get_input_id_node(reordered_gm)

        with patch.object(_registry, 'sp_size', return_value=_SP_SIZE), \
             patch.object(_dist, 'get_rank', return_value=0):
            shard_tensor_node(reordered_gm, reordered_input_ids)

        reordered_gm.graph.lint()


def _create_shard_offsets_graph():
    """Graph mapping the (dynamic) sequence length to this rank's (start, end) shard offsets."""
    import deepspeed.comm as _dist
    from deepspeed.compile.custom_ops import sp_dp_registry as _registry
    from deepspeed.compile.util import create_shard_offsets

    graph = Graph()
    seq_len = graph.placeholder("seq_len")
    output = graph.output(seq_len)
    gm = GraphModule({}, graph)
    with patch.object(_registry, "sp_size", return_value=_SP_SIZE), \
         patch.object(_dist, "get_rank", return_value=0):
        start, end = create_shard_offsets(gm, seq_len)
    output.args = ((start, end), )
    gm.recompile()
    return gm


class TestAutoSPDivisibilityValidation:
    """AutoSP splits the sequence across SP ranks and the heads in the all-to-all, so both must divide evenly."""

    @pytest.mark.parametrize("seq_len, expected", [(16, (0, 8)), (32, (0, 16))])
    def test_shard_offsets_for_divisible_sequence_length(self, seq_len, expected):
        assert _create_shard_offsets_graph()(seq_len) == expected

    def test_shard_offsets_reject_non_divisible_sequence_length(self):
        # The sequence length is dynamic, so the check has to run with the graph rather than at compile time.
        gm = _create_shard_offsets_graph()
        with pytest.raises(RuntimeError, match="sequence length to be divisible by sequence_parallel_size"):
            gm(15)

    @pytest.mark.parametrize("num_heads, num_kv_heads, role, bad_heads", [(3, 3, "query", 3), (4, 1, "key", 1)],
                             ids=["mha", "gqa"])
    def test_rejects_non_divisible_attention_heads(self, num_heads, num_kv_heads, role, bad_heads):
        from deepspeed.compile.custom_ops import sp_dp_registry as _registry
        from deepspeed.compile.passes.sp_compile import pass_insert_attention_all_to_all

        gm = _create_sdpa_graph(seq_len=8, num_heads=num_heads, num_kv_heads=num_kv_heads)
        with patch.object(_registry, "sp_size", return_value=_SP_SIZE):
            with pytest.raises(ValueError, match=re.escape(f"number of {role} heads ({bad_heads}) to be divisible")):
                pass_insert_attention_all_to_all(gm, ())

    def test_accepts_grouped_query_attention_with_divisible_heads(self):
        from deepspeed.compile.custom_ops import sp_dp_registry as _registry
        from deepspeed.compile.passes.sp_compile import pass_insert_attention_all_to_all

        gm = _create_sdpa_graph(seq_len=8, num_heads=4, num_kv_heads=2)
        with patch.object(_registry, "sp_size", return_value=_SP_SIZE):
            pass_insert_attention_all_to_all(gm, ())

        a2a_nodes = [n for n in gm.graph.nodes if n.target == torch.ops.autosp.all_to_all.default]
        assert len(a2a_nodes) == 4

    def test_all_to_all_rejects_non_divisible_heads_before_the_collective(self):
        import importlib
        import deepspeed.comm as _dist

        a2a_module = importlib.import_module("deepspeed.compile.custom_ops.all_to_all")

        def fail_collective(*args, **kwargs):
            raise AssertionError("the collective must not run for a non-divisible head count")

        with patch.object(a2a_module, "is_setup", return_value=True), \
             patch.object(a2a_module, "sp_size", return_value=_SP_SIZE), \
             patch.object(a2a_module, "get_group", return_value=None), \
             patch.object(_dist, "get_rank", return_value=0), \
             patch.object(_dist, "all_to_all_single", side_effect=fail_collective):
            with pytest.raises(ValueError, match=re.escape("number of attention heads (3)")):
                torch.ops.autosp.all_to_all(torch.empty(1, 3, 4, 8), 1, 2, "q")
