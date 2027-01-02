# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import pytest
import deepspeed.comm as dist
import torch
import math
import inspect
import logging
from copy import deepcopy
from io import StringIO
from types import SimpleNamespace

from unit.common import DistributedTest, preferred_dtype
import deepspeed
from deepspeed.accelerator import get_accelerator
from deepspeed.checkpoint.affine import ParamAffineMap
from deepspeed.checkpoint.constants import (AFFINE_MAP, AFFINE_MAP_PARAMS, ORIGINAL_VOCAB_SIZE,
                                            UNIVERSAL_CHECKPOINT_INFO)
from unit.simple_model import SimpleModel, random_dataloader
from deepspeed.utils import groups
from contextlib import contextmanager, nullcontext
from torch import nn
from deepspeed.module_inject.auto_tp import AutoTP
from deepspeed.module_inject.fusedqkv_utils import shared_qk_value_head_ids
from deepspeed.module_inject.layers import (LinearAllreduce, LinearLayer, VocabParallelLinear, VocabParallelEmbedding,
                                            set_autotp_mode, is_autotp_training_mode, GatherFromTensorParallelRegion,
                                            ScatterToTensorParallelRegion, HiddenParallelEmbedding,
                                            Yuan_LinearAllreduce, _sum_replicated_kv_gradient,
                                            _ReplicatedKvGradReducer)
from deepspeed.module_inject.tp_shard import AutoTPMeta, get_shard_size_list
from unit.checkpoint.common import compare_lr_scheduler_states, compare_optimizer_states
import os
from deepspeed.runtime.utils import (is_model_parallel_parameter, get_tp_replicated_flat_range,
                                     iter_tp_replicated_slices, nonfinite_sentinel_for_slices,
                                     slice_non_replicated_tp_tensor, split_tp_replicated_tensor,
                                     validate_muon_tp_replicated_param)
from deepspeed.utils import logger as ds_logger


def skip_on_device():
    if get_accelerator().device_name() == 'xpu':
        pytest.skip("XPU requires a higher version for test")


def reset_tp_model_init_state():
    set_autotp_mode(training=False)


def _reset_tp_groups(monkeypatch):
    monkeypatch.setattr(groups, "_DATA_PARALLEL_GROUP", None)
    monkeypatch.setattr(groups, "_MODEL_PARALLEL_GROUP", None)
    monkeypatch.setattr(groups, "_TENSOR_MODEL_PARALLEL_GROUP", None)


def _patch_tp_group_creation(monkeypatch, *, rank=2, initialize_mesh_device=None):
    new_group_calls = []

    def fake_new_group(ranks):
        ranks = tuple(ranks)
        new_group_calls.append(ranks)
        return ranks

    _reset_tp_groups(monkeypatch)
    monkeypatch.setattr(groups.dist, "get_world_size", lambda group=None: 4)
    monkeypatch.setattr(groups.dist, "get_rank", lambda group=None: rank)
    monkeypatch.setattr(groups.dist, "new_group", fake_new_group)
    monkeypatch.setattr(groups, "log_dist", lambda *args, **kwargs: None)
    if initialize_mesh_device is not None:
        monkeypatch.setattr(groups.dist, "initialize_mesh_device", initialize_mesh_device)

    return new_group_calls


def test_init_tp_mesh_device_debug_detail_uses_explicit_groups(monkeypatch):

    def fail_initialize_mesh_device(*args, **kwargs):
        raise AssertionError("DeviceMesh should be skipped when TORCH_DISTRIBUTED_DEBUG=DETAIL")

    new_group_calls = _patch_tp_group_creation(monkeypatch, initialize_mesh_device=fail_initialize_mesh_device)
    monkeypatch.setenv("TORCH_DISTRIBUTED_DEBUG", "DETAIL")

    data_parallel_group, tensor_parallel_group = groups._init_tp_mesh_device(tensor_model_parallel_size=2)

    assert new_group_calls == [(0, 2), (1, 3), (0, 1), (2, 3)]
    assert data_parallel_group == (0, 2)
    assert tensor_parallel_group == (2, 3)
    assert groups.get_data_parallel_group() == (0, 2)
    assert groups.get_tensor_model_parallel_group() == (2, 3)


def test_init_tp_mesh_device_split_error_falls_back_to_explicit_groups(monkeypatch):

    def raise_split_error(*args, **kwargs):
        raise RuntimeError(groups._DEVICE_MESH_SPLIT_UNSUPPORTED)

    new_group_calls = _patch_tp_group_creation(monkeypatch, initialize_mesh_device=raise_split_error)
    monkeypatch.delenv("TORCH_DISTRIBUTED_DEBUG", raising=False)

    data_parallel_group, tensor_parallel_group = groups._init_tp_mesh_device(tensor_model_parallel_size=2)

    assert new_group_calls == [(0, 2), (1, 3), (0, 1), (2, 3)]
    assert data_parallel_group == (0, 2)
    assert tensor_parallel_group == (2, 3)
    assert groups.get_data_parallel_group() == (0, 2)
    assert groups.get_tensor_model_parallel_group() == (2, 3)


class DummyMPU:

    def __init__(self, tp_world_size=1):
        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.tp_world_size = tp_world_size
        # Real TP/DP groups, so that an AutoTP engine accepts the mpu instead of rejecting the world group as a TP
        # group. new_group is collective, so every rank creates every group in the same order.
        for start in range(0, self.world_size, tp_world_size):
            tp_ranks = list(range(start, start + tp_world_size))
            tp_group = dist.new_group(ranks=tp_ranks)
            if self.rank in tp_ranks:
                self.tp_group = tp_group
        for tp_rank in range(tp_world_size):
            dp_ranks = list(range(tp_rank, self.world_size, tp_world_size))
            dp_group = dist.new_group(ranks=dp_ranks)
            if self.rank in dp_ranks:
                self.dp_group = dp_group

    def get_model_parallel_rank(self):
        return self.rank % self.tp_world_size

    def get_model_parallel_world_size(self):
        return self.tp_world_size

    def get_data_parallel_rank(self):
        return self.rank // self.tp_world_size

    def get_data_parallel_world_size(self):
        return self.world_size // self.tp_world_size

    def get_data_parallel_group(self):
        return self.dp_group

    def get_model_parallel_group(self):
        return self.tp_group


class SequentialLinearModel(torch.nn.Module):

    def __init__(self, hidden_dim, empty_grad=False, nlayers=1):
        super(SequentialLinearModel, self).__init__()
        self.linears = torch.nn.ModuleList([torch.nn.Linear(hidden_dim, hidden_dim) for _ in range(nlayers)])
        if empty_grad:
            self.linear2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.cross_entropy_loss = torch.nn.CrossEntropyLoss()
        self.empty_grad = empty_grad

    def forward(self, x, y):
        if len(self.linears) == 1:
            x = self.linears[0](x)
        else:
            for i, l in enumerate(self.linears):
                x = self.linears[i](x)
        return self.cross_entropy_loss(x, y)


class UnevenVocabOutputModel(torch.nn.Module):

    def __init__(self, hidden_dim, vocab_size):
        super().__init__()
        self.lm_head = torch.nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        return self.lm_head(x)


def _full_vocab_causal_loss(logits, labels, **kwargs):
    return nn.functional.cross_entropy(logits[..., :-1, :].flatten(0, 1), labels[..., 1:].flatten())


class OffsetEmbedding(nn.Embedding):

    def forward(self, input_ids):
        return super().forward(input_ids) + 1


class TiedEmbeddingAliasModel(nn.Module):

    def __init__(self,
                 head_first=False,
                 vocab_size=37,
                 embedding_cls=nn.Embedding,
                 scale_grad_by_freq=False,
                 loss_hook=True):
        super().__init__()
        embedding = embedding_cls(vocab_size, 8, padding_idx=0, scale_grad_by_freq=scale_grad_by_freq)
        head = nn.Linear(8, vocab_size, bias=False)
        head.weight = embedding.weight
        if head_first:
            self.lm_head = head
        self.embed_tokens = embedding
        self.embed_alias = embedding
        self.nested = nn.Module()
        self.nested.embed_tokens = embedding
        self.nested_alias = self.nested
        self.other_embedding = nn.Embedding(vocab_size, 8, padding_idx=vocab_size - 1)
        self.other_embedding.weight = embedding.weight
        self.projection = nn.Linear(8, 8, bias=False)
        if not head_first:
            self.lm_head = head
        self.config = SimpleNamespace(vocab_size=vocab_size,
                                      base_model_tp_plan={
                                          "embed_tokens": "embedding_rowwise",
                                          "embed_alias": "colwise",
                                          "other_embedding": "colwise",
                                          "projection": "colwise_gather_output",
                                          "lm_head": "colwise_gather_output",
                                      })
        if loss_hook:
            self.loss_function = _full_vocab_causal_loss

    def forward(self, input_ids, labels):
        hidden = (self.embed_tokens(input_ids) + self.embed_alias(input_ids) + self.nested.embed_tokens(input_ids) +
                  self.nested_alias.embed_tokens(input_ids) + self.other_embedding(input_ids)) / 5
        hidden = self.projection(hidden)
        logits = self.lm_head(hidden)
        if hasattr(self, "embed_out"):
            logits = logits + self.embed_out(hidden)
        loss_fn = getattr(self, "loss_function", _full_vocab_causal_loss)
        return SimpleNamespace(logits=logits, loss=loss_fn(logits, labels, vocab_size=self.config.vocab_size))


class ReadOnlyLossTiedEmbeddingModel(TiedEmbeddingAliasModel):

    @property
    def loss_function(self):
        return _full_vocab_causal_loss


class IgnoredLossSetterTiedEmbeddingModel(ReadOnlyLossTiedEmbeddingModel):

    @ReadOnlyLossTiedEmbeddingModel.loss_function.setter
    def loss_function(self, value):
        pass


def _fused_qkv_model(name):
    """A tiny random model whose attention keeps q, k and v in one fused projection."""
    transformers = pytest.importorskip("transformers")
    if name == "persimmon":
        config = transformers.PersimmonConfig(vocab_size=128,
                                              hidden_size=64,
                                              intermediate_size=128,
                                              num_hidden_layers=2,
                                              num_attention_heads=8,
                                              max_position_embeddings=64,
                                              use_cache=False)
        model_class = transformers.PersimmonForCausalLM
    else:
        config = transformers.CodeGenConfig(vocab_size=128,
                                            n_embd=64,
                                            n_layer=2,
                                            n_head=8,
                                            rotary_dim=4,
                                            n_positions=64,
                                            use_cache=False)
        model_class = transformers.CodeGenForCausalLM
    for key in ("hidden_dropout", "attention_dropout", "resid_pdrop", "embd_pdrop", "attn_pdrop"):
        if hasattr(config, key):
            setattr(config, key, 0.0)
    config._attn_implementation = "eager"
    return config, model_class


class TestFusedQKVLayouts(DistributedTest):
    """A fused query_key_value weight must be split in the layout its model packs it in.

    Persimmon packs it per head, like Bloom, and has no HuggingFace tp_plan; CodeGen interleaves
    q, v and k in mp_num blocks and its tp_plan names qkv_proj column-parallel. A split in the
    wrong layout gives every rank the wrong rows, so the logits no longer match one process.
    """
    world_size = 2
    reuse_dist_env = False

    @pytest.mark.parametrize("name", ["persimmon", "codegen"])
    def test_logits_match_one_process(self, name):
        config, model_class = _fused_qkv_model(name)
        torch.manual_seed(42)
        model = model_class(config)
        reference = deepcopy(model)
        device = torch.device(get_accelerator().current_device_name())
        torch.manual_seed(1234)
        input_ids = torch.randint(0, config.vocab_size, (1, 16), device=device)
        expected = reference.to(device)(input_ids=input_ids).logits.float()

        ds_config = {
            "train_micro_batch_size_per_gpu": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-6,
                    "torch_adam": True,
                },
            },
            "tensor_parallel": {
                "autotp_size": self.world_size,
            },
            "zero_optimization": {
                "stage": 0,
            },
        }
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=ds_config)
        logits = engine(input_ids=input_ids).logits.float()
        error = (logits - expected).abs().max().item()
        assert error <= 1e-3 * expected.abs().max().item(), \
            f"{name}: logits differ from the one-process logits by {error:.2e}"


@pytest.mark.sequential
class TestTiedEmbeddingAliasesAndFallback(DistributedTest):
    world_size = 2

    def _assert_training_matches_reference(self, engine, reference, vocab_parallel):
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
        vocab_size = reference.config.vocab_size
        device = get_accelerator().current_device_name()
        input_ids = torch.tensor([[0, 1, 19, 36, 0, 1]], device=device) % vocab_size
        head = engine.module.lm_head
        assert engine.module.embed_tokens is engine.module.embed_alias
        assert engine.module.embed_tokens is engine.module.nested.embed_tokens
        assert engine.module.nested is engine.module.nested_alias
        assert engine.module.other_embedding is not engine.module.embed_tokens
        assert engine.module.other_embedding.weight is head.weight
        for _ in range(2):
            expected = reference(input_ids, input_ids)
            output = engine(input_ids, input_ids)
            expected_width = vocab_size
            if vocab_parallel:
                expected_width = torch.tensor_split(reference.lm_head.weight,
                                                    self.world_size)[dist.get_rank()].shape[0]
            assert output.logits.shape == (1, input_ids.shape[1], expected_width)
            torch.testing.assert_close(output.loss, expected.loss)
            expected.loss.backward()
            engine.backward(output.loss)
            gradient = head.weight.grad.detach().clone()
            if vocab_parallel:
                head.gather_params([gradient])
            torch.testing.assert_close(gradient, reference.lm_head.weight.grad)
            reference_optimizer.step()
            reference_optimizer.zero_grad()
            engine.step()
            weight = head.weight.detach().clone()
            if vocab_parallel:
                head.gather_params([weight])
            torch.testing.assert_close(weight, reference.lm_head.weight)

    @pytest.mark.parametrize("head_first", [False, True])
    @pytest.mark.parametrize("vocab_parallel_lm_head", [None, False, True])
    def test_aliases_and_explicit_opt_out(self, head_first, vocab_parallel_lm_head):
        torch.manual_seed(42)
        model = TiedEmbeddingAliasModel(head_first=head_first).to(get_accelerator().current_device_name())
        reference = deepcopy(model)
        tp_config = {"autotp_size": self.world_size}
        if vocab_parallel_lm_head is not None:
            tp_config["vocab_parallel_lm_head"] = vocab_parallel_lm_head
        engine, _, _, _ = deepspeed.initialize(model=model,
                                               optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
                                               config={
                                                   "train_micro_batch_size_per_gpu": 1,
                                                   "gradient_clipping": 0.0,
                                                   "tensor_parallel": tp_config,
                                               })
        self._assert_training_matches_reference(engine, reference, vocab_parallel_lm_head is not False)

    @pytest.mark.parametrize("explicit", [False, True])
    @pytest.mark.parametrize("unsupported", [
        "missing_loss", "read_only_loss", "ignored_loss_setter", "embedding_forward", "embedding_options",
        "small_vocab", "empty_grain_shard", "multiple_heads"
    ])
    def test_unsupported_implicit_sharding_preserves_replicated_training(self, explicit, unsupported):
        torch.manual_seed(42)
        if unsupported == "read_only_loss":
            model = ReadOnlyLossTiedEmbeddingModel(loss_hook=False)
        elif unsupported == "ignored_loss_setter":
            model = IgnoredLossSetterTiedEmbeddingModel()
        else:
            vocab_size = 37
            if unsupported == "small_vocab":
                vocab_size = 1
            elif unsupported == "empty_grain_shard":
                vocab_size = 32
            model = TiedEmbeddingAliasModel(
                loss_hook=unsupported != "missing_loss",
                vocab_size=vocab_size,
                embedding_cls=OffsetEmbedding if unsupported == "embedding_forward" else nn.Embedding,
                scale_grad_by_freq=unsupported == "embedding_options")
        if unsupported == "multiple_heads":
            model.embed_out = nn.Linear(8, model.config.vocab_size, bias=False)
            model.embed_out.weight = model.embed_tokens.weight
            model.config.base_model_tp_plan["embed_out"] = "colwise_gather_output"
        model = model.to(get_accelerator().current_device_name())
        reference = deepcopy(model)
        original_loss = getattr(model, "loss_function", None)
        tp_config = {"autotp_size": self.world_size}
        if unsupported == "empty_grain_shard":
            tp_config["tp"] = {"tp_grain_size": 32}
        if explicit:
            tp_config["vocab_parallel_lm_head"] = True
        ds_config = {
            "train_micro_batch_size_per_gpu": 1,
            "gradient_clipping": 0.0,
            "tensor_parallel": tp_config,
        }
        if explicit:
            with pytest.raises((ValueError, NotImplementedError)):
                deepspeed.initialize(model=model, config=ds_config)
            assert model.embed_tokens.weight.shape == (model.config.vocab_size, 8)
            return

        log_output = StringIO()
        handler = logging.StreamHandler(log_output)
        handler.setLevel(logging.WARNING)
        ds_logger.addHandler(handler)
        try:
            engine, _, _, _ = deepspeed.initialize(model=model,
                                                   optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
                                                   config=ds_config)
        finally:
            ds_logger.removeHandler(handler)
        warned = [
            any("embedding_rowwise" in line and "replicated" in line for line in log_output.getvalue().splitlines())
        ]
        dist.broadcast_object_list(warned, src=0)
        assert warned[0]
        assert getattr(model, "loss_function", None) is original_loss
        self._assert_training_matches_reference(engine, reference, vocab_parallel=False)


@pytest.mark.sequential
class TestHeuristicVocabParallelLMHead(DistributedTest):
    world_size = 2
    reuse_dist_env = False

    def test_training_path_replaces_head_and_uses_distributed_loss(self):
        transformers = pytest.importorskip("transformers")

        class HeuristicLlamaForCausalLM(transformers.LlamaForCausalLM):
            _tp_plan = None

        model_config = transformers.LlamaConfig(vocab_size=33,
                                                hidden_size=32,
                                                intermediate_size=64,
                                                num_hidden_layers=1,
                                                num_attention_heads=4,
                                                num_key_value_heads=4,
                                                use_cache=False,
                                                tie_word_embeddings=False)
        model_config.base_model_tp_plan = None
        model = HeuristicLlamaForCausalLM(model_config)
        ds_config = {
            "train_micro_batch_size_per_gpu": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-6,
                    "torch_adam": True,
                },
            },
            "tensor_parallel": {
                "autotp_size": self.world_size,
                "vocab_parallel_lm_head": True,
            },
            "zero_optimization": {
                "stage": 0,
            },
        }

        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=ds_config)

        assert isinstance(engine.module.lm_head, VocabParallelLinear)
        device = torch.device(get_accelerator().current_device_name())
        input_ids = torch.randint(0, model_config.vocab_size, (1, 8), device=device)
        dist.broadcast(input_ids,
                       src=groups.get_tensor_model_parallel_src_rank(),
                       group=groups.get_tensor_model_parallel_group())
        output = engine(input_ids=input_ids, labels=input_ids)
        assert torch.isfinite(output.loss)
        engine.backward(output.loss)
        assert engine.module.lm_head.weight.grad is not None


@pytest.mark.sequential
class TestVocabParallelLMHeadRequiresSupportedHead(DistributedTest):
    world_size = 2
    reuse_dist_env = False

    def test_unsupported_head_name_raises_instead_of_downgrading(self):

        class NonStandardHeadModel(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.embed_tokens = torch.nn.Embedding(32, 8)
                self.output_proj = torch.nn.Linear(8, 32, bias=False)

            def forward(self, x):
                return self.output_proj(self.embed_tokens(x))

        ds_config = {
            "train_micro_batch_size_per_gpu": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-6,
                    "torch_adam": True,
                },
            },
            "tensor_parallel": {
                "autotp_size": self.world_size,
                "vocab_parallel_lm_head": True,
                "partition_config": {
                    "use_default_specs": False,
                    "layer_specs": [{
                        "patterns": [".*output_proj\\.weight$"],
                        "partition_type": "column",
                    }],
                },
            },
            "zero_optimization": {
                "stage": 0,
            },
        }
        model = NonStandardHeadModel()

        with pytest.raises(ValueError, match="requires a supported nn.Linear"):
            deepspeed.initialize(model=model, model_parameters=model.parameters(), config=ds_config)


@pytest.mark.sequential
class TestVocabParallelLMHeadCheckpointParity(DistributedTest):
    world_size = 2
    reuse_dist_env = False

    def test_save_load_round_trip_preserves_loss(self, tmpdir):
        transformers = pytest.importorskip("transformers")
        vocab_size = 37

        def build_model(seed):
            torch.manual_seed(seed)
            model_config = transformers.LlamaConfig(vocab_size=vocab_size,
                                                    hidden_size=32,
                                                    intermediate_size=64,
                                                    num_hidden_layers=1,
                                                    num_attention_heads=4,
                                                    num_key_value_heads=4,
                                                    use_cache=False,
                                                    tie_word_embeddings=False)
            model_config.base_model_tp_plan = None
            return transformers.LlamaForCausalLM(model_config)

        ds_config = {
            "train_micro_batch_size_per_gpu": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-6,
                    "torch_adam": True,
                },
            },
            "tensor_parallel": {
                "autotp_size": self.world_size,
                "vocab_parallel_lm_head": True,
            },
            "zero_optimization": {
                "stage": 0,
            },
        }

        saved_engine, _, _, _ = deepspeed.initialize(model=build_model(42), config=ds_config)
        assert isinstance(saved_engine.module.lm_head, VocabParallelLinear)

        device = torch.device(get_accelerator().current_device_name())
        input_ids = torch.randint(0, vocab_size, (1, 8), device=device)
        dist.broadcast(input_ids,
                       src=groups.get_tensor_model_parallel_src_rank(),
                       group=groups.get_tensor_model_parallel_group())

        saved_loss = saved_engine(input_ids=input_ids, labels=input_ids).loss.detach().clone()
        ckpt_path = os.path.join(tmpdir, "vocab_parallel_lm_head")
        saved_engine.save_checkpoint(ckpt_path)

        loaded_engine, _, _, _ = deepspeed.initialize(model=build_model(7), config=ds_config)
        # A different initialization keeps the comparison meaningful: a checkpoint that never
        # reaches the sharded head would leave this diverged loss in place.
        diverged_loss = loaded_engine(input_ids=input_ids, labels=input_ids).loss.detach().clone()
        assert not torch.allclose(diverged_loss, saved_loss)

        loaded_engine.load_checkpoint(ckpt_path)
        restored_loss = loaded_engine(input_ids=input_ids, labels=input_ids).loss

        torch.testing.assert_close(restored_loss, saved_loss)


@pytest.mark.sequential
class TestTiedVocabParallelLMHead(DistributedTest):
    world_size = 2
    reuse_dist_env = False

    def _build_tied_model(self, seed, vocab_size, model_type="llama", padding_idx=None, tie_word_embeddings=True):
        transformers = pytest.importorskip("transformers")
        torch.manual_seed(seed)
        config_class = transformers.LlamaConfig
        model_class = transformers.LlamaForCausalLM
        if model_type == "gemma3":
            gemma3 = pytest.importorskip("transformers.models.gemma3.modeling_gemma3")
            config_class = transformers.Gemma3TextConfig
            model_class = gemma3.Gemma3ForCausalLM
        model_config = config_class(vocab_size=vocab_size,
                                    hidden_size=32,
                                    intermediate_size=64,
                                    num_hidden_layers=1,
                                    num_attention_heads=4,
                                    num_key_value_heads=4,
                                    head_dim=8,
                                    pad_token_id=padding_idx,
                                    use_cache=False,
                                    tie_word_embeddings=tie_word_embeddings)
        model_config.base_model_tp_plan = None
        return model_class(model_config)

    @pytest.mark.parametrize("backend", ["torch", "fused_linear"])
    @pytest.mark.parametrize("model_type,padding_idx", [("llama", 0), ("llama", 19), ("gemma3", 0), ("gemma3", 36)])
    def test_tied_embedding_training_matches_unsharded_reference(self, model_type, padding_idx, backend):
        vocab_size = 37
        ds_config = {
            "train_micro_batch_size_per_gpu": 1,
            "gradient_clipping": 0.0,
            "tensor_parallel": {
                "autotp_size": self.world_size,
                "vocab_parallel_lm_head": True,
                "vocab_parallel_ce_backend": backend,
            },
            "zero_optimization": {
                "stage": 0,
            },
        }

        device = torch.device(get_accelerator().current_device_name())
        model = self._build_tied_model(42, vocab_size, model_type, padding_idx).to(device)
        reference = deepcopy(model)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=ds_config)

        assert isinstance(engine.module.lm_head, VocabParallelLinear)
        assert isinstance(engine.module.model.embed_tokens, VocabParallelEmbedding)
        # A tied model must keep sharing one physical Parameter after AutoTP replacement,
        # otherwise the two shards would silently diverge during training.
        assert engine.module.lm_head.weight is engine.module.model.embed_tokens.weight

        # Padding lookups participate in the loss so their unwanted embedding gradients
        # cannot hide behind an attention mask; the tied output-head contribution is valid.
        input_ids = torch.tensor([[padding_idx, 1, 19, 0, 36, padding_idx, 2, 3]], device=device)
        head = engine.module.lm_head
        for _ in range(3):
            torch.testing.assert_close(engine.module.get_input_embeddings()(input_ids),
                                       reference.get_input_embeddings()(input_ids))
            expected = reference(input_ids=input_ids, labels=input_ids)
            output = engine(input_ids=input_ids, labels=input_ids)
            torch.testing.assert_close(output.loss, expected.loss)
            expected.loss.backward()
            engine.backward(output.loss)

            # Compare on every rank so a shard-local mismatch cannot strand peers in the next collective.
            full_grad = head.weight.grad.detach().clone()
            head.gather_params([full_grad])
            torch.testing.assert_close(full_grad, reference.lm_head.weight.grad)
            reference_optimizer.step()
            reference_optimizer.zero_grad()
            engine.step()
            full_weight = head.weight.detach().clone()
            head.gather_params([full_weight])
            torch.testing.assert_close(full_weight, reference.lm_head.weight)

    def _fused_linear_engine(self, model, zero_stage=0):
        ds_config = {
            "train_micro_batch_size_per_gpu": 1,
            "gradient_clipping": 0.0,
            "tensor_parallel": {
                "autotp_size": self.world_size,
                "vocab_parallel_lm_head": True,
                "vocab_parallel_ce_backend": "fused_linear",
            },
            "zero_optimization": {
                "stage": zero_stage,
            },
        }
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=ds_config)
        return engine

    @pytest.mark.parametrize("tie_word_embeddings", [True, False])
    def test_fused_linear_loss_skips_logits_only_when_hf_computes_loss(self, tie_word_embeddings):
        vocab_size = 37
        device = torch.device(get_accelerator().current_device_name())
        model = self._build_tied_model(42, vocab_size, tie_word_embeddings=tie_word_embeddings).to(device)
        reference = deepcopy(model)
        engine = self._fused_linear_engine(model)
        head = engine.module.lm_head
        local_vocab_size = head.weight.shape[0]

        input_ids = torch.tensor([[3, 1, 19, 0, 36, 5, 2, 3]], device=device)
        labels = input_ids.clone()
        labels[0, :3] = -100
        num_items_in_batch = torch.tensor(7, device=device)

        expected = reference(input_ids=input_ids, labels=labels, num_items_in_batch=num_items_in_batch)
        output = engine(input_ids=input_ids, labels=labels, num_items_in_batch=num_items_in_batch)
        # A training forward with labels never materializes the logits.
        assert output.logits.shape == (1, input_ids.shape[1], 0)
        torch.testing.assert_close(output.loss, expected.loss)
        expected.loss.backward()
        engine.backward(output.loss)
        full_grad = head.weight.grad.detach().clone()
        head.gather_params([full_grad])
        torch.testing.assert_close(full_grad, reference.lm_head.weight.grad)

        # Without labels the caller wants the logits themselves.
        expected_logits = torch.tensor_split(reference(input_ids=input_ids).logits, self.world_size,
                                             dim=-1)[dist.get_rank()]
        torch.testing.assert_close(engine(input_ids=input_ids).logits, expected_logits)

        # Evaluation keeps the rank-local logits for metrics, and still reports the loss.
        engine.eval()
        reference.eval()
        with torch.no_grad():
            expected = reference(input_ids=input_ids, labels=labels)
            output = engine(input_ids=input_ids, labels=labels)
        assert output.logits.shape == (1, input_ids.shape[1], local_vocab_size)
        torch.testing.assert_close(output.loss, expected.loss)

        # Labels passed positionally arm the fused loss as well.
        engine.train()
        parameters = list(inspect.signature(engine.module.forward).parameters)
        positional = [None] * (parameters.index("labels") + 1)
        positional[parameters.index("input_ids")] = input_ids
        positional[-1] = labels
        output = engine(*positional)
        assert output.logits.shape == (1, input_ids.shape[1], 0)
        torch.testing.assert_close(output.loss, reference(input_ids=input_ids, labels=labels).loss)

        # A loss that ignores the capture reads empty logits; the forward names the cause.
        engine.module.loss_function = lambda logits, labels, **kwargs: logits.sum()
        log_output = StringIO()
        handler = logging.StreamHandler(log_output)
        handler.setLevel(logging.WARNING)
        ds_logger.addHandler(handler)
        try:
            engine(input_ids=input_ids, labels=labels)
        finally:
            ds_logger.removeHandler(handler)
        assert "never consumed the LM-head capture" in log_output.getvalue()

    def test_fused_linear_loss_rejects_unsupported_configurations(self):
        transformers = pytest.importorskip("transformers")
        device = torch.device(get_accelerator().current_device_name())
        model_config = transformers.Gemma2Config(vocab_size=37,
                                                 hidden_size=32,
                                                 intermediate_size=64,
                                                 num_hidden_layers=1,
                                                 num_attention_heads=4,
                                                 num_key_value_heads=4,
                                                 head_dim=8,
                                                 use_cache=False,
                                                 tie_word_embeddings=False,
                                                 final_logit_softcapping=1.0)
        model_config.base_model_tp_plan = None
        model = transformers.Gemma2ForCausalLM(model_config).to(device)
        with pytest.raises(ValueError, match="final_logit_softcapping"):
            self._fused_linear_engine(model)

        model = self._build_tied_model(42, 37).to(device)
        with pytest.raises(ValueError, match="ZeRO stage 3"):
            self._fused_linear_engine(model, zero_stage=3)

    @pytest.mark.parametrize("vocab_size", [36, 37])
    def test_universal_checkpoint_reconstructs_tied_weight(self, vocab_size):
        model = self._build_tied_model(42, vocab_size)
        original_weight = model.lm_head.weight.detach().clone()
        engine, _, _, _ = deepspeed.initialize(model=model,
                                               config={
                                                   "train_micro_batch_size_per_gpu": 1,
                                                   "tensor_parallel": {
                                                       "autotp_size": self.world_size,
                                                       "vocab_parallel_lm_head": True,
                                                   },
                                               })
        uc_info = getattr(engine.module, UNIVERSAL_CHECKPOINT_INFO)
        assert uc_info[ORIGINAL_VOCAB_SIZE] == vocab_size
        affine_map = ParamAffineMap.from_dict(uc_info[AFFINE_MAP][AFFINE_MAP_PARAMS][r"^model\.embed_tokens\.weight$"])
        shards = [None] * self.world_size
        dist.all_gather_object(shards,
                               engine.module.lm_head.weight.detach().cpu(),
                               group=groups.get_tensor_model_parallel_group())
        torch.testing.assert_close(affine_map.rebuild(dict(enumerate(shards))), original_weight)

    def test_save_load_round_trip_preserves_loss(self, tmpdir):
        vocab_size = 37
        ds_config = {
            "train_micro_batch_size_per_gpu": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-6,
                    "torch_adam": True,
                },
            },
            "tensor_parallel": {
                "autotp_size": self.world_size,
                "vocab_parallel_lm_head": True,
            },
            "zero_optimization": {
                "stage": 0,
            },
        }

        saved_engine, _, _, _ = deepspeed.initialize(model=self._build_tied_model(42, vocab_size), config=ds_config)
        assert saved_engine.module.lm_head.weight is saved_engine.module.model.embed_tokens.weight

        device = torch.device(get_accelerator().current_device_name())
        input_ids = torch.randint(0, vocab_size, (1, 8), device=device)
        dist.broadcast(input_ids,
                       src=groups.get_tensor_model_parallel_src_rank(),
                       group=groups.get_tensor_model_parallel_group())

        saved_loss = saved_engine(input_ids=input_ids, labels=input_ids).loss.detach().clone()
        ckpt_path = os.path.join(tmpdir, "tied_vocab_parallel_lm_head")
        saved_engine.save_checkpoint(ckpt_path)

        loaded_engine, _, _, _ = deepspeed.initialize(model=self._build_tied_model(7, vocab_size), config=ds_config)
        # A different initialization keeps the comparison meaningful: a checkpoint that never
        # reaches the sharded tied weight would leave this diverged loss in place.
        diverged_loss = loaded_engine(input_ids=input_ids, labels=input_ids).loss.detach().clone()
        assert not torch.allclose(diverged_loss, saved_loss)

        loaded_engine.load_checkpoint(ckpt_path)
        restored_loss = loaded_engine(input_ids=input_ids, labels=input_ids).loss

        torch.testing.assert_close(restored_loss, saved_loss)

    def test_zero3_consolidated_state_dict_keeps_tied_weight_shared(self):
        # ZeRO-3's generic shared-weight detection (engine.py's `param.ds_id` dedup) relies on
        # the tied pair being the *same* Parameter object; this guards against a regression
        # where VocabParallelEmbedding/VocabParallelLinear stop sharing that object under ZeRO-3.
        vocab_size = 37
        ds_config = {
            "train_micro_batch_size_per_gpu": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-6,
                    "torch_adam": True,
                },
            },
            "tensor_parallel": {
                "autotp_size": self.world_size,
                "vocab_parallel_lm_head": True,
            },
            "zero_optimization": {
                "stage": 3,
            },
        }

        model = self._build_tied_model(42, vocab_size)
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=ds_config)

        device = torch.device(get_accelerator().current_device_name())
        input_ids = torch.randint(0, vocab_size, (1, 8), device=device)
        dist.broadcast(input_ids,
                       src=groups.get_tensor_model_parallel_src_rank(),
                       group=groups.get_tensor_model_parallel_group())
        output = engine(input_ids=input_ids, labels=input_ids)
        assert torch.isfinite(output.loss)
        engine.backward(output.loss)

        state_dict = engine._zero3_consolidated_16bit_state_dict()
        if dist.get_rank() == 0:
            assert "lm_head.weight" in state_dict
            assert "model.embed_tokens.weight" in state_dict
            torch.testing.assert_close(state_dict["lm_head.weight"], state_dict["model.embed_tokens.weight"])
            assert state_dict["lm_head.weight"].shape == (vocab_size, 32)


class RowParallelOutputTrainingModel(nn.Module):

    def __init__(self, hidden_dim, vocab_size, head, bias):
        super().__init__()
        self.projection = nn.Linear(hidden_dim, hidden_dim)
        self.head_name = head
        setattr(self, head, nn.Linear(hidden_dim, vocab_size, bias=bias))

    def forward(self, x):
        return getattr(self, self.head_name)(torch.tanh(self.projection(x)))


@contextmanager
def should_assert_with_msg(expected_message):
    try:
        yield
    except AssertionError as e:
        if dist.get_rank() == 0:
            print(expected_message)
            print(str(e))
        if str(e) == expected_message:
            pass
        else:
            raise e
    else:
        raise AssertionError(f"Expected AssertionError with message '{expected_message}' "
                             "but no exception was raised.")


@pytest.mark.parametrize("tp_size", [2, 4])
class TestTpParallelStates(DistributedTest):
    world_size = 4

    def test(self, tp_size: int):
        skip_on_device()
        dp_size = 4 / tp_size
        hidden_dim = 128
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "tensor_parallel": {
                "autotp_size": tp_size,
                "partition_config": {
                    "use_default_specs": False,
                    "layer_specs": [{
                        "patterns": [".*\\.weight$"],
                        "partition_type": "skip",
                    }],
                }
            },
            "zero_optimization": {
                "stage": 0
            }
        }
        model = SimpleModel(hidden_dim=hidden_dim)
        model, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)
        assert groups.get_tensor_model_parallel_world_size() == tp_size
        assert groups.get_data_parallel_world_size() == dp_size


@pytest.mark.parametrize("tp_size", [2, 4])
class TestAutoTpZeroStage3(DistributedTest):
    """AutoTP + ZeRO stage 3 initialization must succeed."""

    world_size = 4
    reuse_dist_env = False

    def _build_config(self, tp_size: int) -> dict:
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "tensor_parallel": {
                "autotp_size": tp_size,
                "partition_config": {
                    "use_default_specs": False,
                    "layer_specs": [{
                        "patterns": [r".*\.weight$"],
                        "partition_type": "column",
                    }],
                }
            },
            "zero_optimization": {
                "stage": 3
            }
        }
        if preferred_dtype() is torch.float16:
            config_dict["fp16"] = {"enabled": True}
        elif preferred_dtype() is torch.bfloat16:
            config_dict["bf16"] = {"enabled": True}
        return config_dict

    def test_autotp_zero3_inference(self, tp_size: int):
        skip_on_device()
        model = SimpleModel(hidden_dim=64)
        config_dict = self._build_config(tp_size)
        model, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)
        assert groups.get_tensor_model_parallel_world_size() == tp_size


class TestTpModelInitCompatibility(DistributedTest):
    world_size = 4
    reuse_dist_env = False

    def test_tp_model_init_merges_config(self):
        skip_on_device()
        reset_tp_model_init_state()
        model = SimpleModel(hidden_dim=8)
        deepspeed.tp_model_init(model, tp_size=1, dtype=preferred_dtype())
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 0,
            }
        }
        engine, _, _, _ = deepspeed.initialize(model=model,
                                               model_parameters=model.parameters(),
                                               config=config_dict,
                                               mpu=DummyMPU())
        assert engine.autotp_size() == 1
        assert is_autotp_training_mode()

    def test_tp_model_init_config_autotp_size_mismatch(self):
        skip_on_device()
        reset_tp_model_init_state()
        model = SimpleModel(hidden_dim=8)
        deepspeed.tp_model_init(model, tp_size=1, dtype=preferred_dtype())
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "tensor_parallel": {
                "autotp_size": 2,
            },
            "zero_optimization": {
                "stage": 0,
            }
        }
        with pytest.raises(ValueError, match="tensor_parallel.autotp_size"):
            deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict, mpu=DummyMPU())

    def test_tp_model_init_autocreates_tp_group(self):
        skip_on_device()
        reset_tp_model_init_state()
        # Verify tp_model_init creates TP groups when no mpu is provided.
        model = SimpleModel(hidden_dim=8)
        tp_size = 2
        deepspeed.tp_model_init(model, tp_size=tp_size, dtype=preferred_dtype())
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "tensor_parallel": {
                "partition_config": {
                    "use_default_specs": False,
                    "layer_specs": [{
                        "patterns": [".*\\.weight$"],
                        "partition_type": "skip",
                    }],
                }
            },
            "zero_optimization": {
                "stage": 0,
            }
        }
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)
        assert engine.autotp_size() == tp_size
        assert groups.get_tensor_model_parallel_world_size() == tp_size
        assert groups.get_data_parallel_world_size() == dist.get_world_size() // tp_size

    def test_tp_model_init_tp_group_rejects_mpu(self):
        skip_on_device()
        reset_tp_model_init_state()
        model = SimpleModel(hidden_dim=8)
        tp_group = dist.new_group(ranks=[0])
        deepspeed.tp_model_init(model, tp_size=1, dtype=preferred_dtype(), tp_group=tp_group)
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 0,
            }
        }
        with pytest.raises(ValueError, match="tp_model_init provided tp_group"):
            deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict, mpu=DummyMPU())

    def test_tp_model_init_dtype_mismatch(self):
        skip_on_device()
        reset_tp_model_init_state()
        model = SimpleModel(hidden_dim=8)
        deepspeed.tp_model_init(model, tp_size=1, dtype=torch.float16)
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "bf16": {
                "enabled": True,
            },
            "zero_optimization": {
                "stage": 0,
            }
        }
        with pytest.raises(ValueError, match="Conflicting dtype"):
            deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict, mpu=DummyMPU())

    @pytest.mark.sequential
    @pytest.mark.parametrize("tp_size", [2, 4])
    @pytest.mark.parametrize("tp_overlap_comm", [True, False])
    def test_tp_model_init_row_parallel(self, tp_size: int, tp_overlap_comm: bool):
        run_tp_layer_fwd_bwd(tp_size, tp_overlap_comm, column_parallel=False, use_tp_model_init=True)

    @pytest.mark.sequential
    @pytest.mark.parametrize("tp_size", [2, 4])
    @pytest.mark.parametrize("tp_overlap_comm", [True, False])
    def test_tp_model_init_column_parallel(self, tp_size: int, tp_overlap_comm: bool):
        run_tp_layer_fwd_bwd(tp_size, tp_overlap_comm, column_parallel=True, use_tp_model_init=True)


@pytest.mark.parametrize("tp_size", [2, 4])
class TestTpDataloaderCorrectness(DistributedTest):
    world_size = 4
    reuse_dist_env = False

    def test(self, tp_size: int):
        skip_on_device()
        hidden_dim = 128
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-6
                }
            },
            "tensor_parallel": {
                "autotp_size": tp_size,
                "partition_config": {
                    "use_default_specs": False,
                    "layer_specs": [{
                        "patterns": [".*\\.weight$"],
                        "partition_type": "skip",
                    }],
                }
            },
            "zero_optimization": {
                "stage": 0,
            }
        }
        if preferred_dtype() is torch.float16:
            config_dict["fp16"] = {"enabled": True}
        elif preferred_dtype() is torch.bfloat16:
            config_dict["bf16"] = {"enabled": True}

        model = SimpleModel(hidden_dim=hidden_dim)
        model, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)
        torch.manual_seed(42)

        data_loader = random_dataloader(model=model,
                                        total_samples=3,
                                        hidden_dim=hidden_dim,
                                        device=model.device,
                                        dtype=preferred_dtype())
        dist.barrier()
        with should_assert_with_msg(
                "Data inconsistency within the TP group. Please check the Dataloader implementation to ensure consistency."
        ):
            for batch in data_loader:
                batch[0] += dist.get_rank()
                model(batch[0], batch[1])

        model = SimpleModel(hidden_dim=hidden_dim)
        model, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)
        data_loader = random_dataloader(model=model,
                                        total_samples=3,
                                        hidden_dim=hidden_dim,
                                        device=model.device,
                                        dtype=preferred_dtype())
        for batch in data_loader:
            dist.broadcast(batch[0],
                           src=groups.get_tensor_model_parallel_src_rank(),
                           group=groups.get_tensor_model_parallel_group())
            dist.broadcast(batch[1],
                           src=groups.get_tensor_model_parallel_src_rank(),
                           group=groups.get_tensor_model_parallel_group())
            model(batch[0], batch[1])


def process_linear_layer(hidden_dim, input, output_dim=None):
    torch.manual_seed(42)
    if output_dim is None:
        output_dim = hidden_dim
    torch_linear = nn.Linear(hidden_dim,
                             output_dim,
                             dtype=preferred_dtype(),
                             device=get_accelerator().current_device_name())
    torch_out = torch_linear(input)
    torch_loss = torch_out.sum()
    torch_loss.backward()
    return torch_linear, torch_out


def run_tp_layer_fwd_bwd(tp_size,
                         tp_overlap_comm,
                         column_parallel,
                         use_tp_model_init=False,
                         gather_output=False,
                         output_dim=None):
    skip_on_device()
    hidden_dim = 128
    batch_size_per_device = 1
    config_dict = {
        "train_micro_batch_size_per_gpu": 1,
        "steps_per_print": 1,
        "optimizer": {
            "type": "Adam",
            "params": {
                "lr": 1e-6
            }
        },
        "tensor_parallel": {
            "autotp_size": tp_size,
            "tp_overlap_comm": tp_overlap_comm
        },
        "zero_optimization": {
            "stage": 0,
        }
    }
    partition_type = "column" if column_parallel else "row"
    config_dict["tensor_parallel"]["partition_config"] = {
        "use_default_specs":
        False,
        "layer_specs": [{
            "patterns": [".*\\.weight$"],
            "partition_type": partition_type,
            "gather_output": gather_output,
        }],
    }
    if preferred_dtype() is torch.float16:
        config_dict["fp16"] = {"enabled": True}
    elif preferred_dtype() is torch.bfloat16:
        config_dict["bf16"] = {"enabled": True}

    model = SequentialLinearModel(hidden_dim=hidden_dim)
    if use_tp_model_init:
        reset_tp_model_init_state()
        deepspeed.tp_model_init(model, tp_size=tp_size, dtype=preferred_dtype())
        mpu = DummyMPU(tp_world_size=tp_size)
        model, _, _, _ = deepspeed.initialize(model=model,
                                              model_parameters=model.parameters(),
                                              config=config_dict,
                                              mpu=mpu)
    else:
        model, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)

    input = torch.randn(batch_size_per_device,
                        hidden_dim,
                        dtype=preferred_dtype(),
                        requires_grad=True,
                        device=get_accelerator().current_device_name())
    dist.broadcast(input,
                   model.mpu.get_tensor_model_parallel_src_rank(),
                   group=model.mpu.get_tensor_model_parallel_group())

    # Note: correctness checks below use standalone TP wrappers and do not
    # rely on the model's AutoTP-partitioned parameters.
    torch_linear, torch_out = process_linear_layer(hidden_dim, input, output_dim=output_dim)
    if column_parallel:
        linear = LinearLayer(deepcopy(torch_linear),
                             model.mpu.get_tensor_model_parallel_group(),
                             gather_output=gather_output)
        out = linear(input.to(get_accelerator().current_device_name()))
        loss = out.sum()
        loss.backward()

        expected_out = torch_out
        output_partition_sizes = list(linear._partition_sizes)
        tp_rank = model.mpu.get_tensor_model_parallel_rank()
        if not gather_output:
            shard_offset = sum(output_partition_sizes[:tp_rank])
            expected_out = torch_out.narrow(-1, shard_offset, output_partition_sizes[tp_rank])
        torch_grad = torch_linear.weight.grad.split(output_partition_sizes, dim=0)[tp_rank]
        torch_bias_grad = torch_linear.bias.grad.split(output_partition_sizes, dim=0)[tp_rank]

        torch.testing.assert_close(linear.bias.grad,
                                   torch_bias_grad.to(get_accelerator().current_device_name()),
                                   atol=1e-3,
                                   rtol=1e-3)
        torch.testing.assert_close(linear.weight.grad,
                                   torch_grad.to(get_accelerator().current_device_name()),
                                   atol=1e-3,
                                   rtol=1e-3)
        torch.testing.assert_close(expected_out.to(get_accelerator().current_device_name()).contiguous(),
                                   out.contiguous(),
                                   atol=1e-2,
                                   rtol=1e-2)
    else:
        linear = LinearAllreduce(deepcopy(torch_linear), model.mpu.get_tensor_model_parallel_group())
        input_ = torch.chunk(input, tp_size, dim=-1)[model.mpu.get_tensor_model_parallel_rank()]
        out = linear(input_.to(get_accelerator().current_device_name()))
        loss = out.sum()
        loss.backward()

        torch_grad = torch.chunk(torch_linear.weight.grad, tp_size, dim=1)[model.mpu.get_tensor_model_parallel_rank()]
        torch_bias_grad = torch_linear.bias.grad
        torch.testing.assert_close(linear.bias.grad,
                                   torch_bias_grad.to(get_accelerator().current_device_name()),
                                   atol=1e-3,
                                   rtol=1e-3)
        torch.testing.assert_close(linear.weight.grad,
                                   torch_grad.to(get_accelerator().current_device_name()),
                                   atol=1e-3,
                                   rtol=1e-3)
        torch.testing.assert_close(out, torch_out.to(get_accelerator().current_device_name()), atol=1e-2, rtol=1e-2)


@pytest.mark.sequential
@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("tp_overlap_comm", [True, False])
class TestTpLayerFwdBwd(DistributedTest):
    world_size = 4
    reuse_dist_env = False

    def testRowParallel(self, tp_size: int, tp_overlap_comm: bool):
        run_tp_layer_fwd_bwd(tp_size, tp_overlap_comm, column_parallel=False)

    def testColumnParallel(self, tp_size: int, tp_overlap_comm: bool):
        run_tp_layer_fwd_bwd(tp_size, tp_overlap_comm, column_parallel=True)

    def testGatheredColumnParallel(self, tp_size: int, tp_overlap_comm: bool):
        run_tp_layer_fwd_bwd(tp_size, tp_overlap_comm, column_parallel=True, gather_output=True)

    def testUnevenGatheredColumnParallel(self, tp_size: int, tp_overlap_comm: bool):
        run_tp_layer_fwd_bwd(tp_size, tp_overlap_comm, column_parallel=True, gather_output=True, output_dim=129)


class TestYuanOutputProjectionBias(DistributedTest):
    """Yuan's output projection must keep its bias whole across a real tensor-parallel group.

    LinearAllreduce sums the ranks' partial products and adds the bias once afterwards, so the
    partition has to hand every rank the whole bias. It used to raise on a bias here, and
    dividing the bias by the world size instead would shrink the output's bias by that factor.
    This runs the injected layer, its process group and its real forward against the unsharded
    linear.
    """
    world_size = [2, 4]
    reuse_dist_env = False

    def test_forward_and_backward_match_the_unsharded_layer(self):
        skip_on_device()
        tp_group = dist.get_world_group()
        tp_rank = dist.get_rank(group=tp_group)
        tp_size = dist.get_world_size(group=tp_group)
        num_heads, head_dim, out_features = 8, 4, 12
        device = get_accelerator().current_device_name()

        set_autotp_mode(training=True)
        try:
            torch.manual_seed(0)
            torch_linear = nn.Linear(num_heads * head_dim, out_features, bias=True)
            layer = Yuan_LinearAllreduce(deepcopy(torch_linear),
                                         tp_group,
                                         name='o_proj',
                                         tp_meta=AutoTPMeta(num_kv_heads=num_heads)).to(device)
            x = torch.randn(3, num_heads * head_dim)
            torch_out = torch_linear(x)
            torch_out.sum().backward()

            # Each rank receives the attention output for its own value heads.
            columns = torch.cat([
                torch.arange(head * head_dim, (head + 1) * head_dim)
                for head in shared_qk_value_head_ids(num_heads, tp_size, tp_rank)
            ])
            out = layer(x[:, columns].to(device))
            out.sum().backward()

            torch.testing.assert_close(out, torch_out.to(device), atol=1e-2, rtol=1e-2)
            torch.testing.assert_close(layer.bias.grad, torch_linear.bias.grad.to(device), atol=1e-3, rtol=1e-3)
            torch.testing.assert_close(layer.weight.grad,
                                       torch_linear.weight.grad[:, columns].to(device),
                                       atol=1e-3,
                                       rtol=1e-3)
        finally:
            set_autotp_mode(training=False)


def test_replicated_kv_gradient_hook_and_staging(monkeypatch):
    import deepspeed.module_inject.layers as layers_module

    kv_start = 3
    # Some backends return the weight gradient in a transposed layout.
    grad = torch.arange(40.0).reshape(5, 8).t()
    assert grad.shape == (8, 5) and not grad.is_contiguous()

    collectives = []

    def fake_all_reduce(tensor, group=None):
        collectives.append((tuple(tensor.shape), tensor.is_contiguous()))
        tensor.fill_(-1.0)

    # Collective backends reject non-contiguous inputs, so the test stands in for that
    # documented contract and records what actually reaches the backend.
    monkeypatch.setattr(layers_module.dist, "all_reduce", fake_all_reduce)
    reduced = _sum_replicated_kv_gradient(grad, kv_start, group=None)

    assert collectives == [((5, 5), True)]
    torch.testing.assert_close(reduced[:kv_start], grad[:kv_start])
    torch.testing.assert_close(reduced[kv_start:], torch.full((5, 5), -1.0))
    assert not reduced.is_contiguous()

    # PyTorch < 2.1 AccumulateGrad hooks receive (grad_inputs, grad_outputs).
    param = nn.Parameter(torch.zeros(4, 2))
    param.grad = torch.ones(4, 2)
    monkeypatch.setattr(layers_module.dist, "all_reduce", lambda tensor, group=None: tensor.fill_(7.0))
    reducer = _ReplicatedKvGradReducer(param, kv_start=2, group=None)
    reducer.post_accumulate_hook((torch.empty_like(param.grad), ), (torch.empty_like(param.grad), ))
    torch.testing.assert_close(param.grad[:2], torch.ones(2, 2))
    torch.testing.assert_close(param.grad[2:], torch.full((2, 2), 7.0))


def _run_two_accumulated_backwards(monkeypatch, register_tensor_hook):
    import deepspeed.module_inject.layers as layers_module
    from deepspeed.utils.torch import register_grad_hook

    param = nn.Parameter(torch.zeros(4, 1))
    # Simulate a two-rank TP sum on the replicated K/V rows.
    monkeypatch.setattr(layers_module.dist, "all_reduce", lambda tensor, group=None: tensor.mul_(2))
    reducer = _ReplicatedKvGradReducer(param, kv_start=2, group=None)
    if register_tensor_hook:
        param.register_hook(reducer.tensor_hook)
    register_grad_hook(param, reducer.post_accumulate_hook)
    for _ in range(2):
        (param * 1.0).sum().backward()
    return param


@pytest.mark.parametrize("register_tensor_hook", [True, False])
def test_replicated_kv_gradient_reduces_each_micro_batch_once(monkeypatch, register_tensor_hook):
    # The second case simulates the torch_npu path where the plain tensor hook is skipped under
    # ZeRO 1/2. The post-accumulate fallback must reduce only the new K/V rows, not the whole
    # accumulated gradient.
    param = _run_two_accumulated_backwards(monkeypatch, register_tensor_hook)
    torch.testing.assert_close(param.grad, torch.tensor([[2.0], [2.0], [4.0], [4.0]]))


def test_replicated_kv_gradient_defers_to_accumulation_boundary(monkeypatch):
    import deepspeed.module_inject.layers as layers_module
    from deepspeed.utils.torch import register_grad_hook

    param = nn.Parameter(torch.zeros(4, 1))
    calls = []

    def fake_all_reduce(tensor, group=None):
        calls.append(tensor.shape)
        tensor.mul_(2)

    monkeypatch.setattr(layers_module, "_all_reduce_replicated_kv_rows", fake_all_reduce)
    reducer = _ReplicatedKvGradReducer(param, kv_start=2, group=None)
    param.register_hook(reducer.tensor_hook)
    register_grad_hook(param, reducer.post_accumulate_hook)
    try:
        reducer.set_accumulation_state(is_boundary=False, defer_allowed=True)
        (param * 1.0).sum().backward()
        assert calls == []

        reducer.set_accumulation_state(is_boundary=True, defer_allowed=True)
        (param * 1.0).sum().backward()
        assert calls == [(2, 1)]
        torch.testing.assert_close(param.grad, torch.tensor([[2.0], [2.0], [4.0], [4.0]]))
    finally:
        reducer.set_accumulation_state(is_boundary=True, defer_allowed=False)


def test_replicated_kv_gradient_deferred_boundary_reduces_new_rows(monkeypatch):
    """A reentrant boundary can run the post hook more than once in one backward."""
    import deepspeed.module_inject.layers as layers_module

    param = nn.Parameter(torch.zeros(4, 1))
    calls = []

    def fake_all_reduce(tensor, group=None):
        calls.append(tensor.shape)
        tensor.mul_(2)

    monkeypatch.setattr(layers_module, "_all_reduce_replicated_kv_rows", fake_all_reduce)
    reducer = _ReplicatedKvGradReducer(param, kv_start=2, group=None)
    reducer.set_accumulation_state(is_boundary=True, defer_allowed=True)

    param.grad = torch.ones(4, 1)
    reducer.post_accumulate_hook()
    torch.testing.assert_close(param.grad, torch.tensor([[1.0], [1.0], [2.0], [2.0]]))

    # A later phase adds one more local contribution to the K/V rows.
    param.grad[2:] += 1.0
    reducer.post_accumulate_hook()
    assert calls == [(2, 1), (2, 1)]
    torch.testing.assert_close(param.grad, torch.tensor([[1.0], [1.0], [4.0], [4.0]]))


@pytest.mark.parametrize("tensor_hook_first_micro_batch", [True, False])
def test_replicated_kv_gradient_fallback_spans_the_whole_window(monkeypatch, tensor_hook_first_micro_batch):
    """The fallback delta must survive the non-boundary prologues of a long window.

    torch_npu skips the plain tensor hook under ZeRO 1/2, so the post-accumulate fallback
    reduces each micro-batch; a non-boundary prologue must not forget earlier rows.
    """
    import deepspeed.module_inject.layers as layers_module
    from deepspeed.utils.torch import register_grad_hook

    param = nn.Parameter(torch.zeros(4, 1))
    calls = []

    def fake_all_reduce(tensor, group=None):
        calls.append(tensor.shape)
        tensor.mul_(2)

    monkeypatch.setattr(layers_module, "_all_reduce_replicated_kv_rows", fake_all_reduce)
    reducer = _ReplicatedKvGradReducer(param, kv_start=2, group=None)
    # Stand in for the backend that skips the hook on later micro-batches as well as for the
    # plain skipped-hook path: either way every K/V row must be reduced exactly once.
    handle = param.register_hook(reducer.tensor_hook) if tensor_hook_first_micro_batch else None
    register_grad_hook(param, reducer.post_accumulate_hook)
    try:
        for micro in range(3):
            reducer.set_accumulation_state(is_boundary=(micro == 2), defer_allowed=False)
            (param * 1.0).sum().backward()
            if micro == 0 and handle is not None:
                handle.remove()
        assert calls == [(2, 1)] * 3
        torch.testing.assert_close(param.grad, torch.tensor([[3.0], [3.0], [6.0], [6.0]]))
    finally:
        reducer.set_accumulation_state(is_boundary=True, defer_allowed=False)


def test_replicated_kv_gradient_fallback_reduces_a_cleared_gradient_whole(monkeypatch):
    """A non-local window clears param.grad every micro-batch; reduce each one whole.

    BF16_Optimizer (immediate_grad_update=False) zeroes the same tensor in place before each
    backward. With the tensor hook skipped, the fallback sees only this micro-batch's rows.
    """
    import deepspeed.module_inject.layers as layers_module

    param = nn.Parameter(torch.zeros(4, 1))
    param.grad = torch.zeros(4, 1)
    calls = []

    def fake_all_reduce(tensor, group=None):
        calls.append(tensor.shape)
        tensor.mul_(2)

    monkeypatch.setattr(layers_module, "_all_reduce_replicated_kv_rows", fake_all_reduce)
    reducer = _ReplicatedKvGradReducer(param, kv_start=2, group=None)
    try:
        for local in (1.0, 2.0):
            # BF16 zeroes in place after the prologue; only this micro-batch's rows remain.
            reducer.set_accumulation_state(is_boundary=False, defer_allowed=False, gradient_accumulates=False)
            param.grad.zero_()
            param.grad[2:] += local
            reducer.post_accumulate_hook()
            torch.testing.assert_close(param.grad[2:], torch.full((2, 1), 2 * local))
        assert calls == [(2, 1), (2, 1)]
    finally:
        reducer.set_accumulation_state(is_boundary=True, defer_allowed=False)


def test_replicated_kv_gradient_clears_the_snapshot_across_a_non_local_window(monkeypatch):
    """A local window after a non-local one must not reuse the earlier snapshot."""
    import deepspeed.module_inject.layers as layers_module

    param = nn.Parameter(torch.zeros(4, 1))
    param.grad = torch.zeros(4, 1)
    monkeypatch.setattr(layers_module, "_all_reduce_replicated_kv_rows", lambda tensor, group=None: tensor.mul_(2))
    reducer = _ReplicatedKvGradReducer(param, kv_start=2, group=None)
    try:
        for accumulates, local in ((True, 1.0), (False, 2.0), (True, 3.0)):
            reducer.set_accumulation_state(is_boundary=False, defer_allowed=False, gradient_accumulates=accumulates)
            param.grad.zero_()
            param.grad[2:] += local
            reducer.post_accumulate_hook()
            torch.testing.assert_close(param.grad[2:], torch.full((2, 1), 2 * local))
    finally:
        reducer.set_accumulation_state(is_boundary=True, defer_allowed=False)


def test_replicated_kv_gradient_reentrant_fallback_reduces_only_new_rows(monkeypatch):
    """Two post-accumulate hooks in one non-cumulative backward must not reduce twice."""
    import deepspeed.module_inject.layers as layers_module

    param = nn.Parameter(torch.zeros(4, 1))
    param.grad = torch.zeros(4, 1)
    monkeypatch.setattr(layers_module, "_all_reduce_replicated_kv_rows", lambda tensor, group=None: tensor.mul_(2))
    reducer = _ReplicatedKvGradReducer(param, kv_start=2, group=None)
    try:
        reducer.set_accumulation_state(is_boundary=False, defer_allowed=False, gradient_accumulates=False)
        param.grad[2:] += 1.0
        reducer.post_accumulate_hook()
        torch.testing.assert_close(param.grad[2:], torch.full((2, 1), 2.0))

        # A second reentrant region adds one more contribution in the same backward.
        param.grad[2:] += 1.0
        reducer.post_accumulate_hook()
        torch.testing.assert_close(param.grad[2:], torch.full((2, 1), 4.0))
    finally:
        reducer.set_accumulation_state(is_boundary=True, defer_allowed=False)


def test_replicated_kv_gradient_cumulative_non_local_window_uses_the_delta(monkeypatch):
    """A coalesced window keeps param.grad cumulative even when the stage is non-local."""
    import deepspeed.module_inject.layers as layers_module

    param = nn.Parameter(torch.zeros(4, 1))
    param.grad = torch.zeros(4, 1)
    monkeypatch.setattr(layers_module, "_all_reduce_replicated_kv_rows", lambda tensor, group=None: tensor.mul_(2))
    reducer = _ReplicatedKvGradReducer(param, kv_start=2, group=None)
    try:
        for _ in range(2):
            reducer.set_accumulation_state(is_boundary=False, defer_allowed=False, gradient_accumulates=True)
            param.grad[2:] += 1.0
            reducer.post_accumulate_hook()
        torch.testing.assert_close(param.grad[2:], torch.full((2, 1), 4.0))
    finally:
        reducer.set_accumulation_state(is_boundary=True, defer_allowed=False)


def test_replicated_kv_gradient_snapshot_does_not_keep_the_full_gradient_alive(monkeypatch):
    """The reentrant snapshot keeps the small K/V copy, not the whole fused gradient."""
    import gc
    import weakref
    import deepspeed.module_inject.layers as layers_module

    param = nn.Parameter(torch.zeros(4, 1))
    param.grad = torch.zeros(4, 1)
    monkeypatch.setattr(layers_module, "_all_reduce_replicated_kv_rows", lambda tensor, group=None: tensor.mul_(2))
    reducer = _ReplicatedKvGradReducer(param, kv_start=2, group=None)
    try:
        reducer.set_accumulation_state(is_boundary=False, defer_allowed=False, gradient_accumulates=False)
        param.grad[2:] += 1.0
        grad_ref = weakref.ref(param.grad)
        reducer.post_accumulate_hook()
        assert grad_ref() is not None

        param.grad = None
        gc.collect()
        assert grad_ref() is None
        assert reducer._kv is not None
    finally:
        reducer.set_accumulation_state(is_boundary=True, defer_allowed=False)


def _remove_kv_tensor_hooks(engine):
    removed = 0
    for reducer in engine._replicated_kv_reducers:
        hooks = getattr(reducer.param, "_backward_hooks", None) or {}
        for key, hook in list(hooks.items()):
            if getattr(hook, "__self__", None) is reducer:
                del hooks[key]
                removed += 1
    assert removed == len(engine._replicated_kv_reducers)
    return removed


def test_replicated_kv_gradient_boundary_only_deferred_window(monkeypatch):
    """A boundary-only window must not reuse the previous window's reentrant state."""
    import deepspeed.module_inject.layers as layers_module

    param = nn.Parameter(torch.zeros(4, 1))
    param.grad = torch.zeros(4, 1)
    monkeypatch.setattr(layers_module, "_all_reduce_replicated_kv_rows", lambda tensor, group=None: tensor.mul_(2))
    reducer = _ReplicatedKvGradReducer(param, kv_start=2, group=None)
    try:
        # Window 1: a deferred partial followed by the boundary.
        reducer.set_accumulation_state(is_boundary=False, defer_allowed=True)
        param.grad[2:] += 1.0
        reducer.post_accumulate_hook()
        reducer.set_accumulation_state(is_boundary=True, defer_allowed=True)
        reducer.post_accumulate_hook()
        torch.testing.assert_close(param.grad[2:], torch.full((2, 1), 2.0))

        # Window 2: its only backward is the boundary; the tensor is cleared in place.
        param.grad.zero_()
        param.grad[2:] += 2.0
        reducer.set_accumulation_state(is_boundary=True, defer_allowed=True)
        reducer.post_accumulate_hook()
        torch.testing.assert_close(param.grad[2:], torch.full((2, 1), 4.0))
    finally:
        reducer.set_accumulation_state(is_boundary=True, defer_allowed=False)


@contextmanager
def _count_kv_gradient_all_reduces(kv_rows, hidden):
    """Count the K/V-row all-reduces issued by the fused c_attn gradient hook.

    The hook runs in the autograd thread, so the test observes it by wrapping the collective it
    calls. Only the replicated K/V slices have these shapes; the other all-reduces in the step
    operate on full activations or gradients.
    """
    import deepspeed.module_inject.layers as layers_module

    counts = {"weight": 0, "bias": 0}
    original_all_reduce = layers_module.dist.all_reduce

    def counting_all_reduce(tensor, *args, **kwargs):
        shape = tuple(tensor.shape)
        if shape == (kv_rows, hidden):
            counts["weight"] += 1
        elif shape == (kv_rows, ):
            counts["bias"] += 1
        return original_all_reduce(tensor, *args, **kwargs)

    layers_module.dist.all_reduce = counting_all_reduce
    try:
        yield counts
    finally:
        layers_module.dist.all_reduce = original_all_reduce


class TestGPTBigCodeMultiQueryTraining(DistributedTest):
    """GPTBigCode MQA must train like one device under AutoTP.

    TP=2 covers ZeRO 0/1/2/3 with DP=2; TP=4 covers the four-way query split. Each rank's
    partial K/V gradient must be summed, and the hook is asserted in every case.
    """
    world_size = 4
    reuse_dist_env = False

    @pytest.mark.parametrize("zero_stage", [0, 1, 2, 3])
    def test_matches_single_device_training_tp2(self, zero_stage):
        self._train_and_compare(2, zero_stage)

    def test_matches_single_device_training_tp4(self):
        self._train_and_compare(4, 0)

    def _train_and_compare(self, expected_tp, zero_stage):
        skip_on_device()
        assert dist.get_world_size() == 4, (f"this case expects four ranks, got {dist.get_world_size()}")
        transformers = pytest.importorskip("transformers")
        hidden, heads, steps, lr = 32, 4, 4, 0.5
        kv_rows = 2 * (hidden // heads)
        device = torch.device(get_accelerator().current_device_name())

        def build_model():
            torch.manual_seed(0)
            config = transformers.GPTBigCodeConfig(vocab_size=64,
                                                   n_positions=32,
                                                   n_embd=hidden,
                                                   n_layer=2,
                                                   n_head=heads,
                                                   multi_query=True,
                                                   attn_pdrop=0.0,
                                                   resid_pdrop=0.0,
                                                   embd_pdrop=0.0)
            return transformers.GPTBigCodeForCausalLM(config)

        batches = [
            torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(step)).to(device)
            for step in range(steps)
        ]

        reference = build_model().to(device)
        # Plain SGD: Adam would turn floating-point noise on gradients that are zero in the unsharded
        # model into visible updates and blur the comparison.
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=lr)
        reference_losses = []
        reference_kv_grads = None
        for input_ids in batches:
            loss = reference(input_ids=input_ids, labels=input_ids).loss
            loss.backward()
            if zero_stage == 0 and reference_kv_grads is None:
                c_attn = reference.transformer.h[0].attn.c_attn
                reference_kv_grads = (c_attn.weight.grad[hidden:].clone(), c_attn.bias.grad[hidden:].clone())
            reference_optimizer.step()
            reference_optimizer.zero_grad()
            reference_losses.append(loss.item())

        ds_config = {
            "train_micro_batch_size_per_gpu": 2,
            "optimizer": {
                "type": "SGD",
                "params": {
                    "lr": lr,
                },
            },
            # The reference does not clip, and DeepSpeed clips to norm 1.0 by default.
            "gradient_clipping": 0.0,
            "zero_allow_untested_optimizer": True,
            "tensor_parallel": {
                "autotp_size": expected_tp,
            },
            "zero_optimization": {
                "stage": zero_stage,
            },
        }
        try:
            engine, _, _, _ = deepspeed.initialize(model=build_model(), config=ds_config)
            c_attn = engine.module.transformer.h[0].attn.c_attn

            if zero_stage == 0:
                # Every rank must hold its query rows plus the whole K/V block.
                expected_query_width = hidden // expected_tp
                assert c_attn.weight.shape[0] == expected_query_width + kv_rows

                # Checkpoint metadata must describe the same shard the partition built.
                checkpoint_map = c_attn._bigcode_affine_map((hidden + kv_rows, hidden))
                assert checkpoint_map is not None
                assert checkpoint_map.shard_shapes[c_attn.tp_index] == tuple(c_attn.weight.shape)

            losses = []
            for step, input_ids in enumerate(batches):
                if step == 0:
                    with _count_kv_gradient_all_reduces(kv_rows, hidden) as hook_calls:
                        loss = engine(input_ids=input_ids, labels=input_ids).loss
                        engine.backward(loss)
                    assert hook_calls["weight"] > 0, "the K/V weight gradient hook did not run"
                    if c_attn.bias is not None:
                        assert hook_calls["bias"] > 0, "the K/V bias gradient hook did not run"
                    if zero_stage == 0:
                        # The shared rows' gradient on every rank must be the whole gradient,
                        # not the part from this rank's heads.
                        torch.testing.assert_close(c_attn.weight.grad[-kv_rows:], reference_kv_grads[0])
                        torch.testing.assert_close(c_attn.bias.grad[-kv_rows:], reference_kv_grads[1])
                else:
                    loss = engine(input_ids=input_ids, labels=input_ids).loss
                    engine.backward(loss)
                engine.step()
                losses.append(loss.item())

            torch.testing.assert_close(torch.tensor(losses), torch.tensor(reference_losses), atol=1e-5, rtol=0)
            if zero_stage == 0:
                kv_on_ranks = [None] * dist.get_world_size()
                dist.all_gather_object(kv_on_ranks, c_attn.weight.detach()[-kv_rows:].cpu())
                assert all(torch.equal(kv, kv_on_ranks[0]) for kv in kv_on_ranks)
        finally:
            reset_tp_model_init_state()

    @pytest.mark.parametrize("zero_stage,bf16,offload_optimizer,grad_accum_fp32", [
        (0, False, False, False),
        (1, False, False, False),
        (2, False, False, False),
        (3, False, False, False),
        (3, False, True, False),
        (0, True, False, False),
        (1, True, False, True),
        (2, True, True, False),
    ])
    def test_global_grad_norm_matches_single_device_tp2(self, zero_stage, bf16, offload_optimizer, grad_accum_fp32):
        """Replicated K/V rows in fused c_attn must be counted once in the global gradient norm."""
        skip_on_device()
        if bf16 and not get_accelerator().is_bf16_supported():
            pytest.skip("bf16 is not supported on this accelerator")
        assert dist.get_world_size() == 4
        transformers = pytest.importorskip("transformers")
        hidden, heads, steps, lr = 32, 4, 3, 0.2
        kv_rows = 2 * (hidden // heads)
        device = torch.device(get_accelerator().current_device_name())

        def build_model():
            torch.manual_seed(0)
            config = transformers.GPTBigCodeConfig(vocab_size=64,
                                                   n_positions=32,
                                                   n_embd=hidden,
                                                   n_layer=2,
                                                   n_head=heads,
                                                   multi_query=True,
                                                   attn_pdrop=0.0,
                                                   resid_pdrop=0.0,
                                                   embd_pdrop=0.0)
            return transformers.GPTBigCodeForCausalLM(config)

        batches = [
            torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(step + 10)).to(device)
            for step in range(steps)
        ]

        # Compare global norm and multi-step clipped trajectory against an unsharded reference.
        ref_dtype = torch.bfloat16 if bf16 else torch.float32
        reference = build_model().to(device=device, dtype=ref_dtype)
        ref_params = list(reference.parameters())
        ref_optimizer = torch.optim.SGD(ref_params, lr=lr)
        max_norm = 0.5
        ref_norms = []
        ref_losses = []
        for input_ids in batches:
            loss = reference(input_ids=input_ids, labels=input_ids).loss
            loss.backward()
            total_norm = torch.sqrt(sum((p.grad.detach().cpu().double()**2).sum() for p in ref_params))
            ref_norms.append(float(total_norm))
            clip_coef = min(1.0, max_norm / (float(total_norm) + 1e-6))
            for p in ref_params:
                p.grad.detach().mul_(clip_coef)
            ref_optimizer.step()
            ref_optimizer.zero_grad()
            ref_losses.append(loss.item())

        ds_config = {
            "train_micro_batch_size_per_gpu": 2,
            "optimizer": {
                "type": "SGD",
                "params": {
                    "lr": lr,
                },
            },
            "bf16": {
                "enabled": bf16,
            },
            "gradient_clipping": max_norm,
            "zero_allow_untested_optimizer": True,
            "tensor_parallel": {
                "autotp_size": 2,
            },
            "zero_optimization": {
                "stage": zero_stage,
            },
        }
        if offload_optimizer:
            ds_config["zero_optimization"]["offload_optimizer"] = {
                "device": "cpu",
                "pin_memory": False,
            }
        if grad_accum_fp32:
            ds_config["data_types"] = {"grad_accum_dtype": "fp32"}

        engine = None
        try:
            try:
                engine, _, _, _ = deepspeed.initialize(model=build_model(), config=ds_config)
                c_attn = engine.module.transformer.h[0].attn.c_attn
                w_shape = getattr(c_attn.weight, "ds_shape", c_attn.weight.shape)
                w_numel = getattr(c_attn.weight, "ds_numel", c_attn.weight.numel())
                expected_kv_start = w_shape[0] - kv_rows
                expected_w_range = (expected_kv_start * hidden, w_numel)
                assert get_tp_replicated_flat_range(c_attn.weight) == expected_w_range
                if c_attn.bias is not None:
                    b_numel = getattr(c_attn.bias, "ds_numel", c_attn.bias.numel())
                    assert get_tp_replicated_flat_range(c_attn.bias) == (expected_kv_start, b_numel)

                ds_losses = []
                for step, input_ids in enumerate(batches):
                    loss = engine(input_ids=input_ids, labels=input_ids).loss
                    engine.backward(loss)
                    engine.step()
                    norm = engine.get_global_grad_norm()
                    atol = 5e-2 if bf16 else 1e-4
                    torch.testing.assert_close(torch.tensor(float(norm)),
                                               torch.tensor(ref_norms[step]),
                                               atol=atol,
                                               rtol=1e-2 if bf16 else 1e-4)
                    ds_losses.append(loss.item())

                torch.testing.assert_close(torch.tensor(ds_losses),
                                           torch.tensor(ref_losses),
                                           atol=5e-2 if bf16 else 1e-5,
                                           rtol=1e-2 if bf16 else 0)
                if zero_stage == 0:
                    # Clipping must scale full K/V gradients so replicated rows remain identical across TP ranks.
                    kv_on_ranks = [None] * dist.get_world_size()
                    dist.all_gather_object(kv_on_ranks, c_attn.weight.detach()[-kv_rows:].cpu())
                    assert all(torch.equal(kv, kv_on_ranks[0]) for kv in kv_on_ranks)
            finally:
                if engine is not None:
                    engine.destroy()
        finally:
            reset_tp_model_init_state()

    @pytest.mark.parametrize("zero_stage,bf16,offload_optimizer,grad_accum_fp32", [
        (0, False, False, False),
        (0, True, False, False),
        (1, True, False, True),
        (2, True, True, False),
        (2, True, True, True),
        (3, False, True, False),
    ])
    def test_kv_dominant_clipping_and_weight_updates_tp2(self, zero_stage, bf16, offload_optimizer, grad_accum_fp32):
        """When replicated K/V gradients dominate the norm, BF16 and offload paths must clip and update accurately."""
        skip_on_device()
        if bf16 and not get_accelerator().is_bf16_supported():
            pytest.skip("bf16 is not supported on this accelerator")
        assert dist.get_world_size() == 4
        transformers = pytest.importorskip("transformers")
        hidden, heads, lr = 32, 4, 0.25
        kv_rows = 2 * (hidden // heads)
        device = torch.device(get_accelerator().current_device_name())

        def build_kv_only_model():
            torch.manual_seed(0)
            config = transformers.GPTBigCodeConfig(vocab_size=64,
                                                   n_positions=32,
                                                   n_embd=hidden,
                                                   n_layer=1,
                                                   n_head=heads,
                                                   multi_query=True,
                                                   attn_pdrop=0.0,
                                                   resid_pdrop=0.0,
                                                   embd_pdrop=0.0)
            model = transformers.GPTBigCodeForCausalLM(config)
            c_attn = model.transformer.h[0].attn.c_attn
            for p in model.parameters():
                p.requires_grad_(p is c_attn.weight or p is c_attn.bias)
            return model

        input_ids = torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(42)).to(device)
        ref_dtype = torch.bfloat16 if bf16 else torch.float32
        reference = build_kv_only_model().to(device=device, dtype=ref_dtype)
        ref_c_attn = reference.transformer.h[0].attn.c_attn
        loss = (reference(input_ids=input_ids, labels=input_ids).loss * 100.0)
        loss.backward()
        ref_params = [p for p in reference.parameters() if p.requires_grad]
        ref_norm = float(torch.sqrt(sum((p.grad.detach().cpu().double()**2).sum() for p in ref_params)))
        max_norm = ref_norm * 0.5
        clip_coef = max_norm / (ref_norm + 1e-6)
        assert clip_coef < 0.6
        with torch.no_grad():
            for p in ref_params:
                p.sub_(p.grad * (clip_coef * lr))

        ds_config = {
            "train_micro_batch_size_per_gpu": 2,
            "optimizer": {
                "type": "SGD",
                "params": {
                    "lr": lr,
                },
            },
            "bf16": {
                "enabled": bf16,
            },
            "gradient_clipping": max_norm,
            "zero_allow_untested_optimizer": True,
            "tensor_parallel": {
                "autotp_size": 2,
            },
            "zero_optimization": {
                "stage": zero_stage,
            },
        }
        if offload_optimizer:
            ds_config["zero_optimization"]["offload_optimizer"] = {
                "device": "cpu",
                "pin_memory": False,
            }
        if grad_accum_fp32:
            ds_config["data_types"] = {"grad_accum_dtype": "fp32"}

        engine = None
        try:
            try:
                engine, _, _, _ = deepspeed.initialize(model=build_kv_only_model(), config=ds_config)
                loss = (engine(input_ids=input_ids, labels=input_ids).loss * 100.0)
                engine.backward(loss)
                engine.step()

                norm = float(engine.get_global_grad_norm())
                torch.testing.assert_close(torch.tensor(norm),
                                           torch.tensor(ref_norm),
                                           atol=2e-2 if bf16 else 1e-4,
                                           rtol=2e-2 if bf16 else 1e-4)

                c_attn = engine.module.transformer.h[0].attn.c_attn
                if zero_stage == 3:
                    with deepspeed.zero.GatheredParameters([c_attn.weight, c_attn.bias]):
                        w_kv = c_attn.weight.detach()[-kv_rows:].cpu()
                        b_kv = c_attn.bias.detach()[-kv_rows:].cpu()
                else:
                    w_kv = c_attn.weight.detach()[-kv_rows:].cpu()
                    b_kv = c_attn.bias.detach()[-kv_rows:].cpu()

                update_tol = 1e-2 if bf16 else 1e-5
                torch.testing.assert_close(w_kv.float(),
                                           ref_c_attn.weight.detach()[-kv_rows:].cpu().float(),
                                           atol=update_tol,
                                           rtol=update_tol)
                torch.testing.assert_close(b_kv.float(),
                                           ref_c_attn.bias.detach()[-kv_rows:].cpu().float(),
                                           atol=update_tol,
                                           rtol=update_tol)
            finally:
                if engine is not None:
                    engine.destroy()
        finally:
            reset_tp_model_init_state()

    @pytest.mark.parametrize("zero_stage,bf16,grad_accum_fp32", [
        (1, True, True),
        (2, False, False),
        (3, False, False),
        (3, True, False),
    ])
    def test_nonfinite_excluded_kv_grad_triggers_overflow_tp2(self, zero_stage, bf16, grad_accum_fp32):
        """A nonfinite value in excluded K/V elements on TP rank > 0 must still trigger overflow."""
        skip_on_device()
        if bf16 and not get_accelerator().is_bf16_supported():
            pytest.skip("bf16 is not supported on this accelerator")
        assert dist.get_world_size() == 4
        transformers = pytest.importorskip("transformers")
        hidden, heads = 32, 4
        device = torch.device(get_accelerator().current_device_name())

        def build_model():
            torch.manual_seed(0)
            config = transformers.GPTBigCodeConfig(vocab_size=64,
                                                   n_positions=32,
                                                   n_embd=hidden,
                                                   n_layer=1,
                                                   n_head=heads,
                                                   multi_query=True,
                                                   attn_pdrop=0.0,
                                                   resid_pdrop=0.0,
                                                   embd_pdrop=0.0)
            return transformers.GPTBigCodeForCausalLM(config)

        input_ids = torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(7)).to(device)
        ds_config = {
            "train_micro_batch_size_per_gpu": 2,
            "optimizer": {
                "type": "SGD",
                "params": {
                    "lr": 0.1
                }
            },
            "bf16": {
                "enabled": bf16
            },
            "gradient_clipping": 1.0,
            "zero_allow_untested_optimizer": True,
            "tensor_parallel": {
                "autotp_size": 2
            },
            "zero_optimization": {
                "stage": zero_stage
            },
        }
        if grad_accum_fp32:
            ds_config["data_types"] = {"grad_accum_dtype": "fp32"}

        engine = None
        try:
            try:
                engine, _, _, _ = deepspeed.initialize(model=build_model(), config=ds_config)
                c_attn = engine.module.transformer.h[0].attn.c_attn
                loss = engine(input_ids=input_ids, labels=input_ids).loss
                engine.backward(loss)

                if engine.mpu.get_tensor_model_parallel_rank() == 1:
                    if zero_stage == 1 and bf16 and grad_accum_fp32:
                        for i, group in enumerate(engine.optimizer.bf16_groups):
                            for j, lp in enumerate(group):
                                if lp is c_attn.weight:
                                    engine.optimizer.fp32_groups_gradients[i][j].view(-1)[-1] = float("inf")
                    elif zero_stage == 2:
                        pid = engine.optimizer.get_param_id(c_attn.weight)
                        part_id = dist.get_rank(group=engine.optimizer.real_dp_process_group[0])
                        grad_start = engine.optimizer.grad_start_offset[0][part_id].get(pid)
                        rep_start, rep_end = get_tp_replicated_flat_range(c_attn.weight)
                        for p, g in zip(engine.optimizer.params_in_partition[0],
                                        engine.optimizer.averaged_gradients[0]):
                            if p is c_attn.weight:
                                ov_start = max(grad_start, rep_start)
                                if ov_start < min(grad_start + g.numel(), rep_end):
                                    g.view(-1)[ov_start - grad_start] = float("inf")
                    elif zero_stage == 3:
                        part_rank = engine.optimizer._get_param_partition_rank(c_attn.weight)
                        flat_offset = c_attn.weight.partition_numel() * part_rank
                        rep_start, rep_end = get_tp_replicated_flat_range(c_attn.weight)
                        for p, g in zip(engine.optimizer.fp16_groups[0], engine.optimizer.averaged_gradients[0]):
                            if p is c_attn.weight:
                                ov_start = max(flat_offset, rep_start)
                                if ov_start < min(flat_offset + g.numel(), rep_end):
                                    g.view(-1)[ov_start - flat_offset] = float("inf")

                engine.step()
                assert engine.optimizer.overflow is True
                if zero_stage == 3:
                    with deepspeed.zero.GatheredParameters([c_attn.weight]):
                        assert torch.isfinite(c_attn.weight).all()
                else:
                    assert torch.isfinite(c_attn.weight).all()
            finally:
                if engine is not None:
                    engine.destroy()
        finally:
            reset_tp_model_init_state()

    @pytest.mark.parametrize("zero_stage", [1, 2])
    def test_zero_multigroup_direct_grad_norm_tp2(self, zero_stage):
        """Direct get_grad_norm_direct(grads, params) without group_idx must resolve multi-group offsets."""
        skip_on_device()
        assert dist.get_world_size() == 4
        transformers = pytest.importorskip("transformers")
        hidden, heads = 32, 4
        device = torch.device(get_accelerator().current_device_name())
        torch.manual_seed(0)
        config = transformers.GPTBigCodeConfig(vocab_size=64,
                                               n_positions=32,
                                               n_embd=hidden,
                                               n_layer=1,
                                               n_head=heads,
                                               multi_query=True,
                                               attn_pdrop=0.0,
                                               resid_pdrop=0.0,
                                               embd_pdrop=0.0)
        model = transformers.GPTBigCodeForCausalLM(config)
        c_attn_w = model.transformer.h[0].attn.c_attn.weight
        param_groups = [
            {
                "params": [p for p in model.parameters() if p is not c_attn_w],
                "lr": 0.1
            },
            {
                "params": [c_attn_w],
                "lr": 0.1
            },
        ]
        ds_config = {
            "train_micro_batch_size_per_gpu": 2,
            "optimizer": {
                "type": "SGD",
                "params": {
                    "lr": 0.1
                }
            },
            "gradient_clipping": 1.0,
            "zero_allow_untested_optimizer": True,
            "tensor_parallel": {
                "autotp_size": 2
            },
            "zero_optimization": {
                "stage": zero_stage
            },
        }
        engine = None
        try:
            try:
                engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=param_groups, config=ds_config)
                input_ids = torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(3)).to(device)
                loss = engine(input_ids=input_ids, labels=input_ids).loss
                engine.backward(loss)
                opt = engine.optimizer
                norm_no_group_idx = opt.get_grad_norm_direct(opt.averaged_gradients[1], opt.params_in_partition[1])
                norm_with_group_idx = opt.get_grad_norm_direct(opt.averaged_gradients[1],
                                                               opt.params_in_partition[1],
                                                               process_group=opt.real_dp_process_group[1],
                                                               group_idx=1)
                torch.testing.assert_close(norm_no_group_idx.cpu(), norm_with_group_idx.cpu(), atol=1e-6, rtol=1e-6)
            finally:
                if engine is not None:
                    engine.destroy()
        finally:
            reset_tp_model_init_state()

    def test_zero3_nonzero_padding_excluded_tp2(self):
        """ZeRO-3 norm helpers must ignore partition padding elements beyond ds_numel."""
        skip_on_device()
        assert dist.get_world_size() == 4

        transformers = pytest.importorskip("transformers")
        config = transformers.GPTBigCodeConfig(vocab_size=64,
                                               n_positions=32,
                                               n_embd=14,
                                               n_layer=1,
                                               n_head=2,
                                               multi_query=True,
                                               attn_pdrop=0.0,
                                               resid_pdrop=0.0,
                                               embd_pdrop=0.0)
        model = transformers.GPTBigCodeForCausalLM(config)
        ds_config = {
            "train_micro_batch_size_per_gpu": 1,
            "optimizer": {
                "type": "SGD",
                "params": {
                    "lr": 0.1
                }
            },
            "gradient_clipping": 1.0,
            "zero_allow_untested_optimizer": True,
            "tensor_parallel": {
                "autotp_size": 2
            },
            "zero_optimization": {
                "stage": 3
            },
        }
        engine = None
        try:
            try:
                engine, _, _, _ = deepspeed.initialize(model=model, config=ds_config)
                p = engine.module.transformer.h[0].attn.c_attn.bias
                # hidden=14, heads=2, TP=2 -> Q=7 + K=7 + V=7 -> ds_numel=21; DP=2 -> partition_numel=11 (1 pad elem).
                assert p.ds_numel == 21 and p.partition_numel() == 11
                part_ones = torch.ones_like(p.ds_tensor)
                # TP0 contributes all 21 logical elements (11 on DP0, 10 on DP1; pad excluded).
                # TP1 contributes 7 Q elements (7 on DP0, 0 on DP1; pad excluded). Total = 28.
                direct_norm = engine.optimizer.get_grad_norm_direct([part_ones], [p])
                torch.testing.assert_close(direct_norm.cpu().float()**2,
                                           torch.tensor(float(28.0)),
                                           atol=1e-4,
                                           rtol=1e-4)
                part_norm = engine.optimizer._param_partition_norm2(p, part_ones)
                local_sq = part_norm.float().square()
                dist.all_reduce(local_sq, op=dist.ReduceOp.SUM)
                torch.testing.assert_close(local_sq.cpu(), torch.tensor(float(28.0)), atol=1e-4, rtol=1e-4)
                # Asymmetric single-rank NaN checks: [Inf, NaN] on rank 0 and [1.0, NaN] on rank 1
                # must survive MAX reduction against finite peers and return -1.0 on every rank.
                rank = dist.get_rank()
                part_inf = part_ones.clone()
                part_nan = part_ones.clone()
                if rank == 0:
                    part_inf[0] = float("inf")
                    part_nan[0] = float("nan")
                inf_norm = engine.optimizer.get_grad_norm_direct([part_inf, part_nan], [p, p], norm_type=float("inf"))
                assert float(inf_norm.item()) == -1.0
                part_only_nan = part_ones.clone()
                if rank == 1:
                    part_only_nan[0] = float("nan")
                inf_norm_rank1 = engine.optimizer.get_grad_norm_direct([part_ones, part_only_nan], [p, p],
                                                                       norm_type=float("inf"))
                assert float(inf_norm_rank1.item()) == -1.0
            finally:
                if engine is not None:
                    engine.destroy()
        finally:
            reset_tp_model_init_state()

    @pytest.mark.parametrize("zero_stage", [0, 1, 2])
    def test_muon_engine_rejects_tp_replicated_param_all_ranks(self, zero_stage):
        """All ranks must agree before backward to reject trainable Muon weights with replicated TP slices."""
        skip_on_device()
        assert dist.get_world_size() == 4
        transformers = pytest.importorskip("transformers")
        from deepspeed.runtime.zero.muon.muon_optimizer import MuonWithAuxAdam
        device = torch.device(get_accelerator().current_device_name())

        def build_model():
            config = transformers.GPTBigCodeConfig(vocab_size=64,
                                                   n_positions=32,
                                                   n_embd=32,
                                                   n_layer=1,
                                                   n_head=4,
                                                   multi_query=True,
                                                   attn_pdrop=0.0,
                                                   resid_pdrop=0.0,
                                                   embd_pdrop=0.0)
            return transformers.GPTBigCodeForCausalLM(config)

        ds_config = {
            "train_micro_batch_size_per_gpu": 2,
            "optimizer": {
                "type": "Muon",
                "params": {
                    "lr": 0.02,
                    "torch_adam": True,
                },
            },
            "zero_allow_untested_optimizer": True,
            "tensor_parallel": {
                "autotp_size": 2,
            },
            "zero_optimization": {
                "stage": zero_stage,
            },
        }
        if zero_stage > 0:
            ds_config["zero_optimization"]["reduce_scatter"] = False

        prev_dynamo_disable = torch._dynamo.config.disable
        if device.type == "cpu":
            torch._dynamo.config.disable = True
        try:
            # Trainable c_attn.weight under Muon must raise on every rank before backward.
            engine = None
            try:
                with pytest.raises(NotImplementedError, match="Muon optimizer is not supported"):
                    engine, _, _, _ = deepspeed.initialize(model=build_model(), config=ds_config)
            finally:
                if engine is not None:
                    engine.destroy()
                reset_tp_model_init_state()

            # Frozen c_attn.weight must initialize and step cleanly.
            frozen_model = build_model()
            frozen_model.transformer.h[0].attn.c_attn.weight.requires_grad_(False)
            engine = None
            try:
                engine, _, _, _ = deepspeed.initialize(model=frozen_model, config=ds_config)
                input_ids = torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(7)).to(device)
                loss = engine(input_ids=input_ids, labels=input_ids).loss
                engine.backward(loss)
                engine.step()
            finally:
                if engine is not None:
                    engine.destroy()
                reset_tp_model_init_state()

            # Assigning c_attn.weight to the Adam half (use_muon=False) must also succeed.
            adam_half_cfg = {
                "train_micro_batch_size_per_gpu": 2,
                "zero_allow_untested_optimizer": True,
                "tensor_parallel": {
                    "autotp_size": 2,
                },
                "zero_optimization": {
                    "stage": zero_stage,
                },
            }
            if zero_stage > 0:
                adam_half_cfg["zero_optimization"]["reduce_scatter"] = False

            def make_client_muon(model_params):
                muon_p, adam_p = [], []
                for p in model_params:
                    if not p.requires_grad:
                        continue
                    if p.ndim >= 2 and get_tp_replicated_flat_range(p) is None:
                        p.use_muon = True
                        muon_p.append(p)
                    else:
                        p.use_muon = False
                        adam_p.append(p)
                return MuonWithAuxAdam(
                    [
                        {
                            "params": muon_p,
                            "use_muon": True,
                            "lr": 0.02,
                            "momentum": 0.95,
                            "weight_decay": 0.0,
                        },
                        {
                            "params": adam_p,
                            "use_muon": False,
                            "lr": 0.02,
                            "betas": (0.9, 0.95),
                            "eps": 1e-8,
                            "weight_decay": 0.0,
                        },
                    ],
                    adam_optimizer=torch.optim.AdamW,
                    adam_optimizer_kwargs={},
                )

            engine = None
            try:
                engine, _, _, _ = deepspeed.initialize(model=build_model(),
                                                       optimizer=make_client_muon,
                                                       config=adam_half_cfg)
                input_ids = torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(9)).to(device)
                loss = engine(input_ids=input_ids, labels=input_ids).loss
                engine.backward(loss)
                engine.step()
            finally:
                if engine is not None:
                    engine.destroy()
                reset_tp_model_init_state()
        finally:
            torch._dynamo.config.disable = prev_dynamo_disable

    def test_muon_client_frozen_mixed_group_and_native_torch_muon_tp2(self):
        """Client mixed frozen+trainable Muon group must skip frozen weights; native torch.optim.Muon must reject."""
        skip_on_device()
        assert dist.get_world_size() == 4
        transformers = pytest.importorskip("transformers")
        from deepspeed.runtime.zero.muon.muon_optimizer import MuonWithAuxAdam
        device = torch.device(get_accelerator().current_device_name())

        def build_model():
            config = transformers.GPTBigCodeConfig(vocab_size=64,
                                                   n_positions=32,
                                                   n_embd=32,
                                                   n_layer=1,
                                                   n_head=4,
                                                   multi_query=True,
                                                   attn_pdrop=0.0,
                                                   resid_pdrop=0.0,
                                                   embd_pdrop=0.0)
            return transformers.GPTBigCodeForCausalLM(config)

        base_cfg = {
            "train_micro_batch_size_per_gpu": 2,
            "zero_allow_untested_optimizer": True,
            "tensor_parallel": {
                "autotp_size": 2,
            },
            "zero_optimization": {
                "stage": 0,
            },
        }
        prev_dynamo_disable = torch._dynamo.config.disable
        if device.type == "cpu":
            torch._dynamo.config.disable = True
        try:
            # P1.2: Frozen c_attn.weight mixed into a client use_muon=True group alongside trainable c_fc.weight.
            model = build_model()
            for p in model.parameters():
                p.requires_grad_(False)
            model.transformer.h[0].mlp.c_fc.weight.requires_grad_(True)
            model.transformer.h[0].mlp.c_fc.weight.use_muon = True
            model.transformer.h[0].attn.c_attn.weight.use_muon = True

            def make_mixed_frozen_muon(model_params):
                params_list = list(model_params)
                return MuonWithAuxAdam(
                    [{
                        "params": [p for p in params_list if getattr(p, "use_muon", False)],
                        "use_muon": True,
                        "lr": 0.02,
                        "momentum": 0.95,
                        "weight_decay": 0.0,
                    }],
                    adam_optimizer=torch.optim.AdamW,
                    adam_optimizer_kwargs={},
                )

            engine = None
            try:
                engine, _, _, _ = deepspeed.initialize(model=model, optimizer=make_mixed_frozen_muon, config=base_cfg)
                c_fc_w = engine.module.transformer.h[0].mlp.c_fc.weight
                c_attn_w = engine.module.transformer.h[0].attn.c_attn.weight
                fc_before = c_fc_w.detach().clone()
                attn_before = c_attn_w.detach().clone()

                input_ids = torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(11)).to(device)
                loss = engine(input_ids=input_ids, labels=input_ids).loss
                engine.backward(loss)
                engine.step()

                assert (c_fc_w.detach() - fc_before).abs().max().item() > 0.0
                assert torch.equal(c_attn_w.detach(), attn_before)
                assert c_attn_w.grad is None
            finally:
                if engine is not None:
                    engine.destroy()
                reset_tp_model_init_state()

            # P1.3: Native torch.optim.Muon instance and factory must both reject consistently across all 4 ranks.
            native_muon = getattr(torch.optim, "Muon", None)
            if native_muon is not None:
                # Client factory path (note: GPTBigCodeForCausalLM forwards c_attn inside AutoTP)
                engine = None
                try:
                    with pytest.raises(NotImplementedError, match="Muon optimizer is not supported"):
                        engine, _, _, _ = deepspeed.initialize(
                            model=build_model(),
                            optimizer=lambda params: native_muon(
                                [p for p in params if p.ndim >= 2 and p.requires_grad], lr=0.02),
                            config=base_cfg,
                        )
                finally:
                    if engine is not None:
                        engine.destroy()
                    reset_tp_model_init_state()

                # Client optimizer instance path (model initialized under TP without zero.Init so c_attn remaps)
                inst_model = build_model()
                inst_opt = native_muon([inst_model.transformer.h[0].attn.c_attn.weight], lr=0.02)
                engine = None
                try:
                    with pytest.raises(NotImplementedError, match="Muon optimizer is not supported"):
                        engine, _, _, _ = deepspeed.initialize(model=inst_model, optimizer=inst_opt, config=base_cfg)
                finally:
                    if engine is not None:
                        engine.destroy()
                    reset_tp_model_init_state()

            # Bundled distributed/single-device Muon classes must also reject consistently across all 4 ranks.
            from deepspeed.runtime.zero.muon.original_muon import (
                Muon as BundledMuon,
                SingleDeviceMuon,
                SingleDeviceMuonWithAuxAdam,
            )
            for opt_factory in (
                    lambda params: BundledMuon([p for p in params if p.ndim >= 2 and p.requires_grad], lr=0.02),
                    lambda params: SingleDeviceMuon([p for p in params if p.ndim >= 2 and p.requires_grad], lr=0.02),
                    lambda params: SingleDeviceMuonWithAuxAdam(
                        [{
                            "params": [p for p in params if p.ndim >= 2 and p.requires_grad],
                            "use_muon": True,
                            "lr": 0.02,
                            "momentum": 0.95,
                            "weight_decay": 0.0,
                        }]),
            ):
                engine = None
                try:
                    with pytest.raises(NotImplementedError, match="Muon optimizer is not supported"):
                        engine, _, _, _ = deepspeed.initialize(model=build_model(),
                                                               optimizer=opt_factory,
                                                               config=base_cfg)
                finally:
                    if engine is not None:
                        engine.destroy()
                    reset_tp_model_init_state()
        finally:
            torch._dynamo.config.disable = prev_dynamo_disable


def test_slice_non_replicated_tp_tensor():
    param = nn.Parameter(torch.arange(12.0).reshape(3, 4))
    param.ds_tp_replicated_flat_range = (4, 12)

    assert len(slice_non_replicated_tp_tensor(param, param, tensor_mp_rank=0)) == 1
    assert torch.equal(
        slice_non_replicated_tp_tensor(param, param, tensor_mp_rank=1)[0].reshape(-1),
        param.reshape(-1)[:4])

    # Non-contiguous transposed 2D whole-row suffix split must return a zero-copy view.
    non_contig = torch.arange(12.0).reshape(4, 3).t()
    assert not non_contig.is_contiguous()
    nc_param = nn.Parameter(non_contig.clone())
    nc_param.ds_tp_replicated_flat_range = (4, 12)
    nc_slices = slice_non_replicated_tp_tensor(non_contig, nc_param, tensor_mp_rank=1)
    assert len(nc_slices) == 1
    assert nc_slices[0].untyped_storage().data_ptr() == non_contig.untyped_storage().data_ptr()
    assert torch.equal(nc_slices[0], non_contig[:1])

    # DP sub-slices: partial overlap, complete overlap, and non-overlapping interior.
    partial_dp = param.reshape(-1)[2:6]
    partial_slices = slice_non_replicated_tp_tensor(partial_dp, param, tensor_mp_rank=1, flat_offset=2)
    assert len(partial_slices) == 1 and torch.equal(partial_slices[0], torch.tensor([2.0, 3.0]))
    assert slice_non_replicated_tp_tensor(param.reshape(-1)[4:10], param, tensor_mp_rank=1, flat_offset=4) == []

    interior = nn.Parameter(torch.arange(12.0))
    interior.ds_tp_replicated_flat_range = (4, 8)
    interior_slices = slice_non_replicated_tp_tensor(interior, interior, tensor_mp_rank=1)
    assert len(interior_slices) == 2
    assert torch.equal(interior_slices[0], torch.arange(4.0))
    assert torch.equal(interior_slices[1], torch.arange(8.0, 12.0))

    # Transposed (ZenFlow) 32x32 shard: original (0, 31) with unique query grad 3.0 maps to
    # transposed flat offset 992, while replicated (16, 0) with value 5.0 maps to offset 16.
    zf_param = nn.Parameter(torch.zeros(32, 32))
    zf_param.ds_tp_replicated_flat_range = (512, 1024)
    zf_grad_orig = torch.zeros(32, 32)
    zf_grad_orig[0, 31] = 3.0
    zf_grad_orig[16, 0] = 5.0
    zf_flat = zf_grad_orig.t().contiguous().view(-1)
    inc0, exc0 = split_tp_replicated_tensor(zf_flat[:512],
                                            zf_param,
                                            tensor_mp_rank=1,
                                            flat_offset=0,
                                            transposed_shape=(32, 32))
    inc1, exc1 = split_tp_replicated_tensor(zf_flat[512:],
                                            zf_param,
                                            tensor_mp_rank=1,
                                            flat_offset=512,
                                            transposed_shape=(32, 32))
    assert float(inc0[0].norm(2).item()) == pytest.approx(0.0)
    assert float(inc1[0].norm(2).item()) == pytest.approx(3.0)
    assert float(exc0[0].norm(2).item()) == pytest.approx(5.0)
    assert float(exc1[0].norm(2).item()) == pytest.approx(0.0)

    # Non-square (6, 4) transposed to (4, 6) with rep_range=(16, 24) and NaN in excluded K/V entry.
    ns_param = nn.Parameter(torch.zeros(6, 4))
    ns_param.ds_tp_replicated_flat_range = (16, 24)
    ns_grad_orig = torch.zeros(6, 4)
    ns_grad_orig[0, 3] = 3.0  # transposed flat index 18 -> included
    ns_grad_orig[4, 0] = float("nan")  # transposed flat index 4 -> excluded
    ns_flat = ns_grad_orig.t().contiguous().view(-1)
    ns_inc0, ns_exc0 = split_tp_replicated_tensor(ns_flat[:12],
                                                  ns_param,
                                                  tensor_mp_rank=1,
                                                  flat_offset=0,
                                                  transposed_shape=(4, 6))
    ns_inc1, ns_exc1 = split_tp_replicated_tensor(ns_flat[12:],
                                                  ns_param,
                                                  tensor_mp_rank=1,
                                                  flat_offset=12,
                                                  transposed_shape=(4, 6))
    assert torch.isfinite(ns_inc0[0]).all() and float(ns_inc0[0].norm(2).item()) == pytest.approx(0.0)
    assert torch.isfinite(ns_inc1[0]).all() and float(ns_inc1[0].norm(2).item()) == pytest.approx(3.0)
    assert math.isinf(float(nonfinite_sentinel_for_slices(ns_exc0).item()))
    assert float(nonfinite_sentinel_for_slices(ns_exc1).item()) == pytest.approx(0.0)

    # Chunked streaming with a non-divisible chunk_size preserves finite norm and NaN detection.
    chunk_norms = []
    chunk_invalid = False
    chunk_count = 0
    for c_inc, c_exc in iter_tp_replicated_slices(ns_flat,
                                                  ns_param,
                                                  tensor_mp_rank=1,
                                                  flat_offset=0,
                                                  transposed_shape=(4, 6),
                                                  chunk_size=7):
        chunk_count += 1
        for sub in c_inc:
            assert torch.isfinite(sub).all()
            chunk_norms.append(sub.float().norm(2))
        sentinel = nonfinite_sentinel_for_slices(c_exc)
        if sentinel is not None and math.isinf(float(sentinel.item())):
            chunk_invalid = True
    assert chunk_count == 4
    assert float(torch.linalg.vector_norm(torch.stack(chunk_norms), ord=2).item()) == pytest.approx(3.0)
    assert chunk_invalid is True


def test_muon_rejects_tp_replicated_param():
    from deepspeed.runtime.zero.muon.muon_optimizer import MuonWithAuxAdam

    p = nn.Parameter(torch.ones(3, 4))
    p.ds_tp_replicated_flat_range = (4, 12)
    with pytest.raises(NotImplementedError, match="Muon optimizer is not supported"):
        validate_muon_tp_replicated_param(p)

    normal = nn.Parameter(torch.ones(3, 4))
    validate_muon_tp_replicated_param(normal)

    # Standalone MuonWithAuxAdam.step must reject atomically before updating an earlier matrix.
    w_ok = nn.Parameter(torch.ones(8, 8))
    w_bad = nn.Parameter(torch.ones(4, 4))
    w_bad.ds_tp_replicated_flat_range = (8, 16)
    w_ok.grad = torch.full_like(w_ok, 0.5)
    w_bad.grad = torch.full_like(w_bad, 0.5)
    w_ok_before = w_ok.detach().clone()
    w_bad_before = w_bad.detach().clone()
    opt = MuonWithAuxAdam(
        [{
            "params": [w_ok, w_bad],
            "use_muon": True,
            "lr": 0.02,
            "momentum": 0.95,
            "weight_decay": 0.01,
        }],
        adam_optimizer=torch.optim.AdamW,
        adam_optimizer_kwargs={},
    )
    prev_dynamo = torch._dynamo.config.disable
    torch._dynamo.config.disable = True
    try:
        with pytest.raises(NotImplementedError, match="Muon optimizer is not supported"):
            opt.step()
    finally:
        torch._dynamo.config.disable = prev_dynamo
    assert torch.equal(w_ok.detach(), w_ok_before)
    assert torch.equal(w_bad.detach(), w_bad_before)
    assert len(opt.state) == 0


class TestFusedFP16AndPipelineGradNorm(DistributedTest):
    """Covers real FP16_Optimizer, FP16_UnfusedOptimizer, inf-norm minimal MPU compat, and tied pipeline stages."""

    world_size = 2
    reuse_dist_env = False

    def test_fused_fp16_cached_mask_handles_absent_first_step_grad(self):
        from deepspeed.runtime.fp16.fused_optimizer import FP16_Optimizer

        class _SimpleMPU:

            def __init__(self, rank, group):
                self._rank = rank
                self._group = group

            def get_tensor_model_parallel_rank(self):
                return self._rank

            def get_model_parallel_rank(self):
                return self._rank

            def get_model_parallel_group(self):
                return self._group

        rank = dist.get_rank()
        tp_group = dist.new_group(ranks=[0, 1])
        mpu = _SimpleMPU(rank, tp_group)
        device = get_accelerator().current_device_name()

        dtype = torch.float16
        # Param p has 1 Q element (4 on rank 0, 3 on rank 1) and 1 replicated K/V element (6 on both).
        # Step 1: p.grad is None, other.grad = 1.0 -> caches mask.
        # Step 2: p.grad gets populated -> sqrt(4^2 + 3^2 + 6^2) = sqrt(61) with clipping active.
        p = nn.Parameter(torch.ones(2, dtype=dtype, device=device))
        p.tensor_model_parallel = True
        p.ds_tp_replicated_flat_range = (1, 2)
        other = nn.Parameter(torch.ones(1, dtype=dtype, device=device))

        base_opt = torch.optim.SGD([{"params": [p, other]}], lr=0.1)
        fp16_opt = FP16_Optimizer(base_opt, mpu=mpu, clip_grad=1.0, static_loss_scale=1.0, dynamic_loss_scale=False)

        other.grad = other.new_tensor([1.0])
        fp16_opt.step()
        assert fp16_opt.overflow is False

        q_val = 4.0 if rank == 0 else 3.0
        p.grad = p.new_tensor([q_val, 6.0])
        other.grad = None
        fp16_opt.step()
        assert fp16_opt.overflow is False
        expected_norm = math.sqrt(61.0)
        torch.testing.assert_close(torch.tensor(float(fp16_opt._global_grad_norm)),
                                   torch.tensor(expected_norm),
                                   atol=1e-4,
                                   rtol=1e-4)
        expected_kv = 1.0 - 0.1 * (6.0 / (expected_norm + 1e-6))
        torch.testing.assert_close(p.detach()[1].float().cpu(), torch.tensor(expected_kv), atol=1e-3, rtol=1e-3)

        # Step 2b: Both partially replicated p and adjacent replicated other populated simultaneously
        # verify merged mask intervals through the real FP16_Optimizer.step() contract.
        kv_before_merged = float(p.detach()[1].item())
        p.grad = p.new_tensor([q_val, 6.0])
        other.grad = other.new_tensor([2.0])
        fp16_opt.step()
        assert fp16_opt.overflow is False
        expected_merged_norm = math.sqrt(65.0)
        torch.testing.assert_close(torch.tensor(float(fp16_opt._global_grad_norm)),
                                   torch.tensor(expected_merged_norm),
                                   atol=1e-4,
                                   rtol=1e-4)
        expected_kv_after_merged = kv_before_merged - 0.1 * (6.0 / (expected_merged_norm + 1e-6))
        torch.testing.assert_close(p.detach()[1].float().cpu(),
                                   torch.tensor(expected_kv_after_merged),
                                   atol=1e-3,
                                   rtol=1e-3)

        # Step 3: Inf in excluded K/V slice on rank 1 triggers overflow and skips update.
        kv_before_inf = p.detach()[1].clone()
        p.grad = p.new_tensor([q_val, float("inf") if rank == 1 else 6.0])
        other.grad = None
        fp16_opt.step()
        assert fp16_opt.overflow is True
        torch.testing.assert_close(p.detach()[1].cpu(), kv_before_inf.cpu())

        # Step 4: Subsequent finite step recovers cleanly and updates weights.
        p.grad = p.new_tensor([q_val, 6.0])
        fp16_opt.step()
        assert fp16_opt.overflow is False
        expected_kv_after = float(kv_before_inf.item()) - 0.1 * (6.0 / (expected_norm + 1e-6))
        torch.testing.assert_close(p.detach()[1].float().cpu(), torch.tensor(expected_kv_after), atol=1e-3, rtol=1e-3)

    def test_fused_adam_legacy_tp_replicated_kv_and_moe(self, monkeypatch):
        from deepspeed.moe.experts import Experts
        from deepspeed.runtime.fp16.fused_optimizer import FP16_Optimizer

        class _SimpleMPU:

            def __init__(self, rank, group):
                self._rank = rank
                self._group = group

            def get_tensor_model_parallel_rank(self):
                return self._rank

            def get_model_parallel_rank(self):
                return self._rank

            def get_model_parallel_group(self):
                return self._group

        class _LegacyApexFusedAdamStub:
            """Models legacy apex.optimizers.FusedAdam.step(grads, output_params, scale, grad_norms).

            DeepSpeed invokes this interface only when ``fused_adam_legacy=True``; the bundled
            ``deepspeed.ops.adam.FusedAdam`` uses the ``fused_adam_legacy=False`` path.
            """

            def __init__(self, param_groups):
                self.param_groups = param_groups
                self.step_calls = 0
                self.last_scale = None
                self.last_grad_norms = None

            def step(self, grads=None, output_params=None, scale=None, grad_norms=None):
                if grads is not None:
                    self.step_calls += 1
                    self.last_scale = scale
                    self.last_grad_norms = grad_norms

        rank = dist.get_rank()
        tp_group = dist.new_group(ranks=[0, 1])
        mpu = _SimpleMPU(rank, tp_group)
        device = get_accelerator().current_device_name()

        # Sub-case 1: TP=2 replicated K/V slice and excluded-slice Inf overflow.
        p = nn.Parameter(torch.ones(2, dtype=torch.float16, device=device))
        p.tensor_model_parallel = True
        p.ds_tp_replicated_flat_range = (1, 2)
        stub_kv = _LegacyApexFusedAdamStub([{"params": [p]}])
        opt_kv = FP16_Optimizer(stub_kv,
                                mpu=mpu,
                                clip_grad=1.0,
                                static_loss_scale=1.0,
                                dynamic_loss_scale=False,
                                fused_adam_legacy=True)

        q_val = 4.0 if rank == 0 else 3.0
        p.grad = p.new_tensor([q_val, 6.0])
        overflow = opt_kv.step()
        expected_kv_norm = math.sqrt(61.0)
        assert overflow is False
        assert stub_kv.step_calls == 1
        assert stub_kv.last_scale is not None
        assert stub_kv.last_grad_norms is not None
        torch.testing.assert_close(torch.tensor(float(stub_kv.last_grad_norms[0])),
                                   torch.tensor(expected_kv_norm),
                                   atol=1e-4,
                                   rtol=1e-4)
        torch.testing.assert_close(torch.tensor(float(stub_kv.last_scale)),
                                   torch.tensor(expected_kv_norm + 1e-6),
                                   atol=1e-4,
                                   rtol=1e-4)

        p.grad = p.new_tensor([q_val, float("inf") if rank == 1 else 6.0])
        overflow = opt_kv.step()
        assert overflow is True
        assert opt_kv.overflow is True
        assert stub_kv.step_calls == 1

        # Sub-case 1b: Excluded replicated non-TP and pipeline-replicated params must still trigger overflow.
        rep = nn.Parameter(torch.ones(1, dtype=torch.float16, device=device))
        pipe_rep = nn.Parameter(torch.ones(1, dtype=torch.float16, device=device))
        pipe_rep.ds_pipe_replicated = True
        stub_excl = _LegacyApexFusedAdamStub([{"params": [rep, pipe_rep]}])
        opt_excl = FP16_Optimizer(stub_excl,
                                  mpu=mpu,
                                  clip_grad=1.0,
                                  static_loss_scale=1.0,
                                  dynamic_loss_scale=False,
                                  fused_adam_legacy=True)
        rep.grad = rep.new_tensor([3.0])
        pipe_rep.grad = pipe_rep.new_tensor([4.0])
        overflow = opt_excl.step()
        assert overflow is False
        assert stub_excl.step_calls == 1
        torch.testing.assert_close(torch.tensor(float(stub_excl.last_grad_norms[0])),
                                   torch.tensor(3.0),
                                   atol=1e-4,
                                   rtol=1e-4)
        torch.testing.assert_close(torch.tensor(float(stub_excl.last_scale)),
                                   torch.tensor(3.0 + 1e-6),
                                   atol=1e-4,
                                   rtol=1e-4)

        rep.grad = rep.new_tensor([float("inf") if rank == 1 else 3.0])
        pipe_rep.grad = pipe_rep.new_tensor([4.0])
        overflow = opt_excl.step()
        assert overflow is True
        assert opt_excl.overflow is True
        assert stub_excl.step_calls == 1

        rep.grad = rep.new_tensor([3.0])
        pipe_rep.grad = pipe_rep.new_tensor([float("inf") if rank == 1 else 4.0])
        overflow = opt_excl.step()
        assert overflow is True
        assert opt_excl.overflow is True
        assert stub_excl.step_calls == 1

        # Sub-case 2: TP=2, EP=1 replicated MoE expert must not double-count across TP ranks.
        ep1_group = [dist.new_group(ranks=[r]) for r in range(2)][rank]
        monkeypatch.setattr(groups, "_EXPERT_PARALLEL_GROUP", {"ep_size_1": ep1_group})
        monkeypatch.setattr(groups, "expert_tensor_parallel_world_size", 1)
        expert_layer = Experts(nn.Linear(2, 1, bias=False, dtype=torch.float16, device=device),
                               num_local_experts=1,
                               expert_group_name="ep_size_1")
        expert_p = next(expert_layer.parameters())
        stub_ep1 = _LegacyApexFusedAdamStub([{"params": [expert_p], "name": "ep_size_1", "moe": True}])
        opt_ep1 = FP16_Optimizer(stub_ep1,
                                 mpu=mpu,
                                 clip_grad=1.0,
                                 static_loss_scale=1.0,
                                 dynamic_loss_scale=False,
                                 fused_adam_legacy=True,
                                 has_moe_layers=True)
        expert_p.grad = expert_p.new_tensor([[3.0, 4.0]])
        overflow = opt_ep1.step()
        assert overflow is False
        assert stub_ep1.step_calls == 1
        assert stub_ep1.last_scale is not None
        assert stub_ep1.last_grad_norms is not None
        torch.testing.assert_close(torch.tensor(float(stub_ep1.last_grad_norms[0])),
                                   torch.tensor(5.0),
                                   atol=1e-4,
                                   rtol=1e-4)
        torch.testing.assert_close(torch.tensor(float(stub_ep1.last_scale)),
                                   torch.tensor(5.0 + 1e-6),
                                   atol=1e-4,
                                   rtol=1e-4)

        # Sub-case 3: TP=2, EP=2 sharded MoE experts reduce across the EP group.
        ep2_group = dist.new_group(ranks=[0, 1])
        monkeypatch.setattr(groups, "_EXPERT_PARALLEL_GROUP", {"ep_size_2": ep2_group})
        expert_layer2 = Experts(nn.Linear(2, 1, bias=False, dtype=torch.float16, device=device),
                                num_local_experts=1,
                                expert_group_name="ep_size_2")
        expert_p2 = next(expert_layer2.parameters())
        stub_ep2 = _LegacyApexFusedAdamStub([{"params": [expert_p2], "name": "ep_size_2", "moe": True}])
        opt_ep2 = FP16_Optimizer(stub_ep2,
                                 mpu=mpu,
                                 clip_grad=1.0,
                                 static_loss_scale=1.0,
                                 dynamic_loss_scale=False,
                                 fused_adam_legacy=True,
                                 has_moe_layers=True)
        expert_p2.grad = expert_p2.new_tensor([[3.0, 0.0]] if rank == 0 else [[0.0, 4.0]])
        overflow = opt_ep2.step()
        assert overflow is False
        assert stub_ep2.step_calls == 1
        assert stub_ep2.last_scale is not None
        assert stub_ep2.last_grad_norms is not None
        torch.testing.assert_close(torch.tensor(float(stub_ep2.last_grad_norms[0])),
                                   torch.tensor(5.0),
                                   atol=1e-4,
                                   rtol=1e-4)
        torch.testing.assert_close(torch.tensor(float(stub_ep2.last_scale)),
                                   torch.tensor(5.0 + 1e-6),
                                   atol=1e-4,
                                   rtol=1e-4)

    def test_fused_adam_legacy_pipeline_asymmetric_dense_moe_groups_no_deadlock(self, monkeypatch):
        from deepspeed.moe.experts import Experts
        from deepspeed.runtime.fp16.fused_optimizer import FP16_Optimizer

        class _PipelineMPU:

            def __init__(self, mp_group, pp_group):
                self._mp_group = mp_group
                self._pp_group = pp_group

            def get_tensor_model_parallel_rank(self):
                return 0

            def get_model_parallel_rank(self):
                return 0

            def get_model_parallel_group(self):
                return self._mp_group

            def get_pipeline_model_parallel_world_size(self):
                return 2

            def get_pipeline_model_parallel_group(self):
                return self._pp_group

        class _LegacyApexFusedAdamStub:

            def __init__(self, param_groups):
                self.param_groups = param_groups
                self.step_calls = 0
                self.last_scale = None
                self.last_grad_norms = None

            def step(self, grads=None, output_params=None, scale=None, grad_norms=None):
                if grads is not None:
                    self.step_calls += 1
                    self.last_scale = scale
                    self.last_grad_norms = grad_norms

        rank = dist.get_rank()
        device = get_accelerator().current_device_name()
        mp_group = dist.new_group(ranks=[0, 1])
        pp_group = dist.new_group(ranks=[0, 1])
        ep1_group = [dist.new_group(ranks=[r]) for r in range(2)][rank]
        mpu = _PipelineMPU(mp_group, pp_group)
        monkeypatch.setattr(groups, "_EXPERT_PARALLEL_GROUP", {"ep_size_1": ep1_group})
        monkeypatch.setattr(groups, "expert_tensor_parallel_world_size", 1)

        def _make_dense_group():
            p = nn.Parameter(torch.ones(4, dtype=torch.float16, device=device))
            return {"params": [p]}, p

        def _make_moe_group():
            layer = Experts(nn.Linear(4, 1, bias=False, dtype=torch.float16, device=device),
                            num_local_experts=1,
                            expert_group_name="ep_size_1")
            p = next(layer.parameters())
            return {"params": [p], "name": "ep_size_1", "moe": True}, p

        if rank == 0:
            g0, p0 = _make_dense_group()
            g1, p1 = _make_dense_group()
            g2, p2 = _make_moe_group()
        else:
            g0, p0 = _make_dense_group()
            g1, p1 = _make_moe_group()
            g2, p2 = _make_moe_group()

        stub = _LegacyApexFusedAdamStub([g0, g1, g2])
        opt = FP16_Optimizer(stub,
                             mpu=mpu,
                             clip_grad=1.0,
                             static_loss_scale=1.0,
                             dynamic_loss_scale=False,
                             fused_adam_legacy=True,
                             has_moe_layers=True)

        for p in (p0, p1, p2):
            p.grad = torch.ones_like(p)

        overflow = opt.step()
        assert overflow is False
        assert stub.step_calls == 1
        assert stub.last_grad_norms is not None
        assert len(stub.last_grad_norms) == 3
        torch.testing.assert_close(torch.tensor([float(n) for n in stub.last_grad_norms]),
                                   torch.tensor([2.0, 2.0, 2.0]),
                                   atol=1e-4,
                                   rtol=1e-4)
        assert stub.last_scale is not None
        torch.testing.assert_close(torch.tensor(float(stub.last_scale)),
                                   torch.tensor(math.sqrt(24.0) + 1e-6),
                                   atol=1e-4,
                                   rtol=1e-4)

        # Sub-case B: Dense-only stage 0 (has_moe_layers=False) paired with stage 1 owning 1 dense + 1 MoE group.
        if rank == 0:
            gb0, pb0 = _make_dense_group()
            gb1, pb1 = _make_dense_group()
        else:
            gb0, pb0 = _make_dense_group()
            gb1, pb1 = _make_moe_group()

        stub_b = _LegacyApexFusedAdamStub([gb0, gb1])
        opt_b = FP16_Optimizer(stub_b,
                               mpu=mpu,
                               clip_grad=1.0,
                               static_loss_scale=1.0,
                               dynamic_loss_scale=False,
                               fused_adam_legacy=True,
                               has_moe_layers=(rank == 1))

        for p in (pb0, pb1):
            p.grad = torch.ones_like(p)

        overflow_b = opt_b.step()
        assert overflow_b is False
        assert stub_b.step_calls == 1
        assert stub_b.last_grad_norms is not None
        assert len(stub_b.last_grad_norms) == 2
        torch.testing.assert_close(torch.tensor([float(n) for n in stub_b.last_grad_norms]),
                                   torch.tensor([2.0, 2.0]),
                                   atol=1e-4,
                                   rtol=1e-4)
        assert stub_b.last_scale is not None
        torch.testing.assert_close(torch.tensor(float(stub_b.last_scale)),
                                   torch.tensor(4.0 + 1e-6),
                                   atol=1e-4,
                                   rtol=1e-4)

        pb0.grad = torch.ones_like(pb0)
        pb1.grad = torch.full_like(pb1, float("inf") if rank == 1 else 1.0)
        overflow_b = opt_b.step()
        assert overflow_b is True
        assert opt_b.overflow is True
        assert stub_b.step_calls == 1

    def test_unfused_fp16_optimizer_clips_with_replicated_kv(self):
        from deepspeed.runtime.fp16.unfused_optimizer import FP16_UnfusedOptimizer

        class _SimpleMPU:

            def __init__(self, rank, group):
                self._rank = rank
                self._group = group

            def get_tensor_model_parallel_rank(self):
                return self._rank

            def get_model_parallel_rank(self):
                return self._rank

            def get_model_parallel_group(self):
                return self._group

        rank = dist.get_rank()
        tp_group = dist.new_group(ranks=[0, 1])
        mpu = _SimpleMPU(rank, tp_group)
        device = get_accelerator().current_device_name()

        p = nn.Parameter(torch.ones(2, dtype=torch.float16, device=device))
        p.tensor_model_parallel = True
        p.ds_tp_replicated_flat_range = (1, 2)
        base_opt = torch.optim.SGD([{"params": [p]}], lr=0.1)
        unfused_opt = FP16_UnfusedOptimizer(base_opt,
                                            mpu=mpu,
                                            clip_grad=1.0,
                                            static_loss_scale=1.0,
                                            dynamic_loss_scale=False)

        q_val = 4.0 if rank == 0 else 3.0
        p.grad = p.new_tensor([q_val, 6.0])
        unfused_opt.step()
        expected_norm = math.sqrt(61.0)
        torch.testing.assert_close(torch.tensor(float(unfused_opt._global_grad_norm)),
                                   torch.tensor(expected_norm),
                                   atol=1e-4,
                                   rtol=1e-4)
        expected_kv = 1.0 - 0.1 * (6.0 / (expected_norm + 1e-6))
        torch.testing.assert_close(p.detach()[1].float().cpu(), torch.tensor(expected_kv), atol=1e-3, rtol=1e-3)

        class _StubFusedLamb:

            def __init__(self, params):
                self.param_groups = [{"params": params}]
                self.step_calls = 0
                self.last_scale = None

            def step(self, grads=None, output_params=None, scale=None):
                if grads is not None:
                    self.step_calls += 1
                    self.last_scale = scale

        p_lamb = nn.Parameter(torch.ones(2, dtype=torch.float16, device=device))
        p_lamb.tensor_model_parallel = True
        p_lamb.ds_tp_replicated_flat_range = (1, 2)
        rep_lamb = nn.Parameter(torch.ones(1, dtype=torch.float16, device=device))
        stub_lamb = _StubFusedLamb([p_lamb, rep_lamb])
        lamb_opt = FP16_UnfusedOptimizer(stub_lamb,
                                         mpu=mpu,
                                         clip_grad=1.0,
                                         static_loss_scale=1.0,
                                         dynamic_loss_scale=False,
                                         fused_lamb_legacy=True)

        p_lamb.grad = p_lamb.new_tensor([q_val, 6.0])
        rep_lamb.grad = rep_lamb.new_tensor([0.0])
        overflow = lamb_opt.step()
        assert overflow is False
        assert lamb_opt.overflow is False
        assert stub_lamb.step_calls == 1
        expected_scale = expected_norm + 1e-6
        assert stub_lamb.last_scale is not None
        torch.testing.assert_close(torch.tensor(float(stub_lamb.last_scale)),
                                   torch.tensor(expected_scale),
                                   atol=1e-4,
                                   rtol=1e-4)

        p_lamb.grad = p_lamb.new_tensor([q_val, float("inf") if rank == 1 else 6.0])
        rep_lamb.grad = rep_lamb.new_tensor([0.0])
        overflow = lamb_opt.step()
        assert overflow is True
        assert lamb_opt.overflow is True
        assert stub_lamb.step_calls == 1

        p_lamb.grad = p_lamb.new_tensor([q_val, 6.0])
        rep_lamb.grad = rep_lamb.new_tensor([float("inf") if rank == 1 else 0.0])
        overflow = lamb_opt.step()
        assert overflow is True
        assert lamb_opt.overflow is True
        assert stub_lamb.step_calls == 1

    def test_inf_norm_with_minimal_mpu(self):
        from deepspeed.runtime.utils import clip_grad_norm_, get_weight_norm

        class _MinimalMPU:

            def __init__(self, group):
                self._group = group

            def get_model_parallel_group(self):
                return self._group

        rank = dist.get_rank()
        tp_group = dist.new_group(ranks=[0, 1])
        mpu = _MinimalMPU(tp_group)
        device = get_accelerator().current_device_name()

        p = nn.Parameter(torch.full((2, ), 2.0 if rank == 0 else 3.0, device=device))
        p.grad = torch.full_like(p, 2.0 if rank == 0 else 3.0)
        assert get_weight_norm([p], norm_type=float("inf"), mpu=mpu) == pytest.approx(3.0)
        norm = clip_grad_norm_([p], max_norm=1.5, norm_type=float("inf"), mpu=mpu)
        assert float(norm.item()) == pytest.approx(3.0)

    def test_pipeline_tied_weight_clip_grad_norm_not_double_counted(self):
        from deepspeed.pipe import PipelineModule, TiedLayerSpec
        from deepspeed.runtime.pipe.topology import PipeDataParallelTopology
        from deepspeed.runtime.utils import clip_grad_norm_

        rank = dist.get_rank()
        topo = PipeDataParallelTopology(num_pp=2, num_dp=1)
        pipe = PipelineModule(layers=[TiedLayerSpec("shared", nn.Linear, 1, 1) for _ in (0, 1)],
                              num_stages=2,
                              partition_method="uniform",
                              topology=topo)
        mpu = pipe._grid
        layer = pipe.tied_modules["shared"]
        assert layer.weight.ds_pipe_replicated == (rank == 1)
        assert layer.bias.ds_pipe_replicated is False

        layer.weight.grad = layer.weight.new_tensor([[1.0 if rank == 0 else 2.0]])
        layer.bias.grad = layer.bias.new_tensor([0.0 if rank == 0 else 4.0])
        pipe.allreduce_tied_weight_gradients()

        norm = clip_grad_norm_(parameters=pipe.parameters(), max_norm=1.0, mpu=mpu)
        assert norm.shape == torch.Size([])
        torch.testing.assert_close(norm.cpu(), torch.tensor(5.0), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(layer.weight.grad.detach().cpu(), torch.tensor([[3.0 / 5.0]]), atol=1e-5, rtol=1e-5)
        if rank == 1:
            torch.testing.assert_close(layer.bias.grad.detach().cpu(), torch.tensor([4.0 / 5.0]), atol=1e-5, rtol=1e-5)

        # Rank-1-only Inf on a tied (ds_pipe_replicated) parameter must still invalidate the norm.
        layer.weight.grad = layer.weight.new_tensor([[float("inf") if rank == 1 else 3.0]])
        layer.bias.grad = layer.bias.new_tensor([1.0])
        inf_norm = clip_grad_norm_(parameters=pipe.parameters(), max_norm=1.0, mpu=mpu)
        assert not math.isfinite(float(inf_norm.item()))

    def test_pipeline_mixed_client_optimizers_and_single_stage_muon_rejection(self):
        from deepspeed.pipe import PipelineModule
        from deepspeed.runtime.pipe.topology import PipeDataParallelTopology
        from deepspeed.runtime.zero.muon.muon_optimizer import MuonWithAuxAdam

        rank = dist.get_rank()
        base_cfg = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 0,
            },
        }
        prev_dynamo = torch._dynamo.config.disable
        torch._dynamo.config.disable = True
        try:
            # Subcase A: Stage 0 uses MuonWithAuxAdam, stage 1 uses AdamW -> both initialize cleanly.
            pipe_a = PipelineModule(
                layers=[nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False)],
                num_stages=2,
                partition_method="uniform",
                topology=PipeDataParallelTopology(num_pp=2, num_dp=1),
                loss_fn=nn.MSELoss(),
            )
            opt_a = (MuonWithAuxAdam(
                [{
                    "params": list(pipe_a.parameters()),
                    "use_muon": True,
                    "lr": 0.02,
                    "momentum": 0.95,
                    "weight_decay": 0.0,
                }],
                adam_optimizer=torch.optim.AdamW,
                adam_optimizer_kwargs={},
            ) if rank == 0 else torch.optim.AdamW(list(pipe_a.parameters()), lr=1e-3))
            engine_a = None
            try:
                engine_a, _, _, _ = deepspeed.initialize(model=pipe_a, optimizer=opt_a, config=base_cfg)
                dist.barrier()
            finally:
                if engine_a is not None:
                    engine_a.destroy()

            # Subcase B: Both use AdamW, only stage 0 sets optional "use_muon": False -> both initialize cleanly.
            pipe_b = PipelineModule(
                layers=[nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False)],
                num_stages=2,
                partition_method="uniform",
                topology=PipeDataParallelTopology(num_pp=2, num_dp=1),
                loss_fn=nn.MSELoss(),
            )
            opt_b = torch.optim.AdamW([{
                "params": list(pipe_b.parameters()),
                "lr": 1e-3,
                **({
                    "use_muon": False
                } if rank == 0 else {}),
            }])
            engine_b = None
            try:
                engine_b, _, _, _ = deepspeed.initialize(model=pipe_b, optimizer=opt_b, config=base_cfg)
                dist.barrier()
            finally:
                if engine_b is not None:
                    engine_b.destroy()

            # Subcase C: Stage 0 uses MuonWithAuxAdam on a TP-replicated matrix, stage 1 uses AdamW -> both reject.
            pipe_c = PipelineModule(
                layers=[nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False)],
                num_stages=2,
                partition_method="uniform",
                topology=PipeDataParallelTopology(num_pp=2, num_dp=1),
                loss_fn=nn.MSELoss(),
            )
            if rank == 0:
                stage0_p = next(pipe_c.parameters())
                stage0_p.ds_tp_replicated_flat_range = (8, 16)
                opt_c = MuonWithAuxAdam(
                    [{
                        "params": [stage0_p],
                        "use_muon": True,
                        "lr": 0.02,
                        "momentum": 0.95,
                        "weight_decay": 0.0,
                    }],
                    adam_optimizer=torch.optim.AdamW,
                    adam_optimizer_kwargs={},
                )
            else:
                opt_c = torch.optim.AdamW(list(pipe_c.parameters()), lr=1e-3)
            engine_c = None
            try:
                with pytest.raises(NotImplementedError, match="Muon optimizer is not supported"):
                    engine_c, _, _, _ = deepspeed.initialize(model=pipe_c, optimizer=opt_c, config=base_cfg)
            finally:
                if engine_c is not None:
                    engine_c.destroy()

            # Subcase D: Optimizer-free evaluation stage (linear on stage 0, identity on stage 1 with optimizer=None).
            pipe_d = PipelineModule(
                layers=[nn.Linear(4, 4, bias=False), nn.Identity()],
                num_stages=2,
                partition_method="uniform",
                topology=PipeDataParallelTopology(num_pp=2, num_dp=1),
                loss_fn=nn.MSELoss(),
            )
            opt_d = torch.optim.AdamW(list(pipe_d.parameters()), lr=1e-3) if rank == 0 else None
            engine_d = None
            try:
                engine_d, _, _, _ = deepspeed.initialize(model=pipe_d, optimizer=opt_d, config=base_cfg)
                loss_d = engine_d.eval_batch(iter([(torch.ones(1, 4), torch.zeros(1, 4))]),
                                             compute_loss=True,
                                             bcast_loss=False)
                if engine_d.is_last_stage():
                    assert loss_d is not None and torch.isfinite(loss_d)
                else:
                    assert loss_d is None
            finally:
                if engine_d is not None:
                    engine_d.destroy()

            # Subcase E: Same optimizer-free stage 1 topology where stage 0 holds an offending Muon weight -> both reject.
            pipe_e = PipelineModule(
                layers=[nn.Linear(4, 4, bias=False), nn.Identity()],
                num_stages=2,
                partition_method="uniform",
                topology=PipeDataParallelTopology(num_pp=2, num_dp=1),
                loss_fn=nn.MSELoss(),
            )
            if rank == 0:
                stage0_e = next(pipe_e.parameters())
                stage0_e.ds_tp_replicated_flat_range = (8, 16)
                opt_e = MuonWithAuxAdam(
                    [{
                        "params": [stage0_e],
                        "use_muon": True,
                        "lr": 0.02,
                        "momentum": 0.95,
                        "weight_decay": 0.0,
                    }],
                    adam_optimizer=torch.optim.AdamW,
                    adam_optimizer_kwargs={},
                )
            else:
                opt_e = None
            engine_e = None
            try:
                with pytest.raises(NotImplementedError, match="Muon optimizer is not supported"):
                    engine_e, _, _, _ = deepspeed.initialize(model=pipe_e, optimizer=opt_e, config=base_cfg)
            finally:
                if engine_e is not None:
                    engine_e.destroy()
        finally:
            torch._dynamo.config.disable = prev_dynamo

    @pytest.mark.parametrize("pp_getter_name", ["get_pipe_parallel_group", "get_pipeline_model_parallel_group"])
    def test_muon_validation_pp_getter_variants_reject_all_stages(self, pp_getter_name):
        """Both PP group getter conventions must propagate single-stage Muon rejection to all PP ranks."""
        from deepspeed.runtime.zero.muon.muon_optimizer import MuonWithAuxAdam

        class _SingleGetterPPMPU:

            def __init__(self, dp_group, mp_group, pp_group):
                self._dp_group = dp_group
                self._mp_group = mp_group
                self._pp_group = pp_group

            def get_data_parallel_rank(self):
                return 0

            def get_data_parallel_world_size(self):
                return 1

            def get_data_parallel_group(self):
                return self._dp_group

            def get_model_parallel_rank(self):
                return 0

            def get_model_parallel_world_size(self):
                return 1

            def get_model_parallel_group(self):
                return self._mp_group

        rank = dist.get_rank()
        device = get_accelerator().current_device_name()
        dp_groups = [dist.new_group(ranks=[r]) for r in range(2)]
        mp_groups = [dist.new_group(ranks=[r]) for r in range(2)]
        pp_group = dist.new_group(ranks=[0, 1])

        mpu = _SingleGetterPPMPU(dp_groups[rank], mp_groups[rank], pp_group)
        setattr(mpu, pp_getter_name, lambda: mpu._pp_group)

        other_getter = ("get_pipeline_model_parallel_group"
                        if pp_getter_name == "get_pipe_parallel_group" else "get_pipe_parallel_group")
        assert hasattr(mpu, pp_getter_name)
        assert not hasattr(mpu, other_getter)

        base_cfg = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 0,
            },
        }

        prev_dynamo = torch._dynamo.config.disable
        torch._dynamo.config.disable = True
        try:
            # Stage 0 holds a TP-replicated Muon parameter; stage 1 holds an ordinary AdamW parameter.
            # Because DP and MP groups each have size 1, rank 1 can only reject via the PP group reduction.
            model = nn.Linear(4, 4, bias=False, device=device)
            if rank == 0:
                model.weight.ds_tp_replicated_flat_range = (8, 16)
                opt = MuonWithAuxAdam(
                    [{
                        "params": [model.weight],
                        "use_muon": True,
                        "lr": 0.02,
                        "momentum": 0.95,
                        "weight_decay": 0.0,
                    }],
                    adam_optimizer=torch.optim.AdamW,
                    adam_optimizer_kwargs={},
                )
            else:
                opt = torch.optim.AdamW([model.weight], lr=1e-3)

            engine = None
            try:
                with pytest.raises(NotImplementedError, match="Muon optimizer is not supported"):
                    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=opt, mpu=mpu, config=base_cfg)
            finally:
                if engine is not None:
                    engine.destroy()
        finally:
            torch._dynamo.config.disable = prev_dynamo

    def test_muon_validation_tp_only_mpu_without_pp_getters(self):
        """TP-only MPU exposing neither PP getter (or an uninitialized PP getter) must skip PP reduction cleanly."""
        from deepspeed.runtime.zero.muon.muon_optimizer import MuonWithAuxAdam

        class _TpOnlyNoPPMPU:

            def __init__(self, rank, tp_group, dp_group):
                self._rank = rank
                self._tp_group = tp_group
                self._dp_group = dp_group

            def get_model_parallel_rank(self):
                return self._rank

            def get_model_parallel_world_size(self):
                return 2

            def get_model_parallel_group(self):
                return self._tp_group

            def get_data_parallel_rank(self):
                return 0

            def get_data_parallel_world_size(self):
                return 1

            def get_data_parallel_group(self):
                return self._dp_group

        def _make_muon_opt(weight):
            return MuonWithAuxAdam(
                [{
                    "params": [weight],
                    "use_muon": True,
                    "lr": 0.02,
                    "momentum": 0.95,
                    "weight_decay": 0.0,
                }],
                adam_optimizer=torch.optim.AdamW,
                adam_optimizer_kwargs={},
            )

        rank = dist.get_rank()
        device = get_accelerator().current_device_name()
        tp_group = dist.new_group(ranks=[0, 1])
        dp_groups = [dist.new_group(ranks=[r]) for r in range(2)]
        mpu = _TpOnlyNoPPMPU(rank, tp_group, dp_groups[rank])
        assert not hasattr(mpu, "get_pipe_parallel_group")
        assert not hasattr(mpu, "get_pipeline_model_parallel_group")

        base_cfg = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 0,
            },
        }

        prev_dynamo = torch._dynamo.config.disable
        torch._dynamo.config.disable = True
        try:
            # Valid Muon model initializes cleanly on TP-only MPU with no PP getter.
            valid_model = nn.Linear(4, 4, bias=False, device=device)
            engine = None
            try:
                engine, _, _, _ = deepspeed.initialize(model=valid_model,
                                                       optimizer=_make_muon_opt(valid_model.weight),
                                                       mpu=mpu,
                                                       config=base_cfg)
            finally:
                if engine is not None:
                    engine.destroy()

            # Single-rank replicated parameter still rejects on both TP ranks via get_model_parallel_group().
            bad_model = nn.Linear(4, 4, bias=False, device=device)
            if rank == 0:
                bad_model.weight.ds_tp_replicated_flat_range = (8, 16)
                bad_opt = _make_muon_opt(bad_model.weight)
            else:
                bad_opt = torch.optim.AdamW([bad_model.weight], lr=1e-3)

            bad_engine = None
            try:
                with pytest.raises(NotImplementedError, match="Muon optimizer is not supported"):
                    bad_engine, _, _, _ = deepspeed.initialize(model=bad_model,
                                                               optimizer=bad_opt,
                                                               mpu=mpu,
                                                               config=base_cfg)
            finally:
                if bad_engine is not None:
                    bad_engine.destroy()

            # Megatron-style MPU whose PP getter asserts when PP is uninitialized must also initialize cleanly.
            uninit_pp_mpu = _TpOnlyNoPPMPU(rank, tp_group, dp_groups[rank])

            def _raise_uninitialized_pp():
                raise AssertionError("pipeline model parallel group is not initialized")

            uninit_pp_mpu.get_pipeline_model_parallel_group = _raise_uninitialized_pp
            uninit_model = nn.Linear(4, 4, bias=False, device=device)
            uninit_engine = None
            try:
                uninit_engine, _, _, _ = deepspeed.initialize(model=uninit_model,
                                                              optimizer=_make_muon_opt(uninit_model.weight),
                                                              mpu=uninit_pp_mpu,
                                                              config=base_cfg)
            finally:
                if uninit_engine is not None:
                    uninit_engine.destroy()
        finally:
            torch._dynamo.config.disable = prev_dynamo

    def test_zenflow_stage2_and_stage3_tp_replicated_grad_norm(self):

        class _TpOnlyMPU:

            def __init__(self, rank, tp_group, dp_group):
                self._rank = rank
                self._tp_group = tp_group
                self._dp_group = dp_group

            def get_model_parallel_rank(self):
                return self._rank

            def get_model_parallel_world_size(self):
                return 2

            def get_model_parallel_group(self):
                return self._tp_group

            def get_tensor_model_parallel_rank(self):
                return self._rank

            def get_tensor_model_parallel_world_size(self):
                return 2

            def get_tensor_model_parallel_group(self):
                return self._tp_group

            def get_data_parallel_rank(self):
                return 0

            def get_data_parallel_world_size(self):
                return 1

            def get_data_parallel_group(self):
                return self._dp_group

        class _ZenFlowAdamW(torch.optim.AdamW):

            def step(self, closure=None, step_id=None):
                return super().step(closure=closure)

        rank = dist.get_rank()
        device = get_accelerator().current_device_name()
        tp_group = dist.new_group(ranks=[0, 1])
        dp_groups = [dist.new_group(ranks=[r]) for r in range(2)]
        mpu = _TpOnlyMPU(rank, tp_group, dp_groups[rank])

        for stage in (2, 3):
            model = nn.Linear(4, 6, bias=False, device=device)
            model.weight.tensor_model_parallel = True
            model.weight.ds_tp_replicated_flat_range = (16, 24)
            opt = _ZenFlowAdamW(model.parameters(), lr=1e-3)
            cfg = {
                "train_micro_batch_size_per_gpu": 2,
                "gradient_clipping": 1.0,
                "optimizer": {
                    "type": "AdamW",
                    "params": {
                        "lr": 1e-3
                    }
                },
                "zero_allow_untested_optimizer": True,
                "zero_force_ds_cpu_optimizer": False,
                "zero_optimization": {
                    "stage": stage,
                    "offload_optimizer": {
                        "device": "cpu"
                    },
                    "overlap_comm": True,
                    "zenflow": {
                        "topk_ratio": 0.5,
                        "select_strategy": "step",
                        "select_interval": 1,
                        "update_interval": 1,
                        "overlap_step": False,
                        "offload": False,
                        # Keep step 0 in warmup to avoid the pre-existing group-local src bug
                        # in zenflow_stage_1_and_2.py:249 when DP size is 1 on TP rank > 0.
                        "full_warm_up_rounds": 1,
                    },
                },
            }
            engine = None
            try:
                engine, zero_opt, _, _ = deepspeed.initialize(model=model, optimizer=opt, mpu=mpu, config=cfg)
                # Row 0 triggers dL/dW[0, 3] = 3.0 on rank 1 -> transposed flat idx 18 (unique Q).
                # Row 1 triggers dL/dW[4, 0] = 4.0 on both ranks -> transposed flat idx 4 (replicated K/V).
                x = torch.tensor([[0.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 0.0]], device=device)
                y = engine(x)
                loss = (3.0 if rank == 1 else 0.0) * y[0, 0] + 4.0 * y[1, 4]
                engine.backward(loss)

                expected_local = 4.0 if rank == 0 else 3.0
                torch.testing.assert_close(zero_opt.norm_for_param_grads[0].float().cpu(),
                                           torch.tensor(expected_local),
                                           atol=1e-4,
                                           rtol=1e-4)

                # Also verify get_grad_norm_direct directly uses the transposed layout.
                p = next(engine.module.parameters())
                transposed_grad = torch.zeros(4, 6, device=device)
                if rank == 1:
                    transposed_grad[3, 0] = 3.0  # orig (0, 3) -> included
                transposed_grad[0, 4] = 4.0  # orig (4, 0) -> excluded on rank 1
                direct_norm = zero_opt.get_grad_norm_direct([transposed_grad.reshape(-1)], [p])
                torch.testing.assert_close(torch.as_tensor(direct_norm).float().cpu(),
                                           torch.tensor(5.0),
                                           atol=1e-4,
                                           rtol=1e-4)

                engine.step()
                torch.testing.assert_close(torch.as_tensor(engine.get_global_grad_norm()).float().cpu(),
                                           torch.tensor(5.0),
                                           atol=1e-4,
                                           rtol=1e-4)
            finally:
                if engine is not None:
                    engine.destroy()


class TestFusedAdamLegacyMultiEPOrder(DistributedTest):
    """Overlapping EP=2/EP=4 groups in reversed param_group order must not deadlock legacy FusedAdam."""

    world_size = 4
    reuse_dist_env = False

    def test_reversed_overlapping_ep2_ep4_groups_no_deadlock(self, monkeypatch):
        from deepspeed.moe.experts import Experts
        from deepspeed.runtime.fp16.fused_optimizer import FP16_Optimizer

        class _SimpleMPU:

            def __init__(self, rank, group):
                self._rank = rank
                self._group = group

            def get_tensor_model_parallel_rank(self):
                return self._rank

            def get_model_parallel_rank(self):
                return self._rank

            def get_model_parallel_group(self):
                return self._group

        class _LegacyApexFusedAdamStub:

            def __init__(self, param_groups):
                self.param_groups = param_groups
                self.step_calls = 0
                self.last_scale = None
                self.last_grad_norms = None

            def step(self, grads=None, output_params=None, scale=None, grad_norms=None):
                if grads is not None:
                    self.step_calls += 1
                    self.last_scale = scale
                    self.last_grad_norms = grad_norms

        rank = dist.get_rank()
        device = get_accelerator().current_device_name()
        ep2_groups = [dist.new_group(ranks=[0, 1]), dist.new_group(ranks=[2, 3])]
        ep2_group = ep2_groups[rank // 2]
        ep4_group = dist.new_group(ranks=[0, 1, 2, 3])
        tp_groups = [dist.new_group(ranks=[0, 1]), dist.new_group(ranks=[2, 3])]
        tp_group = tp_groups[rank // 2]
        mpu = _SimpleMPU(rank % 2, tp_group)

        monkeypatch.setattr(groups, "_EXPERT_PARALLEL_GROUP", {"ep_size_2": ep2_group, "ep_size_4": ep4_group})
        monkeypatch.setattr(groups, "expert_tensor_parallel_world_size", 1)

        e2_layer = Experts(nn.Linear(2, 1, bias=False, dtype=torch.float16, device=device),
                           num_local_experts=1,
                           expert_group_name="ep_size_2")
        e4_layer = Experts(nn.Linear(2, 1, bias=False, dtype=torch.float16, device=device),
                           num_local_experts=1,
                           expert_group_name="ep_size_4")
        e2 = next(e2_layer.parameters())
        e4 = next(e4_layer.parameters())
        g_ep2 = {"params": [e2], "name": "ep_size_2", "moe": True}
        g_ep4 = {"params": [e4], "name": "ep_size_4", "moe": True}
        ordered_groups = [g_ep2, g_ep4] if rank % 2 == 0 else [g_ep4, g_ep2]
        stub = _LegacyApexFusedAdamStub(ordered_groups)
        opt = FP16_Optimizer(stub,
                             mpu=mpu,
                             clip_grad=1.0,
                             static_loss_scale=1.0,
                             dynamic_loss_scale=False,
                             fused_adam_legacy=True,
                             has_moe_layers=True)

        e2.grad = e2.new_tensor([[3.0, 0.0]] if rank % 2 == 0 else [[0.0, 4.0]])
        e4_vals = {0: [3.0, 0.0], 1: [4.0, 0.0], 2: [12.0, 0.0], 3: [0.0, 0.0]}
        e4.grad = e4.new_tensor([e4_vals[rank]])

        overflow = opt.step()
        assert overflow is False
        assert stub.step_calls == 1
        assert stub.last_grad_norms is not None
        assert stub.last_scale is not None
        expected_norms = [5.0, 13.0] if rank % 2 == 0 else [13.0, 5.0]
        torch.testing.assert_close(torch.tensor([float(n) for n in stub.last_grad_norms]),
                                   torch.tensor(expected_norms),
                                   atol=1e-4,
                                   rtol=1e-4)
        torch.testing.assert_close(torch.tensor(float(stub.last_scale)),
                                   torch.tensor(math.sqrt(194.0) + 1e-6),
                                   atol=1e-4,
                                   rtol=1e-4)


class TestGPTBigCodeMultiQueryAccumulation(DistributedTest):
    """The replicated K/V sum is deferred to the accumulation boundary for ZeRO 0/1. A window
    that starts under no_sync keeps the per-micro-batch path; the latch prevents mixing."""

    world_size = 4
    reuse_dist_env = False

    @pytest.mark.parametrize("zero_stage,use_no_sync", [
        (0, False),
        (1, False),
        (2, False),
        (1, True),
    ])
    def test_gas2_matches_single_device(self, zero_stage, use_no_sync):
        skip_on_device()
        assert dist.get_world_size() == 4
        transformers = pytest.importorskip("transformers")
        hidden, heads, gas, steps, lr = 32, 4, 2, 3, 0.5
        kv_rows = 2 * (hidden // heads)
        device = torch.device(get_accelerator().current_device_name())

        def build_model():
            torch.manual_seed(0)
            config = transformers.GPTBigCodeConfig(vocab_size=64,
                                                   n_positions=32,
                                                   n_embd=hidden,
                                                   n_layer=2,
                                                   n_head=heads,
                                                   multi_query=True,
                                                   attn_pdrop=0.0,
                                                   resid_pdrop=0.0,
                                                   embd_pdrop=0.0)
            return transformers.GPTBigCodeForCausalLM(config)

        batches = [[
            torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(step * gas + micro)).to(device)
            for micro in range(gas)
        ] for step in range(steps)]

        reference = build_model().to(device)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=lr)
        reference_losses = []
        for step_batches in batches:
            reference_optimizer.zero_grad()
            for input_ids in step_batches:
                loss = reference(input_ids=input_ids, labels=input_ids).loss
                (loss / gas).backward()
                reference_losses.append(loss.item())
            reference_optimizer.step()

        ds_config = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": gas,
            "optimizer": {
                "type": "SGD",
                "params": {
                    "lr": lr,
                },
            },
            "gradient_clipping": 0.0,
            "zero_allow_untested_optimizer": True,
            "tensor_parallel": {
                "autotp_size": 2,
            },
            "zero_optimization": {
                "stage": zero_stage,
            },
        }
        try:
            engine, _, _, _ = deepspeed.initialize(model=build_model(), config=ds_config)
            losses = []
            counts_per_step = []
            for step_batches in batches:
                with _count_kv_gradient_all_reduces(kv_rows, hidden) as counts:
                    for micro, input_ids in enumerate(step_batches):
                        # The canonical DDP pattern: no_sync covers every non-boundary
                        # micro-batch. The engine latches the deferral decision per window,
                        # so the boundary must stay on the same per-micro-batch path.
                        context = engine.no_sync() if use_no_sync and micro < gas - 1 else nullcontext()
                        with context:
                            loss = engine(input_ids=input_ids, labels=input_ids).loss
                            engine.backward(loss)
                        engine.step()
                        losses.append(loss.item())
                counts_per_step.append(dict(counts))

            torch.testing.assert_close(torch.tensor(losses), torch.tensor(reference_losses), atol=1e-5, rtol=0)
            # Two layers, weight and bias. Deferred windows reduce twice per step; fallback
            # windows reduce once per micro-batch (four per step). ZeRO 3 shares the fallback
            # branch and is covered by the single-micro-batch training test.
            deferred = zero_stage in (0, 1) and not use_no_sync
            expected = 2 if deferred else 4
            for counts in counts_per_step:
                assert counts == {"weight": expected, "bias": expected}, counts

            c_attn = engine.module.transformer.h[0].attn.c_attn
            kv_on_ranks = [None] * dist.get_world_size()
            dist.all_gather_object(kv_on_ranks, c_attn.weight.detach()[-kv_rows:].cpu())
            assert all(torch.equal(kv, kv_on_ranks[0]) for kv in kv_on_ranks)
        finally:
            reset_tp_model_init_state()

    def test_gas2_low_precision_stage1_keeps_kv_replicated(self):
        skip_on_device()
        assert dist.get_world_size() == 4
        transformers = pytest.importorskip("transformers")
        hidden, heads, gas, steps, lr = 32, 4, 2, 2, 0.5
        kv_rows = 2 * (hidden // heads)
        device = torch.device(get_accelerator().current_device_name())
        model_dtype, grad_accum_dtype = "bf16", "fp32"
        dtype = torch.bfloat16

        def build_model():
            torch.manual_seed(0)
            config = transformers.GPTBigCodeConfig(vocab_size=64,
                                                   n_positions=32,
                                                   n_embd=hidden,
                                                   n_layer=2,
                                                   n_head=heads,
                                                   multi_query=True,
                                                   attn_pdrop=0.0,
                                                   resid_pdrop=0.0,
                                                   embd_pdrop=0.0)
            return transformers.GPTBigCodeForCausalLM(config).to(dtype=dtype)

        batches = [[
            torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(step * gas + micro)).to(device)
            for micro in range(gas)
        ] for step in range(steps)]

        ds_config = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": gas,
            "optimizer": {
                "type": "SGD",
                "params": {
                    "lr": lr,
                },
            },
            "gradient_clipping": 0.0,
            "zero_allow_untested_optimizer": True,
            "data_types": {
                "grad_accum_dtype": grad_accum_dtype
            },
            "tensor_parallel": {
                "autotp_size": 2,
            },
            "zero_optimization": {
                "stage": 1,
            },
        }
        ds_config[model_dtype] = {"enabled": True}
        try:
            engine, _, _, _ = deepspeed.initialize(model=build_model(), config=ds_config)
            from deepspeed.runtime.bf16_optimizer import BF16_Optimizer

            assert isinstance(engine.optimizer, BF16_Optimizer)
            for step_batches in batches:
                with _count_kv_gradient_all_reduces(kv_rows, hidden) as counts:
                    for input_ids in step_batches:
                        loss = engine(input_ids=input_ids, labels=input_ids).loss
                        engine.backward(loss)
                        engine.step()
                # bf16 with fp32 accumulation stores earlier micro-batches outside param.grad,
                # so the K/V reduce must stay per micro-batch.
                assert counts == {"weight": 4, "bias": 4}, counts
                assert engine._replicated_kv_reducers
                assert all(reducer._gradient_accumulates is False for reducer in engine._replicated_kv_reducers)

                c_attn = engine.module.transformer.h[0].attn.c_attn
                kv_on_ranks = [None] * dist.get_world_size()
                dist.all_gather_object(kv_on_ranks, c_attn.weight.detach()[-kv_rows:].float().cpu())
                for kv in kv_on_ranks[1:]:
                    torch.testing.assert_close(kv, kv_on_ranks[0], atol=1e-2, rtol=1e-2)
        finally:
            reset_tp_model_init_state()

    @pytest.mark.world_size(2)
    def test_bf16_fallback_matches_hook_losses(self):
        """BF16_Optimizer fallback and tensor-hook paths must agree on the same data."""
        skip_on_device()
        assert dist.get_world_size() == 2
        transformers = pytest.importorskip("transformers")
        from deepspeed.runtime.bf16_optimizer import BF16_Optimizer

        hidden, heads, gas, steps, lr = 32, 4, 2, 2, 0.5
        kv_rows = 2 * (hidden // heads)
        device = torch.device(get_accelerator().current_device_name())

        def build_model():
            torch.manual_seed(0)
            config = transformers.GPTBigCodeConfig(vocab_size=64,
                                                   n_positions=32,
                                                   n_embd=hidden,
                                                   n_layer=2,
                                                   n_head=heads,
                                                   multi_query=True,
                                                   attn_pdrop=0.0,
                                                   resid_pdrop=0.0,
                                                   embd_pdrop=0.0)
            return transformers.GPTBigCodeForCausalLM(config).to(dtype=torch.bfloat16)

        batches = [[
            torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(step * gas + micro)).to(device)
            for micro in range(gas)
        ] for step in range(steps)]
        ds_config = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": gas,
            "optimizer": {
                "type": "SGD",
                "params": {
                    "lr": lr,
                },
            },
            "gradient_clipping": 0.0,
            "zero_allow_untested_optimizer": True,
            "data_types": {
                "grad_accum_dtype": "fp32"
            },
            "tensor_parallel": {
                "autotp_size": 2,
            },
            "zero_optimization": {
                "stage": 1,
            },
            "bf16": {
                "enabled": True,
            },
        }

        def run(fallback):
            engine, _, _, _ = deepspeed.initialize(model=build_model(), config=ds_config)
            assert isinstance(engine.optimizer, BF16_Optimizer)
            if fallback:
                _remove_kv_tensor_hooks(engine)
            losses = []
            counts_per_step = []
            for step_batches in batches:
                with _count_kv_gradient_all_reduces(kv_rows, hidden) as counts:
                    for input_ids in step_batches:
                        loss = engine(input_ids=input_ids, labels=input_ids).loss
                        engine.backward(loss)
                        engine.step()
                        losses.append(loss.item())
                counts_per_step.append(dict(counts))
            assert all(reducer._gradient_accumulates is False for reducer in engine._replicated_kv_reducers)
            engine.destroy()
            reset_tp_model_init_state()
            return torch.tensor(losses), counts_per_step

        try:
            hook_losses, _ = run(fallback=False)
            fallback_losses, fallback_counts = run(fallback=True)
            torch.testing.assert_close(fallback_losses, hook_losses, rtol=1e-4, atol=1e-6)
            for counts in fallback_counts:
                assert counts == {"weight": 4, "bias": 4}, counts
        finally:
            reset_tp_model_init_state()

    @pytest.mark.world_size(2)
    def test_coalesce_grad_reduction_keeps_fallback_cumulative(self):
        """coalesce_grad_reduction() fallback must match a single-device K/V gradient."""
        skip_on_device()
        assert dist.get_world_size() == 2
        transformers = pytest.importorskip("transformers")
        hidden, heads, gas = 32, 4, 2
        kv_rows = 2 * (hidden // heads)
        device = torch.device(get_accelerator().current_device_name())

        def build_model():
            torch.manual_seed(0)
            config = transformers.GPTBigCodeConfig(vocab_size=64,
                                                   n_positions=32,
                                                   n_embd=hidden,
                                                   n_layer=2,
                                                   n_head=heads,
                                                   multi_query=True,
                                                   attn_pdrop=0.0,
                                                   resid_pdrop=0.0,
                                                   embd_pdrop=0.0)
            return transformers.GPTBigCodeForCausalLM(config)

        batches = [
            torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(micro)).to(device)
            for micro in range(gas)
        ]
        ds_config = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": gas,
            "optimizer": {
                "type": "SGD",
                "params": {
                    "lr": 0.5,
                },
            },
            "gradient_clipping": 0.0,
            "zero_allow_untested_optimizer": True,
            "tensor_parallel": {
                "autotp_size": 2,
            },
            "zero_optimization": {
                "stage": 2,
            },
        }

        reference = build_model().to(device)
        for input_ids in batches:
            loss = reference(input_ids=input_ids, labels=input_ids).loss
            (loss / gas).backward()
        reference_kv_grad = reference.transformer.h[0].attn.c_attn.weight.grad[hidden:].clone()

        try:
            engine, _, _, _ = deepspeed.initialize(model=build_model(), config=ds_config)
            _remove_kv_tensor_hooks(engine)
            with engine.coalesce_grad_reduction():
                for micro, input_ids in enumerate(batches):
                    engine.set_gradient_accumulation_boundary(micro == gas - 1)
                    loss = engine(input_ids=input_ids, labels=input_ids).loss
                    engine.backward(loss)
                c_attn = engine.module.transformer.h[0].attn.c_attn
                kv_grad = c_attn.weight.grad[-kv_rows:].detach().clone()
            assert engine._replicated_kv_reducers
            assert all(reducer._gradient_accumulates is True for reducer in engine._replicated_kv_reducers)
            torch.testing.assert_close(kv_grad, reference_kv_grad)
            engine.step()
            engine.destroy()
        finally:
            reset_tp_model_init_state()

    def test_manual_boundary_no_sync_keeps_kv_replicated(self):
        """A manual window can be shorter than the configured accumulation length.

        set_gradient_accumulation_boundary() closes a three-micro-batch window while the
        configured length is four. The second window starts under no_sync; a quotient-based
        latch would switch the K/V path after the first local partial. ZeRO 0 reproduces the
        pre-fix failure; ZeRO 1 is covered by the no_sync parity case.
        """
        zero_stage = 0
        skip_on_device()
        assert dist.get_world_size() == 4
        transformers = pytest.importorskip("transformers")
        hidden, heads, gas, window, steps, lr = 32, 4, 4, 3, 2, 0.5
        kv_rows = 2 * (hidden // heads)
        device = torch.device(get_accelerator().current_device_name())

        def build_model():
            torch.manual_seed(0)
            config = transformers.GPTBigCodeConfig(vocab_size=64,
                                                   n_positions=32,
                                                   n_embd=hidden,
                                                   n_layer=2,
                                                   n_head=heads,
                                                   multi_query=True,
                                                   attn_pdrop=0.0,
                                                   resid_pdrop=0.0,
                                                   embd_pdrop=0.0)
            return transformers.GPTBigCodeForCausalLM(config)

        batches = [[
            torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(step * window + micro)).to(device)
            for micro in range(window)
        ] for step in range(steps)]

        reference = build_model().to(device)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=lr)
        reference_losses = []
        for step_batches in batches:
            reference_optimizer.zero_grad()
            for input_ids in step_batches:
                loss = reference(input_ids=input_ids, labels=input_ids).loss
                (loss / gas).backward()
                reference_losses.append(loss.item())
            reference_optimizer.step()

        ds_config = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": gas,
            "optimizer": {
                "type": "SGD",
                "params": {
                    "lr": lr,
                },
            },
            "gradient_clipping": 0.0,
            "zero_allow_untested_optimizer": True,
            "tensor_parallel": {
                "autotp_size": 2,
            },
            "zero_optimization": {
                "stage": zero_stage,
            },
        }
        try:
            engine, _, _, _ = deepspeed.initialize(model=build_model(), config=ds_config)
            losses = []
            for step, step_batches in enumerate(batches):
                for micro, input_ids in enumerate(step_batches):
                    # A three-micro-batch window with an accumulation length of four. The
                    # second window starts under no_sync, as in the canonical DDP pattern.
                    boundary = micro == window - 1
                    engine.set_gradient_accumulation_boundary(boundary)
                    context = engine.no_sync() if step > 0 and not boundary else nullcontext()
                    with context:
                        loss = engine(input_ids=input_ids, labels=input_ids).loss
                        engine.backward(loss)
                    engine.step()
                    losses.append(loss.item())

            torch.testing.assert_close(torch.tensor(losses), torch.tensor(reference_losses), atol=1e-5, rtol=0)
            c_attn = engine.module.transformer.h[0].attn.c_attn
            kv_on_ranks = [None] * dist.get_world_size()
            dist.all_gather_object(kv_on_ranks, c_attn.weight.detach()[-kv_rows:].cpu())
            assert all(torch.equal(kv, kv_on_ranks[0]) for kv in kv_on_ranks)
        finally:
            reset_tp_model_init_state()


class TestLegacyLmHeadGatheredTraining(DistributedTest):
    world_size = 2
    reuse_dist_env = False

    def test_standard_cross_entropy_matches_unsharded_reference(self):
        skip_on_device()
        hidden_dim = 32
        vocab_size = 269
        tp_group = dist.get_world_group()
        tp_rank = dist.get_rank(group=tp_group)

        set_autotp_mode(training=True)
        try:
            torch.manual_seed(20260825)
            model = UnevenVocabOutputModel(hidden_dim, vocab_size).to(get_accelerator().current_device_name())
            reference_model = deepcopy(model)

            autotp = AutoTP(module=model,
                            all_reduce_linears=("lm_head", "embed_out"),
                            prefix="",
                            state_dict=None,
                            linear_layer_setting=(nn.Linear, nn.Embedding),
                            orig_layer_impl=None,
                            training_mode=True)
            autotp.mp_size = self.world_size
            autotp.mp_group = tp_group
            autotp.update_linear_policies()
            autotp._replace_last_linear_module(model)

            assert isinstance(model.lm_head, LinearLayer)
            assert model.lm_head.gather_output

            torch.manual_seed(17)
            reference_input = torch.randn(4,
                                          hidden_dim,
                                          device=get_accelerator().current_device_name(),
                                          requires_grad=True)
            dist.broadcast(reference_input, src=0, group=tp_group)
            tp_input = reference_input.detach().clone().requires_grad_(True)

            partition_sizes = get_shard_size_list(vocab_size, self.world_size, model.lm_head.tp_meta, "lm_head")
            labels = torch.tensor([0, vocab_size - 1, partition_sizes[0], 1],
                                  device=get_accelerator().current_device_name())
            reference_logits = reference_model(reference_input)
            tp_logits = model(tp_input)
            reference_loss = nn.functional.cross_entropy(reference_logits, labels)
            tp_loss = nn.functional.cross_entropy(tp_logits, labels)

            torch.testing.assert_close(tp_logits, reference_logits)
            torch.testing.assert_close(tp_loss, reference_loss)

            reference_loss.backward()
            tp_loss.backward()

            expected_weight_grad = reference_model.lm_head.weight.grad.split(partition_sizes, dim=0)[tp_rank]
            expected_bias_grad = reference_model.lm_head.bias.grad.split(partition_sizes, dim=0)[tp_rank]
            torch.testing.assert_close(tp_input.grad, reference_input.grad)
            torch.testing.assert_close(model.lm_head.weight.grad, expected_weight_grad)
            torch.testing.assert_close(model.lm_head.bias.grad, expected_bias_grad)
        finally:
            set_autotp_mode(training=False)


class TestRowParallelOutputHeadTraining(DistributedTest):
    """Catch a missing input-gradient collective or partition/optimizer mismatch."""
    world_size = 2
    reuse_dist_env = False

    @pytest.mark.parametrize("hidden_dim,input_shape,head,bias", [
        (32, (4, ), "lm_head", False),
        (35, (2, 3), "lm_head", True),
        (35, (4, ), "embed_out", True),
    ])
    def test_five_optimizer_steps_match_unsharded_reference(self, hidden_dim, input_shape, head, bias):
        skip_on_device()
        reset_tp_model_init_state()
        torch.manual_seed(8173)
        device = get_accelerator().current_device_name()
        model = RowParallelOutputTrainingModel(hidden_dim, 67, head, bias).to(device)
        reference = deepcopy(model)
        learning_rate = 0.05
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=learning_rate)
        config = {
            "train_micro_batch_size_per_gpu": 1,
            "gradient_accumulation_steps": 2,
            "gradient_clipping": 0.0,
            "zero_optimization": {
                "stage": 0
            },
            "tensor_parallel": {
                "autotp_size": self.world_size,
                "partition_config": {
                    "use_default_specs": False,
                    "layer_specs": [{
                        "patterns": [rf".*{head}\.weight$"],
                        "partition_type": "row"
                    }],
                },
            },
        }
        try:
            engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config)
            assert engine.get_lr() == [learning_rate]
            output_head = getattr(engine.module, head)
            reference_head = getattr(reference, head)
            tp_group = groups.get_tensor_model_parallel_group()
            tp_rank = dist.get_rank(group=tp_group)
            sizes = get_shard_size_list(hidden_dim, self.world_size, output_head.tp_meta, head)
            offset = sum(sizes[:tp_rank])
            initial_weight = reference_head.weight.detach().clone()
            for step in range(5):
                reference_optimizer.zero_grad()
                for micro_step in range(2):
                    torch.manual_seed(100 + 2 * step + micro_step)
                    x = torch.randn(*input_shape, hidden_dim, device=device, requires_grad=True)
                    labels = torch.randint(67, input_shape, device=device)
                    tp_x = x.detach().clone().requires_grad_(True)
                    reference_logits = reference(x)
                    tp_logits = engine(tp_x)
                    reference_loss = nn.functional.cross_entropy(reference_logits.reshape(-1, 67), labels.reshape(-1))
                    tp_loss = nn.functional.cross_entropy(tp_logits.reshape(-1, 67), labels.reshape(-1))
                    torch.testing.assert_close(tp_logits, reference_logits)
                    torch.testing.assert_close(tp_loss, reference_loss)
                    (reference_loss / 2).backward()
                    engine.backward(tp_loss)
                    torch.testing.assert_close(tp_x.grad, x.grad)
                    torch.testing.assert_close(engine.module.projection.weight.grad, reference.projection.weight.grad)
                    torch.testing.assert_close(output_head.weight.grad,
                                               reference_head.weight.grad.narrow(1, offset, sizes[tp_rank]))
                    if bias:
                        torch.testing.assert_close(output_head.bias.grad, reference_head.bias.grad)
                    previous_projection = engine.module.projection.weight.detach().clone()
                    accumulated_gradient = engine.module.projection.weight.grad.detach().clone()
                    engine.step()
                    if micro_step == 1:
                        torch.testing.assert_close(engine.module.projection.weight,
                                                   previous_projection - learning_rate * accumulated_gradient)
                reference_optimizer.step()
                assert engine.global_steps == step + 1
                torch.testing.assert_close(engine.module.projection.weight, reference.projection.weight)
                torch.testing.assert_close(output_head.weight, reference_head.weight.narrow(1, offset, sizes[tp_rank]))
                if bias:
                    torch.testing.assert_close(output_head.bias, reference_head.bias)
                if tp_rank == 0:
                    print(f"PR-E step={step + 1} loss={tp_loss.item():.6f} reference-aligned", flush=True)
            assert not torch.equal(reference_head.weight, initial_weight)
        finally:
            reset_tp_model_init_state()


class TestTiedRowParallelOutputHeadTraining(DistributedTest):
    """Catch a tied embedding and row-parallel head drifting apart or losing either gradient."""
    world_size = 2
    reuse_dist_env = False

    @pytest.mark.parametrize("hidden_dim,padding_idx,embedding_spec,zero_stage", [
        (32, None, False, 0),
        (35, 3, False, 0),
        (35, 3, True, 0),
        (32, 3, False, 2),
    ])
    def test_training_matches_unsharded_reference(self, hidden_dim, padding_idx, embedding_spec, zero_stage):
        skip_on_device()
        reset_tp_model_init_state()
        torch.manual_seed(8173)
        vocab_size = 67
        device = get_accelerator().current_device_name()
        model = TiedRowParallelOutputTrainingModel(hidden_dim, vocab_size, padding_idx).to(device)
        reference = deepcopy(model)
        learning_rate = 0.05
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=learning_rate)
        layer_specs = [{"patterns": [r".*lm_head\.weight$"], "partition_type": "row"}]
        if embedding_spec:
            layer_specs.append({"patterns": [r".*embed_tokens\.weight$"], "partition_type": "row"})
        config = {
            "train_micro_batch_size_per_gpu": 1,
            "gradient_clipping": 0.0,
            "zero_allow_untested_optimizer": True,
            "zero_optimization": {
                "stage": zero_stage
            },
            "tensor_parallel": {
                "autotp_size": self.world_size,
                "partition_config": {
                    "use_default_specs": False,
                    "layer_specs": layer_specs,
                },
            },
        }
        try:
            engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config)
            head = engine.module.lm_head
            assert isinstance(engine.module.embed_tokens, HiddenParallelEmbedding)
            assert head.weight is engine.module.embed_tokens.weight
            initial_weight = reference.lm_head.weight.detach().clone()
            for step in range(3):
                torch.manual_seed(100 + step)
                input_ids = torch.randint(vocab_size, (2, 5), device=device)
                if padding_idx is not None:
                    input_ids[0, 0] = padding_idx
                labels = torch.randint(vocab_size, (2, 5), device=device)
                reference_logits = reference(input_ids)
                tp_logits = engine(input_ids)
                torch.testing.assert_close(tp_logits, reference_logits)
                reference_loss = nn.functional.cross_entropy(reference_logits.reshape(-1, vocab_size),
                                                             labels.reshape(-1))
                tp_loss = nn.functional.cross_entropy(tp_logits.reshape(-1, vocab_size), labels.reshape(-1))
                reference_loss.backward()
                engine.backward(tp_loss)
                if zero_stage == 0:
                    # The tied gradient is the sum of the lookup and projection contributions.
                    full_grad = head.weight.grad.detach().clone()
                    head.gather_params([full_grad])
                    torch.testing.assert_close(full_grad, reference.lm_head.weight.grad)
                engine.step()
                reference_optimizer.step()
                reference_optimizer.zero_grad()
                full_weight = head.weight.detach().clone()
                head.gather_params([full_weight])
                torch.testing.assert_close(full_weight, reference.lm_head.weight)
                torch.testing.assert_close(engine.module.projection.weight, reference.projection.weight)
            assert not torch.equal(reference.lm_head.weight, initial_weight)
        finally:
            reset_tp_model_init_state()

    def test_universal_checkpoint_reconstructs_tied_weight(self):
        skip_on_device()
        reset_tp_model_init_state()
        torch.manual_seed(8173)
        hidden_dim = 35
        model = TiedRowParallelOutputTrainingModel(hidden_dim, 67, None)
        original_weight = model.lm_head.weight.detach().clone()
        config = {
            "train_micro_batch_size_per_gpu": 1,
            "tensor_parallel": {
                "autotp_size": self.world_size,
                "partition_config": {
                    "use_default_specs": False,
                    "layer_specs": [{
                        "patterns": [r".*lm_head\.weight$"],
                        "partition_type": "row"
                    }],
                },
            },
        }
        try:
            engine, _, _, _ = deepspeed.initialize(model=model,
                                                   optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
                                                   config=config)
            uc_info = getattr(engine.module, UNIVERSAL_CHECKPOINT_INFO)
            affine_map = ParamAffineMap.from_dict(uc_info[AFFINE_MAP][AFFINE_MAP_PARAMS][r"^embed_tokens\.weight$"])
            shards = [None] * self.world_size
            dist.all_gather_object(shards,
                                   engine.module.lm_head.weight.detach().cpu(),
                                   group=groups.get_tensor_model_parallel_group())
            assert shards[0].shape[1] != shards[1].shape[1]
            torch.testing.assert_close(affine_map.rebuild(dict(enumerate(shards))), original_weight)
        finally:
            reset_tp_model_init_state()


class TiedRowParallelOutputTrainingModel(nn.Module):

    def __init__(self, hidden_dim, vocab_size, padding_idx):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_dim, padding_idx=padding_idx)
        self.projection = nn.Linear(hidden_dim, hidden_dim)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

    def forward(self, input_ids):
        return self.lm_head(torch.tanh(self.projection(self.embed_tokens(input_ids))))


class TestParamsGather(DistributedTest):
    world_size = 4
    reuse_dist_env = False

    @pytest.mark.parametrize("layer_type", ["linear", "linearallreduce"])
    def test(self, layer_type):
        skip_on_device()
        tp_size = 4
        hidden_dim = 128
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-6
                }
            },
            "tensor_parallel": {
                "autotp_size": tp_size,
                "partition_config": {
                    "use_default_specs": False,
                    "layer_specs": [{
                        "patterns": [".*\\.weight$"],
                        "partition_type": "skip",
                    }],
                }
            },
            "zero_optimization": {
                "stage": 0,
            }
        }
        if preferred_dtype() is torch.float16:
            config_dict["fp16"] = {"enabled": True}
        elif preferred_dtype() is torch.bfloat16:
            config_dict["bf16"] = {"enabled": True}

        torch.manual_seed(42)
        model = SequentialLinearModel(hidden_dim=hidden_dim)
        model, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)

        torch_linear = nn.Linear(hidden_dim, hidden_dim, dtype=preferred_dtype(), device="cpu")
        total_params = sum(p.numel() for p in torch_linear.parameters())
        tp_layer = None
        if layer_type == "linear":
            tp_layer = LinearLayer(deepcopy(torch_linear), groups.get_tensor_model_parallel_group())
        elif layer_type == "linearallreduce":
            tp_layer = LinearAllreduce(deepcopy(torch_linear), groups.get_tensor_model_parallel_group())
        else:
            raise ValueError(f"Invalid linear type: {config_dict['linear_type']}")

        tp_params = sum(p.numel() for p in tp_layer.parameters())

        expected_tp_params = 0
        # compute expected TP params:
        # - column-parallel (LinearLayer): weight & bias both split => total // tp_size
        # - row-parallel    (LinearAllreduce): weight split, bias (1d tensors) replicated
        if layer_type == "linearallreduce":
            weight_params = torch_linear.weight.numel()
            bias_params = torch_linear.bias.numel()
            expected_tp_params = weight_params // tp_size + bias_params
        else:
            expected_tp_params = total_params // tp_size
        assert expected_tp_params == tp_params, (
            f"{layer_type}: expected {expected_tp_params} tp params, got {tp_params}")

        for name, param in tp_layer.named_parameters(recurse=False):
            if is_model_parallel_parameter(param):
                param.gather_params([param])

        torch_linear = torch_linear.to(get_accelerator().current_device_name())
        is_same_weights = all(
            torch.equal(param1, param2) for param1, param2 in zip(tp_layer.parameters(), torch_linear.parameters()))

        assert is_same_weights

        params1 = sum(p.numel() for p in tp_layer.parameters())
        assert total_params == params1

        for name, param in tp_layer.named_parameters(recurse=False):
            if is_model_parallel_parameter(param):
                param._tp_partition([param])

        tp_params2 = sum(p.numel() for p in tp_layer.parameters())

        assert expected_tp_params == tp_params2

    def test_uneven_linear_gather_params(self):
        skip_on_device()
        tp_size = 4
        hidden_dim = 128
        output_dim = 129
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-6
                }
            },
            "tensor_parallel": {
                "autotp_size": tp_size,
                "partition_config": {
                    "use_default_specs": False,
                    "layer_specs": [{
                        "patterns": [".*\\.weight$"],
                        "partition_type": "skip",
                    }],
                }
            },
            "zero_optimization": {
                "stage": 0,
            }
        }
        if preferred_dtype() is torch.float16:
            config_dict["fp16"] = {"enabled": True}
        elif preferred_dtype() is torch.bfloat16:
            config_dict["bf16"] = {"enabled": True}

        torch.manual_seed(42)
        model = SequentialLinearModel(hidden_dim=hidden_dim)
        model, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)

        torch_linear = nn.Linear(hidden_dim, output_dim, dtype=preferred_dtype(), device="cpu")
        total_params = sum(p.numel() for p in torch_linear.parameters())
        tp_layer = LinearLayer(deepcopy(torch_linear), groups.get_tensor_model_parallel_group())
        tp_rank = groups.get_tensor_model_parallel_rank()
        output_partition_sizes = list(tp_layer._partition_sizes)
        expected_tp_params = output_partition_sizes[tp_rank] * (hidden_dim + 1)

        assert expected_tp_params == sum(p.numel() for p in tp_layer.parameters())

        for name, param in tp_layer.named_parameters(recurse=False):
            if is_model_parallel_parameter(param):
                param.gather_params([param])

        torch_linear = torch_linear.to(get_accelerator().current_device_name())
        is_same_weights = all(
            torch.equal(param1, param2) for param1, param2 in zip(tp_layer.parameters(), torch_linear.parameters()))

        assert is_same_weights
        assert total_params == sum(p.numel() for p in tp_layer.parameters())

        for name, param in tp_layer.named_parameters(recurse=False):
            if is_model_parallel_parameter(param):
                param._tp_partition([param])

        assert expected_tp_params == sum(p.numel() for p in tp_layer.parameters())


def dummy_init_engine(config):
    # This is a dummy initialization function for the DeepSpeed engine.
    # We only need to use the config to initialize the distributed settings for the test.
    # Add default partition_config for simple test models if not provided
    if "tensor_parallel" in config and "partition_config" not in config["tensor_parallel"]:
        config["tensor_parallel"]["partition_config"] = {
            "use_default_specs": False,
            "layer_specs": [{
                "patterns": [".*\\.weight$"],
                "partition_type": "skip",
            }],
        }
    model = SequentialLinearModel(hidden_dim=8)
    model, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)


def prepare_tp_model(hidden_dim, nlayers, linear_indices, allreduce_indices, group, return_global_copy=False):
    model = SequentialLinearModel(hidden_dim=hidden_dim, nlayers=nlayers).to(preferred_dtype())
    base_model = None
    if return_global_copy:
        base_model = deepcopy(model)
    for i in linear_indices:
        layer = LinearLayer(model.linears[i], group)
        model.linears[i] = layer

    for i in allreduce_indices:
        layer = LinearAllreduce(model.linears[i], group)
        model.linears[i] = layer

    return model, base_model


class TestUnevenVocabLmHeadCheckpoint(DistributedTest):
    world_size = 3
    reuse_dist_env = False

    def test_consolidated_checkpoint(self):
        skip_on_device()
        hidden_dim = 12
        vocab_size = 10  # Even, but not divisible by the three TP ranks.

        torch.manual_seed(42)
        model = UnevenVocabOutputModel(hidden_dim, vocab_size)
        reference_state = {name: param.detach().cpu().clone() for name, param in model.state_dict().items()}
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "tensor_parallel": {
                "autotp_size": 3,
                "partition_config": {
                    "use_default_specs":
                    False,
                    "layer_specs": [{
                        "patterns": [r".*lm_head\.weight$"],
                        "partition_type": "column",
                        "gather_output": True,
                    }],
                },
            },
            "zero_optimization": {
                "stage": 0,
            },
        }

        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)

        tp_rank = groups.get_tensor_model_parallel_rank()
        output_partition_sizes = list(engine.module.lm_head._partition_sizes)
        assert isinstance(engine.module.lm_head, LinearLayer)
        assert engine.module.lm_head.gather_output
        assert engine.module.lm_head.weight.shape == (output_partition_sizes[tp_rank], hidden_dim)

        checkpoint = engine._consolidated_16bit_state_dict()

        if dist.get_rank() == 0:
            assert checkpoint.keys() == reference_state.keys()
            for name, expected in reference_state.items():
                torch.testing.assert_close(checkpoint[name], expected)
        else:
            assert checkpoint is None


@pytest.mark.parametrize("zero_stage", [0, 1, 2])
@pytest.mark.parametrize("tp_size", [2, 4])
class TestSave(DistributedTest):

    world_size = 4
    reuse_dist_env = False

    def test_save_original_weight(self, tp_size: int, zero_stage: int):
        skip_on_device()
        hidden_dim = 64
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-6
                }
            },
            "tensor_parallel": {
                "autotp_size": tp_size
            },
            "zero_optimization": {
                "stage": zero_stage,
            }
        }
        if preferred_dtype() is torch.float16:
            config_dict["fp16"] = {"enabled": True}
        elif preferred_dtype() is torch.bfloat16:
            config_dict["bf16"] = {"enabled": True}
        dummy_init_engine(config_dict)
        torch.manual_seed(42)

        model, base_model = prepare_tp_model(hidden_dim,
                                             8, [2, 5], [3, 6],
                                             groups.get_tensor_model_parallel_group(),
                                             return_global_copy=True)
        model, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config_dict)

        cur_params_numel = sum(p.numel() for p in model.parameters())
        base_params_numel = sum(p.numel() for p in base_model.parameters())
        assert cur_params_numel < base_params_numel

        tp_state_dict = model._consolidated_16bit_state_dict()

        def compare_state_dicts(state_dict1, state_dict2):
            if state_dict1.keys() != state_dict2.keys():
                print("The state_dicts have different keys!")
                return False

            for key in state_dict1:
                if not torch.allclose(state_dict1[key], state_dict2[key], atol=1e-3):
                    assert state_dict1[key].device == "cpu"
                    print(f"Parameters for {key} are different!")
                    return False

            return True

        base_state_dict = base_model.state_dict()
        if dist.get_rank() == 0:
            # we should consider the case when zero3 is used in the future.
            assert compare_state_dicts(base_state_dict, tp_state_dict), "State_dict is not the same!"
        else:
            assert tp_state_dict is None, "noly rank0 should have the state_dict"

    def test_ckpt_save(self, tmpdir, tp_size: int, zero_stage: int):
        skip_on_device()
        hidden_dim = 64
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3
                }
            },
            "zero_optimization": {
                "stage": zero_stage,
            },
            "tensor_parallel": {
                "autotp_size": tp_size
            },
            "scheduler": {
                "type": "WarmupLR",
                "params": {
                    "warmup_min_lr": 0,
                    "warmup_max_lr": 0.001,
                    "warmup_num_steps": 1000
                }
            }
        }

        if preferred_dtype() is torch.float16:
            config_dict["fp16"] = {"enabled": True}
        elif preferred_dtype() is torch.bfloat16:
            config_dict["bf16"] = {"enabled": True}

        dummy_init_engine(config_dict)

        trained_model, _ = prepare_tp_model(hidden_dim, 8, [2, 5], [3, 6], groups.get_tensor_model_parallel_group())
        loaded_model, _ = prepare_tp_model(hidden_dim, 8, [2, 5], [3, 6], groups.get_tensor_model_parallel_group())

        trained_model, _, _, _ = deepspeed.initialize(model=trained_model,
                                                      model_parameters=trained_model.parameters(),
                                                      config=config_dict)
        torch.manual_seed(42)

        data_loader = random_dataloader(model=trained_model,
                                        total_samples=3,
                                        hidden_dim=hidden_dim,
                                        device=trained_model.device,
                                        dtype=preferred_dtype())
        ckpt_path = os.path.join(tmpdir, 'tp_saved_checkpoint')
        for i, batch in enumerate(data_loader):
            batch[0].requires_grad = True
            loss = trained_model(batch[0], batch[1])
            loss = loss
            trained_model.backward(loss)
            trained_model.step()
        trained_model.save_checkpoint(ckpt_path)

        loaded_model, _, _, _ = deepspeed.initialize(model=loaded_model,
                                                     model_parameters=loaded_model.parameters(),
                                                     config=config_dict)
        loaded_model.load_checkpoint(ckpt_path, load_optimizer_states=True, load_lr_scheduler_states=True)
        compare_optimizer_states(trained_model, loaded_model, hidden_dim, fp16=(preferred_dtype() == torch.float16))
        compare_lr_scheduler_states(trained_model, loaded_model)


@pytest.mark.parametrize("zero_stage", [0, 1, 2])
@pytest.mark.parametrize("tp_size", [2, 4])
# torch.optim.Adam puts fp16 and bf16 at ZeRO stage 0 on FP16_UnfusedOptimizer rather than FP16_Optimizer.
@pytest.mark.parametrize("torch_adam", [False, True])
class TestTpGradNorm(DistributedTest):

    world_size = 4
    reuse_dist_env = False

    def test(self, tp_size: int, zero_stage: int, torch_adam: bool):
        skip_on_device()
        hidden_dim = 64
        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "steps_per_print": 1,
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-6,
                    "torch_adam": torch_adam
                }
            },
            "tensor_parallel": {
                "autotp_size": tp_size
            },
            "zero_optimization": {
                "stage": zero_stage,
            }
        }
        if preferred_dtype() is torch.float16:
            config_dict["fp16"] = {"enabled": True}
        elif preferred_dtype() is torch.bfloat16:
            if zero_stage == 0 and not torch_adam:
                pytest.skip(
                    "This test has an overflow data and needs to implement an overflow skip mechanism in BF16_optimizer"
                )
            config_dict["bf16"] = {"enabled": True}

        torch.manual_seed(42)

        dummy_init_engine(config=config_dict)
        tp_model, base_model = prepare_tp_model(hidden_dim,
                                                8, [2, 5], [3, 6],
                                                groups.get_tensor_model_parallel_group(),
                                                return_global_copy=True)

        base_model, base_optimizer, _, _ = deepspeed.initialize(model=base_model,
                                                                model_parameters=base_model.parameters(),
                                                                config=config_dict)
        data_loader = random_dataloader(model=base_model,
                                        total_samples=20,
                                        hidden_dim=hidden_dim,
                                        device=base_model.device,
                                        dtype=preferred_dtype())

        for i, batch in enumerate(data_loader):
            batch[0].requires_grad = True
            loss = base_model(batch[0], batch[1])
            loss = loss
            base_model.backward(loss)
            base_model.step()

        base_norm = base_optimizer._global_grad_norm

        base_model.destroy()

        tp_model, tp_optimizer, _, _ = deepspeed.initialize(model=tp_model,
                                                            model_parameters=tp_model.parameters(),
                                                            config=config_dict)
        for i, batch in enumerate(data_loader):
            batch[0].requires_grad = True
            loss = tp_model(batch[0], batch[1])
            loss = loss
            tp_model.backward(loss)
            tp_model.step()

        tp_norm = tp_optimizer._global_grad_norm

        assert math.isclose(base_norm, tp_norm, abs_tol=1e-3), f"base_norm: {base_norm}, tp_norm: {tp_norm}"
        tp_params_numel = sum(p.numel() for p in tp_model.parameters())
        base_params_numel = sum(p.numel() for p in base_model.parameters())
        assert tp_params_numel < base_params_numel, f"tp_params_numel: {tp_params_numel}, base_params_numel: {base_params_numel}"


@pytest.mark.sequential
class TestScatterGatherDuality(DistributedTest):
    world_size = 2
    reuse_dist_env = False

    @pytest.mark.parametrize("sizes", [(4, 4), (3, 5)])
    def test_round_trips_preserve_values_and_gradients(self, sizes):
        device = get_accelerator().current_device_name()
        group = dist.new_group(list(range(self.world_size)))
        rank = dist.get_rank(group=group)
        full = torch.arange(2 * sum(sizes), device=device, dtype=torch.float32).reshape(sum(sizes), 2).t()
        full = full.requires_grad_()
        shard = ScatterToTensorParallelRegion.apply(group, full, sizes, rank)
        rebuilt = GatherFromTensorParallelRegion.apply(group, shard, sizes)
        torch.testing.assert_close(rebuilt, full)
        gradient = torch.arange(full.numel(), device=device, dtype=full.dtype).reshape_as(full)
        rebuilt.backward(gradient)
        torch.testing.assert_close(full.grad, gradient)

        local = shard.detach().requires_grad_()
        gathered = GatherFromTensorParallelRegion.apply(group, local, sizes)
        restored = ScatterToTensorParallelRegion.apply(group, gathered, sizes, rank)
        torch.testing.assert_close(restored, local)
        local_gradient = torch.full_like(local, rank + 1)
        restored.backward(local_gradient)
        torch.testing.assert_close(local.grad, local_gradient)


class TestVocabParallelEmbedding(DistributedTest):
    """tensor_parallel.vocab_parallel_embedding: an untied input embedding is sharded along the vocabulary."""
    world_size = 2
    reuse_dist_env = False

    def _model(self, tie_word_embeddings, hf_tp_plan=True, seed=0):
        transformers = pytest.importorskip("transformers")

        class HeuristicLlamaForCausalLM(transformers.LlamaForCausalLM):
            _tp_plan = None

        # 3 key-value heads do not divide over 2 ranks, so a vocabulary split by head count (44 and 22 rows)
        # differs from the even split (33 and 33 rows).
        config = transformers.LlamaConfig(vocab_size=66,
                                          hidden_size=48,
                                          intermediate_size=64,
                                          num_hidden_layers=2,
                                          num_attention_heads=6,
                                          num_key_value_heads=3,
                                          max_position_embeddings=32,
                                          tie_word_embeddings=tie_word_embeddings)
        model_class = transformers.LlamaForCausalLM
        if not hf_tp_plan:
            # Without a HuggingFace tp_plan, AutoTP falls back to its heuristic path.
            config.base_model_tp_plan = None
            model_class = HeuristicLlamaForCausalLM
        torch.manual_seed(seed)
        return model_class(config)

    def _config(self, zero_stage, **tp_options):
        return {
            "train_micro_batch_size_per_gpu": 1,
            "optimizer": {
                "type": "SGD",
                "params": {
                    "lr": 0.1
                }
            },
            "zero_allow_untested_optimizer": True,
            # The reference does not clip; DeepSpeed clips the global gradient norm to 1.0 by default.
            "gradient_clipping": 0.0,
            "zero_optimization": {
                "stage": zero_stage
            },
            "tensor_parallel": {
                "autotp_size": self.world_size,
                "vocab_parallel_embedding": True,
                **tp_options
            },
        }

    def _train_and_compare(self, engine, reference, zero_stage):
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
        # Tokens from both halves of the vocabulary, so that both ranks' rows are looked up and trained.
        input_ids = torch.tensor([[0, 5, 33, 65, 17, 40, 2, 31]], device=get_accelerator().current_device_name())
        for _ in range(2):
            expected = reference(input_ids=input_ids, labels=input_ids)
            output = engine(input_ids=input_ids, labels=input_ids)
            torch.testing.assert_close(output.loss, expected.loss)
            expected.loss.backward()
            reference_optimizer.step()
            reference_optimizer.zero_grad()
            engine.backward(output.loss)
            engine.step()

        embedding = engine.module.get_input_embeddings()
        with deepspeed.zero.GatheredParameters([embedding.weight], enabled=zero_stage == 3):
            weight = embedding.weight.detach().clone()
        embedding.gather_params([weight])
        torch.testing.assert_close(weight, reference.get_input_embeddings().weight)

    @pytest.mark.parametrize("path,zero_stage,zero_init,vocab_parallel_lm_head", [
        ("hf_tp_plan", 0, False, None),
        ("hf_tp_plan", 1, False, None),
        ("hf_tp_plan", 2, False, None),
        ("hf_tp_plan", 3, False, None),
        ("hf_tp_plan", 3, True, None),
        ("hf_tp_plan", 0, False, True),
        ("preset_model", 1, False, None),
        ("skip_grad_allreduce_spec", 1, False, None),
        ("heuristic", 1, False, True),
    ])
    def test_matches_single_device_training(self, path, zero_stage, zero_init, vocab_parallel_lm_head):
        skip_on_device()
        device = get_accelerator().current_device_name()
        tp_options = {}
        if vocab_parallel_lm_head is not None:
            tp_options["vocab_parallel_lm_head"] = vocab_parallel_lm_head
        if path in ("preset_model", "skip_grad_allreduce_spec"):
            tp_options["preset_model"] = "llama"
        if path == "skip_grad_allreduce_spec":
            # The option shards the embedding anyway, so the spec's gradient sum over the tensor-parallel group
            # would add the gradients of different vocabulary rows.
            tp_options["partition_config"] = {
                "layer_specs": [{
                    "patterns": [r".*embed_tokens\.weight$"],
                    "partition_type": "skip",
                    "grad_allreduce": True
                }],
            }
        config = self._config(zero_stage, **tp_options)
        reference = self._model(tie_word_embeddings=False, hf_tp_plan=path != "heuristic").to(device)
        if zero_init:
            # How a large model is built: each parameter is partitioned over all ranks before AutoTP sees it.
            with deepspeed.zero.Init(config_dict_or_path=config):
                model = self._model(tie_word_embeddings=False)
            with deepspeed.zero.GatheredParameters(list(model.parameters()), modifier_rank=0):
                if dist.get_rank() == 0:
                    model.load_state_dict(reference.state_dict())
        else:
            model = deepcopy(reference)
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)

        embedding = engine.module.get_input_embeddings()
        assert isinstance(embedding, VocabParallelEmbedding)
        rows = getattr(embedding.weight, "ds_shape", embedding.weight.shape)[0]
        assert rows == reference.config.vocab_size // self.world_size
        if vocab_parallel_lm_head:
            assert isinstance(engine.module.lm_head, VocabParallelLinear)
        self._train_and_compare(engine, reference, zero_stage)

    @pytest.mark.parametrize("output_head", ["vocab_parallel", "row_parallel"])
    def test_tied_embedding_keeps_the_shard_of_its_output_head(self, output_head):
        skip_on_device()
        model = self._model(tie_word_embeddings=True).to(get_accelerator().current_device_name())
        reference = deepcopy(model)
        if output_head == "vocab_parallel":
            tp_options = {"vocab_parallel_lm_head": True}
        else:
            tp_options = {
                "partition_config": {
                    "use_default_specs": False,
                    "layer_specs": [{
                        "patterns": [r".*lm_head\.weight$"],
                        "partition_type": "row"
                    }],
                }
            }
        engine, _, _, _ = deepspeed.initialize(model=model,
                                               model_parameters=model.parameters(),
                                               config=self._config(zero_stage=0, **tp_options))
        assert engine.module.get_input_embeddings().weight is engine.module.lm_head.weight
        self._train_and_compare(engine, reference, zero_stage=0)

    def test_replaces_every_registration_of_the_embedding(self):
        """A name left on the old module would look up one shard as if it were the whole table."""
        skip_on_device()
        model = self._model(tie_word_embeddings=False).to(get_accelerator().current_device_name())
        # T5's set_input_embeddings() registers one embedding module under several names.
        model.embedding_alias = model.get_input_embeddings()
        engine, _, _, _ = deepspeed.initialize(model=model,
                                               model_parameters=model.parameters(),
                                               config=self._config(zero_stage=0))
        assert engine.module.embedding_alias is engine.module.get_input_embeddings()

    def test_universal_checkpoint_rebuilds_the_embedding(self):
        """Universal checkpoint conversion rebuilds the full embedding from the shards with this metadata."""
        skip_on_device()
        model = self._model(tie_word_embeddings=False)
        original_weight = model.get_input_embeddings().weight.detach().clone()
        engine, _, _, _ = deepspeed.initialize(model=model,
                                               model_parameters=model.parameters(),
                                               config=self._config(zero_stage=0))
        uc_info = getattr(engine.module, UNIVERSAL_CHECKPOINT_INFO)
        affine_map = ParamAffineMap.from_dict(uc_info[AFFINE_MAP][AFFINE_MAP_PARAMS][r"^model\.embed_tokens\.weight$"])
        shards = [None] * self.world_size
        dist.all_gather_object(shards,
                               engine.module.get_input_embeddings().weight.detach().cpu(),
                               group=groups.get_tensor_model_parallel_group())
        torch.testing.assert_close(affine_map.rebuild(dict(enumerate(shards))), original_weight)

    def test_save_load_round_trip_preserves_loss(self, tmpdir):
        skip_on_device()
        config = self._config(zero_stage=1)
        input_ids = torch.tensor([[0, 5, 33, 65, 17, 40, 2, 31]], device=get_accelerator().current_device_name())
        model = self._model(tie_word_embeddings=False, seed=42)
        saved_engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        saved_loss = saved_engine(input_ids=input_ids, labels=input_ids).loss.detach().clone()
        ckpt_path = os.path.join(tmpdir, "vocab_parallel_embedding")
        saved_engine.save_checkpoint(ckpt_path)

        model = self._model(tie_word_embeddings=False, seed=7)
        loaded_engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        # A different initialization keeps the comparison meaningful: a checkpoint that never reaches the
        # sharded embedding would leave this diverged loss in place.
        diverged_loss = loaded_engine(input_ids=input_ids, labels=input_ids).loss.detach().clone()
        assert not torch.allclose(diverged_loss, saved_loss)
        loaded_engine.load_checkpoint(ckpt_path)
        restored_loss = loaded_engine(input_ids=input_ids, labels=input_ids).loss
        torch.testing.assert_close(restored_loss, saved_loss)

    @pytest.mark.parametrize("conflict",
                             ["tied_replicated_head", "embedding_spec", "deepcompile_autotp", "empty_shard"])
    def test_rejects_conflicting_request(self, conflict):
        skip_on_device()
        model = self._model(tie_word_embeddings=conflict == "tied_replicated_head")
        model = model.to(get_accelerator().current_device_name())
        expected_error = ValueError
        tp_options = {}
        if conflict == "tied_replicated_head":
            # Sharding a tied embedding on its own would untie it from the output layer.
            tp_options["vocab_parallel_lm_head"] = False
            expected_error = NotImplementedError
        elif conflict == "embedding_spec":
            # The spec has already split the embedding along the hidden dimension.
            tp_options["partition_config"] = {
                "use_default_specs": False,
                "layer_specs": [{
                    "patterns": [r".*embed_tokens\.weight$"],
                    "partition_type": "row"
                }],
            }
        elif conflict == "empty_shard":
            # One grain of all 66 rows leaves the second rank no rows to look up.
            tp_options["tp"] = {"tp_grain_size": 66}
        config = self._config(zero_stage=0, **tp_options)
        if conflict == "deepcompile_autotp":
            # The pass rewrites only linear layers, so engine.compile() would reject the sharded embedding.
            config["compile"] = {"deepcompile": True, "passes": ["autotp"]}
        # pytest.raises inside a DistributedTest worker hangs the run when nothing is raised.
        try:
            deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
            raised = False
        except expected_error as error:
            raised = "vocab_parallel_embedding" in str(error)
        assert raised
