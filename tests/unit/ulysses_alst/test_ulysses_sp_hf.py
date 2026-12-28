# Copyright (c) The DeepSpeed Contributors
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""
UlyssesPlus: UlyssesSPHF tests
"""

from deepspeed.runtime.sequence_parallel.ulysses_sp import UlyssesSPAttentionHF, UlyssesSPDataLoaderAdapter
from deepspeed.runtime.utils import move_to_device
from deepspeed.utils import groups
from deepspeed.utils import safe_get_full_grad
from torch import tensor
from transformers import AutoModelForCausalLM
from unit.common import DistributedTest, preferred_dtype
from unit.util import torch_assert_equal, torch_assert_close, torch_assert_dicts_of_tensors_equal
import deepspeed
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
import pytest
import torch


def get_grad(param, zero_stage):
    return safe_get_full_grad(param)
    # z1 now has contiguous_gradients enabled by default so `param.grad is None` even under z1
    # if zero_stage == 1:
    #     return param.grad
    # else:
    #     return safe_get_full_grad(param)


@pytest.mark.parametrize("zero_stage", [2, 3])
class TestUlyssesSPHF(DistributedTest):
    world_size = 2

    def test_ulysses_sp_hf(self, zero_stage):
        core_attn_implementation = "sdpa"
        model_name_or_path = 'hf-internal-testing/tiny-random-LlamaForCausalLM'
        seq_length = 64
        sequence_parallel_size = self.world_size
        micro_batch_size = 1

        rank = dist.get_rank()

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": zero_stage,
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3
                }
            },
            "sequence_parallel_size": sequence_parallel_size,
        }

        dtype = preferred_dtype()
        if dtype == torch.bfloat16:
            config_dict["bf16"] = {"enabled": True}
        elif dtype == torch.float16:
            config_dict["fp16"] = {"enabled": True, "loss_scale": 1.0}

        # Part 1. Baseline: Setup
        def collate_fn(batch):
            input_ids, position_ids = batch[0]
            return dict(input_ids=input_ids.unsqueeze(0),
                        position_ids=position_ids.unsqueeze(0),
                        labels=input_ids.unsqueeze(0))

        input_ids = tensor([[1, 10, 10, 10, 2, 2], [1, 20, 20, 20, 2, 2]], )
        position_ids = tensor([[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]])
        ds = torch.utils.data.TensorDataset(input_ids, position_ids)

        # 1. Baseline: DataLoader calibration
        dl_a = torch.utils.data.DataLoader(ds, batch_size=micro_batch_size, collate_fn=collate_fn)
        batch_a = next(iter(dl_a))
        expected_batch_a = {
            'input_ids': tensor([[1, 10, 10, 10, 2, 2]]),
            'position_ids': tensor([[0, 1, 2, 3, 4, 5]]),
            'labels': tensor([[1, 10, 10, 10, 2, 2]])
        }
        torch_assert_dicts_of_tensors_equal(batch_a, expected_batch_a)

        # 2. Baseline: Attention
        model_a = AutoModelForCausalLM.from_pretrained(model_name_or_path)
        model_a, _, _, _ = deepspeed.initialize(config=config_dict,
                                                model=model_a,
                                                model_parameters=model_a.parameters(),
                                                mpu=None)
        batch_a = move_to_device(batch_a, model_a.device)
        loss_a = model_a(**batch_a).loss
        model_a.backward(loss_a)

        grad_a = get_grad(model_a.module.model.layers[0].self_attn.q_proj.weight, zero_stage)
        assert grad_a is not None

        # Part 2. Ulysses: Setup
        mpu = UlyssesSPAttentionHF.register_with_transformers(
            model_name_or_path=model_name_or_path,
            core_attn_implementation=core_attn_implementation,
            sequence_parallel_size=sequence_parallel_size,
            micro_batch_size=micro_batch_size,
            seq_length=seq_length,
            seq_length_is_variable=True,
        )

        model_b = AutoModelForCausalLM.from_pretrained(model_name_or_path,
                                                       attn_implementation=core_attn_implementation)
        model_b, _, _, _ = deepspeed.initialize(config=config_dict,
                                                model=model_b,
                                                model_parameters=model_b.parameters(),
                                                mpu=mpu)

        # 3. Ulysses: UlyssesSPDataLoaderAdapter test
        sp_group = groups._get_sequence_parallel_group()
        sp_world_size = groups._get_sequence_parallel_world_size()
        sp_rank = groups._get_sequence_parallel_rank()
        dl_a = torch.utils.data.DataLoader(ds, batch_size=micro_batch_size, collate_fn=collate_fn)
        dl_b = UlyssesSPDataLoaderAdapter(
            dl_a,
            sp_rank=sp_rank,
            sp_group=sp_group,
            sp_world_size=sp_world_size,
            device=model_b.device,
        )
        batch_b = next(iter(dl_b))

        expected_batch_b = [
            {
                'input_ids': tensor([[1, 10, 10]]),
                'position_ids': tensor([[0, 1, 2]]),
                'shift_labels': tensor([[10, 10, 10]]),
            },
            {
                'input_ids': tensor([[10, 2, 2]]),
                'position_ids': tensor([[3, 4, 5]]),
                'shift_labels': tensor([[2, 2, -100]]),
            },
        ]

        # here we expect each sample to be sharded in half, rank0 getting the first half and rank1 the other half
        torch_assert_dicts_of_tensors_equal(batch_b, expected_batch_b[sp_rank])

        # 4. UlyssesSPAttentionHF test
        batch_b = move_to_device(batch_b, model_b.device)
        outputs = model_b(**batch_b)
        # HF doesn't calculate loss with shift_labels yet and requires us to do it manually (liger does that)
        shift_labels = batch_b["shift_labels"]
        loss_b = model_b.module.loss_function(
            logits=outputs.logits,
            labels=None,
            shift_labels=shift_labels,
            vocab_size=model_b.module.config.vocab_size,
        )

        good_tokens = (shift_labels != -100).sum()
        local_mean = torch.where(good_tokens > 0, loss_b.float(), 0.0)
        local_sum = local_mean * good_tokens

        totals = torch.stack((local_sum.detach(), good_tokens))
        dist.all_reduce(totals, group=sp_group)
        total_good_tokens = totals[1].clamp_min(1)
        loss_b = totals[0] / total_good_tokens
        model_b.backward(local_sum / total_good_tokens)

        grad_b = get_grad(model_b.module.model.layers[0].self_attn.q_proj.weight, zero_stage)
        assert grad_b is not None

        # compare loss of A (non-Ulysses Attention) and B (Ulyssses Attention)
        torch_assert_equal(loss_a, loss_b)

        # - we are feeding the exact same sample to each rank of A
        # - for B we feed half the sample to each rank, but in total it's the same sample as each rank of A sees
        # thus we expect very similar grads (but not exact)
        if zero_stage in [1, 2]:
            # possibly some issue with z1/z2 as it requires higher tolerance than z3?
            torch_assert_close(grad_a, grad_b, rtol=1.6e-02, atol=1e-03)
        else:
            torch_assert_close(grad_a, grad_b)


class TestUlyssesSPHFPEFT(DistributedTest):
    world_size = 2

    def test_ulysses_sp_hf_with_peft_model(self):
        """Test that UlyssesSPAttentionHF.register_with_transformers works with PEFT models.

        PEFT models don't inherit from transformers.PreTrainedModel but have a config attribute.
        This test verifies the duck-typing check for the config attribute works correctly.
        """
        model_name_or_path = 'hf-internal-testing/tiny-random-LlamaForCausalLM'
        seq_length = 64
        sequence_parallel_size = self.world_size
        micro_batch_size = 1

        # Create a mock PEFT model object that has config but doesn't inherit from PreTrainedModel
        from transformers import AutoConfig
        hf_config = AutoConfig.from_pretrained(model_name_or_path)
        # A real PEFT wrapper carries the base model's load-resolved attention implementation;
        # a bare AutoConfig still holds the unresolved 'eager' default, which would trip the
        # consistency check in register_with_transformers.
        hf_config._attn_implementation = "sdpa"

        class MockPEFTModel:
            """Mock PEFT model that simulates PeftModel behavior"""

            def __init__(self, config):
                self.config = config

        mock_peft_model = MockPEFTModel(hf_config)

        # Test that register_with_transformers works with PEFT-like model object
        # This should not crash and should use the config attribute via duck-typing
        mpu = UlyssesSPAttentionHF.register_with_transformers(
            model_name_or_path=mock_peft_model,
            core_attn_implementation="sdpa",
            sequence_parallel_size=sequence_parallel_size,
            micro_batch_size=micro_batch_size,
            seq_length=seq_length,
            seq_length_is_variable=True,
        )

        # Verify mpu is created successfully
        assert mpu is not None

        # Verify that the sequence parallel groups are initialized
        sp_group = mpu.get_sequence_parallel_group()
        assert sp_group is not None
        sp_world_size = mpu.get_sequence_parallel_world_size()
        assert sp_world_size == sequence_parallel_size


class TestUlyssesSPHFDisableInEval(DistributedTest):
    world_size = 2

    def test_disable_in_eval(self):
        """Test that disable_in_eval parameter controls SP behavior during evaluation.

        When disable_in_eval=True, SP operations should be bypassed during eval mode,
        allowing the user to pass full (non-sharded) sequences directly.
        This should produce the same output as a model without SP registered.
        """
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        model_name_or_path = 'hf-internal-testing/tiny-random-LlamaForCausalLM'
        seq_length = 64
        sequence_parallel_size = self.world_size
        micro_batch_size = 1

        dtype = preferred_dtype()
        device = get_accelerator().current_device_name()

        # Full sequence input (not sharded) - this is what users would pass during eval
        # when they want to bypass SP and process sequences independently per rank
        input_ids = tensor([[1, 10, 10, 10, 2, 2]], device=device)
        position_ids = tensor([[0, 1, 2, 3, 4, 5]], device=device)

        # 1. Baseline: model without SP, processing full sequence
        model_baseline = AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=dtype)
        model_baseline = model_baseline.to(device)
        model_baseline.eval()

        # Save original attention function for comparison
        original_sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

        with torch.no_grad():
            outputs_baseline = model_baseline(input_ids=input_ids, position_ids=position_ids)
            logits_baseline = outputs_baseline.logits.clone()

        del model_baseline

        # 2. Model with SP registered but disable_in_eval=True
        # In eval mode, SP is bypassed so full sequence can be passed directly
        mpu = UlyssesSPAttentionHF.register_with_transformers(
            model_name_or_path=model_name_or_path,
            core_attn_implementation="sdpa",
            sequence_parallel_size=sequence_parallel_size,
            micro_batch_size=micro_batch_size,
            seq_length=seq_length,
            seq_length_is_variable=True,
            disable_in_eval=True,
        )

        # Verify that register_with_transformers actually registered the wrapper
        assert mpu is not None, "mpu should not be None when sequence_parallel_size > 1"
        assert ALL_ATTENTION_FUNCTIONS["sdpa"] is not original_sdpa, \
            "register_with_transformers should have replaced the attention function"

        model_sp = AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=dtype)
        model_sp = model_sp.to(device)
        model_sp.eval()

        with torch.no_grad():
            outputs_sp = model_sp(input_ids=input_ids, position_ids=position_ids)
            logits_sp = outputs_sp.logits.clone()

        # Verify: with disable_in_eval=True, full sequence input should produce
        # the same output as baseline (SP is bypassed)
        torch_assert_equal(logits_baseline, logits_sp)


class TestUlyssesSPHFHubKernel(DistributedTest):
    world_size = 2

    def test_register_hub_kernel_attn(self, monkeypatch):
        """Test hub-kernel attention strings are registered before validation.

        This verifies that DeepSpeed can accept kernel-based attention implementations
        by triggering transformers' lazy registration path prior to checking
        ALL_ATTENTION_FUNCTIONS.
        """
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        model_name_or_path = 'hf-internal-testing/tiny-random-LlamaForCausalLM'
        seq_length = 64
        sequence_parallel_size = self.world_size
        micro_batch_size = 1
        hub_attn_implementation = 'kernels-community/flash-attn2'

        called_with = []
        had_hub_key_before = hub_attn_implementation in ALL_ATTENTION_FUNCTIONS
        original_sdpa = ALL_ATTENTION_FUNCTIONS['sdpa']

        def _mock_lazy_import_flash_attention(implementation, attention_wrapper=None, allow_all_kernels=False):
            called_with.append(implementation)
            if implementation == hub_attn_implementation and implementation not in ALL_ATTENTION_FUNCTIONS:
                # Mimic transformers hub-kernel registration behavior.
                ALL_ATTENTION_FUNCTIONS.register(implementation, ALL_ATTENTION_FUNCTIONS['sdpa'])
            return (None, None, None, None), None

        monkeypatch.setattr(
            'transformers.modeling_flash_attention_utils.lazy_import_flash_attention',
            _mock_lazy_import_flash_attention,
        )

        try:
            mpu = UlyssesSPAttentionHF.register_with_transformers(
                model_name_or_path=model_name_or_path,
                core_attn_implementation=hub_attn_implementation,
                sequence_parallel_size=sequence_parallel_size,
                micro_batch_size=micro_batch_size,
                seq_length=seq_length,
                seq_length_is_variable=True,
            )
            assert ALL_ATTENTION_FUNCTIONS['sdpa'] is original_sdpa
            assert ALL_ATTENTION_FUNCTIONS[hub_attn_implementation] is not original_sdpa
        finally:
            if not had_hub_key_before and hub_attn_implementation in ALL_ATTENTION_FUNCTIONS:
                ALL_ATTENTION_FUNCTIONS.pop(hub_attn_implementation, None)

        assert mpu is not None
        assert called_with == [hub_attn_implementation]


class TestUlyssesSPHFAttnImplMismatch(DistributedTest):
    world_size = 2

    def test_register_with_mismatched_attn_impl_raises(self):
        from transformers import AutoConfig

        model_name_or_path = 'hf-internal-testing/tiny-random-LlamaForCausalLM'
        seq_length = 64
        sequence_parallel_size = self.world_size
        micro_batch_size = 1

        hf_config = AutoConfig.from_pretrained(model_name_or_path)
        hf_config._attn_implementation = "sdpa"

        class MockModel:
            """Mock model wrapper exposing a transformers config attribute."""

            def __init__(self, config):
                self.config = config

        with pytest.raises(ValueError, match='does not match model config attn_implementation'):
            UlyssesSPAttentionHF.register_with_transformers(
                model_name_or_path=MockModel(hf_config),
                core_attn_implementation='flash_attention_2',
                sequence_parallel_size=sequence_parallel_size,
                micro_batch_size=micro_batch_size,
                seq_length=seq_length,
                seq_length_is_variable=True,
            )


@pytest.mark.skipif(get_accelerator().device_name() != 'cuda', reason="flex_attention requires CUDA")
@pytest.mark.parametrize("zero_stage", [2, 3])
class TestUlyssesSPHFFlexAttention(DistributedTest):
    """Separate class for flex_attention tests — requires non_daemonic_procs
    because torch.compile (used by flex_attention) creates unpicklable objects
    that break the default multiprocessing.Pool exception handling."""
    world_size = 2
    non_daemonic_procs = True

    def test_ulysses_sp_hf_flex_attention(self, zero_stage):
        core_attn_implementation = "flex_attention"
        # flex_attention's compiled kernel requires head_dim >= 16.
        # tiny-random-LlamaForCausalLM has head_dim=4, so we create a tiny model with head_dim=16.
        from transformers import LlamaConfig
        model_config = LlamaConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            vocab_size=32,
            max_position_embeddings=64,
        )  # head_dim = 32/2 = 16
        seq_length = 64
        sequence_parallel_size = self.world_size
        micro_batch_size = 1

        rank = dist.get_rank()

        config_dict = {
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": zero_stage,
            },
            "optimizer": {
                "type": "Adam",
                "params": {
                    "lr": 1e-3
                }
            },
            "sequence_parallel_size": sequence_parallel_size,
        }

        dtype = preferred_dtype()
        if dtype == torch.bfloat16:
            config_dict["bf16"] = {"enabled": True}
        elif dtype == torch.float16:
            config_dict["fp16"] = {"enabled": True, "loss_scale": 1.0}

        # Part 1. Baseline: Setup
        def collate_fn(batch):
            input_ids, position_ids = batch[0]
            return dict(input_ids=input_ids.unsqueeze(0),
                        position_ids=position_ids.unsqueeze(0),
                        labels=input_ids.unsqueeze(0))

        input_ids = tensor([[1, 10, 10, 10, 2, 2], [1, 20, 20, 20, 2, 2]])
        position_ids = tensor([[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]])
        ds = torch.utils.data.TensorDataset(input_ids, position_ids)

        # 1. Baseline: DataLoader calibration
        dl_a = torch.utils.data.DataLoader(ds, batch_size=micro_batch_size, collate_fn=collate_fn)
        batch_a = next(iter(dl_a))
        expected_batch_a = {
            'input_ids': tensor([[1, 10, 10, 10, 2, 2]]),
            'position_ids': tensor([[0, 1, 2, 3, 4, 5]]),
            'labels': tensor([[1, 10, 10, 10, 2, 2]])
        }
        torch_assert_dicts_of_tensors_equal(batch_a, expected_batch_a)

        # 2. Baseline: Attention
        torch.manual_seed(42)
        model_a = AutoModelForCausalLM.from_config(model_config, attn_implementation=core_attn_implementation)
        model_a, _, _, _ = deepspeed.initialize(config=config_dict,
                                                model=model_a,
                                                model_parameters=model_a.parameters(),
                                                mpu=None)
        batch_a = move_to_device(batch_a, model_a.device)
        loss_a = model_a(**batch_a).loss
        model_a.backward(loss_a)

        grad_a = get_grad(model_a.module.model.layers[0].self_attn.q_proj.weight, zero_stage)
        assert grad_a is not None

        # Part 2. Ulysses: Setup
        mpu = UlyssesSPAttentionHF.register_with_transformers(
            model_name_or_path=model_a.module,
            core_attn_implementation=core_attn_implementation,
            sequence_parallel_size=sequence_parallel_size,
            micro_batch_size=micro_batch_size,
            seq_length=seq_length,
            seq_length_is_variable=True,
        )

        torch.manual_seed(42)
        model_b = AutoModelForCausalLM.from_config(model_config, attn_implementation=core_attn_implementation)
        model_b, _, _, _ = deepspeed.initialize(config=config_dict,
                                                model=model_b,
                                                model_parameters=model_b.parameters(),
                                                mpu=mpu)

        # 3. Ulysses: UlyssesSPDataLoaderAdapter test
        sp_group = groups._get_sequence_parallel_group()
        sp_world_size = groups._get_sequence_parallel_world_size()
        sp_rank = groups._get_sequence_parallel_rank()
        dl_a = torch.utils.data.DataLoader(ds, batch_size=micro_batch_size, collate_fn=collate_fn)
        dl_b = UlyssesSPDataLoaderAdapter(
            dl_a,
            sp_rank=sp_rank,
            sp_group=sp_group,
            sp_world_size=sp_world_size,
            device=model_b.device,
        )
        batch_b = next(iter(dl_b))

        expected_batch_b = [
            {
                'input_ids': tensor([[1, 10, 10]]),
                'position_ids': tensor([[0, 1, 2]]),
                'shift_labels': tensor([[10, 10, 10]]),
            },
            {
                'input_ids': tensor([[10, 2, 2]]),
                'position_ids': tensor([[3, 4, 5]]),
                'shift_labels': tensor([[2, 2, -100]]),
            },
        ]

        # here we expect each sample to be sharded in half, rank0 getting the first half and rank1 the other half
        torch_assert_dicts_of_tensors_equal(batch_b, expected_batch_b[sp_rank])

        # 4. UlyssesSPAttentionHF test
        batch_b = move_to_device(batch_b, model_b.device)
        outputs = model_b(**batch_b)
        # HF doesn't calculate loss with shift_labels yet and requires us to do it manually (liger does that)
        shift_labels = batch_b["shift_labels"]
        loss_b = model_b.module.loss_function(
            logits=outputs.logits,
            labels=None,
            shift_labels=shift_labels,
            vocab_size=model_b.module.config.vocab_size,
        )

        good_tokens = (shift_labels != -100).sum()
        local_mean = torch.where(good_tokens > 0, loss_b.float(), 0.0)
        local_sum = local_mean * good_tokens

        totals = torch.stack((local_sum.detach(), good_tokens))
        dist.all_reduce(totals, group=sp_group)
        total_good_tokens = totals[1].clamp_min(1)
        loss_b = totals[0] / total_good_tokens
        model_b.backward(local_sum / total_good_tokens)

        grad_b = get_grad(model_b.module.model.layers[0].self_attn.q_proj.weight, zero_stage)
        assert grad_b is not None

        # compare loss of A (non-Ulysses Attention) and B (Ulyssses Attention)
        torch_assert_close(loss_a, loss_b, atol=1e-05, rtol=1e-05)

        # - we are feeding the exact same sample to each rank of A
        # - for B we feed half the sample to each rank, but in total it's the same sample as each rank of A sees
        # thus we expect very similar grads (but not exact)
        if zero_stage in [1, 2]:
            # possibly some issue with z1/z2 as it requires higher tolerance than z3?
            torch_assert_close(grad_a, grad_b, rtol=1.6e-02, atol=1e-03)
        else:
            torch_assert_close(grad_a, grad_b)


class TestUlyssesSPHFGroupedQuery(DistributedTest):
    """Verify UlyssesSPAttentionHF forward and backward parity for MHA, GQA, and KV-replicated MQA,
    including under torch.compile."""
    world_size = 2
    non_daemonic_procs = True

    @pytest.mark.parametrize("kv_heads", [4, 2, 1])
    @pytest.mark.parametrize("compile_attn", [False, True])
    def test_qkv_exchange_matches_non_sp_sdpa(self, kv_heads, compile_attn):
        import torch.nn.functional as F
        from types import SimpleNamespace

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
        import torch.nn.functional as F
        from types import SimpleNamespace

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
