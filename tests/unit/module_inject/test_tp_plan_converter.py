# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import pytest
import torch

from deepspeed.module_inject.tp_plan_converter import TPPlanConverter
from deepspeed.module_inject.autotp_config import AutoTPConfig, PartitionType


class TestTPPlanConverter:

    def test_wildcard_to_regex_basic(self):
        assert TPPlanConverter._wildcard_to_regex("layers.*.q_proj") == r".*layers\..*\.q_proj"
        assert TPPlanConverter._wildcard_to_regex("self_attn.*.weight") == r".*self_attn\..*\.weight"
        assert TPPlanConverter._wildcard_to_regex("layers.*.self_attn.q_proj") == r".*layers\..*\.self_attn\.q_proj"

    def test_wildcard_to_regex_special_chars(self):
        assert TPPlanConverter._wildcard_to_regex("layers.0.q_proj") == r".*layers\.0\.q_proj"
        assert TPPlanConverter._wildcard_to_regex("mlp.gate_proj") == r".*mlp\.gate_proj"

    def test_colwise_rowwise_conversion(self):
        hf_plan = {"layers.*.q_proj": "colwise", "layers.*.o_proj": "rowwise"}
        specs = TPPlanConverter.convert(hf_plan)

        assert len(specs) == 2

        q_spec = [s for s in specs if "q_proj" in s.patterns[0]][0]
        o_spec = [s for s in specs if "o_proj" in s.patterns[0]][0]

        assert q_spec.partition_type == PartitionType.COLUMN
        assert not q_spec.gather_output
        assert o_spec.partition_type == PartitionType.ROW
        assert not o_spec.gather_output

    def test_gathered_colwise_conversion(self):
        hf_plan = {
            "lm_head": "colwise_gather_output",
            "legacy_lm_head": "colwise_rep",
        }
        specs = TPPlanConverter.convert(hf_plan)

        assert len(specs) == 2
        assert all(spec.partition_type == PartitionType.COLUMN for spec in specs)
        assert all(spec.gather_output for spec in specs)

    def test_gather_output_from_config_dict(self):
        config = AutoTPConfig.from_dict({
            "layer_specs": [{
                "patterns": [r".*\.lm_head\.weight$"],
                "partition_type": "column",
                "gather_output": True,
            }]
        })

        assert config.layer_specs[0].gather_output

    def test_pattern_weight_suffix(self):
        hf_plan = {"layers.*.q_proj": "colwise"}
        specs = TPPlanConverter.convert(hf_plan)

        assert len(specs) == 1
        assert specs[0].patterns[0].endswith(r"\.weight$")

    def test_pattern_weight_suffix_already_present(self):
        hf_plan = {"layers.*.q_proj.weight": "colwise"}
        specs = TPPlanConverter.convert(hf_plan)

        assert len(specs) == 1
        assert specs[0].patterns[0].endswith(r"\.weight$")

    def test_activation_params_under_colwise_projection_get_grad_allreduce(self):
        """A parameter of the activation that acts on a column-parallel output (Apertus's xIELU)
        is whole on every rank but sees only the rank's slice, and a plan key may name it."""

        class Activation(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.alpha_p = torch.nn.Parameter(torch.ones(1))

        class MLP(torch.nn.Module):

            def __init__(self):
                super().__init__()
                self.up_proj = torch.nn.Linear(4, 8)
                self.down_proj = torch.nn.Linear(8, 4)
                self.act_fn = Activation()

        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList([torch.nn.Module()])
        model.layers[0].mlp = MLP()
        hf_plan = {"layers.*.mlp.up_proj": "colwise", "layers.*.mlp.down_proj": "rowwise"}
        specs = TPPlanConverter.convert(hf_plan, model)

        matching = [spec for spec in specs if spec.matches("layers.0.mlp.act_fn.alpha_p")]
        assert len(matching) == 1
        assert matching[0].partition_type == PartitionType.SKIP and matching[0].grad_allreduce

    def test_empty_plan(self):
        """An empty plan has nothing to convert, so the caller should fall back rather than
        silently partition nothing."""
        assert TPPlanConverter.convert({}) is None

    def test_multiple_patterns(self):
        hf_plan = {
            "layers.*.self_attn.q_proj": "colwise",
            "layers.*.self_attn.k_proj": "colwise",
            "layers.*.self_attn.v_proj": "colwise",
            "layers.*.self_attn.o_proj": "rowwise",
            "layers.*.mlp.gate_proj": "colwise",
            "layers.*.mlp.up_proj": "colwise",
            "layers.*.mlp.down_proj": "rowwise",
        }
        specs = TPPlanConverter.convert(hf_plan)

        assert len(specs) == 7

        colwise_count = sum(1 for s in specs if s.partition_type == PartitionType.COLUMN)
        rowwise_count = sum(1 for s in specs if s.partition_type == PartitionType.ROW)

        assert colwise_count == 5
        assert rowwise_count == 2

    def test_pattern_matches_param_name(self):
        import re

        hf_plan = {"layers.*.self_attn.q_proj": "colwise", "layers.*.mlp.down_proj": "rowwise"}
        specs = TPPlanConverter.convert(hf_plan)

        q_pattern = [s for s in specs if "q_proj" in s.patterns[0]][0]
        down_pattern = [s for s in specs if "down_proj" in s.patterns[0]][0]

        assert re.match(q_pattern.patterns[0], "model.layers.0.self_attn.q_proj.weight")
        assert re.match(q_pattern.patterns[0], "model.layers.10.self_attn.q_proj.weight")
        assert not re.match(q_pattern.patterns[0], "model.layers.0.self_attn.k_proj.weight")

        assert re.match(down_pattern.patterns[0], "model.layers.5.mlp.down_proj.weight")

    def test_unsupported_style_rejects_whole_plan(self):
        """Any unknown style must reject the plan outright, not skip the entry.

        The converter has no notion of which entries pair with which, so applying the supported
        subset can shard one half of a column/row pair — here o_proj would be row-sharded while
        the q_proj feeding it stays whole — and break the model. Failing loudly also keeps the
        model off the heuristic path, which breaks models like Llama4 by wrapping its MoE router.
        """
        hf_plan = {"layers.*.q_proj": "local_colwise", "layers.*.o_proj": "rowwise"}
        with pytest.raises(ValueError, match="local_colwise"):
            TPPlanConverter.convert(hf_plan)

        hf_plan = {"layers.*.q_proj": "local_colwise", "layers.*.experts": "moe_tp_experts"}
        with pytest.raises(ValueError, match="unsupported partition style"):
            TPPlanConverter.convert(hf_plan)

    def test_tied_embedding_style_converts_to_skip(self):
        """`embedding_rowwise` is injected for every tied-embedding model, so rejecting it would
        strand those models on the heuristic path. Tied embeddings stay replicated here, and the
        entry carries no gradient all-reduce because the parameter is never split."""
        hf_plan = {
            "layers.*.self_attn.q_proj": "colwise",
            "layers.*.self_attn.o_proj": "rowwise",
            "embed_tokens": "embedding_rowwise",
            "lm_head": "colwise_gather_output",
        }
        specs = TPPlanConverter.convert(hf_plan)

        assert len(specs) == 4

        embed_spec = [s for s in specs if "embed_tokens" in s.patterns[0]][0]
        lm_head_spec = [s for s in specs if "lm_head" in s.patterns[0]][0]

        assert embed_spec.partition_type == PartitionType.SKIP
        assert not embed_spec.grad_allreduce
        assert lm_head_spec.partition_type == PartitionType.COLUMN
        assert lm_head_spec.gather_output

    def test_alternate_prefixes(self):
        """Test tp_plan with non-layers prefix"""
        hf_plan = {
            "model.layers.*.self_attn.q_proj": "colwise",
            "transformer.layers.*.self_attn.o_proj": "rowwise",
        }

        layer_specs = TPPlanConverter.convert(hf_plan)
        assert len(layer_specs) == 2
        assert any("model\\.layers" in s.patterns[0] for s in layer_specs)
        assert any("transformer\\.layers" in s.patterns[0] for s in layer_specs)

    def test_alternate_projection_names(self):
        """Test tp_plan with qkv and Wq/Wk/Wv style names"""
        hf_plan = {
            "layers.*.attn.qkv": "colwise",
            "layers.*.attn.out_proj": "rowwise",
            "layers.*.attn.Wq": "colwise",
            "layers.*.attn.Wk": "colwise",
            "layers.*.attn.Wv": "colwise",
        }

        layer_specs = TPPlanConverter.convert(hf_plan)
        assert len(layer_specs) == 5
        colwise_count = sum(1 for s in layer_specs if s.partition_type == PartitionType.COLUMN)
        rowwise_count = sum(1 for s in layer_specs if s.partition_type == PartitionType.ROW)

        assert colwise_count == 4  # qkv + Wq/Wk/Wv
        assert rowwise_count == 1  # out_proj

    def test_supplement_replicated_qk_norm_without_model(self):
        """When column-wise q_proj and k_proj are specified without a model,
        q_norm and k_norm are supplemented as replicated_with_grad_allreduce."""
        hf_plan = {
            "layers.*.self_attn.q_proj": "colwise",
            "layers.*.self_attn.k_proj": "colwise",
            "layers.*.self_attn.v_proj": "colwise",
            "layers.*.self_attn.o_proj": "rowwise",
        }
        supplemented = TPPlanConverter.supplement_replicated_qk_norm(dict(hf_plan))
        assert supplemented["layers.*.self_attn.q_norm"] == "replicated_with_grad_allreduce"
        assert supplemented["layers.*.self_attn.k_norm"] == "replicated_with_grad_allreduce"
        assert len(supplemented) == 6

    def test_supplement_replicated_qk_norm_preserves_existing(self):
        """Existing q_norm/k_norm entries in the plan are preserved without duplication."""
        hf_plan = {
            "layers.*.self_attn.q_proj": "colwise",
            "layers.*.self_attn.k_proj": "colwise",
            "layers.*.self_attn.q_norm": "replicated_with_grad_allreduce",
        }
        supplemented = TPPlanConverter.supplement_replicated_qk_norm(dict(hf_plan))
        assert supplemented["layers.*.self_attn.q_norm"] == "replicated_with_grad_allreduce"
        assert supplemented["layers.*.self_attn.k_norm"] == "replicated_with_grad_allreduce"
        assert len(supplemented) == 4

    def test_supplement_replicated_qk_norm_with_model_without_norm(self):
        """When a model is supplied that has no q_norm or k_norm parameters (like LLaMA),
        no unnecessary norm specs are added."""
        import torch.nn as nn

        class DummyModel(nn.Module):

            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([
                    nn.ModuleDict({
                        "self_attn":
                        nn.ModuleDict({
                            "q_proj": nn.Linear(32, 32),
                            "k_proj": nn.Linear(32, 32),
                            "o_proj": nn.Linear(32, 32),
                        })
                    })
                ])

        model = DummyModel()
        hf_plan = {
            "layers.*.self_attn.q_proj": "colwise",
            "layers.*.self_attn.k_proj": "colwise",
            "layers.*.self_attn.o_proj": "rowwise",
        }
        supplemented = TPPlanConverter.supplement_replicated_qk_norm(dict(hf_plan), model=model)
        assert "layers.*.self_attn.q_norm" not in supplemented
        assert "layers.*.self_attn.k_norm" not in supplemented
        assert len(supplemented) == 3

    def test_supplement_replicated_qk_norm_gathered_projections_supplement_replicated(self):
        """Projections using colwise_rep or colwise_gather_output already compute full gradients
        and must not supplement grad_allreduce hooks (they supplement 'replicated' instead)."""
        hf_plan = {
            "layers.*.self_attn.q_proj": "colwise_gather_output",
            "layers.*.self_attn.k_proj": "colwise_rep",
        }
        supplemented = TPPlanConverter.supplement_replicated_qk_norm(dict(hf_plan))
        assert supplemented["layers.*.self_attn.q_norm"] == "replicated"
        assert supplemented["layers.*.self_attn.k_norm"] == "replicated"
        assert len(supplemented) == 4

        specs = TPPlanConverter.convert(supplemented)
        assert all(not s.grad_allreduce for s in specs)

    def test_supplement_replicated_qk_norm_independent_projections(self):
        """Only projections that are column-sharded supplement their matching norm."""
        hf_plan = {
            "layers.*.self_attn.q_proj": "colwise",
            "layers.*.self_attn.k_proj": "rowwise",
        }
        supplemented = TPPlanConverter.supplement_replicated_qk_norm(dict(hf_plan))
        assert supplemented.get("layers.*.self_attn.q_norm") == "replicated_with_grad_allreduce"
        assert "layers.*.self_attn.k_norm" not in supplemented

    def test_supplement_replicated_qk_norm_skips_model_without_named_parameters(self):
        """A supplied model fixture without named_parameters is not assumed to have norms."""

        class MockModelWithoutParams:
            pass

        hf_plan = {
            "layers.*.self_attn.q_proj": "colwise",
            "layers.*.self_attn.k_proj": "colwise",
        }
        supplemented = TPPlanConverter.supplement_replicated_qk_norm(dict(hf_plan), model=MockModelWithoutParams())
        assert "layers.*.self_attn.q_norm" not in supplemented
        assert "layers.*.self_attn.k_norm" not in supplemented
        assert len(supplemented) == 2

    def test_get_hf_tp_plan_supplements_older_transformers_qwen3(self):
        """Simulate transformers < 5.3 where base_model_tp_plan lacks q_norm/k_norm.
        _get_hf_tp_plan should supplement them, and TPPlanConverter should mark them
        as PartitionType.SKIP with grad_allreduce=True."""
        import torch.nn as nn
        from deepspeed.runtime.tensor_parallel.config import _get_hf_tp_plan

        class MockQwen3Config:
            base_model_tp_plan = {
                "layers.*.self_attn.q_proj": "colwise",
                "layers.*.self_attn.k_proj": "colwise",
                "layers.*.self_attn.v_proj": "colwise",
                "layers.*.self_attn.o_proj": "rowwise",
                "layers.*.mlp.gate_proj": "colwise",
                "layers.*.mlp.up_proj": "colwise",
                "layers.*.mlp.down_proj": "rowwise",
            }

        class MockQwen3Attention(nn.Module):

            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(32, 32)
                self.k_proj = nn.Linear(32, 32)
                self.v_proj = nn.Linear(32, 32)
                self.o_proj = nn.Linear(32, 32)
                self.q_norm = nn.LayerNorm(32)
                self.k_norm = nn.LayerNorm(32)

        class MockQwen3Model(nn.Module):

            def __init__(self):
                super().__init__()
                self.config = MockQwen3Config()
                self.layers = nn.ModuleList([
                    nn.ModuleDict({
                        "self_attn":
                        MockQwen3Attention(),
                        "mlp":
                        nn.ModuleDict({
                            "gate_proj": nn.Linear(32, 64),
                            "up_proj": nn.Linear(32, 64),
                            "down_proj": nn.Linear(64, 32),
                        }),
                    })
                ])

        model = MockQwen3Model()
        plan = _get_hf_tp_plan(model)
        assert plan is not None
        assert plan["layers.*.self_attn.q_norm"] == "replicated_with_grad_allreduce"
        assert plan["layers.*.self_attn.k_norm"] == "replicated_with_grad_allreduce"

        specs = TPPlanConverter.convert(plan)
        q_norm_spec = [s for s in specs if "q_norm" in s.patterns[0]][0]
        k_norm_spec = [s for s in specs if "k_norm" in s.patterns[0]][0]

        assert q_norm_spec.partition_type == PartitionType.SKIP
        assert q_norm_spec.grad_allreduce is True
        assert k_norm_spec.partition_type == PartitionType.SKIP
        assert k_norm_spec.grad_allreduce is True

    def test_replicated_style_converts_to_skip_without_grad_allreduce(self):
        """'replicated' style converts to PartitionType.SKIP with grad_allreduce=False."""
        plan = {"layers.*.self_attn.q_norm": "replicated"}
        specs = TPPlanConverter.convert(plan)
        assert len(specs) == 1
        assert specs[0].partition_type == PartitionType.SKIP
        assert specs[0].grad_allreduce is False
        assert specs[0].gather_output is False

    def test_layer_specific_gathered_override_supplements_replicated_norm(self):
        """When a layer-specific colwise_gather_output rule overrides a wildcard colwise rule,
        the overridden layer's norm is supplemented as 'replicated' (grad_allreduce=False),
        while other layers matching the wildcard receive grad_allreduce=True."""
        import torch.nn as nn
        from deepspeed.module_inject.autotp_config import AutoTPConfig

        class MockAttention(nn.Module):

            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(32, 32)
                self.k_proj = nn.Linear(32, 32)
                self.q_norm = nn.LayerNorm(32)
                self.k_norm = nn.LayerNorm(32)

        class MockModel(nn.Module):

            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([
                    nn.ModuleDict({"self_attn": MockAttention()}),
                    nn.ModuleDict({"self_attn": MockAttention()}),
                ])

        model = MockModel()

        # Plan with layer 0 colwise_gather_output override and wildcard colwise fallback
        hf_plan = {
            "layers.0.self_attn.q_proj": "colwise_gather_output",
            "layers.0.self_attn.k_proj": "colwise_gather_output",
            "layers.*.self_attn.q_proj": "colwise",
            "layers.*.self_attn.k_proj": "colwise",
        }

        # Test without model
        supp_no_model = TPPlanConverter.supplement_replicated_qk_norm(dict(hf_plan))
        assert supp_no_model["layers.0.self_attn.q_norm"] == "replicated"
        assert supp_no_model["layers.0.self_attn.k_norm"] == "replicated"
        assert supp_no_model["layers.*.self_attn.q_norm"] == "replicated_with_grad_allreduce"
        assert supp_no_model["layers.*.self_attn.k_norm"] == "replicated_with_grad_allreduce"

        specs_no_model = TPPlanConverter.convert(supp_no_model)
        config_no_model = AutoTPConfig(layer_specs=specs_no_model)
        # Layer 0 norm must match the specific 'replicated' rule (grad_allreduce=False)
        spec_q0 = config_no_model.find_matching_spec("layers.0.self_attn.q_norm.weight")
        assert spec_q0 is not None
        assert spec_q0.grad_allreduce is False
        # Layer 1 norm must match the wildcard 'replicated_with_grad_allreduce' rule (grad_allreduce=True)
        spec_q1 = config_no_model.find_matching_spec("layers.1.self_attn.q_norm.weight")
        assert spec_q1 is not None
        assert spec_q1.grad_allreduce is True

        # Test with model
        supp_model = TPPlanConverter.supplement_replicated_qk_norm(dict(hf_plan), model=model)
        assert supp_model["layers.0.self_attn.q_norm"] == "replicated"
        assert supp_model["layers.0.self_attn.k_norm"] == "replicated"
        assert supp_model["layers.*.self_attn.q_norm"] == "replicated_with_grad_allreduce"
        assert supp_model["layers.*.self_attn.k_norm"] == "replicated_with_grad_allreduce"

        specs_model = TPPlanConverter.convert(supp_model, model=model)
        config_model = AutoTPConfig(layer_specs=specs_model)
        spec_m_q0 = config_model.find_matching_spec("layers.0.self_attn.q_norm.weight")
        assert spec_m_q0 is not None
        assert spec_m_q0.grad_allreduce is False
        spec_m_q1 = config_model.find_matching_spec("layers.1.self_attn.q_norm.weight")
        assert spec_m_q1 is not None
        assert spec_m_q1.grad_allreduce is True

    def test_qwen3_projection_order_preserved_when_adding_norms(self):
        """Preserve existing projection rule order when adding norm rules (Qwen3 regression test).

        When a plan has `layers.*.self_attn.q_proj: colwise` followed by
        `self_attn.q_proj: colwise_gather_output`, the first rule must take precedence
        so that projection outputs are not gathered and norm rules match with
        replicated_with_grad_allreduce (grad_allreduce=True).
        """
        import torch.nn as nn
        from deepspeed.module_inject.autotp_config import AutoTPConfig

        class MockAttention(nn.Module):

            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(32, 32)
                self.k_proj = nn.Linear(32, 32)
                self.q_norm = nn.LayerNorm(32)
                self.k_norm = nn.LayerNorm(32)

        class MockModel(nn.Module):

            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([
                    nn.ModuleDict({"self_attn": MockAttention()}),
                    nn.ModuleDict({"self_attn": MockAttention()}),
                ])

        model = MockModel()

        hf_plan = {
            "layers.*.self_attn.q_proj": "colwise",
            "layers.*.self_attn.k_proj": "colwise",
            "self_attn.q_proj": "colwise_gather_output",
            "self_attn.k_proj": "colwise_gather_output",
        }

        # Test without model
        supp_no_model = TPPlanConverter.supplement_replicated_qk_norm(dict(hf_plan))
        specs_no_model = TPPlanConverter.convert(supp_no_model)
        config_no_model = AutoTPConfig(layer_specs=specs_no_model)
        # Projection must use the first rule ('colwise', gather_output=False), keeping 4 heads
        proj_spec = config_no_model.find_matching_spec("layers.0.self_attn.q_proj.weight")
        assert proj_spec is not None
        assert proj_spec.gather_output is False
        assert proj_spec.partition_type == PartitionType.COLUMN
        # Norm must use the matching first norm rule (grad_allreduce=True)
        norm_spec = config_no_model.find_matching_spec("layers.0.self_attn.q_norm.weight")
        assert norm_spec is not None
        assert norm_spec.grad_allreduce is True
        assert norm_spec.partition_type == PartitionType.SKIP

        # Test with model
        specs_model = TPPlanConverter.convert(dict(hf_plan), model=model)
        config_model = AutoTPConfig(layer_specs=specs_model)
        proj_spec_m = config_model.find_matching_spec("layers.0.self_attn.q_proj.weight")
        assert proj_spec_m is not None
        assert proj_spec_m.gather_output is False
        assert proj_spec_m.partition_type == PartitionType.COLUMN
        norm_spec_m = config_model.find_matching_spec("layers.0.self_attn.q_norm.weight")
        assert norm_spec_m is not None
        assert norm_spec_m.grad_allreduce is True
        assert norm_spec_m.partition_type == PartitionType.SKIP

    def test_qwen3_reversed_projection_order_preserves_gathered_norm(self):
        """When gathered projection rules precede colwise fallback rules (e.g.
        `layers.*.self_attn.q_proj = colwise_gather_output` before `self_attn.q_proj = colwise`),
        the first rule must take precedence so that inferred norm rules match with
        replicated (grad_allreduce=False) instead of replicated_with_grad_allreduce."""
        import torch.nn as nn
        from deepspeed.module_inject.autotp_config import AutoTPConfig

        class MockAttention(nn.Module):

            def __init__(self):
                super().__init__()
                self.q_proj = nn.Linear(32, 32)
                self.k_proj = nn.Linear(32, 32)
                self.q_norm = nn.LayerNorm(32)
                self.k_norm = nn.LayerNorm(32)

        class MockModel(nn.Module):

            def __init__(self):
                super().__init__()
                self.layers = nn.ModuleList([
                    nn.ModuleDict({"self_attn": MockAttention()}),
                    nn.ModuleDict({"self_attn": MockAttention()}),
                ])

        model = MockModel()

        hf_plan = {
            "layers.*.self_attn.q_proj": "colwise_gather_output",
            "layers.*.self_attn.k_proj": "colwise_gather_output",
            "self_attn.q_proj": "colwise",
            "self_attn.k_proj": "colwise",
        }

        # Test without model
        supp_no_model = TPPlanConverter.supplement_replicated_qk_norm(dict(hf_plan))
        specs_no_model = TPPlanConverter.convert(supp_no_model)
        config_no_model = AutoTPConfig(layer_specs=specs_no_model)
        proj_spec = config_no_model.find_matching_spec("layers.0.self_attn.q_proj.weight")
        assert proj_spec is not None
        assert proj_spec.gather_output is True
        assert proj_spec.partition_type == PartitionType.COLUMN
        norm_spec = config_no_model.find_matching_spec("layers.0.self_attn.q_norm.weight")
        assert norm_spec is not None
        assert norm_spec.grad_allreduce is False
        assert norm_spec.partition_type == PartitionType.SKIP

        # Test with model
        specs_model = TPPlanConverter.convert(dict(hf_plan), model=model)
        config_model = AutoTPConfig(layer_specs=specs_model)
        proj_spec_m = config_model.find_matching_spec("layers.0.self_attn.q_proj.weight")
        assert proj_spec_m is not None
        assert proj_spec_m.gather_output is True
        assert proj_spec_m.partition_type == PartitionType.COLUMN
        norm_spec_m = config_model.find_matching_spec("layers.0.self_attn.q_norm.weight")
        assert norm_spec_m is not None
        assert norm_spec_m.grad_allreduce is False
        assert norm_spec_m.partition_type == PartitionType.SKIP
