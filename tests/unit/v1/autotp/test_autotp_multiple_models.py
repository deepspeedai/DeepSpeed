# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Regression tests for multiple AutoTP models living in the same process.

The kv-head / grain sharding state used to be process-wide globals in tp_shard, so a second
AutoTP model overwrote the first one's metadata (#8231). AutoTPMeta is per-model now; these
tests hold that line.
"""

import copy
import os

import pytest
import torch
from types import SimpleNamespace

from unit.common import DistributedTest
from unit.simple_model import SimpleModel, SimpleMoEModel
from unit.v1.moe.autoep_test_utils import MockMoEOnlyTransformer, engine_input_dtype, make_autoep_config

import deepspeed
import deepspeed.comm as dist
from deepspeed.constants import CROSS_RANK, CROSS_SIZE
from deepspeed.utils import groups
from deepspeed.module_inject.auto_ep_layer import AutoEPMoELayer
from deepspeed.module_inject.auto_tp import AutoTP
from deepspeed.module_inject.autotp_config import AutoTPConfig
from deepspeed.module_inject.tp_shard import get_shard_size_list

# Only q_proj is partitioned; matches the naming the kv-head split logic looks for.
PARTITION_CONFIG = {
    "use_default_specs": False,
    "layer_specs": [{
        "patterns": [".*q_proj\\.weight$"],
        "partition_type": "column",
    }],
}


def apply_autotp(model, tp_size, partition_config):
    groups._init_tp_mesh_device(tensor_model_parallel_size=tp_size)
    autotp = AutoTP(module=model,
                    all_reduce_linears=[],
                    prefix="",
                    state_dict=None,
                    linear_layer_setting=None,
                    orig_layer_impl=None,
                    keep_module_on_host=False,
                    partition_config=AutoTPConfig.from_dict(partition_config),
                    model_config=getattr(model, "config", None))
    autotp.set_tensor_parallel_config(tp_size, groups.get_tensor_model_parallel_group())
    autotp.update_linear_policies()
    autotp._replace_module(model)
    return model


class AttentionOnlyModel(torch.nn.Module):
    """Minimal stand-in for a decoder layer, named so AutoTP treats it as attention."""

    class _Attention(torch.nn.Module):

        def __init__(self, hidden_dim, proj_dim):
            super().__init__()
            self.q_proj = torch.nn.Linear(hidden_dim, proj_dim, bias=False)

    def __init__(self, hidden_dim, proj_dim, num_kv_heads):
        super().__init__()
        self.self_attn = AttentionOnlyModel._Attention(hidden_dim, proj_dim)
        # AutoTPMeta probes attributes by name, so any config-like object will do.
        self.config = SimpleNamespace(num_key_value_heads=num_kv_heads,
                                      num_attention_heads=num_kv_heads,
                                      hidden_size=hidden_dim)


class TestAutoTPMultipleModels(DistributedTest):
    world_size = 2
    reuse_dist_env = False

    def test_a_second_model_does_not_reshard_the_first(self):
        # 3 kv heads over 2 ranks is uneven ([128, 64] of 192), while 2 kv heads divides evenly
        # ([96, 96]). The second model's split is what a clobbered kv-head count would give the
        # first one, so the two are distinguishable.
        teacher = AttentionOnlyModel(hidden_dim=64, proj_dim=192, num_kv_heads=3)
        teacher = apply_autotp(teacher, tp_size=2, partition_config=PARTITION_CONFIG)
        teacher_layer = teacher.self_attn.q_proj
        teacher_split = list(teacher_layer._partition_sizes)
        assert teacher_split == [128, 64]

        # A second model with a different kv-head count is built in the same process.
        student = AttentionOnlyModel(hidden_dim=64, proj_dim=192, num_kv_heads=2)
        student = apply_autotp(student, tp_size=2, partition_config=PARTITION_CONFIG)
        assert list(student.self_attn.q_proj._partition_sizes) == [96, 96]

        # The teacher still describes, and re-derives, its own split.
        assert teacher_layer.tp_meta.num_kv_heads == 3
        assert list(teacher_layer._partition_sizes) == teacher_split
        assert get_shard_size_list(192, 2, teacher_layer.tp_meta, teacher_layer.name) == teacher_split
        assert teacher_layer.weight.shape[0] == teacher_split[dist.get_rank()]

    def test_multimodal_outer_config_keeps_kv_head_split(self):
        # Multimodal configs keep the head counts only under text_config; passing the outer
        # config to AutoTP would lose num_kv_heads and fall back to an even-grain split that
        # cuts through KV heads.
        model = AttentionOnlyModel(hidden_dim=64, proj_dim=192, num_kv_heads=3)
        text_config = model.config
        model.config = SimpleNamespace(text_config=text_config)

        model = apply_autotp(model, tp_size=2, partition_config=PARTITION_CONFIG)
        layer = model.self_attn.q_proj
        assert layer.tp_meta.num_kv_heads == 3
        assert list(layer._partition_sizes) == [128, 64]
        assert layer.weight.shape[0] == [128, 64][dist.get_rank()]


class WorldMPU:
    """An mpu with no tensor parallelism: data parallel over every rank."""

    def __init__(self):
        # new_group is collective, so every rank creates every single-rank group.
        singles = [dist.new_group(ranks=[rank]) for rank in range(dist.get_world_size())]
        self.model_parallel_group = singles[dist.get_rank()]

    def get_model_parallel_rank(self):
        return 0

    def get_model_parallel_world_size(self):
        return 1

    def get_model_parallel_group(self):
        return self.model_parallel_group

    def get_data_parallel_rank(self):
        return dist.get_rank()

    def get_data_parallel_world_size(self):
        return dist.get_world_size()

    def get_data_parallel_group(self):
        return dist.get_world_group()


class HalvesMPU(WorldMPU):
    """An mpu with no tensor parallelism and two data parallel groups, each over half of the ranks."""

    def __init__(self):
        super().__init__()
        half = dist.get_world_size() // 2
        halves = [dist.new_group(ranks=list(range(start, start + half))) for start in (0, half)]
        self.data_parallel_group = halves[dist.get_rank() // half]

    def get_data_parallel_rank(self):
        return dist.get_rank(group=self.data_parallel_group)

    def get_data_parallel_world_size(self):
        return dist.get_world_size(group=self.data_parallel_group)

    def get_data_parallel_group(self):
        return self.data_parallel_group


class ExplicitLayoutMPU:
    """An mpu whose tensor parallel and data parallel groups the caller chooses, as another engine's would."""

    def __init__(self, tp_group, dp_group):
        self.tp_group = tp_group
        self.dp_group = dp_group

    def get_model_parallel_group(self):
        return self.tp_group

    def get_model_parallel_world_size(self):
        return dist.get_world_size(group=self.tp_group)

    def get_model_parallel_rank(self):
        return dist.get_rank(group=self.tp_group)

    def get_tensor_model_parallel_group(self):
        return self.tp_group

    def get_tensor_model_parallel_world_size(self):
        return dist.get_world_size(group=self.tp_group)

    def get_tensor_model_parallel_rank(self):
        return dist.get_rank(group=self.tp_group)

    def get_data_parallel_group(self):
        return self.dp_group

    def get_data_parallel_world_size(self):
        return dist.get_world_size(group=self.dp_group)

    def get_data_parallel_rank(self):
        return dist.get_rank(group=self.dp_group)


def build_engine(tp_size, mpu=None, mesh_param=None, model=None, optimizer=None, extra_config=None, shard=False):
    config = {"train_micro_batch_size_per_gpu": 1, "gradient_clipping": 0.0, **(extra_config or {})}
    if tp_size > 1:
        # Unless asked to shard, nothing is; the test is about which groups the engine runs on.
        config["tensor_parallel"] = {
            "autotp_size": tp_size,
            "partition_config": {
                "use_default_specs": False,
                "layer_specs": [{
                    "patterns": [".*\\.weight$"],
                    "partition_type": "column" if shard else "skip",
                }],
            },
        }
    if model is None:
        model = SimpleModel(hidden_dim=8)
    engine, _, _, _ = deepspeed.initialize(model=model,
                                           model_parameters=model.parameters(),
                                           optimizer=optimizer,
                                           config=config,
                                           mpu=mpu,
                                           mesh_param=mesh_param)
    return engine


def train_step(engine):
    inputs = torch.ones(1, 8, device=engine.device)
    labels = torch.zeros(1, dtype=torch.long, device=engine.device)
    loss = engine(inputs, labels)
    engine.backward(loss)
    engine.step()


class TestAutoTPEnginesWithDifferentLayouts(DistributedTest):
    """The process-wide TP/DP groups belong to the first engine; an engine with another layout gets its own (#9081)."""
    world_size = 4
    reuse_dist_env = False

    def test_same_tp_size_reuses_the_groups(self):
        first = build_engine(tp_size=2)
        second = build_engine(tp_size=2)
        # Each engine has its own groups object; with the same layout, both hold the process-wide groups.
        assert first.mpu is not second.mpu
        for engine in (first, second):
            assert isinstance(engine.mpu, groups.TensorParallelGroups)
            assert engine.mpu.get_tensor_model_parallel_group() is groups.get_tensor_model_parallel_group()
            assert engine.mpu.get_data_parallel_group() is groups.get_data_parallel_group()
            assert engine.dp_world_size == 2
        assert groups.mpu is groups

    @pytest.mark.parametrize("second_tp_size", [1, 4])
    def test_different_tp_size_gets_its_own_groups(self, second_tp_size):
        # Before #9081, a TP4 engine silently ran on the first engine's TP2 groups, and a TP1 engine took their
        # data parallel group and then failed deep inside initialize.
        first = build_engine(tp_size=2)
        second = build_engine(tp_size=second_tp_size)
        world_size = dist.get_world_size()
        assert not second.mpu.process_wide
        assert second.mpu.get_tensor_model_parallel_world_size() == second_tp_size
        assert second.dp_world_size == world_size // second_tp_size
        assert dist.get_world_size(second.data_parallel_group) == world_size // second_tp_size
        assert second.get_tensor_parallel_rank() == dist.get_rank() % second_tp_size

        # The process-wide groups, and the first engine, keep the TP2 layout.
        assert groups.mpu is groups
        assert groups.get_tensor_model_parallel_world_size() == 2
        assert first.dp_world_size == 2
        assert first.get_tensor_parallel_rank() == dist.get_rank() % 2

    @pytest.mark.parametrize("second_tp_size", [1, 2, 4])
    def test_mesh_engine_after_autotp_raises(self, second_tp_size):
        # A rejected engine must not replace the mesh used by the first engine. Even with the same TP size,
        # publishing a DP4 mesh would move the first engine's data parallel getters off its DP2 groups.
        first = build_engine(tp_size=2, optimizer=lambda params: torch.optim.SGD(params, lr=0.1))
        mesh_device = groups.mesh_device
        reference = SimpleModel(hidden_dim=8).to(first.device)
        reference.load_state_dict(first.module.state_dict())
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)

        with pytest.raises(RuntimeError, match="9081"):
            build_engine(tp_size=second_tp_size, mesh_param=(dist.get_world_size(), 1))

        assert groups.mesh_device is mesh_device
        inputs = torch.ones(1, 8, device=first.device)
        labels = torch.zeros(1, dtype=torch.long, device=first.device)
        expected_loss = reference(inputs, labels)
        expected_loss.backward()
        reference_optimizer.step()
        loss = first(inputs, labels)
        torch.testing.assert_close(loss, expected_loss)
        first.backward(loss)
        first.step()
        for actual, expected in zip(first.module.parameters(), reference.parameters()):
            torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("bring_own_mesh", [False, True])
    def test_autotp_engine_after_mesh_raises(self, bring_own_mesh):
        # The data parallel getters read groups.mesh_device first, so this engine would run on the mesh's
        # data parallel group, which spans ranks that hold different TP shards.
        build_engine(tp_size=1, mesh_param=(dist.get_world_size(), 1))
        with pytest.raises(RuntimeError, match="mesh.*9081"):
            build_engine(tp_size=2, mesh_param=(dist.get_world_size(), 1) if bring_own_mesh else None)

    def test_tp_model_init_with_implicit_mesh_does_not_publish_tp_groups(self):
        model = SimpleModel(hidden_dim=8)
        deepspeed.tp_model_init(model, tp_size=1, dtype=torch.float32)
        engine = build_engine(tp_size=1,
                              model=model,
                              extra_config={
                                  "data_parallel_size": 2,
                                  "sequence_parallel_size": 2
                              })
        assert engine.dp_world_size == 2
        assert groups._TENSOR_MODEL_PARALLEL_GROUP is None

    def test_mesh_after_plain_moe_preserves_expert_engines_data_parallel_group(self):
        build_engine(tp_size=1, model=SimpleMoEModel(hidden_dim=8))
        original = groups._get_data_parallel_group()
        with pytest.raises(RuntimeError, match="MoE.*9081"):
            build_engine(tp_size=1, mesh_param=(2, 2))
        assert groups._get_data_parallel_group() is original

    def test_moe_engine_with_its_own_groups_raises(self):
        # Expert groups are still built from the process-wide groups, which describe the TP2 engine.
        build_engine(tp_size=2)
        model = SimpleMoEModel(hidden_dim=8)
        with pytest.raises(ValueError, match="MoE.*9081"):
            build_engine(tp_size=4, model=model)
        # It raises before initialize changes the model or creates any groups.
        assert all(param.device.type == "cpu" for param in model.parameters())
        assert groups.get_tensor_model_parallel_world_size() == 2

    @pytest.mark.parametrize("second_tp_size", [1, 4])
    def test_checkpoint_writer_uses_the_engines_own_groups(self, monkeypatch, second_tp_size):
        # The writer read the layout from groups.mpu, which describes the TP2 engine.
        monkeypatch.setenv(CROSS_RANK, "0")
        monkeypatch.setenv(CROSS_SIZE, "1")
        build_engine(tp_size=2)
        writer = {"checkpoint": {"writer": {"type": "mock", "data_parallel": "replica"}}}
        second = build_engine(tp_size=second_tp_size, extra_config=writer)
        dp_writer = second.checkpoint_engine._writer._data_parallel_writer
        assert dp_writer.world_size == dist.get_world_size() // second_tp_size
        assert dp_writer.rank == dist.get_rank() // second_tp_size

    @pytest.mark.parametrize("second_tp_size", [1, 2])
    def test_mesh_engine_after_an_explicit_mpu_raises(self, second_tp_size):
        # The mesh would replace the data parallel group the module getters return for the explicit mpu.
        build_engine(tp_size=1, mpu=HalvesMPU())
        with pytest.raises(RuntimeError, match="9081"):
            build_engine(tp_size=second_tp_size, mesh_param=(dist.get_world_size(), 1))
        assert groups.mesh_device is None
        assert groups._get_data_parallel_world_size() == dist.get_world_size() // 2

    @pytest.mark.parametrize("second_tp_size", [1, 4])
    def test_sharded_model_with_another_tp_size_raises(self, second_tp_size):
        # The TP1 engine broadcast rank 0's shard over the other ranks, overwriting the first engine's weights;
        # a TP4 engine kept the layers on the TP2 groups.
        first = build_engine(tp_size=2)
        with pytest.raises(ValueError, match="already sharded"):
            build_engine(tp_size=second_tp_size, model=first.module)
        assert groups.get_tensor_model_parallel_world_size() == 2
        with pytest.raises(ValueError, match="already sharded"):
            build_engine(tp_size=second_tp_size, model=torch.nn.Sequential(first.module))
        assert groups.get_tensor_model_parallel_world_size() == 2
        # The same tensor parallel size is still accepted.
        build_engine(tp_size=2, model=first.module)

    def test_layer_sharded_for_another_engine_raises(self):
        # Without the model it was sharded in, the layer carried no ds_autotp_size, and the TP1 engine's broadcast
        # overwrote the first engine's shards.
        from deepspeed.module_inject.layers import TensorParallel_Layer
        first = build_engine(tp_size=2, shard=True)
        layer = next(m for m in first.module.modules() if isinstance(m, TensorParallel_Layer) and m.tp_world_size == 2)
        with pytest.raises(ValueError, match="already sharded"):
            build_engine(tp_size=1, model=torch.nn.Sequential(layer))

    def test_tp_model_init_engine_gets_its_own_groups(self):
        # tp_model_init created process-wide groups of its size, which failed after an engine with another one.
        build_engine(tp_size=2)
        model = SimpleModel(hidden_dim=8)
        deepspeed.tp_model_init(model, tp_size=4, dtype=torch.float32)
        second, _, _, _ = deepspeed.initialize(model=model,
                                               model_parameters=model.parameters(),
                                               config={
                                                   "train_micro_batch_size_per_gpu": 1,
                                                   "tensor_parallel": {
                                                       "partition_config": {
                                                           "use_default_specs":
                                                           False,
                                                           "layer_specs": [{
                                                               "patterns": [".*\\.weight$"],
                                                               "partition_type": "skip"
                                                           }],
                                                       }
                                                   },
                                               })
        assert second.mpu.get_tensor_model_parallel_world_size() == 4
        assert groups.get_tensor_model_parallel_world_size() == 2

    @pytest.mark.parametrize("matching_ranks", ["all", "none", "some"])
    def test_tp_model_init_group_must_match_the_engines(self, matching_ranks):
        # The layers sharded over the tp_model_init group while the engine broadcast over its own DP group.
        build_engine(tp_size=2)
        engine_layout = [dist.new_group(ranks=[0, 1]), dist.new_group(ranks=[2, 3])]
        other_layout = [dist.new_group(ranks=[0, 2]), dist.new_group(ranks=[1, 3])]
        rank = dist.get_rank()
        if matching_ranks == "all" or (matching_ranks == "some" and rank < 2):
            tp_group = engine_layout[rank // 2]
        else:
            # With only some ranks mismatched, the others used to wait for them in the next collective.
            tp_group = other_layout[rank % 2]
        model = SimpleModel(hidden_dim=8)
        deepspeed.tp_model_init(model, tp_size=2, dtype=torch.float32, tp_group=tp_group)
        if matching_ranks == "all":
            build_engine(tp_size=2, model=model)
        else:
            with pytest.raises(ValueError, match="tensor parallel group"):
                build_engine(tp_size=2, model=model)

    def test_zero3_engine_without_hpz_after_an_hpz_engine(self):
        # The hpZ group of the first engine was used by a later engine with hpZ disabled.
        sgd = lambda params: torch.optim.SGD(params, lr=0.1)
        hpz = {"zero_allow_untested_optimizer": True, "zero_optimization": {"stage": 3, "zero_hpz_partition_size": 2}}
        build_engine(tp_size=1, optimizer=sgd, extra_config=hpz)
        zero3 = {"zero_allow_untested_optimizer": True, "zero_optimization": {"stage": 3}}
        second = build_engine(tp_size=2, optimizer=sgd, extra_config=zero3)
        assert all(param.ds_secondary_tensor is None for param in second.module.parameters())

    def test_prebuilt_autoep_layers_with_their_own_groups_raise(self):
        # The guard only looked for MoE layers; AutoEP layers built by an earlier engine also use expert groups.
        autoep = make_autoep_config(ep_size=2, mixed_precision=False)
        autoep["optimizer"]["params"]["torch_adam"] = True
        first = build_engine(tp_size=1, model=MockMoEOnlyTransformer(), extra_config=autoep)
        dense_tp2 = build_engine(tp_size=2)
        assert not dense_tp2.mpu.process_wide
        with pytest.raises(ValueError, match="MoE layers"):
            build_engine(tp_size=2, model=first.module)

    def test_hybrid_engine_with_a_mesh_after_autotp_raises(self):
        # The hybrid engine was not given the mesh, so it ran on TP1 groups over every rank instead.
        transformers = pytest.importorskip("transformers")
        build_engine(tp_size=2)
        config = transformers.OPTConfig(vocab_size=64,
                                        hidden_size=32,
                                        ffn_dim=64,
                                        num_hidden_layers=2,
                                        num_attention_heads=4,
                                        max_position_embeddings=128)
        model = transformers.OPTForCausalLM(config)
        with pytest.raises(RuntimeError, match="9081"):
            deepspeed.initialize(model=model,
                                 optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
                                 config={
                                     "train_micro_batch_size_per_gpu": 1,
                                     "hybrid_engine": {
                                         "enabled": True
                                     },
                                 },
                                 mesh_param=(2, 2))

    def test_tp_model_init_at_tp1_after_an_autotp_engine(self):
        build_engine(tp_size=2)
        model = SimpleModel(hidden_dim=8)
        deepspeed.tp_model_init(model, tp_size=1, dtype=torch.float32)
        second = build_engine(tp_size=1, model=model)
        assert second.dp_world_size == dist.get_world_size()

    def test_engine_without_mpu_does_not_inherit_an_explicit_mpu(self):
        # An explicit mpu replaces groups.mpu. A later engine without one used to inherit it, and with it a data
        # parallel group over part of the ranks (#9081).
        explicit = build_engine(tp_size=1, mpu=HalvesMPU())
        assert explicit.dp_world_size == dist.get_world_size() // 2
        second = build_engine(tp_size=1)
        assert second.dp_world_size == dist.get_world_size()
        assert second.mpu.get_tensor_model_parallel_world_size() == 1
        assert dist.get_world_size(second.seq_data_parallel_group) == dist.get_world_size()
        # The process-wide getters keep describing the engine that passed the mpu.
        assert groups._get_data_parallel_world_size() == dist.get_world_size() // 2

    @pytest.mark.parametrize("zero_stage", [1, 3])
    def test_engine_without_mpu_keeps_an_earlier_sequence_parallel_mpu(self, zero_stage):
        # Its config asks for sequence parallelism, which only the earlier engine's Ulysses mpu provides.
        from deepspeed.runtime.sequence_parallel import parallel_state_sp
        parallel_state_sp.initialize_sequence_parallel(2)
        extra_config = {
            "sequence_parallel_size": 2,
            "zero_optimization": {
                "stage": zero_stage
            },
            "zero_allow_untested_optimizer": True
        }
        engines = []
        for mpu in (parallel_state_sp, None):
            model = SimpleModel(hidden_dim=8)
            optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
            engines.append(
                build_engine(tp_size=1, mpu=mpu, model=model, optimizer=optimizer, extra_config=extra_config))
        second = engines[1]
        assert second.sequence_parallel_size == 2
        assert second.seq_dp_world_size == dist.get_world_size()

    @pytest.mark.parametrize("first_size, requested_size", [(2, 4), (4, 2)])
    def test_inherited_sequence_parallel_size_must_match(self, first_size, requested_size):
        # Otherwise the configured batch counts a different number of replicas than the engine uses.
        from deepspeed.runtime.sequence_parallel import parallel_state_sp
        parallel_state_sp.initialize_sequence_parallel(first_size)
        build_engine(tp_size=1, mpu=parallel_state_sp, extra_config={"sequence_parallel_size": first_size})
        with pytest.raises(RuntimeError, match="sequence_parallel_size"):
            build_engine(tp_size=1, extra_config={"sequence_parallel_size": requested_size})

    @pytest.mark.parametrize("earlier", ["autotp", "explicit_mpu"])
    def test_sequence_parallel_config_without_a_sequence_parallel_mpu_raises(self, earlier):
        # Without a sequence parallel mpu to inherit, the engine would run plain data parallelism on a batch size
        # the config divided by the sequence parallel size. The earlier engine keeps training.
        sgd = lambda params: torch.optim.SGD(params, lr=0.1)
        if earlier == "autotp":
            first = build_engine(tp_size=2, optimizer=sgd)
        else:
            first = build_engine(tp_size=1, mpu=HalvesMPU(), optimizer=sgd)
        with pytest.raises(RuntimeError, match="sequence_parallel_size > 1"):
            build_engine(tp_size=1, extra_config={"sequence_parallel_size": 2})
        train_step(first)

    @pytest.mark.parametrize("tp_size, share", [(1, True), (2, True), (2, False)])
    def test_tp_groups_cannot_supply_sequence_parallelism(self, tp_size, share):
        first = build_engine(tp_size=2)
        owner = build_engine(tp_size=1) if tp_size == 1 else first
        with pytest.raises(RuntimeError, match="sequence_parallel_size"):
            build_engine(tp_size=tp_size, mpu=owner.mpu if share else None, extra_config={"sequence_parallel_size": 2})

    def test_engine_without_mpu_after_autotp_and_explicit_mpu(self):
        build_engine(tp_size=2)
        build_engine(tp_size=1, mpu=WorldMPU())
        third = build_engine(tp_size=1)
        assert third.mpu.get_tensor_model_parallel_world_size() == 1
        assert third.dp_world_size == dist.get_world_size()

    @pytest.mark.parametrize("zero_stage", [0, 1])
    @pytest.mark.parametrize("shard", [True, False])
    def test_storage_maps_of_a_model_on_groups_of_its_own(self, shard, zero_stage):
        # Neither the TP group nor the default replica DP group (used for ZeRO-0 / DummyOptim and frozen ZeRO-1
        # parameters) may come from groups.mpu when the engine holds groups of its own.
        from deepspeed.checkpoint.zero_affine import autotp_storage_affine_maps
        build_engine(tp_size=1, mpu=HalvesMPU())
        model = SimpleModel(hidden_dim=8)
        if zero_stage == 1:
            model.linears[0].bias.requires_grad_(False)
            extra = {"zero_allow_untested_optimizer": True, "zero_optimization": {"stage": 1}}
            opt = lambda params: torch.optim.SGD([p for p in params if p.requires_grad], lr=0.1)
        else:
            extra = {"zero_optimization": {"stage": 0}}
            opt = None
        autotp = build_engine(tp_size=2, shard=shard, model=model, optimizer=opt, extra_config=extra)
        assert not autotp.mpu.process_wide
        maps = autotp_storage_affine_maps(autotp.module)
        all_ranks = set(range(dist.get_world_size()))
        assert set(maps) == {name for name, _ in autotp.module.named_parameters()}
        for param_map in maps.values():
            assert not param_map.uncovered_offsets()
            assert {rank for rank, pieces in param_map.pieces_by_rank.items() if pieces} == all_ranks
        serialized = [None] * dist.get_world_size()
        dist.all_gather_object(serialized, {k: v.to_dict() for k, v in maps.items()})
        assert all(rank_maps == serialized[0] for rank_maps in serialized)

        tp1 = build_engine(tp_size=1)
        tp1_maps = autotp_storage_affine_maps(tp1.module)
        for param_map in tp1_maps.values():
            assert not param_map.uncovered_offsets()
            assert {rank for rank, pieces in param_map.pieces_by_rank.items() if pieces} == all_ranks

    @pytest.mark.parametrize("zero_extra", [
        {
            "stage": 3,
            "zero_hpz_partition_size": 2
        },
        {
            "stage": 2,
            "zero_quantized_gradients": True
        },
    ])
    def test_hpz_or_quantized_gradients_with_own_groups_raises(self, zero_extra):
        # hpZ and qgZ groups are still cached process-wide over consecutive world ranks.
        build_engine(tp_size=2)
        extra = {"zero_allow_untested_optimizer": True, "zero_optimization": zero_extra}
        with pytest.raises(ValueError, match="9081"):
            build_engine(tp_size=4, optimizer=lambda params: torch.optim.SGD(params, lr=0.1), extra_config=extra)

    def test_combined_tp_and_sp_mpu_is_not_inherited_without_mpu(self):
        # A sequence_parallel_size > 1 engine without an mpu can only inherit a pure sequence-parallel mpu;
        # inheriting one with mp_world_size > 1 leaves self.mpu None and fails reading checkpoint_mp_rank.
        class CombinedTPSPMPU(HalvesMPU):

            def get_model_parallel_world_size(self):
                return 2

            def get_sequence_parallel_world_size(self):
                return 2

            def get_sequence_parallel_group(self):
                return self.data_parallel_group

        first = build_engine(tp_size=1,
                             mpu=CombinedTPSPMPU(),
                             optimizer=lambda params: torch.optim.SGD(params, lr=0.1))
        with pytest.raises(RuntimeError, match="sequence_parallel_size > 1"):
            build_engine(tp_size=1, extra_config={"sequence_parallel_size": 2})
        second = build_engine(tp_size=1)
        assert isinstance(second.mpu, groups.TensorParallelGroups)
        assert second.dp_world_size == dist.get_world_size()
        train_step(first)

    def test_explicit_mpu_engine_keeps_its_dp_group_after_another_explicit_mpu(self):
        # Building a second explicit-mpu engine replaces groups.mpu; the first engine's rank getters and
        # ZeRO-0 FP32 gradient clipping must keep using its own mpu rather than the second engine's.
        lr, max_norm = 0.1, 0.05
        half = dist.get_world_size() // 2
        subset_engine = build_engine(tp_size=1,
                                     mpu=HalvesMPU(),
                                     optimizer=lambda params: torch.optim.SGD(params, lr=lr),
                                     extra_config={"gradient_clipping": max_norm})
        world_engine = build_engine(tp_size=1, mpu=WorldMPU())
        start = dist.get_rank() // half * half
        assert subset_engine.get_parallel_layout().dp.ranks == tuple(range(start, start + half))
        assert world_engine.get_parallel_layout().dp.ranks == tuple(range(dist.get_world_size()))
        assert groups.mpu is world_engine.mpu
        assert subset_engine.get_data_parallel_rank() == dist.get_rank() % half
        assert subset_engine.get_model_parallel_rank() == 0
        assert world_engine.get_data_parallel_rank() == dist.get_rank()

        scale = 1.0 if dist.get_rank() < half else 10.0
        reference = SimpleModel(hidden_dim=8).to(subset_engine.device)
        reference.load_state_dict(subset_engine.module.state_dict())
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=lr)

        inputs = torch.full((1, 8), scale, device=subset_engine.device)
        labels = torch.zeros(1, dtype=torch.long, device=subset_engine.device)
        expected_loss = reference(inputs, labels)
        expected_loss.backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), max_norm)
        reference_optimizer.step()

        loss = subset_engine(inputs, labels)
        subset_engine.backward(loss)
        subset_engine.step()
        for actual, expected in zip(subset_engine.module.parameters(), reference.parameters()):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_autotp_engine_after_an_explicit_mpu_keeps_it(self):
        # The AutoTP engine used to publish its groups over groups.mpu, so the earlier engine's code that still
        # queries groups (gradient clipping among it) ran on the AutoTP engine's data parallel group.
        explicit_mpu = HalvesMPU()
        build_engine(tp_size=1, mpu=explicit_mpu)
        autotp = build_engine(tp_size=2, optimizer=lambda params: torch.optim.SGD(params, lr=0.1))
        assert groups.mpu is explicit_mpu
        assert groups._get_data_parallel_group() is explicit_mpu.get_data_parallel_group()
        assert not autotp.mpu.process_wide
        rank = dist.get_rank()
        assert autotp.mpu.get_data_parallel_group_ranks() == [rank % 2, rank % 2 + 2]
        # No process-wide TP groups were created for it, and it trains on its own.
        inputs = torch.ones(1, 8, device=autotp.device)
        labels = torch.zeros(1, dtype=torch.long, device=autotp.device)
        loss = autotp(inputs, labels)
        autotp.backward(loss)
        autotp.step()

    def test_autotp_engine_after_autotp_and_explicit_mpu(self):
        first = build_engine(tp_size=2)
        explicit_mpu = WorldMPU()
        build_engine(tp_size=1, mpu=explicit_mpu)
        third = build_engine(tp_size=2)
        assert groups.mpu is explicit_mpu
        assert not third.mpu.process_wide
        # It has the first engine's layout, so it holds the same groups instead of new ones.
        assert third.mpu.get_tensor_model_parallel_group() is first.mpu.get_tensor_model_parallel_group()

    def test_bf16_muon_engine_after_an_autotp_engine(self):
        # The engine's own TP1 groups are dense data parallelism, which BF16 Muon supports.
        from deepspeed.accelerator import get_accelerator
        if not get_accelerator().is_bf16_supported():
            pytest.skip("BF16 is not supported on this accelerator")
        build_engine(tp_size=2)
        muon = {
            "bf16": {
                "enabled": True
            },
            "data_types": {
                "grad_accum_dtype": "fp32"
            },
            "zero_optimization": {
                "stage": 1,
                "reduce_scatter": False
            },
            "optimizer": {
                "type": "Muon",
                "params": {
                    "lr": 1e-3,
                    "momentum": 0.95,
                    "torch_adam": True
                }
            },
        }
        engine = build_engine(tp_size=1, extra_config=muon)
        assert isinstance(engine.mpu, groups.TensorParallelGroups)
        before = [p.detach().float().clone() for p in engine.module.parameters()]
        inputs = torch.ones(1, 8, device=engine.device, dtype=torch.bfloat16)
        labels = torch.zeros(1, dtype=torch.long, device=engine.device)
        loss = engine(inputs, labels)
        engine.backward(loss)
        engine.step()
        assert any(not torch.equal(old, p.detach().float()) for old, p in zip(before, engine.module.parameters()))

    def test_hybrid_engine_after_an_autotp_engine_builds_inference_groups(self):
        # The engine's own TP1 groups must not stand in for the inference tensor parallel groups.
        if not deepspeed.ops.__compatible_ops__.get("transformer_inference", False):
            pytest.skip("HybridEngine needs the inference op, which is not implemented on this system")
        from deepspeed.ops.op_builder.builder import CUDAOpBuilder
        if CUDAOpBuilder.installed_rocm_version() != (0, 0):
            pytest.skip("HybridEngine is not supported on ROCm")
        transformers = pytest.importorskip("transformers")
        build_engine(tp_size=2)
        config = transformers.OPTConfig(vocab_size=64,
                                        hidden_size=32,
                                        ffn_dim=64,
                                        num_hidden_layers=2,
                                        num_attention_heads=4,
                                        max_position_embeddings=128)
        model = transformers.OPTForCausalLM(config)
        engine, _, _, _ = deepspeed.initialize(model=model,
                                               optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
                                               config={
                                                   "train_micro_batch_size_per_gpu": 1,
                                                   "hybrid_engine": {
                                                       "enabled": True,
                                                       "inference_tp_size": 2
                                                   },
                                               })
        assert isinstance(engine.mpu, groups.TensorParallelGroups)
        assert dist.get_world_size(group=engine.mp_group) == 2

    def test_first_engine_without_mpu_is_unchanged(self):
        engine = build_engine(tp_size=1)
        assert engine.mpu is None
        assert groups.mpu is None
        layout = engine.get_parallel_layout()
        assert layout.tp.ranks == (dist.get_rank(), )
        assert layout.dp.ranks == tuple(range(dist.get_world_size()))
        with pytest.raises(AttributeError):
            layout.tp.rank = 1
        with pytest.raises(AttributeError):
            layout.dp = layout.tp

    def test_checkpoint_writer_with_moe_layers(self, monkeypatch):
        # The writer also queries the expert groups, which only the groups module has.
        monkeypatch.setenv(CROSS_RANK, "0")
        monkeypatch.setenv(CROSS_SIZE, "1")
        writer = {"checkpoint": {"writer": {"type": "mock"}}}
        engine = build_engine(tp_size=2, model=SimpleMoEModel(hidden_dim=8), extra_config=writer)
        assert engine.has_moe_layers
        with pytest.raises(NotImplementedError):
            engine.get_parallel_layout()
        assert engine.checkpoint_engine is not None

    def test_autotp_engine_shares_another_engines_groups(self):
        build_engine(tp_size=2)
        # Passing the groups keeps the batch sizes of an engine without an mpu.
        batch = {"train_batch_size": 4, "gradient_accumulation_steps": 1}
        second = build_engine(tp_size=4, extra_config=batch)
        third = build_engine(tp_size=4, mpu=second.mpu, extra_config=batch)
        assert third.get_parallel_layout() == second.get_parallel_layout()
        assert third.mpu is second.mpu
        assert third.data_parallel_group is second.data_parallel_group
        assert third.dp_world_size == dist.get_world_size() // 4
        assert third.train_batch_size() == second.train_batch_size()
        assert groups.get_tensor_model_parallel_world_size() == 2

    def test_autoep_engine_shares_the_process_wide_groups(self):
        first = build_engine(tp_size=2)
        autoep = make_autoep_config(ep_size=2, mixed_precision=False)
        autoep["optimizer"]["params"]["torch_adam"] = True
        second = build_engine(tp_size=2, mpu=first.mpu, model=MockMoEOnlyTransformer(), extra_config=autoep)
        assert second.mpu is first.mpu
        assert any(isinstance(module, AutoEPMoELayer) for module in second.module.modules())
        x = torch.randn(1, 4, 64, device=second.device, dtype=engine_input_dtype(second))
        dist.broadcast(x, groups.get_tensor_model_parallel_src_rank(), group=groups.get_tensor_model_parallel_group())
        loss = second(x).float().mean()
        second.backward(loss)
        second.step()
        assert torch.isfinite(loss.detach()).item()

    def test_shared_groups_must_have_the_engines_tensor_parallel_size(self):
        build_engine(tp_size=2)
        second = build_engine(tp_size=4)
        with pytest.raises(ValueError, match="tensor parallel size 4"):
            build_engine(tp_size=2, mpu=second.mpu)

    def test_engines_over_all_ranks_share_groups_around_a_subset_engine(self):
        # #9074 moves training from every rank to half of them and back: DP4 -> DP2 -> DP4.
        first = build_engine(tp_size=1)
        subset = build_engine(tp_size=1, mpu=HalvesMPU())
        world = build_engine(tp_size=1)
        again = build_engine(tp_size=1, mpu=world.mpu, optimizer=lambda params: torch.optim.SGD(params, lr=0.1))
        assert first.dp_world_size == dist.get_world_size()
        assert subset.dp_world_size == dist.get_world_size() // 2
        assert world.dp_world_size == dist.get_world_size()
        assert again.mpu is world.mpu
        assert again.dp_world_size == dist.get_world_size()
        # Like an engine with groups of its own, one sharing them cannot have what still reads groups.mpu.
        with pytest.raises(ValueError, match="MoE.*9081"):
            build_engine(tp_size=1, mpu=world.mpu, model=SimpleMoEModel(hidden_dim=8))

        inputs = torch.ones(1, 8, device=again.device)
        labels = torch.zeros(1, dtype=torch.long, device=again.device)
        loss = again(inputs, labels)
        again.backward(loss)
        again.step()

    def test_mesh_engine_guards_and_plain_dp_after_mesh(self):
        mesh_engine = build_engine(tp_size=1, mesh_param=(2, 2))
        kept_mesh = groups.mesh_device
        assert mesh_engine.dp_world_size == 2
        assert mesh_engine.sequence_parallel_size == 2
        with pytest.raises(NotImplementedError):
            mesh_engine.get_parallel_layout()

        # Same mesh layout reuses groups.mesh_device; incompatible mesh or explicit mpu raises.
        same_mesh = build_engine(tp_size=1, mesh_param=(2, 2))
        assert same_mesh.mesh_device is kept_mesh
        with pytest.raises(RuntimeError, match="mesh.*9081"):
            build_engine(tp_size=1, mesh_param=(dist.get_world_size(), 1))
        with pytest.raises(RuntimeError, match="mesh.*9081"):
            build_engine(tp_size=1, mpu=HalvesMPU())
        assert groups.mesh_device is kept_mesh

        # A plain DP engine without a mesh gets its own TP1 groups instead of inheriting the (2, 2) mesh.
        lr = 0.1
        plain = build_engine(tp_size=1, optimizer=lambda params: torch.optim.SGD(params, lr=lr))
        assert isinstance(plain.mpu, groups.TensorParallelGroups)
        assert not plain.mpu.process_wide
        assert plain.dp_world_size == dist.get_world_size()
        assert plain.sequence_parallel_size == 1
        assert groups.mesh_device is kept_mesh

        reference = SimpleModel(hidden_dim=8).to(plain.device)
        reference.load_state_dict(plain.module.state_dict())
        reference_opt = torch.optim.SGD(reference.parameters(), lr=lr)
        rank = dist.get_rank()
        x = torch.arange(dist.get_world_size() * 8, dtype=torch.float32,
                         device=plain.device).view(dist.get_world_size(), 8)
        y = torch.zeros(dist.get_world_size(), dtype=torch.long, device=plain.device)
        reference(x, y).backward()
        reference_opt.step()
        loss = plain(x[rank:rank + 1], y[rank:rank + 1])
        plain.backward(loss)
        plain.step()
        for actual, expected in zip(plain.module.parameters(), reference.parameters()):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_moe_or_sp_engine_blocks_conflicting_later_global_layouts(self):
        moe1 = build_engine(tp_size=1,
                            model=SimpleMoEModel(hidden_dim=8),
                            optimizer=lambda params: torch.optim.SGD(params, lr=0.1))
        with pytest.raises(ValueError, match="MoE.*9081"):
            build_engine(tp_size=2, model=SimpleMoEModel(hidden_dim=8))
        with pytest.raises(RuntimeError, match="9081"):
            build_engine(tp_size=1, mpu=HalvesMPU())
        assert moe1.dp_world_size == dist.get_world_size()

    def test_tp_model_init_is_scoped_to_its_model_and_rejects_partial_group(self):
        model1 = SimpleModel(hidden_dim=8)
        deepspeed.tp_model_init(model1, tp_size=2, dtype=torch.float32)
        first = build_engine(tp_size=2, model=model1)
        assert first.autotp_size() == 2

        # A subsequent plain engine without tp_model_init is not sharded at model1's tp_size.
        second = build_engine(tp_size=1)
        assert second.autotp_size() in (0, 1)
        assert second.dp_world_size == dist.get_world_size()

        # A subgroup covering only half the ranks returns NON_GROUP_MEMBER on peers; all ranks reject together.
        partial_group = dist.new_group(ranks=[0, 1])
        bad_model = SimpleModel(hidden_dim=8)
        deepspeed.tp_model_init(bad_model, tp_size=2, dtype=torch.float32, tp_group=partial_group)
        with pytest.raises(ValueError, match="tp_group size"):
            deepspeed.initialize(model=bad_model,
                                 model_parameters=bad_model.parameters(),
                                 config={"train_micro_batch_size_per_gpu": 1})

    def test_presharded_model_with_same_tp_size_but_different_ranks_raises(self):
        dp_groups = [dist.new_group(ranks=[0, 1]), dist.new_group(ranks=[2, 3])]
        tp_groups = [dist.new_group(ranks=[0, 2]), dist.new_group(ranks=[1, 3])]
        rank = dist.get_rank()
        alt_mpu = groups.TensorParallelGroups(dp_groups[rank // 2], tp_groups[rank % 2], process_wide=False)
        first = build_engine(tp_size=2, mpu=alt_mpu, shard=True)
        with pytest.raises(ValueError, match="tensor parallel group"):
            build_engine(tp_size=2, model=first.module)

    def test_explicit_mpu_keeps_its_groups_when_the_model_was_sharded_with_them(self):
        # An explicit mpu whose tensor parallel group matches the recorded one must not be replaced by the
        # recorded data parallel group: the engine would otherwise reduce gradients over another engine's ranks.
        from deepspeed.checkpoint.zero_affine import autotp_storage_affine_maps
        first = build_engine(tp_size=2, shard=True)
        recorded_tp = first.mpu.get_tensor_model_parallel_group()
        rank = dist.get_rank()
        # Single-rank DP groups keep the two TP2 replicas ([0, 1] and [2, 3]) independent instead of reducing
        # across first's [0, 2] and [1, 3] data parallel groups.
        single_dp = [dist.new_group(ranks=[r]) for r in range(dist.get_world_size())][rank]
        second = build_engine(tp_size=2,
                              mpu=ExplicitLayoutMPU(recorded_tp, single_dp),
                              model=first.module,
                              extra_config={
                                  "optimizer": {
                                      "type": "SGD",
                                      "params": {
                                          "lr": 0.1
                                      }
                                  },
                                  "zero_allow_untested_optimizer": True,
                              })
        assert second.mpu.get_tensor_model_parallel_group() is recorded_tp
        assert second.mpu.get_data_parallel_group() is single_dp
        assert second.dp_world_size == 1
        assert second.get_data_parallel_rank() == 0

        expected_holders = {0, 1} if rank < 2 else {2, 3}
        maps = autotp_storage_affine_maps(second.module)
        assert {r for r, pieces in maps["linears.0.weight"].pieces_by_rank.items() if pieces} == expected_holders

        scale = 1.0 if rank < 2 else 5.0
        inputs = torch.full((1, 8), scale, device=second.device)
        labels = torch.zeros(1, dtype=torch.long, device=second.device)
        loss = second(inputs, labels)
        second.backward(loss)
        second.step()

        shard = second.module.linears[0].weight.detach().clone()
        gathered = [torch.empty_like(shard) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, shard)
        assert not torch.allclose(gathered[0], gathered[2])

    def test_explicit_mpu_with_another_tp_group_or_size_raises(self):
        # The model keeps the shards of the recorded group; running on another tensor parallel group or size
        # would gather them from ranks that do not hold them.
        first = build_engine(tp_size=2, shard=True)
        rank = dist.get_rank()
        inputs = torch.full((1, 8), float(rank // 2 + 1), device=first.device)
        labels = torch.zeros(1, dtype=torch.long, device=first.device)
        expected = first(inputs, labels).detach()
        other_tp = [dist.new_group(ranks=[0, 2]), dist.new_group(ranks=[1, 3])][rank % 2]
        other_dp = [dist.new_group(ranks=[0, 1]), dist.new_group(ranks=[2, 3])][rank // 2]
        with pytest.raises(ValueError, match="tensor parallel group"):
            build_engine(tp_size=2, mpu=ExplicitLayoutMPU(other_tp, other_dp), model=first.module)
        # The rejected layout would compare inputs belonging to different DP replicas.
        torch.testing.assert_close(first(inputs, labels), expected)
        with pytest.raises(ValueError, match="tensor parallel size"):
            build_engine(tp_size=2, mpu=WorldMPU())

    def test_optional_tp_group_on_presharded_model(self):
        # Only rank 0 supplies the matching group. All ranks must issue the same validation collectives.
        first = build_engine(tp_size=2, shard=True)
        group = first.mpu.get_tensor_model_parallel_group() if dist.get_rank() == 0 else None
        deepspeed.tp_model_init(first.module, tp_size=2, dtype=torch.float32, tp_group=group)
        second = build_engine(tp_size=2, model=first.module)
        assert second.get_tensor_parallel_rank() == first.get_tensor_parallel_rank()
        assert second.module.linears[0].weight.shape == (4, 8)

    def test_zero3_inference_engine_populates_dp_process_group_for_rollout(self):
        from deepspeed.runtime.rollout.hybrid_engine_rollout import HybridEngineRollout
        build_engine(tp_size=2)
        rollout_engine = build_engine(tp_size=4, extra_config={"zero_optimization": {"stage": 3}})
        assert rollout_engine.optimizer.dp_process_group is rollout_engine.seq_data_parallel_group
        rollout = HybridEngineRollout.__new__(HybridEngineRollout)
        rollout.engine = rollout_engine
        assert rollout._zero3_work_remaining() is not None

    @pytest.mark.parametrize("target_tp_size", [2, 4])
    def test_unsharded_tp1_model_is_sharded_when_reused_by_autotp_engine(self, target_tp_size):
        # A plain TP1 engine after an AutoTP engine records TP1 groups on its unsharded model for zero_affine;
        # passing that unsharded model to a later AutoTP engine must still shard it over target_tp_size.
        from deepspeed.checkpoint.zero_affine import autotp_storage_affine_maps
        build_engine(tp_size=2)
        plain = build_engine(tp_size=1)
        assert not getattr(plain.module, "ds_autotp_parsed", False)

        sharded = build_engine(tp_size=target_tp_size, model=plain.module, shard=True)
        assert sharded.mpu.get_tensor_model_parallel_world_size() == target_tp_size
        assert sharded.module.linears[0].weight.shape[0] == 8 // target_tp_size
        maps = autotp_storage_affine_maps(sharded.module)
        assert not maps["linears.0.weight"].uncovered_offsets()

    def test_local_device_is_bound_before_validation_collectives(self, monkeypatch):
        from deepspeed.accelerator import get_accelerator
        accel = get_accelerator()
        bound_devices = []
        all_reduce_calls = []
        orig_set_device = accel.set_device
        orig_all_reduce = dist.all_reduce

        def record_set_device(device_index):
            bound_devices.append(device_index)
            return orig_set_device(device_index)

        def check_bound_before_all_reduce(*args, **kwargs):
            all_reduce_calls.append(True)
            assert int(os.environ["LOCAL_RANK"]) in bound_devices
            return orig_all_reduce(*args, **kwargs)

        monkeypatch.setattr(accel, "set_device", record_set_device)
        monkeypatch.setattr(dist, "all_reduce", check_bound_before_all_reduce)

        model = SimpleModel(hidden_dim=8)
        deepspeed.tp_model_init(model, tp_size=2, dtype=torch.float32)
        engine = build_engine(tp_size=2, model=model)
        assert engine.mpu.get_tensor_model_parallel_world_size() == 2
        assert all_reduce_calls

        bound_devices.clear()
        all_reduce_calls.clear()
        second = build_engine(tp_size=4)
        assert second.mpu.get_tensor_model_parallel_world_size() == 4
        assert all_reduce_calls

    def test_wrapped_sharded_model_is_not_double_sharded(self):
        # Wrapping an already-sharded AutoTP model (e.g. Sequential or an adapter wrapper) and initializing a
        # second engine at the same TP size must reuse its groups instead of sharding its layers a second time.
        first = build_engine(tp_size=2, shard=True)
        wrapped = torch.nn.Sequential(first.module)
        second = build_engine(tp_size=2, model=wrapped, shard=True)
        assert second.mpu.get_tensor_model_parallel_world_size() == 2
        assert first.module.linears[0].weight.shape[0] == 4

    def test_sharing_wrapped_explicit_mpu_preserves_dp_batch_size(self):
        # Sharing another engine's mpu that wrapped a caller-supplied explicit mpu must keep that mpu's DP world
        # size when computing train_batch_size, rather than reverting to the process world size.
        first = build_engine(tp_size=2, shard=True)
        recorded_tp = first.mpu.get_tensor_model_parallel_group()
        rank = dist.get_rank()
        single_dp = [dist.new_group(ranks=[r]) for r in range(dist.get_world_size())][rank]
        explicit_engine = build_engine(tp_size=2,
                                       mpu=ExplicitLayoutMPU(recorded_tp, single_dp),
                                       model=first.module,
                                       extra_config={"train_batch_size": 1})
        assert explicit_engine.train_batch_size() == 1
        shared = build_engine(tp_size=2, mpu=explicit_engine.mpu, extra_config={"train_batch_size": 1})
        assert shared.dp_world_size == 1
        assert shared.train_batch_size() == 1

    def test_plain_dp_engine_before_autotp_keeps_its_storage_maps(self):
        from deepspeed.checkpoint.zero_affine import autotp_storage_affine_maps
        plain = build_engine(tp_size=1)
        build_engine(tp_size=2, shard=True)
        maps = autotp_storage_affine_maps(plain.module)
        all_ranks = set(range(dist.get_world_size()))
        for param_map in maps.values():
            assert not param_map.uncovered_offsets()
            assert {rank for rank, pieces in param_map.pieces_by_rank.items() if pieces} == all_ranks

    def test_autotp_engine_after_a_tp1_moe_engine_does_not_publish_its_groups(self):
        # The MoE engine reads groups.mpu in its forward. TP2 groups published there made it drop and gather tokens
        # as if its ranks, which train on different inputs, were tensor parallel replicas.
        build_engine(tp_size=1,
                     model=SimpleMoEModel(hidden_dim=8),
                     optimizer=lambda params: torch.optim.SGD(params, lr=0.1))
        second = build_engine(tp_size=2)
        assert groups.mpu is None
        assert not second.mpu.process_wide

    @pytest.mark.parametrize("tp_ranks", [[[0, 1], [2, 3]], [[0, 2], [1, 3]]], ids=["sharded_ranks", "other_ranks"])
    def test_explicit_mpu_without_autotp_must_have_the_sharded_groups(self, tp_ranks):
        # Without AutoTP, only the shard size was checked: the broadcast over the mpu's data parallel group then
        # copied rank 0's shard onto rank 1.
        first = build_engine(tp_size=2, shard=True)
        rank = dist.get_rank()
        tp_group = [dist.new_group(ranks=ranks) for ranks in tp_ranks][[rank in ranks
                                                                        for ranks in tp_ranks].index(True)]
        dp_ranks = [[ranks[0] for ranks in tp_ranks], [ranks[1] for ranks in tp_ranks]]
        dp_group = [dist.new_group(ranks=ranks) for ranks in dp_ranks][[rank in ranks
                                                                        for ranks in dp_ranks].index(True)]
        shard = first.module.linears[0].weight.detach().clone()
        if tp_ranks == [[0, 1], [2, 3]]:
            build_engine(tp_size=1, mpu=ExplicitLayoutMPU(tp_group, dp_group), model=first.module)
        else:
            with pytest.raises(ValueError, match="tensor parallel group"):
                build_engine(tp_size=1, mpu=ExplicitLayoutMPU(tp_group, dp_group), model=first.module)
        assert torch.equal(first.module.linears[0].weight, shard)

    def test_submodules_sharded_over_different_groups_on_some_ranks_raise_on_all(self):
        # Only ranks 2 and 3 see two different groups. They raised alone, and ranks 0 and 1 waited for them.
        from deepspeed.module_inject.layers import LinearLayer
        first = build_engine(tp_size=2, shard=True)
        rank = dist.get_rank()
        other_groups = [dist.new_group(ranks=[1, 2]), dist.new_group(ranks=[0, 3])]
        group = first.mpu.get_tensor_model_parallel_group() if rank < 2 else other_groups[rank - 2]
        layer = LinearLayer(torch.nn.Linear(8, 8), group)
        with pytest.raises(ValueError, match="tensor parallel group"):
            build_engine(tp_size=2, model=torch.nn.Sequential(first.module, layer))

    def test_tp_model_init_records_of_submodules_must_agree(self):
        # The first record found was used, so the TP4 submodule was sharded at TP2.
        model = torch.nn.Sequential(SimpleModel(hidden_dim=8), SimpleModel(hidden_dim=8))
        deepspeed.tp_model_init(model[0], tp_size=2, dtype=torch.float32)
        deepspeed.tp_model_init(model[1], tp_size=4, dtype=torch.float32)
        with pytest.raises(ValueError, match="conflicting tp_model_init"):
            build_engine(tp_size=1, model=model)

    def test_tp_model_init_on_some_ranks_raises_on_all(self):
        # The ranks with a record waited in a collective for the ranks without one.
        model = SimpleModel(hidden_dim=8)
        if dist.get_rank() < 2:
            deepspeed.tp_model_init(model, tp_size=2, dtype=torch.float32)
        with pytest.raises(ValueError, match="some ranks"):
            build_engine(tp_size=1, model=model)

    @pytest.mark.parametrize("autotp_size", [1, 2])
    def test_independent_replicas_cannot_save_to_the_same_files(self, tmpdir, autotp_size):
        from deepspeed.checkpoint.zero_affine import autotp_storage_affine_maps
        # With single-rank data parallel groups, ranks 0 and 2 are both data parallel rank 0 of tensor parallel
        # rank 0, and both wrote mp_rank_00_model_states.pt.
        first = build_engine(tp_size=2, shard=True)
        single_dp = [dist.new_group(ranks=[r]) for r in range(dist.get_world_size())][dist.get_rank()]
        second = build_engine(tp_size=autotp_size,
                              mpu=ExplicitLayoutMPU(first.mpu.get_tensor_model_parallel_group(), single_dp),
                              model=first.module)
        # Only the most recent engine's replica can supply the shard unless the caller selects another DP group.
        maps = autotp_storage_affine_maps(second.module)
        expected = {0, 1} if dist.get_rank() < 2 else {2, 3}
        assert set(maps["linears.0.weight"].pieces_by_rank) == expected
        original = autotp_storage_affine_maps(first.module, dp_group=first.data_parallel_group)
        assert set(original["linears.0.weight"].pieces_by_rank) == set(range(dist.get_world_size()))
        with pytest.raises(RuntimeError, match="overwrite"):
            second.save_checkpoint(str(tmpdir))
        assert not os.path.exists(os.path.join(str(tmpdir), "global_step0"))

    def test_tp_model_init_settings_stay_out_of_the_callers_config(self):
        # The merged settings were written into the caller's dict, so a later model built from it was sharded too.
        model = SimpleModel(hidden_dim=8)
        deepspeed.tp_model_init(model, tp_size=2, dtype=torch.float32)
        config = {"train_micro_batch_size_per_gpu": 1, "tensor_parallel": {"partition_config": PARTITION_CONFIG}}
        deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
        plain_model = SimpleModel(hidden_dim=8)
        plain, _, _, _ = deepspeed.initialize(model=plain_model,
                                              model_parameters=plain_model.parameters(),
                                              config=config)
        assert plain.autotp_size() == 0
        assert config == {
            "train_micro_batch_size_per_gpu": 1,
            "tensor_parallel": {
                "partition_config": PARTITION_CONFIG
            }
        }

    def test_unsharded_tensor_parallel_layer_follows_the_partition_rules(self):
        # A TP1 layer, such as LinearLayer.from_weights builds, holds the full weight; it was left whole in the
        # TP2 model.
        from deepspeed.module_inject.layers import LinearLayer
        model = SimpleModel(hidden_dim=8)
        full = model.linears[0]
        model.linears[0] = LinearLayer.from_weights(weight=full.weight.data, bias=full.bias.data)
        engine = build_engine(tp_size=2, model=model, shard=True)
        assert engine.module.linears[0].weight.shape == (4, 8)

    @pytest.mark.parametrize("tp_size", [1, 2])
    def test_engine_models_can_be_deep_copied(self, tp_size):
        # The engine kept process groups on the model, which deepcopy (an EMA copy, for example) cannot copy.
        engine = build_engine(tp_size=tp_size)
        copied = copy.deepcopy(engine.module)
        for actual, expected in zip(copied.parameters(), engine.module.parameters()):
            assert torch.equal(actual, expected)

    def test_model_given_a_tp_model_init_group_can_be_deep_copied(self):
        # tp_model_init recorded its process group on the model.
        tp_groups = [dist.new_group(ranks=ranks) for ranks in ([0, 1], [2, 3])]
        model = SimpleModel(hidden_dim=8)
        deepspeed.tp_model_init(model, tp_size=2, dtype=torch.float32, tp_group=tp_groups[dist.get_rank() // 2])
        copy.deepcopy(model)

    def test_tp_model_init_sizes_must_agree_across_ranks(self):
        # Every rank had a record, so the presence check passed while ranks built groups of different sizes.
        model = SimpleModel(hidden_dim=8)
        deepspeed.tp_model_init(model, tp_size=2 if dist.get_rank() < 2 else 4, dtype=torch.float32)
        with pytest.raises(ValueError, match="different tp_size"):
            deepspeed.initialize(model=model,
                                 model_parameters=model.parameters(),
                                 config={"train_micro_batch_size_per_gpu": 1})

    @pytest.mark.parametrize("mismatch", ["record", "fp16", "tp_dtype"])
    def test_tp_model_init_dtype_mismatch_raises_on_all_ranks(self, mismatch):
        # A rank that rejects the dtype locally would leave its peers waiting in group creation.
        model = SimpleModel(hidden_dim=8)
        rank_zero = dist.get_rank() == 0
        dtype = torch.float32 if rank_zero and mismatch == "record" else torch.bfloat16
        deepspeed.tp_model_init(model, tp_size=2, dtype=dtype)
        config = {"train_micro_batch_size_per_gpu": 1}
        if rank_zero and mismatch == "fp16":
            config["fp16"] = {"enabled": True}
        if rank_zero and mismatch == "tp_dtype":
            config["tensor_parallel"] = {"dtype": "fp32"}
        with pytest.raises(ValueError, match="dtype"):
            deepspeed.initialize(model=model, config=config)

    @pytest.mark.parametrize("field", ["autotp_size", "tp_size", "tp_group"])
    def test_tp_model_init_config_conflict_raises_on_all_ranks(self, field):
        model = SimpleModel(hidden_dim=8)
        tp_group = dist.get_world_group() if field == "tp_group" else None
        deepspeed.tp_model_init(model, tp_size=4, dtype=torch.float32, tp_group=tp_group)
        other_group = dist.new_group(ranks=[0]) if field == "tp_group" else None
        tp_config = {}
        if dist.get_rank() == 0:
            if field == "autotp_size":
                tp_config["autotp_size"] = 2
            else:
                tp_config["tp"] = {field: other_group if field == "tp_group" else 2}
        with pytest.raises(ValueError, match="tensor_parallel"):
            deepspeed.initialize(model=model,
                                 config={
                                     "train_micro_batch_size_per_gpu": 1,
                                     "tensor_parallel": tp_config
                                 })

    def test_storage_maps_of_a_wrapped_model_use_its_engines_groups(self):
        # The wrapper hid the engine's own TP4 group, so the maps used the earlier engine's process-wide TP2 layout.
        from deepspeed.checkpoint.zero_affine import autotp_storage_affine_maps
        build_engine(tp_size=2)
        second = build_engine(tp_size=4)
        assert not second.mpu.process_wide
        maps = autotp_storage_affine_maps(torch.nn.Sequential(second.module))
        for param_map in maps.values():
            holders = {rank for rank, pieces in param_map.pieces_by_rank.items() if pieces}
            assert holders == set(range(dist.get_world_size()))

    def test_storage_maps_use_the_given_data_parallel_group(self):
        # ZeRO-1 recorded its data parallel group on the parameters, which took precedence over the given one.
        from deepspeed.checkpoint.zero_affine import autotp_storage_affine_maps
        engine = build_engine(tp_size=1,
                              optimizer=lambda params: torch.optim.SGD(params, lr=0.1),
                              extra_config={
                                  "zero_allow_untested_optimizer": True,
                                  "zero_optimization": {
                                      "stage": 1
                                  }
                              })
        half = dist.get_world_size() // 2
        halves = [list(range(0, half)), list(range(half, dist.get_world_size()))]
        half_group = [dist.new_group(ranks=ranks) for ranks in halves][dist.get_rank() // half]
        maps = autotp_storage_affine_maps(engine.module, dp_group=half_group)
        for param_map in maps.values():
            holders = {rank for rank, pieces in param_map.pieces_by_rank.items() if pieces}
            assert holders == set(halves[dist.get_rank() // half])

    def test_rejected_engine_restores_the_init_context_and_autotp_mode(self):
        # initialize suspended zero.Init and switched AutoTP to training mode before rejecting the engine.
        from deepspeed.module_inject.layers import is_autotp_training_mode
        build_engine(tp_size=1, mpu=HalvesMPU())
        moe_model = SimpleMoEModel(hidden_dim=8)
        with deepspeed.zero.Init():
            with pytest.raises(ValueError, match="MoE.*9081"):
                build_engine(tp_size=2, model=moe_model)
            created_after = torch.nn.Linear(4, 4)
        assert hasattr(created_after.weight, "ds_id")
        assert not is_autotp_training_mode()


class MLP(torch.nn.Module):

    def __init__(self, hidden_dim):
        super().__init__()
        self.up = torch.nn.Linear(hidden_dim, 4 * hidden_dim)
        self.down = torch.nn.Linear(4 * hidden_dim, hidden_dim)
        self.loss = torch.nn.CrossEntropyLoss()

    def forward(self, x, y):
        return self.loss(self.down(torch.relu(self.up(x))), y)


MLP_PARTITION_CONFIG = {
    "use_default_specs":
    False,
    "layer_specs": [
        {
            "patterns": [".*up\\.weight$"],
            "partition_type": "column",
        },
        {
            "patterns": [".*down\\.weight$"],
            "partition_type": "row",
        },
    ],
}


class TestAutoTPEnginesWithDifferentTPSizesTrain(DistributedTest):
    world_size = 4
    reuse_dist_env = False

    @pytest.mark.parametrize("zero_stage", [0, 1, 2, 3])
    @pytest.mark.parametrize("tp_sizes", [(1, 2), (2, 4), (4, 2)])
    def test_each_engine_matches_an_unsharded_model(self, tp_sizes, zero_stage):
        hidden_dim, lr, clip = 8, 1e-2, 0.1
        global_batch = 2 * dist.get_world_size()
        torch.manual_seed(0)
        reference = MLP(hidden_dim)
        engines = []
        for tp_size in tp_sizes:
            config = {
                "train_micro_batch_size_per_gpu": global_batch * tp_size // dist.get_world_size(),
                "gradient_clipping": clip,
                "optimizer": {
                    "type": "Adam",
                    "params": {
                        "lr": lr,
                        "torch_adam": True
                    }
                },
                "zero_optimization": {
                    "stage": zero_stage
                },
            }
            if tp_size > 1:
                config["tensor_parallel"] = {"autotp_size": tp_size, "partition_config": MLP_PARTITION_CONFIG}
            model = copy.deepcopy(reference)
            engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config)
            engines.append(engine)

        for engine, tp_size in zip(engines, tp_sizes):
            # A process-wide lookup would describe the first engine for both layouts.
            layout = engine.get_parallel_layout()
            rank = dist.get_rank()
            dp_rank, tp_rank = divmod(rank, tp_size)
            assert layout.dp.rank == dp_rank
            assert layout.tp.rank == tp_rank
            assert layout.dp.world_size == dist.get_world_size() // tp_size
            assert layout.tp.world_size == tp_size
            assert layout.dp.ranks == tuple(range(tp_rank, dist.get_world_size(), tp_size))
            assert layout.tp.ranks == tuple(range(dp_rank * tp_size, (dp_rank + 1) * tp_size))
            if tp_size > 1:
                assert engine.mpu.get_tensor_model_parallel_world_size() == tp_size
            else:
                assert engine.get_tensor_parallel_rank() == 0
                assert engine.get_model_parallel_rank() == 0
            # ZeRO-3 partitions the TP shard further; ds_shape is the shard it partitions.
            up_shape = getattr(engine.module.up.weight, "ds_shape", engine.module.up.weight.shape)
            down_shape = getattr(engine.module.down.weight, "ds_shape", engine.module.down.weight.shape)
            assert up_shape[0] == 4 * hidden_dim // tp_size
            assert down_shape[1] == 4 * hidden_dim // tp_size

        device = engines[0].device
        reference = reference.to(device)
        reference_optimizer = torch.optim.Adam(reference.parameters(), lr=lr)
        generator = torch.Generator().manual_seed(1)
        for _ in range(4):
            # Each data parallel rank gets its own part of the batch, so a wrong data parallel group shows up as
            # a different update.
            x = torch.randn(global_batch, hidden_dim, generator=generator).to(device)
            y = torch.randint(0, hidden_dim, (global_batch, ), generator=generator).to(device)
            for engine in engines:
                dp_size, dp_rank = engine.dp_world_size, engine.get_data_parallel_rank()
                part = slice(dp_rank * global_batch // dp_size, (dp_rank + 1) * global_batch // dp_size)
                with torch.no_grad():
                    expected_loss = reference(x[part], y[part])
                loss = engine(x[part], y[part])
                torch.testing.assert_close(loss, expected_loss, rtol=1e-4, atol=1e-5)
                engine.backward(loss)
                engine.step()
            reference_optimizer.zero_grad()
            reference(x, y).backward()
            torch.nn.utils.clip_grad_norm_(reference.parameters(), clip)
            reference_optimizer.step()

        x = torch.randn(global_batch, hidden_dim, generator=generator).to(device)
        y = torch.randint(0, hidden_dim, (global_batch, ), generator=generator).to(device)
        for engine in engines:
            dp_size, dp_rank = engine.dp_world_size, engine.get_data_parallel_rank()
            part = slice(dp_rank * global_batch // dp_size, (dp_rank + 1) * global_batch // dp_size)
            with torch.no_grad():
                torch.testing.assert_close(engine(x[part], y[part]), reference(x[part], y[part]), rtol=1e-4, atol=1e-5)
