# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Cross-stage universal checkpoint loads, in the v1 functional subtree the Modal GPU merge-queue suite selects.

The four ZeRO-1/2 <-> ZeRO-3 directions, resuming a pre-first-step checkpoint, a TP2 x PP2 pipeline run
resumed as ZeRO-3, and the mismatched or damaged checkpoints the loaders reject.
"""

import copy
import glob
import os
import re
import shutil
import traceback
from types import SimpleNamespace

import pytest
import torch

import deepspeed
import deepspeed.comm as dist
from deepspeed.checkpoint import UNIVERSAL_CHECKPOINT_INFO
from deepspeed.checkpoint.affine import AFFINE_MAP_FORMAT_VERSION, contiguous_split_map, replicated_map
from deepspeed.checkpoint.constants import (AFFINE_MAP, AFFINE_MAP_PARAMS, AFFINE_MAP_VERSION, OPTIMIZER_STATE_DICT,
                                            ORIGINAL_VOCAB_SIZE, PARAMETER_WITH_ROW_PARALLELISM_PATTERNS,
                                            PARAM_GROUP_PARAM_NAMES, TP_REPLICATED_PARAMETER_PATTERNS,
                                            VOCABULARY_PARAMETER_PATTERNS, ZERO3_SUB_GROUP_PARAMS)
from deepspeed.checkpoint.ds_to_universal import main as convert_to_universal
from deepspeed.checkpoint.universal_checkpoint import (_shape_flat_universal_state, match_universal_param_groups,
                                                       merge_scheduler_states, restore_universal_scheduler_order)
from deepspeed.pipe import PipelineModule
from deepspeed.runtime.pipe.topology import PipeModelDataParallelTopology
from deepspeed.runtime.zero.utils import ZeRORuntimeException
from deepspeed.utils import groups, safe_get_full_fp32_param, safe_get_full_optimizer_state

from unit.common import DistributedTest
from unit.simple_model import SimpleModel, random_dataloader

CP_TAG = "test_tag"


def _train(engine, hidden_dim, steps):
    data_loader = random_dataloader(model=engine,
                                    total_samples=steps,
                                    hidden_dim=hidden_dim,
                                    device=engine.device,
                                    dtype=torch.float32)
    for batch in data_loader:
        loss = engine(batch[0], batch[1])
        engine.backward(loss)
        engine.step()


class _CopyToTensorParallel(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x

    @staticmethod
    def backward(ctx, grad):
        grad = grad.clone()
        dist.all_reduce(grad, group=ctx.group)
        return grad, None


class _ReduceFromTensorParallel(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, group):
        x = x.clone()
        dist.all_reduce(x, group=group)
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class _ColumnParallelLinear(torch.nn.Module):
    """Megatron's column-parallel linear: this rank keeps a block of output rows of weight and bias."""

    def __init__(self, full, tp_rank, tp_size):
        super().__init__()
        self.weight = torch.nn.Parameter(full.weight.detach().chunk(tp_size, dim=0)[tp_rank].clone())
        self.bias = torch.nn.Parameter(full.bias.detach().chunk(tp_size, dim=0)[tp_rank].clone())
        # A persistent buffer that differs between TP ranks, as a rank-local statistic would.
        self.register_buffer("tp_marker", torch.tensor(float(tp_rank)))
        self.group = None

    def forward(self, x):
        return torch.nn.functional.gelu(
            torch.nn.functional.linear(_CopyToTensorParallel.apply(x, self.group), self.weight, self.bias))


class _RowParallelLinear(torch.nn.Module):
    """Megatron's row-parallel linear: a block of weight columns, the bias replicated and added after the sum."""

    def __init__(self, full, tp_rank, tp_size):
        super().__init__()
        self.weight = torch.nn.Parameter(full.weight.detach().chunk(tp_size, dim=1)[tp_rank].clone())
        self.bias = torch.nn.Parameter(full.bias.detach().clone())
        self.group = None

    def forward(self, x):
        return _ReduceFromTensorParallel.apply(torch.nn.functional.linear(x, self.weight), self.group) + self.bias


class _ResidualBatchNorm(torch.nn.Module):
    """BatchNorm cancels any per-feature constant, which would leave the bias before it with only rounding noise for
    a gradient; adding the input back keeps that gradient real. That noise still passes through BatchNorm's gain
    1 / sqrt(var + eps), and a feature's variance over a micro-batch of two samples can drop to ~1e-9, so eps caps
    the gain at ~32 to keep the comparison with the pipeline run from depending on the CPU's kernels."""

    def __init__(self, hidden):
        super().__init__()
        self.norm = torch.nn.BatchNorm1d(hidden, affine=False, eps=1e-3)

    def forward(self, x):
        return x + self.norm(x)


class _DenseStack(torch.nn.Module):
    """The same layers unsharded, named as PipelineModule names them, for the ZeRO-3 target."""

    def __init__(self, layers):
        super().__init__()
        for i, layer in enumerate(layers):
            self.add_module(str(i), layer)

    def forward(self, x, y):
        for i, layer in enumerate(self.children()):
            x = layer(x)
            if i % 2 == 0 and isinstance(layer, torch.nn.Linear):
                x = torch.nn.functional.gelu(x)
        return torch.nn.functional.mse_loss(x, y)


class _CustomLambdaLR(torch.optim.lr_scheduler.LambdaLR):
    pass


class TestUniversalCheckpointDivergentGroupSteps(DistributedTest):
    """Every target sub-group restores its OWN group's step, not the first group's step broadcast to all.

    A multi-task model (MT-DNN style) can carry two optimizer groups whose steps have diverged: the shared
    trunk trained for more steps than a per-task head. Resuming must keep each group's own step. A loader
    that seeds every sub-group with one shared step instead moves the lagging group to the wrong counter. The
    checkpoint's per-group steps are made to diverge directly (the scalar group's step is lowered by one),
    which isolates the exact contract under test: read each group's own step, not the first group's. The target
    lists its groups in the other order, so each must also find its own settings by parameter name.
    """
    world_size = 2

    @pytest.mark.parametrize("scheduler", ["lambda", "one_cycle", "sequential", "custom"])
    @pytest.mark.parametrize("source_stage", [1, 2])
    def test_steps_restore_per_group(self, tmpdir, source_stage, scheduler):
        hidden = 4
        target_stage = 3  # the ZeRO-3 target is where one shared step was broadcast to every sub-group

        class _TrunkScalar(torch.nn.Module):
            """A shared trunk (group 0) and a trainable scalar scale (group 1)."""

            def __init__(self, hidden):
                super().__init__()
                self.trunk = torch.nn.Parameter(torch.randn(hidden, hidden) * 0.1)
                self.head = torch.nn.Parameter(torch.tensor(0.1))

            def forward(self, x, y):
                return torch.nn.functional.mse_loss(torch.nn.functional.relu(x @ self.trunk) * self.head, y)

        def _config(stage, load_universal=False):
            cfg = {
                "train_batch_size": 4,
                "zero_optimization": {
                    "stage": stage,
                },
            }
            if load_universal:
                cfg["checkpoint"] = {"load_universal": True}
            return cfg

        steps = 3

        def build(load_universal=False):
            torch.manual_seed(0)
            model = _TrunkScalar(hidden)
            # Trunk in one group, scalar in its own: two groups with independent step counters and their own
            # settings. The target starts from other settings, in the other order, so a positional pairing would
            # give each group the other's settings.
            param_groups = [{
                "params": [model.trunk],
                "lr": 1.0 if load_universal else 0.01,
                "weight_decay": 0.5 if load_universal else 0.02,
            }, {
                "params": [model.head],
                "lr": 1.0 if load_universal else 0.05,
                "weight_decay": 0.5 if load_universal else 0.0,
            }]
            if load_universal:
                param_groups.reverse()
            return model, param_groups

        def state_steps(engine):
            """(scalar step, trunk steps) read off the restored fp32 state buffers, identified by numel:
            the scalar is the lone numel==1 buffer, the trunk sub-groups are the larger ones."""
            scalar = None
            trunk = []
            for buffer, state in engine.optimizer.optimizer.state.items():
                if "step" not in state:
                    continue
                if buffer.numel() == 1:
                    scalar = int(state["step"])
                else:
                    trunk.append(int(state["step"]))
            return scalar, trunk

        generator = torch.Generator().manual_seed(1)
        data = [torch.randn(2, hidden, generator=generator) for _ in range(steps)]

        def schedule(optimizer):
            if scheduler == "lambda":
                # Constant through the source's steps, halved on the first step after the load.
                return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 if step <= steps else 0.5)
            if scheduler == "custom":
                # A scheduler of the user's own, whose per-group state the load cannot know.
                return _CustomLambdaLR(optimizer, lambda step: 1.0)
            if scheduler == "sequential":
                # The schedulers it combines keep their own per-group base rates; the next step after the load
                # switches to the second, which sets the rates from its own.
                return torch.optim.lr_scheduler.SequentialLR(optimizer, [
                    torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.5, total_iters=steps + 1),
                    torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
                ],
                                                             milestones=[steps + 1])
            # Per-group peaks, and a state that also holds lists that are not per group (its phases).
            return torch.optim.lr_scheduler.OneCycleLR(optimizer,
                                                       max_lr=[group["lr"] for group in optimizer.param_groups],
                                                       total_steps=2 * steps)

        def reference_lrs(scheduler_steps):
            """The rates of the source's groups after ``scheduler_steps`` steps, in the target's (reversed) order."""
            _, param_groups = build()
            optimizer = torch.optim.AdamW(param_groups)
            reference = schedule(optimizer)
            for _ in range(scheduler_steps):
                optimizer.step()
                reference.step()
            return [group["lr"] for group in reversed(optimizer.param_groups)]

        model, param_groups = build()
        engine, _, _, _ = deepspeed.initialize(model=model,
                                               optimizer=torch.optim.AdamW(param_groups),
                                               lr_scheduler=schedule,
                                               config_params=_config(source_stage))
        data = [t.to(engine.device) for t in data]
        for batch in data:
            loss = engine(batch, batch)
            engine.backward(loss)
            engine.step()
        universal_tag = _save_as_universal(engine, tmpdir)

        # Diverge the two groups' steps: lower only the scalar group's saved step by one, so the source
        # checkpoint genuinely carries [steps, steps - 1] instead of [steps, steps].
        if dist.get_rank() == 0:
            head_step = os.path.join(tmpdir, universal_tag, "zero", "head", "step.pt")
            assert os.path.isfile(head_step), "expected per-parameter step.pt for the scalar group"
            torch.save(torch.tensor(float(steps - 1), dtype=torch.float32), head_step)
        dist.barrier()

        model, param_groups = build(load_universal=True)
        engine, _, _, _ = deepspeed.initialize(model=model,
                                               optimizer=torch.optim.AdamW(param_groups),
                                               lr_scheduler=schedule,
                                               config_params=_config(target_stage, load_universal=True))
        if scheduler == "custom":
            with pytest.raises(ValueError, match="load_lr_scheduler_states=False"):
                engine.load_checkpoint(tmpdir, tag=universal_tag)
            engine.destroy()
            return
        engine.load_checkpoint(tmpdir, tag=universal_tag)

        # The two groups must restore different steps: trunk at its own, scalar at the lowered one. A bug that
        # broadcasts a single step to every sub-group would give the scalar the trunk's step instead.
        scalar_step, trunk_steps = state_steps(engine)
        assert scalar_step is not None, "scalar group's state was not restored"
        assert scalar_step == steps - 1, f"scalar group restored step {scalar_step}, expected {steps - 1}"
        assert trunk_steps and set(trunk_steps) == {steps}, f"trunk group steps {trunk_steps}"
        # Group settings follow parameter membership too: target group 0 holds head, group 1 holds trunk.
        assert engine.optimizer.param_groups[0]["weight_decay"] == 0.0
        assert engine.optimizer.param_groups[1]["weight_decay"] == 0.02
        assert [group["lr"] for group in engine.optimizer.param_groups] == pytest.approx(reference_lrs(steps))
        # The scheduler's per-group state follows the groups too, and only that.
        engine.lr_scheduler.step()
        lrs = [group["lr"] for group in engine.optimizer.param_groups]
        assert lrs == pytest.approx(reference_lrs(steps + 1)), (lrs, engine.lr_scheduler.state_dict())
        engine.destroy()


class TestUniversalCheckpointDivergentGroupStepsZeRO3Source(DistributedTest):
    """A ZeRO-3 source's per-group steps reach a ZeRO-1/2 target by parameter name, not by position.

    Same contract as TestUniversalCheckpointDivergentGroupSteps, but the source is ZeRO-3, whose steps live
    in the global optimizer state keyed by fp32 sub-group. The target's parameter groups are ordered the
    other way round, so a positional or first-found lookup gives the scalar group the trunk's step. The
    converter's sub-group name record (ZERO3_SUB_GROUP_PARAMS) is what lets the loader match by name.
    """
    world_size = 2

    @pytest.mark.parametrize("target_stage", [1, 2])
    def test_steps_restore_per_group(self, tmpdir, target_stage):
        hidden = 4
        steps = 3

        class _TrunkScalar(torch.nn.Module):
            """A shared trunk (group 0) and a trainable scalar scale (group 1)."""

            def __init__(self, hidden):
                super().__init__()
                self.trunk = torch.nn.Parameter(torch.randn(hidden, hidden) * 0.1)
                self.head = torch.nn.Parameter(torch.tensor(0.1))

            def forward(self, x, y):
                return torch.nn.functional.mse_loss(torch.nn.functional.relu(x @ self.trunk) * self.head, y)

        def _config(stage, load_universal=False):
            # A small sub_group_size keeps the trunk and the scalar in separate fp32 sub-groups, so the
            # source's two parameter groups carry independent steps.
            cfg = {
                "train_batch_size": 4,
                "zero_optimization": {
                    "stage": stage,
                    "sub_group_size": 8,
                },
            }
            if load_universal:
                cfg["checkpoint"] = {"load_universal": True}
            return cfg

        def group_steps(engine, group_id):
            """The steps restored on this rank for one target optimizer group. ZeRO-1/2 pads the scalar's
            group and partitions it over the DP ranks, so a rank holding only padding has no state for it."""
            inner = engine.optimizer.optimizer
            return [
                int(inner.state[param]["step"]) for param in inner.param_groups[group_id]["params"]
                if "step" in inner.state.get(param, {})
            ]

        def steps_on_all_ranks(engine, group_id):
            gathered = [None] * dist.get_world_size()
            dist.all_gather_object(gathered, group_steps(engine, group_id))
            return [step for steps in gathered for step in steps]

        def build(stage, load_universal, reverse_groups=False):
            torch.manual_seed(0)
            model = _TrunkScalar(hidden)
            model_groups = [
                {
                    "params": [model.trunk],
                    "lr": 1.0 if load_universal else 0.01,
                    "weight_decay": 0.5 if load_universal else 0.02,
                },
                {
                    "params": [model.head],
                    "lr": 1.0 if load_universal else 0.05,
                    "weight_decay": 0.5 if load_universal else 0.0,
                },
            ]
            if reverse_groups:
                model_groups = [model_groups[1], model_groups[0]]

            def schedule(optimizer):
                # Constant through the source's steps, halved on the first step after the load.
                return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 if step <= steps else 0.5)

            engine, _, _, _ = deepspeed.initialize(model=model,
                                                   optimizer=torch.optim.AdamW(model_groups),
                                                   lr_scheduler=schedule,
                                                   config_params=_config(stage, load_universal))
            return engine

        source = build(3, load_universal=False)
        generator = torch.Generator().manual_seed(1)
        data = [torch.randn(2, hidden, generator=generator) for _ in range(steps)]
        data = [t.to(source.device) for t in data]
        for batch in data:
            loss = source(batch, batch)
            source.backward(loss)
            source.step()
        universal_tag = _save_as_universal(source, tmpdir)

        # Diverge the two groups' steps: lower only the scalar group's saved step by one, so the source
        # checkpoint genuinely carries [steps, steps - 1]. The sub-group holding the scalar is found
        # through the converter's name record, which is also what the loader is supposed to use.
        if dist.get_rank() == 0:
            opt_path = os.path.join(tmpdir, universal_tag, "zero", "optimizer_state.pt")
            sd = torch.load(opt_path, map_location=torch.device('cpu'), weights_only=False)
            state = sd[OPTIMIZER_STATE_DICT]["state"]
            sub_group_params = sd.get(ZERO3_SUB_GROUP_PARAMS)
            assert sub_group_params is not None, "converter did not record the sub-group parameter names"
            head_id = next(sgid for sgid, names in sub_group_params.items() if "head" in names)
            state[head_id]["step"] = torch.tensor(float(steps - 1), dtype=torch.float32)
            torch.save(sd, opt_path)
        dist.barrier()

        # The target's groups are ordered the other way round, so a positional lookup pairs group 0 with
        # the source's scalar sub-group.
        target = build(target_stage, load_universal=True, reverse_groups=True)
        target.load_checkpoint(tmpdir, tag=universal_tag)

        # Target group 0 holds the scalar head, group 1 the trunk.
        head_steps = steps_on_all_ranks(target, 0)
        trunk_steps = steps_on_all_ranks(target, 1)
        assert head_steps and set(head_steps) == {steps - 1}, f"scalar group steps {head_steps}"
        assert trunk_steps and set(trunk_steps) == {steps}, f"trunk group steps {trunk_steps}"
        # Group settings must follow parameter membership too: target group 0 holds head, group 1 holds trunk.
        assert target.optimizer.param_groups[0]["lr"] == 0.05
        assert target.optimizer.param_groups[0]["weight_decay"] == 0.0
        assert target.optimizer.param_groups[1]["lr"] == 0.01
        assert target.optimizer.param_groups[1]["weight_decay"] == 0.02
        # The scheduler's per-group base learning rates follow the groups too.
        target.lr_scheduler.step()
        lrs = [group["lr"] for group in target.optimizer.param_groups]
        assert lrs == [0.025, 0.005], (lrs, target.lr_scheduler.state_dict())
        target.destroy()


class TestUniversalCheckpointPipelineToZeRO3(DistributedTest):
    """A TP2 x PP2 run under ZeRO-1, the most a pipeline engine allows, resumed as ZeRO-3 over 4 data-parallel ranks.

    Each stage's optimizer has its own learning rate, and the last stage ends in a BatchNorm, whose running
    statistics live only in the pipeline's layer files.
    """
    world_size = 4

    # The source describes its TP shards either with the Megatron name patterns or with affine maps, as AutoTP does.
    @pytest.mark.parametrize("shard_info", ["patterns", "affine_maps"])
    def test_load(self, tmpdir, shard_info):
        hidden, tp, steps_before_save, steps_after_load = 8, 2, 2, 3
        dims = [(hidden, 2 * hidden), (2 * hidden, hidden)] * 2
        row_weight, row_bias = r"^[13]\.weight$", r"^[13]\.bias$"

        stage_lrs = [0.01, 0.02]

        def full_layers():
            torch.manual_seed(0)
            return [torch.nn.Linear(i, o) for i, o in dims] + [_ResidualBatchNorm(hidden)]

        # Two micro-batches per step: the source accumulates both, the target's 4 ranks see each twice. A
        # micro-batch holds two samples, for BatchNorm's batch statistics.
        generator = torch.Generator().manual_seed(1)
        batches = [(torch.randn(2, hidden, generator=generator), torch.randn(2, hidden, generator=generator))
                   for _ in range(2 * (steps_before_save + steps_after_load) + 1)]
        eval_batch = batches.pop()

        topology = PipeModelDataParallelTopology(num_pp=2, num_mp=tp, num_dp=1)
        coord = topology.get_coord(dist.get_rank())
        tp_rank = coord.model
        layers = [(_ColumnParallelLinear if i % 2 == 0 else _RowParallelLinear)(full, tp_rank, tp)
                  for i, full in enumerate(full_layers()[:len(dims)])]
        layers.append(full_layers()[-1])
        # Balancing parameters ends the first stage after a row-parallel layer. The pipeline engine sends activations
        # assuming every TP rank holds the same tensor, which a column-parallel output is not.
        model = PipelineModule(layers=layers,
                               topology=topology,
                               loss_fn=torch.nn.MSELoss(),
                               partition_method="parameters")
        for layer in layers[:len(dims)]:
            layer.group = model._grid.get_slice_parallel_group()
        config = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": 2,
            "gradient_clipping": 0.0,
            "zero_optimization": {
                "stage": 1
            },
            "pipeline": {
                "activation_checkpoint_interval": 0
            },
        }

        def schedule(optimizer):
            # Each stage's scheduler holds only its own group's base rate, from which it sets that group's rate at
            # every step, so the target must get every stage's base rate, each for its own group.
            return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)

        source, _, _, _ = deepspeed.initialize(config=config,
                                               model=model,
                                               optimizer=torch.optim.Adam(model.parameters(),
                                                                          lr=stage_lrs[coord.pipe]),
                                               lr_scheduler=schedule)
        device = source.device
        loader = iter([(x.to(device), y.to(device)) for x, y in batches])
        for _ in range(steps_before_save):
            source.train_batch(data_iter=loader)

        def whole_source_states():
            # Each rank holds one TP block of its stage's parameters; put the whole tensors together.
            local = {name: [s.cpu() for s in states] for name, states in _full_optimizer_states(source).items()}
            everyone = [None] * self.world_size
            dist.all_gather_object(everyone, (tp_rank, local))
            blocks = {}
            for rank_tp, rank_states in everyone:
                for name, states in rank_states.items():
                    blocks.setdefault(name, {})[rank_tp] = states
            whole = {}
            for name, by_tp in blocks.items():
                per_state = list(zip(*(by_tp[r] for r in range(tp))))
                if re.match(row_bias, name):
                    assert all(torch.equal(s[0], s[1]) for s in per_state), name
                    whole[name] = [s[0] for s in per_state]
                else:
                    whole[name] = [torch.cat(s, dim=1 if re.match(row_weight, name) else 0) for s in per_state]
            assert len(whole) == 2 * len(dims)
            return whole

        expected = whole_source_states()
        if shard_info == "patterns":
            uc_info = {
                PARAMETER_WITH_ROW_PARALLELISM_PATTERNS: [row_weight],
                TP_REPLICATED_PARAMETER_PATTERNS: [row_bias],
            }
        else:
            block = [2 * hidden // tp] * tp
            column_maps = {
                "weight": contiguous_split_map((2 * hidden, hidden), block, 0),
                "bias": contiguous_split_map((2 * hidden, ), block, 0),
            }
            row_maps = {
                "weight": contiguous_split_map((hidden, 2 * hidden), block, 1),
                "bias": replicated_map((hidden, ), tp),
            }
            params = {}
            for layer in range(len(dims)):
                maps = column_maps if layer % 2 == 0 else row_maps
                for name, shard_map in maps.items():
                    params[rf"^{layer}\.{name}$"] = shard_map.to_dict()
            uc_info = {AFFINE_MAP: {AFFINE_MAP_VERSION: AFFINE_MAP_FORMAT_VERSION, AFFINE_MAP_PARAMS: params}}
        source.save_checkpoint(tmpdir, tag=CP_TAG, client_state={UNIVERSAL_CHECKPOINT_INFO: uc_info})

        # Which parameters each stage trains, and the BatchNorm statistics as saved.
        local_names = [name for name, _ in source.module.named_parameters()]
        local_buffers = {name: buf.cpu() for name, buf in source.module.named_buffers()}
        everyone = [None] * self.world_size
        dist.all_gather_object(everyone, (coord.pipe, local_names, local_buffers))
        stage_params = [set(), set()]
        saved_buffers = {}
        for stage, names, buffers in everyone:
            stage_params[stage].update(names)
            saved_buffers.update(buffers)
        assert saved_buffers

        # The run that never stopped, for the target to follow after the load.
        uninterrupted = []
        for _ in range(steps_after_load):
            loss = source.train_batch(data_iter=loader)
            uninterrupted.append((loss.item(), whole_source_states()))
        source.destroy()
        # A real resume starts new processes; here the pipeline grid would stay registered as the global mpu.
        groups.mpu = None

        cp_dir = os.path.join(tmpdir, CP_TAG)
        dist.barrier()
        # Rank 0 converts alone; share its outcome so a failure fails every rank instead of leaving them waiting.
        error = [None]
        if dist.get_rank() == 0:
            try:
                convert_to_universal(
                    SimpleNamespace(input_folder=cp_dir,
                                    output_folder=f"{cp_dir}_universal",
                                    num_extract_workers=1,
                                    num_merge_workers=1,
                                    keep_temp_folder=False,
                                    strict=True,
                                    inject_missing_state=False))
            except Exception:
                error = [traceback.format_exc()]
        dist.broadcast_object_list(error, src=0)
        assert error[0] is None, f"ds_to_universal failed on rank 0:\n{error[0]}"

        # A universal load by T model-parallel ranks reads model file r * N // T on rank r (engine.py). Keeping TP2
        # without the pipeline, each rank must find its own TP rank's buffers there, not TP rank 0's.
        model_files = sorted(glob.glob(os.path.join(cp_dir + "_universal", "mp_rank_*_model_states.pt")))
        for target_tp_rank in range(tp):
            module = torch.load(model_files[target_tp_rank * len(model_files) // tp], weights_only=False)["module"]
            markers = {name: float(buf) for name, buf in module.items() if name.endswith("tp_marker")}
            assert markers and set(markers.values()) == {float(target_tp_rank)}, markers

        dense = _DenseStack(full_layers())
        # One group per source stage, in the other order and with other settings, so the load must match them by
        # parameter name to give each group its own stage's learning rate.
        target_groups = [{
            "params": [param for name, param in dense.named_parameters() if name in stage_params[stage]],
            "lr": 1.0
        } for stage in (1, 0)]
        target, _, _, _ = deepspeed.initialize(config={
            "train_batch_size": 2 * self.world_size,
            "gradient_clipping": 0.0,
            "zero_optimization": {
                "stage": 3
            },
            "checkpoint": {
                "load_universal": True
            },
        },
                                               model=dense,
                                               optimizer=torch.optim.Adam(target_groups),
                                               lr_scheduler=schedule)
        target.load_checkpoint(tmpdir, tag=f"{CP_TAG}_universal")

        # Evaluation uses BatchNorm's running statistics, so it matches the source only if they were restored.
        reference = _DenseStack(full_layers())
        with torch.no_grad():
            for name, param in reference.named_parameters():
                param.copy_(expected[name][0])
            for name, buf in reference.named_buffers():
                buf.copy_(saved_buffers[name])
        reference.eval()
        target.eval()
        with torch.no_grad():
            eval_loss = target(eval_batch[0].to(target.device), eval_batch[1].to(target.device))
            torch.testing.assert_close(eval_loss.item(), reference(*eval_batch).item(), rtol=1e-5, atol=1e-6)
        target.train()

        loaded = _full_optimizer_states(target)
        assert loaded.keys() == expected.keys()
        for name, states in expected.items():
            assert len(loaded[name]) == len(states) == 3, name
            for expected_state, loaded_state in zip(states, loaded[name]):
                assert torch.equal(expected_state, loaded_state), name
        assert [group["lr"] for group in target.optimizer.param_groups] == [stage_lrs[1], stage_lrs[0]]
        for state in target.optimizer.optimizer.state.values():
            assert int(state["step"]) == steps_before_save

        # Rank r takes micro-batch r % 2 of the source's pair, so the data-parallel mean of the gradients is the
        # source's accumulated gradient. The TP all-reduces sum in another order, so the match is close, not exact.
        for step, (source_loss, source_states) in enumerate(uninterrupted):
            x, y = batches[2 * (steps_before_save + step) + dist.get_rank() % 2]
            loss = target(x.to(target.device), y.to(target.device))
            target.backward(loss)
            target.step()
            mean_loss = loss.detach().clone()
            dist.all_reduce(mean_loss)
            torch.testing.assert_close(mean_loss.item() / self.world_size, source_loss, rtol=1e-5, atol=1e-6)
            for name, states in _full_optimizer_states(target).items():
                for kind, source_state, target_state in zip(("fp32", "exp_avg", "exp_avg_sq"), source_states[name],
                                                            states):
                    torch.testing.assert_close(target_state,
                                               source_state,
                                               msg=lambda m: f"step {step + 1}, {name} {kind}: {m}")
        for state in target.optimizer.optimizer.state.values():
            assert int(state["step"]) == steps_before_save + steps_after_load
        assert [group["lr"] for group in target.optimizer.param_groups] == [stage_lrs[1], stage_lrs[0]]
        target.destroy()


def _local_adam_snapshot(engine):
    # Capture each flat FP32 master and its Adam state before an expected load failure.
    return copy.deepcopy([(param.detach(), state) for param, state in engine.optimizer.optimizer.state.items()])


def _full_optimizer_states(engine):
    """Every parameter's whole fp32 master and Adam moments, gathered across the ZeRO partition."""
    states = {}
    for name, param in engine.module.named_parameters():
        states[name] = [
            safe_get_full_fp32_param(param).cpu(),
            safe_get_full_optimizer_state(param, "exp_avg").cpu(),
            safe_get_full_optimizer_state(param, "exp_avg_sq").cpu(),
        ]
    return states


class _ScaledModel(SimpleModel):
    """SimpleModel behind a trainable 0-D scale, a parameter with no dimension to partition along."""

    def __init__(self, hidden_dim, nlayers):
        super().__init__(hidden_dim, nlayers=nlayers)
        self.scale = torch.nn.Parameter(torch.tensor(0.9))

    def forward(self, x, y):
        return super().forward(x * self.scale, y)


class _ScalarFirstModel(_ScaledModel):
    """Like _ScaledModel, but the caller keeps the scalar alone in its own group and places that group first. A lone
    1-element parameter padded by the ZeRO-1/2 sub-group split leaves at least one rank without a fragment of that
    group (hence no local optimizer state for it there). Putting it in group 0 makes such a rank's torch state dict be
    keyed {1, 2, ...} with group 0 absent, which is the layout that previously tripped
    ``ds_to_universal.extract_zero_shards`` (indexed by ``range(len(state_groups))``)."""


def _save_and_convert(engine, tmpdir, tag, uc_info=None):
    """Save ``engine`` under ``tag`` and convert the checkpoint, returning the universal checkpoint's tag."""
    engine.save_checkpoint(tmpdir, tag=tag, client_state={UNIVERSAL_CHECKPOINT_INFO: uc_info or {}})
    engine.destroy()

    cp_dir = os.path.join(tmpdir, tag)
    dist.barrier()
    if dist.get_rank() == 0:
        convert_to_universal(
            SimpleNamespace(input_folder=cp_dir,
                            output_folder=f"{cp_dir}_universal",
                            num_extract_workers=1,
                            num_merge_workers=1,
                            keep_temp_folder=False,
                            strict=True,
                            inject_missing_state=False))
    dist.barrier()
    return f"{tag}_universal"


def _save_as_universal(engine, tmpdir):
    """Save ``engine`` and convert the checkpoint, returning the universal checkpoint's tag."""
    return _save_and_convert(engine, tmpdir, CP_TAG)


@pytest.mark.parametrize("source_stage,target_stage", [(1, 3), (2, 3), (3, 1), (3, 2)])
class TestUniversalCheckpointAcrossZeROStages(DistributedTest):
    world_size = 2

    def test_load(self, tmpdir, source_stage, target_stage):
        hidden_dim = 10
        steps_before_save = 2

        group_lrs = [0.1, 0.05]

        def build(stage, load_universal):
            # A small sub_group_size splits ZeRO-3's groups into several sub-groups.
            ds_config = {"train_batch_size": 2, "zero_optimization": {"stage": stage, "sub_group_size": 100}}
            if load_universal:
                ds_config["checkpoint"] = {"load_universal": True}
            model = _ScaledModel(hidden_dim, nlayers=2)
            # Two groups with their own settings. The target starts from other settings, so the check below
            # sees what the load restored.
            group_params = [list(layer.parameters()) for layer in model.linears]
            group_params[0].append(model.scale)
            param_groups = [{
                "params": params,
                "lr": 1.0 if load_universal else lr,
                "weight_decay": 0.0 if load_universal else 0.01 * i
            } for i, (params, lr) in enumerate(zip(group_params, group_lrs))]
            engine, _, _, _ = deepspeed.initialize(config=ds_config,
                                                   model=model,
                                                   optimizer=torch.optim.Adam(param_groups))
            return engine

        source = build(source_stage, load_universal=False)
        _train(source, hidden_dim, steps_before_save)
        if source_stage < 3:
            # ZeRO-1/2 links optimizer state after the first group's step only, so later groups' moments are not
            # visible to safe_get_full_optimizer_state until #8956. Link them again now that all groups have state.
            source.optimizer._hp_optimizer_states_linked = False
            source.optimizer._lazy_init_hp_params_optimizer_state()
        expected = _full_optimizer_states(source)
        universal_tag = _save_as_universal(source, tmpdir)

        target = build(target_stage, load_universal=True)
        target.load_checkpoint(tmpdir, tag=universal_tag)

        loaded = _full_optimizer_states(target)
        assert loaded.keys() == expected.keys()
        for name, states in expected.items():
            for expected_state, loaded_state in zip(states, loaded[name]):
                assert torch.equal(expected_state, loaded_state), name
        optimizer = target.optimizer.optimizer
        owned = {buf for buf, st in optimizer.state.items() if "exp_avg" in st}
        assert owned
        # The restored step lands only on the groups this rank owns moments for. A rank that holds no
        # fragment for a group (e.g. a scalar's own group, whose moments live on a wider group's buffer)
        # must not get a bare step: it would be an incomplete state entry the optimizer cannot use next step.
        for buf, st in optimizer.state.items():
            if buf in owned:
                assert int(st["step"]) == steps_before_save, buf
            else:
                assert "step" not in st, buf

        for i, (param_group, lr) in enumerate(zip(target.optimizer.param_groups, group_lrs)):
            assert param_group["lr"] == lr and param_group["weight_decay"] == 0.01 * i, param_group

        # The restored optimizer must also be able to keep training, advancing every owned step once.
        _train(target, hidden_dim, 1)
        for buf in owned:
            assert int(optimizer.state[buf]["step"]) == steps_before_save + 1, buf
        target.destroy()


@pytest.mark.parametrize("source_stage", [1, 2])
class TestUniversalCheckpointBeforeFirstStepToZeRO3(DistributedTest):
    world_size = 2

    def test_load(self, tmpdir, source_stage):
        """A ZeRO-1/2 checkpoint saved before the first step has no Adam state; ZeRO-3 starts it fresh."""
        hidden_dim = 10

        def build(stage, load_universal):
            ds_config = {"train_batch_size": 2, "zero_optimization": {"stage": stage, "sub_group_size": 100}}
            if load_universal:
                ds_config["checkpoint"] = {"load_universal": True}
            model = SimpleModel(hidden_dim, nlayers=2)
            engine, _, _, _ = deepspeed.initialize(config=ds_config,
                                                   model=model,
                                                   optimizer=torch.optim.Adam(model.parameters(), lr=0.1))
            return engine

        source = build(source_stage, load_universal=False)
        expected = {name: safe_get_full_fp32_param(param).cpu() for name, param in source.module.named_parameters()}
        universal_tag = _save_as_universal(source, tmpdir)

        target = build(3, load_universal=True)
        target.load_checkpoint(tmpdir, tag=universal_tag)
        for name, param in target.module.named_parameters():
            assert torch.equal(safe_get_full_fp32_param(param).cpu(), expected[name]), name
        assert not any(target.optimizer.optimizer.state.values())

        _train(target, hidden_dim, 1)
        optimizer_states = list(target.optimizer.optimizer.state.values())
        assert optimizer_states
        for state in optimizer_states:
            assert int(state["step"]) == 1
        target.destroy()


class TestUniversalCheckpointTensorParallelBeforeFirstStepToZeRO3(DistributedTest):
    """A TP2 ZeRO-1 checkpoint saved before the first step: every TP rank's weight shard must reach ZeRO-3."""
    world_size = 2

    def test_load(self, tmpdir):
        hidden, tp = 8, 2

        def full_layers(seed):
            torch.manual_seed(seed)
            return [torch.nn.Linear(hidden, 2 * hidden), torch.nn.Linear(2 * hidden, hidden)]

        full = full_layers(seed=0)
        topology = PipeModelDataParallelTopology(num_pp=1, num_mp=tp, num_dp=1)
        tp_rank = topology.get_coord(dist.get_rank()).model
        layers = [_ColumnParallelLinear(full[0], tp_rank, tp), _RowParallelLinear(full[1], tp_rank, tp)]
        model = PipelineModule(layers=layers, topology=topology, loss_fn=torch.nn.MSELoss())
        for layer in layers:
            layer.group = model._grid.get_slice_parallel_group()
        source, _, _, _ = deepspeed.initialize(config={
            "train_micro_batch_size_per_gpu": 1,
            "zero_optimization": {
                "stage": 1
            },
        },
                                               model=model,
                                               optimizer=torch.optim.Adam(model.parameters(), lr=0.01))
        uc_info = {
            PARAMETER_WITH_ROW_PARALLELISM_PATTERNS: [r"^1\.weight$"],
            TP_REPLICATED_PARAMETER_PATTERNS: [r"^1\.bias$"],
        }
        universal_tag = _save_and_convert(source, tmpdir, CP_TAG, uc_info=uc_info)
        groups.mpu = None

        # The target starts from other weights, so matching the source's shows what the load restored.
        dense = _DenseStack(full_layers(seed=1))
        target, _, _, _ = deepspeed.initialize(config={
            "train_batch_size": self.world_size,
            "zero_optimization": {
                "stage": 3
            },
            "checkpoint": {
                "load_universal": True
            },
        },
                                               model=dense,
                                               optimizer=torch.optim.Adam(dense.parameters(), lr=0.01))
        target.load_checkpoint(tmpdir, tag=universal_tag)
        for name, param in target.module.named_parameters():
            layer, attr = name.split(".")
            assert torch.equal(safe_get_full_fp32_param(param).cpu(), getattr(full[int(layer)], attr)), name
        assert not any(target.optimizer.optimizer.state.values())
        target.destroy()


@pytest.mark.parametrize("source_stage,target_stage", [(2, 3), (3, 2)])
class TestUniversalCheckpointAcrossZeROStagesRejects(DistributedTest):
    world_size = 2

    def _build(self, stage, hidden_dim, one_group, load_universal=False):
        ds_config = {"train_batch_size": 2, "zero_optimization": {"stage": stage, "sub_group_size": 100}}
        if load_universal:
            ds_config["checkpoint"] = {"load_universal": True}
        model = SimpleModel(hidden_dim, nlayers=2)
        if one_group:
            params = model.parameters()
        else:
            params = [{"params": list(layer.parameters())} for layer in model.linears]
        engine, _, _, _ = deepspeed.initialize(config=ds_config,
                                               model=model,
                                               optimizer=torch.optim.Adam(params, lr=0.1))
        return engine

    def test_param_group_count_mismatch(self, tmpdir, source_stage, target_stage):
        """Pairing groups by position would leave the layers of the groups one side lacks unrestored."""
        hidden_dim = 10
        source = self._build(source_stage, hidden_dim, one_group=True)
        _train(source, hidden_dim, 2)
        universal_tag = _save_as_universal(source, tmpdir)

        target = self._build(target_stage, hidden_dim, one_group=False, load_universal=True)
        _train(target, hidden_dim, 1)
        before = _local_adam_snapshot(target)
        assert before
        with pytest.raises(ValueError, match="optimizer parameter groups"):
            target.load_checkpoint(tmpdir, tag=universal_tag)
        torch.testing.assert_close(_local_adam_snapshot(target), before, rtol=0, atol=0)
        target.destroy()

    def test_incomplete_adam_moment_pair(self, tmpdir, source_stage, target_stage):
        """Without exp_avg_sq.pt, ZeRO-3 would restart the moments at step 1 and ZeRO-1/2 would fail its next step."""
        hidden_dim = 10
        source = self._build(source_stage, hidden_dim, one_group=True)
        _train(source, hidden_dim, 2)
        universal_tag = _save_as_universal(source, tmpdir)
        if dist.get_rank() == 0:
            zero_dir = os.path.join(tmpdir, universal_tag, "zero")
            for name in os.listdir(zero_dir):
                exp_avg_sq = os.path.join(zero_dir, name, "exp_avg_sq.pt")
                if os.path.isfile(exp_avg_sq):
                    os.remove(exp_avg_sq)
        dist.barrier()

        target = self._build(target_stage, hidden_dim, one_group=True, load_universal=True)
        with pytest.raises(ZeRORuntimeException, match="only one of the Adam moments"):
            target.load_checkpoint(tmpdir, tag=universal_tag)

    def test_missing_both_adam_moments_with_saved_step(self, tmpdir, source_stage, target_stage):
        """Missing both moment files on a trained checkpoint must be rejected rather than treated as pre-first-step."""
        hidden_dim = 10
        source = self._build(source_stage, hidden_dim, one_group=True)
        _train(source, hidden_dim, 2)
        universal_tag = _save_as_universal(source, tmpdir)
        if dist.get_rank() == 0:
            zero_dir = os.path.join(tmpdir, universal_tag, "zero")
            for name in os.listdir(zero_dir):
                for moment in ("exp_avg.pt", "exp_avg_sq.pt"):
                    moment_path = os.path.join(zero_dir, name, moment)
                    if os.path.isfile(moment_path):
                        os.remove(moment_path)
        dist.barrier()

        target = self._build(target_stage, hidden_dim, one_group=True, load_universal=True)
        with pytest.raises(ZeRORuntimeException, match="moments exp_avg.pt and exp_avg_sq.pt are missing"):
            target.load_checkpoint(tmpdir, tag=universal_tag)

    def test_adam_moments_missing_for_part_of_a_group(self, tmpdir, source_stage, target_stage):
        """One group cannot both start fresh and keep its history, so every rank must reject the load."""
        hidden_dim = 10
        source = self._build(source_stage, hidden_dim, one_group=True)
        _train(source, hidden_dim, 2)
        universal_tag = _save_as_universal(source, tmpdir)
        if dist.get_rank() == 0:
            param_dir = os.path.join(tmpdir, universal_tag, "zero", "linears.0.bias")
            for moment in ("exp_avg.pt", "exp_avg_sq.pt"):
                os.remove(os.path.join(param_dir, moment))
        dist.barrier()

        target = self._build(target_stage, hidden_dim, one_group=True, load_universal=True)
        with pytest.raises(ZeRORuntimeException, match="Adam moments for only some parameters"):
            target.load_checkpoint(tmpdir, tag=universal_tag)


def test_tp_sharded_target_rejects_bare_source():
    """A ds_to_universal conversion from ZeRO-3 writes one bare flat tensor per parameter, without a
    tensor-parallel layout. A tensor-parallel target shard is smaller than it, so the load must
    reject the mismatch rather than slice a full tensor into a shard."""
    full = torch.arange(8)
    shard = torch.nn.Parameter(torch.zeros(4))
    with pytest.raises(ValueError, match=re.escape("only without tensor parallelism")):
        _shape_flat_universal_state(shard, full, "moment.pt")
    # A non-parallel target takes the whole tensor.
    whole = torch.nn.Parameter(torch.zeros(8))
    assert torch.equal(_shape_flat_universal_state(whole, full, "moment.pt"), full)


@pytest.mark.parametrize("source_stage,target_stage", [(3, 1), (3, 2), (1, 3), (2, 3)])
class TestUniversalCheckpointCrossStageScalarOwnGroup(DistributedTest):
    """A scalar parameter in its own optimizer group: under ZeRO-1/2 it leaves some rank without a
    fragment for that group, so the loader must not require a per-parameter step there."""

    world_size = 2

    def test_load(self, tmpdir, source_stage, target_stage):
        hidden_dim = 10
        steps_before_save = 2

        def build(stage, load_universal):
            ds_config = {"train_batch_size": 2, "zero_optimization": {"stage": stage, "sub_group_size": 100}}
            if load_universal:
                ds_config["checkpoint"] = {"load_universal": True}
            model = _ScaledModel(hidden_dim, nlayers=2)
            # The scalar keeps its own group: no other parameter in the group can carry its step on a rank
            # that holds only the scale's fragment.
            param_groups = [{"params": list(layer.parameters())} for layer in model.linears]
            param_groups.append({"params": [model.scale]})
            engine, _, _, _ = deepspeed.initialize(config=ds_config,
                                                   model=model,
                                                   optimizer=torch.optim.Adam(param_groups))
            return engine

        source = build(source_stage, load_universal=False)
        _train(source, hidden_dim, steps_before_save)
        universal_tag = _save_as_universal(source, tmpdir)

        target = build(target_stage, load_universal=True)
        target.load_checkpoint(tmpdir, tag=universal_tag)

        # Every restored parameter must carry the source's global step on the ranks that own its group's moments, so the very
        # next step continues from it. A rank that holds no fragment for the scalar's group has no local state there at all,
        # so its (empty) state must not carry a restored step: a bare step with no moments is broken state.
        optimizer = target.optimizer.optimizer
        owned = {buf for buf, state in optimizer.state.items() if "exp_avg" in state}
        assert owned
        for buf, state in optimizer.state.items():
            if buf in owned:
                assert int(state["step"]) == steps_before_save, buf
            else:
                assert "step" not in state, buf

        _train(target, hidden_dim, 1)
        for buf in owned:
            assert int(optimizer.state[buf]["step"]) == steps_before_save + 1, buf
        target.destroy()


@pytest.mark.parametrize("target_stage", [1, 2])
class TestUniversalCheckpointCrossStageScalarReConvert(DistributedTest):
    """A checkpoint saved right after a cross-stage load into ZeRO-1/2 must still convert. With the scalar alone in
    group 0, a rank that holds no fragment of that group saves no optimizer state for it, so its state dict omits
    group 0's id; ``extract_zero_shards`` must iterate the ids that were actually saved, not a positional range that
    KeyError's on the absent id."""

    world_size = 2

    def test_convert_after_cross_stage_load(self, tmpdir, target_stage):
        hidden_dim = 10
        steps_before_save = 2

        def build(stage, load_universal):
            ds_config = {"train_batch_size": 2, "zero_optimization": {"stage": stage, "sub_group_size": 100}}
            if load_universal:
                ds_config["checkpoint"] = {"load_universal": True}
            model = _ScalarFirstModel(hidden_dim, nlayers=2)
            # The scalar keeps its own group and leads the list: a rank without its fragment has group 0 absent from
            # its saved state.
            param_groups = [{
                "params": [model.scale]
            }] + [{
                "params": list(layer.parameters())
            } for layer in model.linears]
            engine, _, _, _ = deepspeed.initialize(config=ds_config,
                                                   model=model,
                                                   optimizer=torch.optim.Adam(param_groups))
            return engine

        source = build(3, load_universal=False)
        _train(source, hidden_dim, steps_before_save)
        universal_tag = _save_as_universal(source, tmpdir)

        target = build(target_stage, load_universal=True)
        target.load_checkpoint(tmpdir, tag=universal_tag)

        # Save immediately after the load, before any optimizer step, and convert. This is the moment that used to
        # raise KeyError on the group whose fragment some rank does not hold.
        reconverted_tag = _save_and_convert(target, tmpdir, "afterload")

        # The re-converted checkpoint must load and carry the source step on every rank-owned group.
        checker = build(target_stage, load_universal=True)
        checker.load_checkpoint(tmpdir, tag=reconverted_tag)
        optimizer = checker.optimizer.optimizer
        owned = {buf for buf, state in optimizer.state.items() if "exp_avg" in state}
        assert owned
        for buf, state in optimizer.state.items():
            if buf in owned:
                assert int(state["step"]) == steps_before_save, buf
        _train(checker, hidden_dim, 1)
        for buf in owned:
            assert int(optimizer.state[buf]["step"]) == steps_before_save + 1, buf
        checker.destroy()


class TestUniversalCheckpointLegacyZeRO3SubGroupSplit(DistributedTest):
    """A legacy ZeRO-3 universal checkpoint (without ZERO3_SUB_GROUP_PARAMS) loaded with a smaller sub_group_size
    splits one saved sub-group into multiple target sub-groups; every target sub-group must still receive the saved
    step via the first-recorded-step fallback so the next Adam update succeeds."""

    world_size = 2

    def test_legacy_step_fallback_on_subgroup_split(self, tmpdir):
        hidden_dim = 10
        steps_before_save = 2

        def build(sub_group_size, load_universal):
            ds_config = {
                "train_batch_size": 2,
                "zero_optimization": {
                    "stage": 3,
                    "sub_group_size": sub_group_size,
                },
            }
            if load_universal:
                ds_config["checkpoint"] = {"load_universal": True}
            model = SimpleModel(hidden_dim, nlayers=3)
            engine, _, _, _ = deepspeed.initialize(config=ds_config,
                                                   model=model,
                                                   optimizer=torch.optim.Adam(model.parameters(), lr=0.1))
            return engine

        source = build(sub_group_size=10000, load_universal=False)
        assert len(source.optimizer.fp16_groups) == 1
        _train(source, hidden_dim, steps_before_save)
        universal_tag = _save_as_universal(source, tmpdir)

        # Strip ZERO3_SUB_GROUP_PARAMS to simulate a legacy ZeRO-3 universal checkpoint.
        if dist.get_rank() == 0:
            opt_path = os.path.join(tmpdir, universal_tag, "zero", "optimizer_state.pt")
            sd = torch.load(opt_path, map_location=torch.device('cpu'), weights_only=False)
            sd.pop(ZERO3_SUB_GROUP_PARAMS, None)
            torch.save(sd, opt_path)
        dist.barrier()

        target = build(sub_group_size=50, load_universal=True)
        assert len(target.optimizer.fp16_groups) > 1
        target.load_checkpoint(tmpdir, tag=universal_tag)

        optimizer = target.optimizer.optimizer
        assert len(optimizer.state) == len(target.optimizer.fp16_groups)
        for state in optimizer.state.values():
            assert int(state["step"]) == steps_before_save

        _train(target, hidden_dim, 1)
        for state in optimizer.state.values():
            assert int(state["step"]) == steps_before_save + 1
        target.destroy()

    def test_legacy_divergent_steps_rejected(self, tmpdir):
        """A legacy ZeRO-3 checkpoint without ZERO3_SUB_GROUP_PARAMS cannot safely restore divergent counters."""
        hidden_dim = 10
        steps_before_save = 2

        def build(sub_group_size, load_universal):
            ds_config = {
                "train_batch_size": 2,
                "zero_optimization": {
                    "stage": 3,
                    "sub_group_size": sub_group_size,
                },
            }
            if load_universal:
                ds_config["checkpoint"] = {"load_universal": True}
            model = SimpleModel(hidden_dim, nlayers=3)
            engine, _, _, _ = deepspeed.initialize(config=ds_config,
                                                   model=model,
                                                   optimizer=torch.optim.Adam(model.parameters(), lr=0.1))
            return engine

        source = build(sub_group_size=50, load_universal=False)
        assert len(source.optimizer.fp16_groups) > 1
        _train(source, hidden_dim, steps_before_save)
        universal_tag = _save_as_universal(source, tmpdir)

        if dist.get_rank() == 0:
            opt_path = os.path.join(tmpdir, universal_tag, "zero", "optimizer_state.pt")
            sd = torch.load(opt_path, map_location=torch.device('cpu'), weights_only=False)
            sd.pop(ZERO3_SUB_GROUP_PARAMS, None)
            state = sd[OPTIMIZER_STATE_DICT]["state"]
            second_id = sorted(state)[1]
            state[second_id]["step"] = torch.tensor(float(steps_before_save - 1), dtype=torch.float32)
            torch.save(sd, opt_path)
        dist.barrier()

        target = build(sub_group_size=50, load_universal=True)
        with pytest.raises(ValueError, match="without zero3_sub_group_params"):
            target.load_checkpoint(tmpdir, tag=universal_tag)
        target.destroy()


@pytest.mark.parametrize("target_stage", [2, 3])
class TestUniversalCheckpointMergedStepConflictRejects(DistributedTest):
    """When parameters with different saved Adam steps would share a single flat step counter in the target
    (larger ZeRO-3 sub_group_size or loading into ZeRO-1/2), both loaders must reject the load rather than
    silently applying one parameter's step to the others."""

    world_size = 2

    def test_rejects_conflicting_steps_in_shared_counter(self, tmpdir, target_stage):
        hidden_dim = 10
        steps_before_save = 2

        def build(stage, sub_group_size, load_universal):
            ds_config = {
                "train_batch_size": 2,
                "zero_optimization": {
                    "stage": stage,
                    "sub_group_size": sub_group_size,
                },
            }
            if load_universal:
                ds_config["checkpoint"] = {"load_universal": True}
            model = SimpleModel(hidden_dim, nlayers=2)
            params = [{"params": layer.parameters()} for layer in model.linears]
            engine, _, _, _ = deepspeed.initialize(config=ds_config,
                                                   model=model,
                                                   optimizer=torch.optim.Adam(params, lr=0.1))
            return engine

        # Small sub_group_size puts weight (100 elems) and bias (10 elems) in separate ZeRO-3 sub-groups.
        source = build(stage=3, sub_group_size=50, load_universal=False)
        assert len(source.optimizer.fp16_groups) > 1
        _train(source, hidden_dim, steps_before_save)
        universal_tag = _save_as_universal(source, tmpdir)

        if dist.get_rank() == 0:
            opt_path = os.path.join(tmpdir, universal_tag, "zero", "optimizer_state.pt")
            sd = torch.load(opt_path, map_location=torch.device('cpu'), weights_only=False)
            sub_group_params = sd[ZERO3_SUB_GROUP_PARAMS]
            # A conflict in the second layer must leave the first layer untouched.
            bias_sg = next(sg_id for sg_id, names in sub_group_params.items() if "linears.1.bias" in names)
            sd[OPTIMIZER_STATE_DICT]["state"][bias_sg]["step"] = torch.tensor(float(steps_before_save - 1),
                                                                              dtype=torch.float32)
            torch.save(sd, opt_path)
        dist.barrier()

        # Larger sub_group_size (ZeRO-3) or ZeRO-2 puts weight and bias behind one shared step counter.
        target = build(stage=target_stage, sub_group_size=10000, load_universal=True)
        _train(target, hidden_dim, 1)
        before = _local_adam_snapshot(target)
        assert before
        with pytest.raises(ValueError, match="different saved steps"):
            target.load_checkpoint(tmpdir, tag=universal_tag)
        torch.testing.assert_close(_local_adam_snapshot(target), before, rtol=0, atol=0)
        target.destroy()


class _TwoWeights(torch.nn.Module):
    """Two equal weights, so one flat ZeRO-1/2 group of both splits between two ranks at the boundary."""

    def __init__(self, hidden):
        super().__init__()
        torch.manual_seed(0)
        self.first = torch.nn.Parameter(torch.randn(hidden, hidden) * 0.1)
        self.second = torch.nn.Parameter(torch.randn(hidden, hidden) * 0.1)

    def forward(self, x, y):
        return torch.nn.functional.mse_loss(x @ self.first @ self.second, y)


class TestUniversalCheckpointZeRO12SourceStepsAgreeAcrossRanks(DistributedTest):
    """Parameters owned by different ranks that share one target step counter must agree on their saved steps.

    Each rank reads only the step.pt of the parameters it owns, so a rank-local check let each rank install a
    different step for the same group.
    """
    world_size = 2

    def test_differing_steps_are_rejected_on_every_rank(self, tmpdir):
        hidden = 4

        def build(groups, load_universal):
            model = _TwoWeights(hidden)
            param_groups = [{"params": [getattr(model, name) for name in names], "lr": 0.01} for names in groups]
            config = {"train_batch_size": 4, "zero_optimization": {"stage": 2}}
            if load_universal:
                config["checkpoint"] = {"load_universal": True}
            engine, _, _, _ = deepspeed.initialize(model=model,
                                                   optimizer=torch.optim.Adam(param_groups),
                                                   config_params=config)
            return engine

        source = build([["first"], ["second"]], load_universal=False)
        x = torch.randn(2, hidden, device=source.device)
        for _ in range(2):
            source.backward(source(x, x))
            source.step()
        universal_tag = _save_as_universal(source, tmpdir)
        if dist.get_rank() == 0:
            torch.save(torch.tensor(1.0), os.path.join(tmpdir, universal_tag, "zero", "second", "step.pt"))
        dist.barrier()

        # One target group: rank 0 owns `first` (step 2), rank 1 owns `second` (step 1).
        target = build([["first", "second"]], load_universal=True)
        with pytest.raises(ValueError, match="different saved steps"):
            target.load_checkpoint(tmpdir, tag=universal_tag)
        target.destroy()


class TestUniversalCheckpointUnsteppedSourceIntoTrainedZeRO12(DistributedTest):
    """A source saved before its first step replaces the target's Adam history, not only its weights."""
    world_size = 2

    def test_load(self, tmpdir):
        hidden_dim = 10

        def build(stage, load_universal):
            ds_config = {"train_batch_size": 2, "zero_optimization": {"stage": stage}}
            if load_universal:
                ds_config["checkpoint"] = {"load_universal": True}
            model = SimpleModel(hidden_dim, nlayers=2)
            engine, _, _, _ = deepspeed.initialize(config=ds_config,
                                                   model=model,
                                                   optimizer=torch.optim.Adam(model.parameters(), lr=0.1))
            return engine

        universal_tag = _save_as_universal(build(1, load_universal=False), tmpdir)

        target = build(2, load_universal=True)
        _train(target, hidden_dim, 2)
        target.load_checkpoint(tmpdir, tag=universal_tag)
        assert not any(target.optimizer.optimizer.state.values())
        _train(target, hidden_dim, 1)
        for state in target.optimizer.optimizer.state.values():
            assert int(state["step"]) == 1
        target.destroy()


def test_empty_target_group_without_saved_group(tmp_path):
    # Merging two pipeline stages consumes both saved groups, even though the group counts agree.
    metadata = {PARAM_GROUP_PARAM_NAMES: [["a"], ["b"]]}
    with pytest.raises(ValueError, match="group 1"):
        match_universal_param_groups([{"a", "b"}, set()], [{"lr": 0.1}, {"lr": 0.1}], metadata, tmp_path)


class TestUniversalCheckpointConversionIntoUsedFolder(DistributedTest):
    """Converting into a folder an earlier conversion used must not keep that conversion's optimizer history."""
    world_size = 1

    def test_pipeline_buffers_from_literal_input_folder(self, tmpdir):
        layer = torch.nn.BatchNorm1d(4)
        layer.running_mean.fill_(3)
        layers = [torch.nn.Linear(4, 4), layer, torch.nn.Linear(4, 4)]
        model = PipelineModule(layers=layers, num_stages=1, loss_fn=torch.nn.MSELoss())
        source, _, _, _ = deepspeed.initialize(config={
            "train_batch_size": 1,
            "zero_optimization": {
                "stage": 1
            }
        },
                                               model=model,
                                               optimizer=torch.optim.Adam(model.parameters()))
        tag = _save_and_convert(source, tmpdir, "pipeline[1]")
        state = torch.load(os.path.join(tmpdir, tag, "mp_rank_00_model_states.pt"),
                           map_location="cpu",
                           weights_only=False)
        assert torch.equal(state["module"]["1.running_mean"], torch.full((4, ), 3.0))

    def test_stale_states_are_removed(self, tmpdir):
        hidden_dim = 10

        def save(tag, steps):
            model = SimpleModel(hidden_dim, nlayers=1)
            engine, _, _, _ = deepspeed.initialize(config={
                "train_batch_size": 1,
                "zero_optimization": {
                    "stage": 1
                }
            },
                                                   model=model,
                                                   optimizer=torch.optim.Adam(model.parameters(), lr=0.1))
            _train(engine, hidden_dim, steps)
            engine.save_checkpoint(tmpdir, tag=tag, client_state={UNIVERSAL_CHECKPOINT_INFO: {}})
            engine.destroy()
            return os.path.join(tmpdir, tag)

        # A glob over the entire output path would match the input directory and delete the checkpoint.
        trained = save("run1", 2)
        source = tmpdir.join("run1", "mp_rank_00_model_states.pt")
        original = source.read_binary()
        output = tmpdir.mkdir("run[1]")
        stale = output.ensure("zero_pp_rank_0_mp_rank_00_model_states.pt")
        # The earlier conversion keeps its temp folder, whose fragments must not be merged into the later one.
        for input_folder, keep_temp_folder in ((trained, True), (save("fresh", 0), False)):
            convert_to_universal(
                SimpleNamespace(input_folder=input_folder,
                                output_folder=str(output),
                                num_extract_workers=1,
                                num_merge_workers=1,
                                keep_temp_folder=keep_temp_folder,
                                strict=True,
                                inject_missing_state=False))
            assert source.read_binary() == original
            assert not stale.exists()
        param_dirs = [d for d in output.join("zero").listdir() if d.isdir()]
        assert param_dirs
        for param_dir in param_dirs:
            assert sorted(os.listdir(param_dir)) == ["fp32.pt"], param_dir

    @pytest.mark.parametrize("source_steps", [0, 1])
    def test_reused_folder_zero1_then_zero3_loads_into_zero2(self, tmpdir, source_steps):
        """Reusing an output folder from ZeRO-1 (step 2) for ZeRO-3 must not leave stale ZeRO-1 files."""
        hidden_dim = 10

        def save(tag, stage, steps):
            model = SimpleModel(hidden_dim, nlayers=1)
            engine, _, _, _ = deepspeed.initialize(config={
                "train_batch_size": 1,
                "zero_optimization": {
                    "stage": stage
                }
            },
                                                   model=model,
                                                   optimizer=torch.optim.Adam(model.parameters(), lr=0.1))
            _train(engine, hidden_dim, steps)
            engine.save_checkpoint(tmpdir, tag=tag, client_state={UNIVERSAL_CHECKPOINT_INFO: {}})
            engine.destroy()
            return os.path.join(tmpdir, tag)

        # A glob over the tag would pick the two-step ZeRO-3 metadata from the neighboring checkpoint.
        save("run1", 3, 2)
        tag = "run[1]"
        output = os.path.join(tmpdir, tag)
        for input_folder in (save("zero1", 1, 2), save("zero[3]", 3, source_steps)):
            convert_to_universal(
                SimpleNamespace(input_folder=input_folder,
                                output_folder=output,
                                num_extract_workers=1,
                                num_merge_workers=1,
                                keep_temp_folder=False,
                                strict=True,
                                inject_missing_state=False))

        assert not glob.glob(os.path.join(glob.escape(output), "mp_rank_*_model_states.pt"))
        assert not glob.glob(os.path.join(glob.escape(output), "zero", "*", "step.pt"))

        target_model = SimpleModel(hidden_dim, nlayers=1)
        target, _, _, _ = deepspeed.initialize(config={
            "train_batch_size": 1,
            "zero_optimization": {
                "stage": 2
            },
            "checkpoint": {
                "load_universal": True
            }
        },
                                               model=target_model,
                                               optimizer=torch.optim.Adam(target_model.parameters(), lr=0.1))
        loaded, _ = target.load_checkpoint(tmpdir, tag=tag)
        assert os.path.dirname(loaded) == output
        assert target.global_steps == source_steps
        _train(target, hidden_dim, 1)
        assert target.optimizer.optimizer.state
        for state in target.optimizer.optimizer.state.values():
            assert int(state["step"]) == source_steps + 1
        target.destroy()

    @pytest.mark.parametrize("tag", ["inplace", "zero", "tmp/nested"])
    def test_conversion_preserves_source_files(self, tmpdir, tag):
        hidden_dim = 10
        model = SimpleModel(hidden_dim, nlayers=1)
        source, _, _, _ = deepspeed.initialize(config={
            "train_batch_size": 1,
            "zero_optimization": {
                "stage": 1
            }
        },
                                               model=model,
                                               optimizer=torch.optim.Adam(model.parameters(), lr=0.1))
        _train(source, hidden_dim, 1)
        source.save_checkpoint(tmpdir, tag=tag, client_state={UNIVERSAL_CHECKPOINT_INFO: {}})
        source.destroy()

        cp_dir = os.path.join(tmpdir, tag)
        output = cp_dir if tag == "inplace" else str(tmpdir)
        expected_error = shutil.SameFileError if tag == "inplace" else ValueError
        with pytest.raises(expected_error):
            convert_to_universal(
                SimpleNamespace(input_folder=cp_dir,
                                output_folder=output,
                                num_extract_workers=1,
                                num_merge_workers=1,
                                keep_temp_folder=False,
                                strict=True,
                                inject_missing_state=False))

        model_state_path = os.path.join(cp_dir, "mp_rank_00_model_states.pt")
        assert os.path.isfile(model_state_path)
        assert torch.load(model_state_path, map_location="cpu", weights_only=False)["global_steps"] == 1

    def test_conversion_rejects_unsupported_momentum(self, tmpdir):
        model = SimpleModel(10, nlayers=1)
        config = {"train_batch_size": 1, "zero_optimization": {"stage": 2}, "zero_allow_untested_optimizer": True}
        engine, _, _, _ = deepspeed.initialize(config=config,
                                               model=model,
                                               optimizer=torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9))
        _train(engine, 10, 2)
        with pytest.raises(ValueError, match="momentum_buffer"):
            _save_and_convert(engine, tmpdir, "sgd")

    def test_mixed_stage_model_states_rejected(self, tmpdir):
        """A directory mixing ZeRO-1/2 and ZeRO-3 *model_states.pt files must be rejected."""
        hidden_dim = 10
        model = SimpleModel(hidden_dim, nlayers=1)
        source, _, _, _ = deepspeed.initialize(config={
            "train_batch_size": 1,
            "zero_optimization": {
                "stage": 3
            }
        },
                                               model=model,
                                               optimizer=torch.optim.Adam(model.parameters(), lr=0.1))
        _train(source, hidden_dim, 1)
        universal_tag = _save_as_universal(source, tmpdir)

        torch.save({"global_steps": 99}, os.path.join(tmpdir, universal_tag, "mp_rank_00_model_states.pt"))

        target_model = SimpleModel(hidden_dim, nlayers=1)
        target, _, _, _ = deepspeed.initialize(config={
            "train_batch_size": 1,
            "zero_optimization": {
                "stage": 2
            },
            "checkpoint": {
                "load_universal": True
            }
        },
                                               model=target_model,
                                               optimizer=torch.optim.Adam(target_model.parameters(), lr=0.1))
        with pytest.raises(ValueError, match="reconvert into a clean directory"):
            target.load_checkpoint(tmpdir, tag=universal_tag)
        target.destroy()

    @pytest.mark.parametrize("target_stage", [2, 3])
    @pytest.mark.parametrize("steps", [0, 1])
    def test_stale_step_file_in_zero3_checkpoint_rejected(self, tmpdir, target_stage, steps):
        """A ZeRO-3 universal checkpoint carrying a leftover step.pt must be rejected."""
        hidden_dim = 10
        model = SimpleModel(hidden_dim, nlayers=1)
        source, _, _, _ = deepspeed.initialize(config={
            "train_batch_size": 1,
            "zero_optimization": {
                "stage": 3
            }
        },
                                               model=model,
                                               optimizer=torch.optim.Adam(model.parameters(), lr=0.1))
        _train(source, hidden_dim, steps)
        universal_tag = _save_as_universal(source, tmpdir)

        param_dirs = sorted(d for d in glob.glob(os.path.join(tmpdir, universal_tag, "zero", "*")) if os.path.isdir(d))
        assert param_dirs
        torch.save(torch.tensor(2.0), os.path.join(param_dirs[0], "step.pt"))

        target_model = SimpleModel(hidden_dim, nlayers=1)
        target, _, _, _ = deepspeed.initialize(config={
            "train_batch_size": 1,
            "zero_optimization": {
                "stage": target_stage
            },
            "checkpoint": {
                "load_universal": True
            }
        },
                                               model=target_model,
                                               optimizer=torch.optim.Adam(target_model.parameters(), lr=0.1))
        with pytest.raises(ValueError, match="step.pt"):
            target.load_checkpoint(tmpdir, tag=universal_tag)
        target.destroy()


class TestUniversalCheckpointPipelineCombinedSchedulers(DistributedTest):
    """Combined schedulers (SequentialLR, ChainedScheduler) across pipeline stages restore every group's LR."""
    world_size = 2

    @pytest.mark.parametrize("scheduler_kind", ["step", "swa"])
    def test_resume_compact_pipeline_groups(self, tmpdir, scheduler_kind):

        def build(load=False):

            def make_scheduler(opt):
                if scheduler_kind == "swa":
                    return torch.optim.swa_utils.SWALR(opt, swa_lr=0.05 if load else 0.001, anneal_epochs=3)
                return torch.optim.lr_scheduler.StepLR(opt, 1, gamma=0.5)

            torch.manual_seed(123)
            model = PipelineModule(layers=[torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)],
                                   num_stages=2,
                                   partition_method="uniform",
                                   loss_fn=torch.nn.MSELoss())
            params = [{"params": list(model.parameters()), "lr": 0.01 * (dist.get_rank() + 1)}]
            if load:
                params = [{"params": [], "lr": 0.3}, *params, {"params": [], "lr": 0.4}]
            config = {
                "train_micro_batch_size_per_gpu": 1,
                "gradient_clipping": 0.0,
                "zero_optimization": {
                    "stage": 1
                },
                "checkpoint": {
                    "load_universal": load
                },
            }
            return deepspeed.initialize(model=model,
                                        config=config,
                                        optimizer=torch.optim.Adam(params),
                                        lr_scheduler=make_scheduler)[0]

        x = torch.ones(1, 2)
        source = build()
        source.train_batch(iter([(x, x)]))
        tag = _save_as_universal(source, tmpdir)
        groups.mpu = None

        reference = build()
        reference.train_batch(iter([(x, x)]))
        restored = build(load=True)
        restored.load_checkpoint(tmpdir, tag=tag)
        # The other stage's active group is not a spare group for either empty slot.
        assert restored.lr_scheduler.get_last_lr()[::2] == [0.3, 0.4]
        assert [g["lr"] for g in restored.basic_optimizer.param_groups[::2]] == [0.3, 0.4]
        for batch in (-x, x):
            assert restored.lr_scheduler.get_last_lr()[1] == reference.lr_scheduler.get_last_lr()[0]
            for engine in (reference, restored):
                engine.train_batch(iter([(batch, x)]))
            for actual, expected in zip(restored.module.parameters(), reference.module.parameters()):
                torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("scheduler_kind", ["sequential", "chained"])
    @pytest.mark.parametrize("reverse_groups", [False, True])
    @pytest.mark.parametrize("empty_group", [False, True])
    def test_load_combined_scheduler(self, tmpdir, scheduler_kind, reverse_groups, empty_group):
        hidden, steps_before_save = 6, 2
        stage_lrs = [0.01, 0.02]

        def make_layers():
            torch.manual_seed(0)
            return [torch.nn.Linear(hidden, hidden), torch.nn.Linear(hidden, hidden)]

        def make_scheduler(optimizer):
            s1 = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
            s2 = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
            if scheduler_kind == "sequential":
                return torch.optim.lr_scheduler.SequentialLR(optimizer, [s1, s2], milestones=[steps_before_save + 1])
            return torch.optim.lr_scheduler.ChainedScheduler([s1, s2])

        topology = PipeModelDataParallelTopology(num_pp=2, num_mp=1, num_dp=1)
        coord = topology.get_coord(dist.get_rank())
        model = PipelineModule(layers=make_layers(),
                               topology=topology,
                               loss_fn=torch.nn.MSELoss(),
                               partition_method="parameters")
        # An empty slot on each stage leaves more saved scheduler entries than target groups.
        params = model.parameters()
        if empty_group:
            params = [{"params": []}, {"params": list(params)}]
        source, _, _, _ = deepspeed.initialize(config={
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": 1,
            "gradient_clipping": 0.0,
            "zero_optimization": {
                "stage": 1
            },
            "pipeline": {
                "activation_checkpoint_interval": 0
            },
        },
                                               model=model,
                                               optimizer=torch.optim.Adam(params, lr=stage_lrs[coord.pipe]),
                                               lr_scheduler=make_scheduler)

        generator = torch.Generator().manual_seed(3)
        batches = [(torch.randn(2, hidden, generator=generator), torch.randn(2, hidden, generator=generator))
                   for _ in range(steps_before_save)]
        loader = iter([(x.to(source.device), y.to(source.device)) for x, y in batches])
        for _ in range(steps_before_save):
            source.train_batch(data_iter=loader)

        universal_tag = _save_as_universal(source, tmpdir)
        groups.mpu = None

        dense = _DenseStack(make_layers())
        stage_indices = (1, 0) if reverse_groups else (0, 1)
        target_groups = [{
            "params": list(getattr(dense, str(stage)).parameters()),
            "lr": 1.0
        } for stage in stage_indices]
        target, _, _, _ = deepspeed.initialize(config={
            "train_batch_size": 2 * self.world_size,
            "gradient_clipping": 0.0,
            "zero_optimization": {
                "stage": 3
            },
            "checkpoint": {
                "load_universal": True
            },
        },
                                               model=dense,
                                               optimizer=torch.optim.Adam(target_groups),
                                               lr_scheduler=make_scheduler)
        target.load_checkpoint(tmpdir, tag=universal_tag)

        ref_opt = torch.optim.Adam([{
            "params": [torch.nn.Parameter(torch.zeros(1))],
            "lr": stage_lrs[stage]
        } for stage in stage_indices])
        ref_sched = make_scheduler(ref_opt)
        for _ in range(steps_before_save):
            ref_opt.step()
            ref_sched.step()

        assert [g["lr"]
                for g in target.optimizer.param_groups] == pytest.approx([g["lr"] for g in ref_opt.param_groups])
        for _ in range(2):
            target.lr_scheduler.step()
            ref_sched.step()
            assert [g["lr"]
                    for g in target.optimizer.param_groups] == pytest.approx([g["lr"] for g in ref_opt.param_groups])
        target.destroy()


def test_merge_scheduler_states_rejects_mismatched_combined_children():
    stage0 = {
        "base_lrs": [0.01],
        "_schedulers": [{
            "base_lrs": [0.01]
        }, {
            "base_lrs": [0.01]
        }],
    }
    stage1 = {
        "base_lrs": [0.02],
        "_schedulers": [{
            "base_lrs": [0.02]
        }],
    }
    with pytest.raises(ValueError, match="load_lr_scheduler_states=False"):
        merge_scheduler_states([stage0, stage1])


def test_restore_universal_scheduler_order_validates_identity_order():
    opt = torch.optim.Adam([{
        "params": [torch.nn.Parameter(torch.zeros(1))],
        "lr": 0.01
    }, {
        "params": [torch.nn.Parameter(torch.zeros(1))],
        "lr": 0.02
    }])
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt,
        [
            torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0),
            torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.9)
        ],
        milestones=[1],
    )
    sched._schedulers[0].base_lrs = [0.01]
    with pytest.raises(ValueError, match="load_lr_scheduler_states=False"):
        restore_universal_scheduler_order(sched, [0, 1], 2)


@pytest.mark.parametrize("stage_states", [
    [{
        "base_lrs": [0.01],
        "step_size": 2
    }, {
        "base_lrs": [0.02],
        "gamma": 0.9
    }],
    [{
        "base_lrs": [0.01],
        "gamma": 0.9
    }, {
        "base_lrs": [0.02],
        "gamma": 0.5
    }],
    [{
        "base_lrs": [0.01],
        "my_scales": [0.1]
    }, {
        "base_lrs": [0.02],
        "my_scales": [0.2]
    }],
    [{
        "base_lrs": [0.01]
    }, None],
])
def test_merge_scheduler_states_rejects_mismatched_stage_entries(stage_states):
    with pytest.raises(ValueError, match="load_lr_scheduler_states=False"):
        merge_scheduler_states(stage_states)


def test_extract_zero_shards_skips_replicated_pipeline_params_in_group_names(tmpdir):
    from deepspeed.checkpoint.constants import (BASE_OPTIMIZER_STATE, PARAM_SLICE_MAPPINGS,
                                                PIPELINE_REPLICATED_PARAMETER_PATTERNS,
                                                SINGLE_PARTITION_OF_FP32_GROUPS)
    from deepspeed.checkpoint.ds_to_universal import _get_pipeline_scheduler_state, extract_zero_shards

    class _FakeCheckpoint:

        def get_zero_checkpoint_state(self, pp_index, tp_index, dp_index):
            return {
                OPTIMIZER_STATE_DICT: {
                    PARAM_SLICE_MAPPINGS: [{
                        "tied.weight": SimpleNamespace(start=0, numel=2),
                        f"stage{pp_index}.weight": SimpleNamespace(start=2, numel=2),
                    }],
                    BASE_OPTIMIZER_STATE: {
                        "state": {},
                        "param_groups": [{
                            "lr": 0.01
                        }]
                    },
                    SINGLE_PARTITION_OF_FP32_GROUPS: [torch.zeros(4)],
                }
            }

        def get_checkpoint_info(self, key):
            return {PIPELINE_REPLICATED_PARAMETER_PATTERNS: [r"^tied\.weight$"]}

    fake = _FakeCheckpoint()
    _, _, pp0_names = extract_zero_shards(str(tmpdir), fake, (0, 0, 0))
    _, _, pp1_names = extract_zero_shards(str(tmpdir), fake, (1, 0, 0))
    assert pp0_names[0] == ["tied.weight", "stage0.weight"]
    assert pp1_names[0] == ["stage1.weight"]

    mp0 = os.path.join(tmpdir, "mp_0.pt")
    mp1 = os.path.join(tmpdir, "mp_1.pt")
    torch.save({"lr_scheduler": {"base_lrs": [0.01]}}, mp0)
    torch.save({}, mp1)
    pipe_ckpt = SimpleNamespace(pp_degree=2, tp_degree=1, mp_rank_files=[mp0, mp1])
    with pytest.raises(ValueError, match="load_lr_scheduler_states=False"):
        _get_pipeline_scheduler_state(pipe_ckpt)


class TestUniversalCheckpointReloadWithoutOptimizerStates(DistributedTest):
    world_size = 1

    def test_reload_without_optimizer_states_ignores_stale_group_order(self, tmpdir):
        hidden_dim = 6

        class _CustomLambdaLR(torch.optim.lr_scheduler.LambdaLR):
            pass

        def make_groups(model, reverse=False):
            params = list(model.parameters())
            groups_cfg = [{"params": params[:1], "lr": 0.01}, {"params": params[1:], "lr": 0.02}]
            return groups_cfg[::-1] if reverse else groups_cfg

        src_model = SimpleModel(hidden_dim, nlayers=1)
        source, _, _, _ = deepspeed.initialize(
            config={
                "train_batch_size": 1,
                "zero_optimization": {
                    "stage": 1
                }
            },
            model=src_model,
            optimizer=torch.optim.Adam(make_groups(src_model)),
            lr_scheduler=lambda opt: torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0))
        _train(source, hidden_dim, 1)
        universal_tag = _save_as_universal(source, tmpdir)

        tgt_model = SimpleModel(hidden_dim, nlayers=1)
        target, _, _, _ = deepspeed.initialize(
            config={
                "train_batch_size": 1,
                "zero_optimization": {
                    "stage": 2
                },
                "checkpoint": {
                    "load_universal": True
                }
            },
            model=tgt_model,
            optimizer=torch.optim.Adam(make_groups(tgt_model, reverse=True)),
            lr_scheduler=lambda opt: torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 1.0))
        target.load_checkpoint(tmpdir, tag=universal_tag, load_optimizer_states=True)
        assert target.optimizer.universal_param_group_order == [1, 0]

        # A subsequent reload with load_optimizer_states=False must not reuse the stale group order on the scheduler.
        target.lr_scheduler = _CustomLambdaLR(target.optimizer.optimizer, lambda step: 1.0)
        target.load_checkpoint(tmpdir, tag=universal_tag, load_optimizer_states=False, load_lr_scheduler_states=True)
        target.destroy()


class _PaddedVocabulary(torch.nn.Module):

    def __init__(self, vocab, hidden):
        super().__init__()
        torch.manual_seed(0)
        self.embed = torch.nn.Parameter(torch.randn(vocab, hidden) * 0.1)

    def forward(self, x, y):
        return torch.nn.functional.mse_loss(x @ self.embed.t(), y)


class TestUniversalCheckpointVocabularyIntoZeRO3(DistributedTest):
    """ds_to_universal strips a vocabulary tensor's padding; ZeRO-3 pads it back to its own vocabulary."""
    world_size = 2

    def test_load(self, tmpdir):
        vocab, padded_vocab, hidden = 10, 12, 4

        def build(stage, load_universal):
            model = _PaddedVocabulary(padded_vocab, hidden)
            config = {"train_batch_size": 4, "zero_optimization": {"stage": stage}}
            if load_universal:
                config["checkpoint"] = {"load_universal": True}
            engine, _, _, _ = deepspeed.initialize(model=model,
                                                   optimizer=torch.optim.Adam(model.parameters(), lr=0.1),
                                                   config_params=config)
            return engine

        source = build(1, load_universal=False)
        x, y = torch.randn(2, hidden, device=source.device), torch.randn(2, padded_vocab, device=source.device)
        source.backward(source(x, y))
        source.step()
        expected = [state.cpu() for state in _full_optimizer_states(source)["embed"]]
        universal_tag = _save_and_convert(source, tmpdir, CP_TAG, {
            VOCABULARY_PARAMETER_PATTERNS: [r"^embed$"],
            ORIGINAL_VOCAB_SIZE: vocab
        })

        target = build(3, load_universal=True)
        target.load_checkpoint(tmpdir, tag=universal_tag)
        for expected_state, loaded_state in zip(expected, _full_optimizer_states(target)["embed"]):
            assert torch.equal(loaded_state[:vocab], expected_state[:vocab])
            assert not loaded_state[vocab:].any()
        target.destroy()
