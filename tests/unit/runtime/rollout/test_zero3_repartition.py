# Copyright (c) DeepSpeed Team.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""Contract tests for Zero3Repartition: one ZeRO-3 engine changes its data-parallel ranks in place.

One engine (B) is built over four ranks, trains, shrinks to two ranks, trains, grows back to four, trains, and
shrinks again with the first shrink's (cached) plan. It keeps the global batch, so its accumulation steps double on
two ranks. Every micro-batch is the whole batch on every rank, so every layout computes the same gradient exactly: two
or four equal gradients average without rounding, and halving the loss for two accumulation steps is exact. The
oracle is a plain engine (C) that stays on four ranks and trains on the same batches: after each phase, B's fp32 master
and Adam moments (the full tensors, gathered over its current ranks) must equal C's bit for bit, and the move itself
must keep B's state bit for bit.

A torch AdamW model is no oracle over several steps: plain ZeRO-3 differs from it by 5e-7 after one step, on two and
four ranks alike, and Adam amplifies that to 1e-3 after five steps.

Attention is eager, for deterministic backward passes.
"""

import contextlib
import copy
import inspect
import os
import types
from unittest import mock

import pytest
import torch

import deepspeed
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.checkpoint.affine_transfer_executor import StagingBudget, prepare_transfers
from deepspeed.checkpoint.zero_affine import zero_optimizer_storage_shard
from deepspeed.ops.op_builder import FusedAdamBuilder
from deepspeed.runtime.rollout import zero3_repartition
from deepspeed.runtime.rollout.zero3_repartition import TrainerMPU, Zero3Repartition
from deepspeed.runtime.zero.offload_config import OffloadStateTypeEnum
from deepspeed.utils import groups, safe_get_full_fp32_param, safe_get_full_optimizer_state
from unit.common import DistributedTest

transformers = pytest.importorskip("transformers")
# zero.Init replaces torch.Tensor.__new__, and the first use of a transformers model class imports torch._dynamo, whose
# polyfill of Tensor.__new__ rejects the replacement: load the class before a test builds the model under zero.Init.
Qwen3ForCausalLM = transformers.Qwen3ForCausalLM

CONFIG = {
    "train_micro_batch_size_per_gpu": 1,
    "optimizer": {
        "type": "Adam",
        "params": {
            "lr": 1e-3,
            "weight_decay": 0.01,
            "torch_adam": True
        }
    },
    "zero_optimization": {
        "stage": 3,
        "stage3_param_persistence_threshold": 0
    },
    # The learning rate changes at every step, so a rank that sat out and kept its scheduler or param groups would
    # update with another one.
    "scheduler": {
        "type": "WarmupLR",
        "params": {
            "warmup_min_lr": 1e-4,
            "warmup_max_lr": 1e-3,
            "warmup_num_steps": 20,
            "warmup_type": "linear"
        }
    }
}
MOMENTS = ("exp_avg", "exp_avg_sq")


def tiny_qwen3(spread_norms=True, vocab_size=101):
    """A two-layer Qwen3. ``spread_norms`` draws the norm weights from [0.5, 1.5] instead of leaving them at 1 (not
    under zero.Init, where the parameters are already partitioned when it would write them)."""
    cfg = transformers.Qwen3Config(vocab_size=vocab_size,
                                   hidden_size=64,
                                   intermediate_size=96,
                                   num_hidden_layers=2,
                                   num_attention_heads=4,
                                   num_key_value_heads=2,
                                   head_dim=16,
                                   max_position_embeddings=64,
                                   tie_word_embeddings=False,
                                   attn_implementation="eager")
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(cfg)
    if spread_norms:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "norm" in name:
                    p.uniform_(0.5, 1.5)
    return model


class ScaledQwen3(torch.nn.Module):
    """tiny_qwen3 with its logits scaled per token by ``logit_scale``, which starts at 1, for keeping in fp32: bf16
    logits times an fp32 parameter are fp32, as models use the parameters they keep in fp32 (attention sinks, for
    one). Qwen3's own weights cannot stay fp32 in bf16 training without autocast: a norm's fp32 output reaches a bf16
    Linear.

    The vocabulary has 128 entries, so ``logit_scale`` splits over four and over two ranks with no ragged end: on some
    CPUs, Adam's update of a ragged partition's last elements differs from the same elements inside a larger partition
    by one ulp, also in plain torch."""

    def __init__(self):
        super().__init__()
        self.model = tiny_qwen3(spread_norms=False, vocab_size=128)
        self.logit_scale = torch.nn.Parameter(torch.ones(self.model.config.vocab_size))

    def forward(self, input_ids):
        return self.model(input_ids=input_ids).logits * self.logit_scale


class ShiftedQwen3(torch.nn.Module):
    """tiny_qwen3 with a learned scale and shift of its logits, a parameter of two elements that a forward can leave out
    (``shift=False``). Over four ranks its partition holds data on ranks 0 and 1 and only padding on ranks 2 and 3."""

    def __init__(self):
        super().__init__()
        self.model = tiny_qwen3()
        self.scale_shift = torch.nn.Parameter(torch.tensor([1.0, 0.0]))

    def forward(self, input_ids, shift=True):
        logits = self.model(input_ids=input_ids).logits
        return logits * self.scale_shift[0] + self.scale_shift[1] if shift else logits


class IntegerGradients(torch.nn.Module):
    """One parameter per block, whose gradient is the block's slice of the input. With small integers as input, sums and
    averages over ranks and micro-batches are exact in any order, so ranks may train on different data and layouts
    still agree. Over four ranks the sizes leave ragged ends, padding and ranks without data."""
    SIZES = (5, 64, 1, 7, 130)

    class Block(torch.nn.Module):

        def __init__(self, numel):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.linspace(-1, 1, numel))

        def forward(self, x):
            return (self.weight * x).sum()

    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList(self.Block(numel) for numel in self.SIZES)

    def forward(self, x, backwards=False):
        calls = list(zip(self.blocks, x.split(self.SIZES)))
        return sum(block(part) for block, part in (reversed(calls) if backwards else calls))

    @classmethod
    def micro_batches(cls, step):
        """The step's four micro-batches, all different."""
        generator = torch.Generator().manual_seed(700 + step)
        x = torch.randint(-31, 32, (4, sum(cls.SIZES)), generator=generator)
        return x.float().to(get_accelerator().current_device_name())


class TwoLanes(TrainerMPU):
    """Four ranks as two tensor-parallel lanes of two data-parallel ranks, [0, 1] and [2, 3]."""

    def __init__(self):
        lanes = [TrainerMPU([0, 1]), TrainerMPU([2, 3])]
        tensor_groups = [dist.new_group([0, 2]), dist.new_group([1, 3])]
        lane, index = divmod(dist.get_rank(), 2)
        self.ranks, self._dp = lanes[lane].ranks, lanes[lane].get_data_parallel_group()
        self._mp, self._lane = tensor_groups[index], lane

    def get_model_parallel_world_size(self):
        return 2

    def get_model_parallel_rank(self):
        return self._lane

    get_tensor_model_parallel_world_size = get_model_parallel_world_size
    get_tensor_model_parallel_rank = get_model_parallel_rank


class SequenceLanes(TrainerMPU):
    """An mpu that reports sequence parallelism over two ranks beside its data-parallel ranks."""

    def get_sequence_parallel_world_size(self):
        return 2

    def get_sequence_parallel_group(self):
        return self._mp  # not used: an engine is only built with this mpu, or refuses it


class ReversedGroup(TrainerMPU):
    """An mpu whose data-parallel group has ``ranks`` in descending order, so its first rank is the highest one."""

    def __init__(self, ranks):
        super().__init__(ranks)
        # Not through deepspeed.comm, whose new_group always sorts the ranks.
        self._dp = torch.distributed.new_group(self.ranks[::-1], sort_ranks=False)


def raised(fn):
    """What ``fn`` raised on every rank ('' where it returned). A rank that raised alone would leave the others in the
    next collective, so the ranks compare notes here."""
    try:
        fn()
        mine = ""
    except Exception as err:
        mine = f"{type(err).__name__}: {err}" + (f" (from {err.__cause__})" if err.__cause__ else "")
    everyone = [None] * dist.get_world_size()
    dist.all_gather_object(everyone, mine)
    return everyone


def in_the_module(**functions):
    """Replace these functions of torch in the repartition's module only: torch's own collectives allocate too."""
    return mock.patch.object(zero3_repartition, "torch", types.SimpleNamespace(**{**vars(torch), **functions}))


def scaler_state(engine):
    """What a loss scaler carries from step to step (fp16's dynamic scaler; a static one has only its scale)."""
    scaler = engine.optimizer.loss_scaler
    return scaler.cur_scale, getattr(scaler, "cur_iter", None), getattr(scaler, "last_overflow_iter", None)


def full_state(engine):
    """Every trainable parameter's full fp32 master and moments (collective over the engine's ranks)."""
    state = {}
    for name, p in engine.module.named_parameters():
        state[f"fp32:{name}"] = safe_get_full_fp32_param(p).clone()
        for k in MOMENTS:
            state[f"{k}:{name}"] = safe_get_full_optimizer_state(p, k).clone()
    return state


class TestZero3Repartition(DistributedTest):
    world_size = 4

    @pytest.mark.parametrize("dtype", ["fp32", "bf16"])
    def test_training_continues_across_dp_sizes(self, dtype):
        device = torch.device(get_accelerator().current_device_name())
        rank = dist.get_rank()
        config = copy.deepcopy(CONFIG)
        if dtype == "bf16":
            if not get_accelerator().is_bf16_supported():
                pytest.skip("bf16 is not supported")
            config["bf16"] = {"enabled": True}
        # Each engine its own mpu, all made by every rank in the same order.
        b4, b2, b23, c_mpu = (TrainerMPU(ranks) for ranks in ([0, 1, 2, 3], [0, 1], [2, 3], [0, 1, 2, 3]))
        # Every rank first builds a model of another size of its own, so ZeRO-3 numbers the modules and parameters of
        # the engines below differently on every rank; the members' fetch traces must still compare equal.
        own_mpu = [TrainerMPU([r]) for r in range(4)][rank]
        other = torch.nn.Sequential(*(torch.nn.Linear(4, 4) for _ in range(1 + rank)))
        deepspeed.initialize(model=other, model_parameters=other.parameters(), config=CONFIG, mpu=own_mpu)[0].destroy()

        def build(cfg, mpu):
            model = tiny_qwen3()
            return deepspeed.initialize(model=model, model_parameters=model.parameters(), config=cfg, mpu=mpu)[0]

        engine, plain = build(config, b4), build(config, c_mpu)
        numel = sum(p.ds_numel for p in plain.module.parameters())
        problems = []  # this rank's failed checks, raised on every rank together (see agree)
        steps = 0

        def check(ok, what):
            if not ok:
                problems.append(what)

        def agree(where):
            # Some checks run on part of the ranks; a rank that raised alone would leave the others in the next
            # collective, so every rank raises together here.
            everyone = [None] * dist.get_world_size()
            dist.all_gather_object(everyone, problems)
            failed = {r: p for r, p in enumerate(everyone) if p}
            assert not failed, f"{where}: {failed}"

        def guarded(what, fn, *args):
            # An exception on the ranks of a two-rank phase would leave ranks 2 and 3 in the next collective: it is
            # recorded instead, and every rank raises at the next agree.
            try:
                fn(*args)
            except Exception as err:
                problems.append(f"{what} raised {type(err).__name__}: {err}")

        snapshots = []

        def check_layout(ranks):
            # Only active ranks query the engine. A later move must leave earlier snapshots intact.
            layout = engine.get_parallel_layout()
            snapshots.append((layout, tuple(ranks)))
            for saved, expected in snapshots:
                check(saved.dp.ranks == expected, f"DP ranks {saved.dp.ranks}, expected {expected}")
                check(saved.dp.rank == expected.index(rank), f"DP rank {saved.dp.rank} in {expected}")
                check(saved.dp.world_size == len(expected), f"DP size {saved.dp.world_size} for {expected}")
                check(saved.tp.ranks == (rank, ) and saved.tp.rank == 0, f"TP layout {saved.tp}")

        def train(pairs):
            # One batch per step for every engine; every micro-batch is the whole batch on every rank of a layout,
            # ``gas`` micro-batches per step. C trains on all four ranks every step.
            nonlocal steps
            batch = torch.randint(1, 101, (4, 6), generator=torch.Generator().manual_seed(100 + steps)).to(device)

            def micro_steps(e, gas):
                for _ in range(gas):
                    loss = e(input_ids=batch).logits.float().mean()
                    e.backward(loss)
                    e.step()

            steps += 1
            for e, ranks in pairs + [(plain, [0, 1, 2, 3])]:
                if rank in ranks:
                    if e is engine:
                        guarded(f"layout before step {steps}", check_layout, ranks)
                    gas = 4 // len(ranks)
                    check(e.gradient_accumulation_steps() == gas, f"accumulation {e.gradient_accumulation_steps()}")
                    guarded(f"step {steps}", micro_steps, e, gas)
                agree(f"step {steps}")  # before the next engine, whose collectives may span the ranks that failed

        def check_equal(after, before, what):
            check(after.keys() == before.keys(), f"{what}: entries differ")
            bad = {
                k: (after[k] - before[k]).abs().max().item()
                for k in before if k in after and not torch.equal(after[k], before[k])
            }
            check(not bad, f"{what}: {len(bad)} of {len(before)} differ, e.g. {dict(list(bad.items())[:3])}")

        def check_against_plain(where, ranks):
            expected = full_state(plain)  # every rank: C is over all four
            if rank in ranks:
                check_equal(full_state(engine), expected, f"B vs C {where}")
            agree(where)

        # Three steps, so that the micro-step counter (3) is not a multiple of the next layout's accumulation steps.
        for _ in range(3):
            train([(engine, [0, 1, 2, 3])])
        before = full_state(engine)
        check_against_plain("on four ranks", [0, 1, 2, 3])

        # Shrink: ranks 2 and 3 leave and give back their state.
        allocated = get_accelerator().memory_allocated()
        to_two, to_four = Zero3Repartition(engine, b2), Zero3Repartition(engine, b4)
        guarded("the shrink", to_two.execute)
        agree("the shrink")
        # The CPU accelerator reports the process's resident memory, which does not shrink when tensors are freed.
        if rank in (2, 3) and get_accelerator().device_name() != "cpu":
            # A quarter of the model's lp (= fp32 master for fp32) or fp32 master, two moments and gradients.
            freed = allocated - get_accelerator().memory_allocated()
            check(freed >= 3 * 4 * numel // 4, f"freed only {freed} bytes")
        # Every rank had stepped, so the members keep their complete fetch traces (no step without prefetching).
        check(not to_two.trace_restarted, "the shrink restarted complete traces")
        if rank in (0, 1):
            check(engine.optimizer.parameter_offload.get_param_coordinator().is_complete_trace(), "trace after shrink")
            check_equal(full_state(engine), before, "B's move to two ranks")
            check(engine.gradient_accumulation_steps() == 2, "accumulation after the shrink")
            check(engine.dp_world_size == 2, "dp_world_size after the shrink")
        agree("after the shrink")
        for _ in range(2):
            train([(engine, [0, 1])])
        before = full_state(engine) if rank in (0, 1) else None
        check_against_plain("on two ranks", [0, 1])

        # Grow: ranks 2 and 3 come back, filled from ranks 0 and 1, and take over the step counters.
        guarded("the grow", to_four.execute)
        agree("the grow")
        after = full_state(engine)
        if rank in (0, 1):
            check_equal(after, before, "B's move back to four ranks")
        check(engine.gradient_accumulation_steps() == 1, "accumulation after the grow")
        check(engine.global_steps == 5, f"global_steps {engine.global_steps}")
        counters = [None] * 4
        dist.all_gather_object(counters, (engine.global_steps, engine.global_samples, engine.micro_steps))
        check(len(set(counters)) == 1, f"counters differ: {counters}")
        agree("after the grow")
        train([(engine, [0, 1, 2, 3])])
        check_against_plain("after a step back on four ranks", [0, 1, 2, 3])

        # Shrink again with the same object: the source has the first shrink's ranks and partition sizes (DeepSpeed
        # built that layout, the grow installed this one), so the first plan serves again; B must still match C.
        first_plans = to_two.plans
        guarded("the second shrink", to_two.execute)
        agree("the second shrink")
        check(to_two.plan_cached and to_two.plans is first_plans, "the second shrink made a new plan")
        train([(engine, [0, 1])])
        check_against_plain("on two ranks again", [0, 1])

        # Over to ranks 2 and 3, then back to four: the grow's object now moves from other ranks with the same partition
        # sizes, so it must plan anew rather than reuse its plan from ranks 0 and 1.
        guarded("the move to ranks 2 and 3", Zero3Repartition(engine, b23).execute)
        agree("the move to ranks 2 and 3")
        train([(engine, [2, 3])])
        guarded("the grow from ranks 2 and 3", to_four.execute)
        agree("the grow from ranks 2 and 3")
        check(not to_four.plan_cached, "the grow from ranks 2 and 3 reused the plan from ranks 0 and 1")
        train([(engine, [0, 1, 2, 3])])
        check_against_plain("back on four ranks from ranks 2 and 3", [0, 1, 2, 3])

    def test_ranks_that_never_stepped_rejoin(self):
        # The engine shrinks before its first step, so ranks 2 and 3 join the grow without a parameter fetch trace
        # while ranks 0 and 1 have a complete one. ZeRO-3 compares a trace that is not complete with the other ranks'
        # in a collective; without a common restart the first step after the grow fails (a list-length disagreement)
        # or hangs. Then it shrinks again with the same object, from the same source layout as its first shrink, when
        # the optimizer had no moments yet: this time the moments must move too. B must match C, which trains on four
        # ranks throughout.
        device = torch.device(get_accelerator().current_device_name())
        rank = dist.get_rank()
        b4, b2, c_mpu = (TrainerMPU(ranks) for ranks in ([0, 1, 2, 3], [0, 1], [0, 1, 2, 3]))
        engines = []
        for mpu in (b4, c_mpu):
            model = tiny_qwen3()
            engines.append(
                deepspeed.initialize(model=model, model_parameters=model.parameters(), config=CONFIG, mpu=mpu)[0])
        engine, plain = engines
        to_two, to_four = Zero3Repartition(engine, b2), Zero3Repartition(engine, b4)
        to_two.execute()
        layouts = [[0, 1], [0, 1], [0, 1, 2, 3], [0, 1]]
        for step, ranks in enumerate(layouts):
            batch = torch.randint(1, 101, (4, 6), generator=torch.Generator().manual_seed(200 + step)).to(device)
            if step == 2:
                to_four.execute()
                assert to_four.trace_restarted, "ranks without a fetch trace joined ranks with one, and nobody restarted"
            if step == 3:
                to_two.execute()
            for e, members in ((engine, ranks), (plain, [0, 1, 2, 3])):
                if rank in members:
                    for _ in range(4 // len(members)):
                        e.backward(e(input_ids=batch).logits.float().mean())
                        e.step()
                dist.barrier()
        expected = full_state(plain)
        if rank in layouts[-1]:
            got = full_state(engine)
            bad = [k for k in expected if not torch.equal(got[k], expected[k])]
            assert not bad, f"{len(bad)} of {len(expected)} differ from the engine that stayed on four ranks: {bad[:3]}"

    def test_unused_parameter_after_a_change(self):
        # At each accumulation boundary ZeRO-3 zeroes the gradient partitions that the window did not write, so that a
        # parameter without a gradient (a skipped branch, an unused expert) is not updated again with its last one. It
        # lists the parameters that have data in this rank's partition once, at the first boundary, and that list
        # depends on the layout. B shrinks to ranks 2 and 3, where scale_shift has data on both while it had only
        # padding there over four ranks, trains a step that uses scale_shift and one that does not, then grows back and
        # does the same. A list kept from the old layout leaves scale_shift out on ranks 2 and 3, which then apply the
        # first step's gradient again. C trains on four ranks throughout.
        device = torch.device(get_accelerator().current_device_name())
        rank = dist.get_rank()
        b4, b23, c_mpu = (TrainerMPU(ranks) for ranks in ([0, 1, 2, 3], [2, 3], [0, 1, 2, 3]))
        engines = []
        for mpu in (b4, c_mpu):
            model = ShiftedQwen3()
            engines.append(
                deepspeed.initialize(model=model, model_parameters=model.parameters(), config=CONFIG, mpu=mpu)[0])
        engine, plain = engines
        problems = []

        def agree(where):
            everyone = [None] * dist.get_world_size()
            dist.all_gather_object(everyone, problems)
            failed = {r: p for r, p in enumerate(everyone) if p}
            assert not failed, f"{where}: {failed}"

        def train(step, ranks, shift):
            batch = torch.randint(1, 101, (4, 6), generator=torch.Generator().manual_seed(400 + step)).to(device)
            for e, members in ((engine, ranks), (plain, [0, 1, 2, 3])):
                if rank in members:
                    for _ in range(4 // len(members)):
                        e.backward(e(batch, shift=shift).float().mean())
                        e.step()
                dist.barrier()

        def check_against_plain(where, ranks):
            expected = full_state(plain)
            if rank in ranks:
                got = full_state(engine)
                bad = [k for k in expected if not torch.equal(got[k], expected[k])]
                if bad:
                    problems.append(f"{where}: {len(bad)} of {len(expected)} differ from C: {bad[:6]}")
            agree(where)

        to_two, to_four = Zero3Repartition(engine, b23), Zero3Repartition(engine, b4)
        for step in range(2):
            train(step, [0, 1, 2, 3], shift=True)
        to_two.execute()
        train(2, [2, 3], shift=True)
        train(3, [2, 3], shift=False)
        check_against_plain("on ranks 2 and 3", [2, 3])
        to_four.execute()
        train(4, [0, 1, 2, 3], shift=True)
        train(5, [0, 1, 2, 3], shift=False)
        check_against_plain("back on four ranks", [0, 1, 2, 3])

    def test_parameters_kept_in_fp32(self):
        # data_types.keep_in_fp32_modules keeps ScaledQwen3's logit_scale in fp32 beside the bf16 weights (applied by
        # zero.Init): ZeRO-3 then holds a low-precision buffer and a gradient buffer per dtype, and the kept parameter's
        # fp32 master is its partition itself. The engine (B) shrinks to two ranks, trains, grows back and trains. It
        # must keep both dtypes, move its state bit for bit and match C, which trains on four ranks throughout; the kept
        # parameter's forward value must stay its fp32 master. The scale starts at 1, where bf16 values are 2**-8 and
        # 2**-7 apart and Adam moves it by about the learning rate, so a kept parameter stored, reduced or updated in
        # bf16 differs.
        if not get_accelerator().is_bf16_supported():
            pytest.skip("bf16 is not supported")
        device = torch.device(get_accelerator().current_device_name())
        rank = dist.get_rank()
        config = copy.deepcopy(CONFIG)
        config["bf16"] = {"enabled": True}
        config["data_types"] = {"keep_in_fp32_modules": ["logit_scale"]}
        b4, b2, c_mpu = (TrainerMPU(ranks) for ranks in ([0, 1, 2, 3], [0, 1], [0, 1, 2, 3]))
        engines = []
        for mpu in (b4, c_mpu):
            # zero.Init partitions over data_parallel_group (the world when none is given), not over mpu's group.
            with deepspeed.zero.Init(config_dict_or_path=config, data_parallel_group=mpu.get_data_parallel_group()):
                model = ScaledQwen3()
            engines.append(
                deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config, mpu=mpu)[0])
        engine, plain = engines
        expected_dtypes = {
            n: torch.float32 if n == "logit_scale" else torch.bfloat16
            for n, _ in engine.module.named_parameters()
        }
        problems = []

        def agree(where):
            everyone = [None] * dist.get_world_size()
            dist.all_gather_object(everyone, problems)
            failed = {r: p for r, p in enumerate(everyone) if p}
            assert not failed, f"{where}: {failed}"

        def dtypes():
            return {n: p.ds_tensor.dtype for n, p in engine.module.named_parameters()}

        def check_kept(where):
            # On the engine's ranks (collective over them).
            if dtypes() != expected_dtypes:
                problems.append(f"{where}: partition dtypes {dtypes()}")
            p = engine.module.logit_scale
            master = safe_get_full_fp32_param(p)
            with deepspeed.zero.GatheredParameters([p]):
                if not torch.equal(p.data, master):
                    problems.append(f"{where}: logit_scale's forward value is not its fp32 master")

        def check_against_plain(where, ranks):
            expected = full_state(plain)
            if rank in ranks:
                got = full_state(engine)
                bad = [k for k in expected if not torch.equal(got[k], expected[k])]
                if bad:
                    problems.append(f"{where}: {len(bad)} of {len(expected)} differ from C, e.g. {bad[:3]}")
                check_kept(where)
            agree(where)

        def train(step, ranks):
            batch = torch.randint(1, 101, (4, 6), generator=torch.Generator().manual_seed(300 + step)).to(device)
            for e, members in ((engine, ranks), (plain, [0, 1, 2, 3])):
                if rank in members:
                    for _ in range(4 // len(members)):
                        e.backward(e(batch).mean())
                        e.step()
                dist.barrier()

        assert dtypes() == expected_dtypes, f"zero.Init kept no parameter in fp32, nothing to test: {dtypes()}"
        to_two, to_four = Zero3Repartition(engine, b2), Zero3Repartition(engine, b4)
        for step in range(3):
            train(step, [0, 1, 2, 3])
        check_against_plain("on four ranks", [0, 1, 2, 3])
        before = full_state(engine)
        to_two.execute()
        if rank in (0, 1):
            if any(not torch.equal(v, before[k]) for k, v in full_state(engine).items()):
                problems.append("the move to two ranks changed the state")
        agree("after the shrink")
        for step in range(3, 5):
            train(step, [0, 1])
        check_against_plain("on two ranks", [0, 1])
        before = full_state(engine) if rank in (0, 1) else None
        to_four.execute()
        after = full_state(engine)
        if rank in (0, 1) and any(not torch.equal(v, before[k]) for k, v in after.items()):
            problems.append("the move back to four ranks changed the state")
        agree("after the grow")
        train(5, [0, 1, 2, 3])
        check_against_plain("back on four ranks", [0, 1, 2, 3])

    def test_dynamic_loss_scale_follows_the_engine(self):
        # fp16's dynamic loss scaler changes at optimizer steps: here a step overflows while ranks 2 and 3 sit out,
        # which halves the scale. After the grow every rank must scale by the staying ranks' scale and count from their
        # iteration, as the engine that stays on four ranks does; a rank that kept its own would scale its loss and
        # unscale its partition by another factor than the ranks it reduces with. The skipped step must reach the ranks
        # that sat out as well.
        if not get_accelerator().is_fp16_supported():
            pytest.skip("fp16 is not supported")
        device = torch.device(get_accelerator().current_device_name())
        rank = dist.get_rank()
        config = copy.deepcopy(CONFIG)
        config["fp16"] = {
            "enabled": True,
            "loss_scale": 0,
            "initial_scale_power": 8,
            "loss_scale_window": 2,
            "hysteresis": 1,
            "min_loss_scale": 1
        }
        b4, b2, c_mpu = (TrainerMPU(ranks) for ranks in ([0, 1, 2, 3], [0, 1], [0, 1, 2, 3]))
        engines = []
        for mpu in (b4, c_mpu):
            model = tiny_qwen3()
            engines.append(
                deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config, mpu=mpu)[0])
        engine, plain = engines

        def train(step, ranks, factor=1.0):
            batch = torch.randint(1, 101, (4, 6), generator=torch.Generator().manual_seed(500 + step)).to(device)
            for e, members in ((engine, ranks), (plain, [0, 1, 2, 3])):
                if rank in members:
                    for _ in range(4 // len(members)):
                        e.backward(e(input_ids=batch).logits.float().mean() * factor)
                        e.step()
                dist.barrier()

        def check_scalers(where):
            expected, got = ((scaler_state(e), e.skipped_steps, e.was_step_applied()) for e in (plain, engine))
            everyone = [None] * dist.get_world_size()
            dist.all_gather_object(everyone, got)
            assert all(got == expected for got in everyone), f"{where}: {everyone}, expected {expected}"

        to_two, to_four = Zero3Repartition(engine, b2), Zero3Repartition(engine, b4)
        for step in range(3):
            train(step, [0, 1, 2, 3])
        left_with = scaler_state(plain)
        to_two.execute()
        train(3, [0, 1])
        train(4, [0, 1], factor=float("inf"))
        assert plain.skipped_steps == 1 and not plain.was_step_applied(), "the step did not overflow"
        assert scaler_state(
            plain)[0] != left_with[0], "the scale is what it was, so the test would not see a stale one"
        to_four.execute()
        check_scalers("after the grow")
        train(5, [0, 1, 2, 3])
        check_scalers("after a step back on four ranks")

    @pytest.mark.parametrize("unsupported", ["bf16_master", "amsgrad_in_one_group"])
    def test_unsupported_optimizer_state_is_refused_on_every_rank(self, unsupported):
        # The move is one batch of fp32 tensors, and every sub-group is moved and rebuilt with the first one's state.
        # Low-precision master weights and optimizer states, or optimizer state that differs between parameter groups,
        # would be refused by the executor or left behind: every rank must raise before anything moves, and the engine
        # must train on unchanged.
        device = torch.device(get_accelerator().current_device_name())
        b4, b2 = (TrainerMPU(ranks) for ranks in ([0, 1, 2, 3], [0, 1]))
        config = copy.deepcopy(CONFIG)
        model = tiny_qwen3()
        if unsupported == "bf16_master":
            if not get_accelerator().is_bf16_supported():
                pytest.skip("bf16 is not supported")
            config["bf16"] = {"enabled": True, "bf16_master_weights_and_grads": True, "bf16_optimizer_states": True}
            engine = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config, mpu=b4)[0]
            expected = "fp32 master weights and optimizer states"
        else:
            del config["optimizer"]
            params = list(model.parameters())
            optimizer = torch.optim.Adam([{"params": params[:-1]}, {"params": params[-1:], "amsgrad": True}], lr=1e-3)
            engine = deepspeed.initialize(model=model, optimizer=optimizer, config=config, mpu=b4)[0]
            expected = "same optimizer state in every parameter group"

        def step(seed):
            batch = torch.randint(1, 101, (4, 6), generator=torch.Generator().manual_seed(seed)).to(device)
            engine.backward(engine(input_ids=batch).logits.float().mean())
            engine.step()

        step(600)
        before = full_state(engine)
        with pytest.raises(RuntimeError, match=expected):
            Zero3Repartition(engine, b2).execute()
        after = full_state(engine)
        assert all(torch.equal(after[k], before[k]) for k in before), "the refused move changed the state"
        assert engine.dp_world_size == 4
        step(601)

    @pytest.mark.parametrize(
        "mode", ["torch_autocast", "quantized_gradients", "quantized_weights", "zenflow", "lanes", "sequence_lanes"])
    def test_unsupported_modes_are_refused_on_every_rank(self, mode):
        # Each keeps state or groups that the move does not carry or remake (see _check): refused before anything moves.
        config = copy.deepcopy(CONFIG)
        zero = config["zero_optimization"]
        expected = mode.replace("_", " ")
        if mode == "torch_autocast":
            config["torch_autocast"] = {"enabled": True, "dtype": "fp16"}
            expected = "fp16 torch_autocast"
        elif mode == "quantized_gradients":
            zero["zero_quantized_gradients"] = True
        elif mode == "quantized_weights":
            if get_accelerator().device_name() == "cpu":
                pytest.skip("the quantizer is not implemented on CPU")
            zero["zero_quantized_nontrainable_weights"] = True
        elif mode == "zenflow":
            zero["zenflow"] = {
                "topk_ratio": 0.3,
                "select_strategy": "step",
                "select_interval": 6,
                "update_interval": 3,
                "full_warm_up_rounds": 0,
                "overlap_step": False
            }
            expected = "ZenFlow"
        elif mode == "lanes":
            expected = "tensor parallelism"
        elif mode == "sequence_lanes":
            expected = "sequence parallelism"
        half = TrainerMPU([0, 1])
        lanes = {"lanes": TwoLanes, "sequence_lanes": lambda: SequenceLanes([0, 1, 2, 3])}
        mpu = lanes[mode]() if mode in lanes else TrainerMPU([0, 1, 2, 3])
        model = torch.nn.Linear(8, 8)
        engine = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config, mpu=mpu)[0]
        groups.mpu = half  # one per process: an engine built later, without these lanes, sets its own
        errors = raised(Zero3Repartition(engine, half).execute)
        assert all(expected in e for e in errors), errors

    @pytest.mark.parametrize("target", ["sequence_parallel", "reversed_group"])
    def test_a_target_mpu_the_move_cannot_follow_is_refused_on_every_rank(self, target):
        # An mpu other than TrainerMPU can bring sequence parallelism that the engine does not have, or a group whose
        # ranks are not in ascending order. The plans place the partitions in ascending order and the engine by its rank
        # in the group, so with equal partitions a move to such a group would succeed and swap the ranks' weights.
        engine_mpu, half = TrainerMPU([0, 1, 2, 3]), TrainerMPU([0, 1])
        if target == "sequence_parallel":
            mpu, expected = SequenceLanes([0, 1]), "sequence parallelism"
        else:
            if "sort_ranks" not in inspect.signature(torch.distributed.new_group).parameters:
                pytest.skip("this torch always sorts a group's ranks")
            mpu, expected = ReversedGroup([0, 1]), "global ranks [1, 0]"
        model = IntegerGradients()
        engine = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=CONFIG,
                                      mpu=engine_mpu)[0]

        def train(step, ranks):
            if dist.get_rank() in ranks:
                x = IntegerGradients.micro_batches(step)
                for k in range(ranks.index(dist.get_rank()), 4, len(ranks)):
                    engine.backward(engine(x[k]))
                    engine.step()
            dist.barrier()

        train(0, [0, 1, 2, 3])
        before = full_state(engine)
        errors = raised(Zero3Repartition(engine, mpu).execute)
        assert all(expected in e for e in errors), errors
        after = full_state(engine)
        assert all(torch.equal(after[k], before[k]) for k in before), "the refused move changed the state"
        assert engine.mpu is engine_mpu and engine.dp_world_size == 4
        assert not any(raised(Zero3Repartition(engine, half).execute))
        train(1, [0, 1])

    def test_only_a_settled_engine_with_every_parameter_trained_moves(self):
        # A move between a backward and its step would drop the gradient: ZeRO-3 counts a micro-step only at the next
        # forward, so without accumulation nothing but the finished backward shows it. A parameter frozen after
        # deepspeed.initialize is still in the optimizer's groups but has no shard to move, and would come out zeroed.
        engine_mpu, half = TrainerMPU([0, 1, 2, 3]), TrainerMPU([0, 1])
        model = IntegerGradients()
        engine = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=CONFIG,
                                      mpu=engine_mpu)[0]
        to_two = Zero3Repartition(engine, half)
        engine.backward(engine(engine.module.micro_batches(0)[dist.get_rank()]))
        errors = raised(to_two.execute)
        assert all("gradients are pending" in e for e in errors), errors
        engine.step()

        frozen = engine.module.blocks[1].weight
        before = full_state(engine)
        frozen.requires_grad_(False)
        errors = raised(to_two.execute)
        assert all("parameters are all trained" in e for e in errors), errors
        frozen.requires_grad_(True)
        after = full_state(engine)
        assert all(torch.equal(after[k], before[k]) for k in before), "a refused move changed the state"
        assert not any(raised(to_two.execute))

    def test_a_refused_transfer_leaves_the_engine_as_it_was(self):
        # What only the transfer can refuse (a staging budget below one element), or fails on one rank alone (an
        # allocation), must be refused on every rank before the engine changes: it keeps its state and layout, a rank
        # outside the layout does not count as a member, and the same move works afterwards.
        rank = dist.get_rank()
        b4, b2, c_mpu = (TrainerMPU(ranks) for ranks in ([0, 1, 2, 3], [0, 1], [0, 1, 2, 3]))
        engines = []
        for mpu in (b4, c_mpu):
            model = IntegerGradients()
            engines.append(
                deepspeed.initialize(model=model, model_parameters=model.parameters(), config=CONFIG, mpu=mpu)[0])
        engine, plain = engines

        def train(step, ranks):
            x = IntegerGradients.micro_batches(step)
            for e, members in ((engine, ranks), (plain, [0, 1, 2, 3])):
                if rank in members:
                    for k in range(members.index(rank), 4, len(members)):
                        e.backward(e(x[k]))
                        e.step()
                dist.barrier()

        def out_of_memory(name, dtype):
            """torch.<name> fails for this dtype in the repartition's module."""
            allocate = getattr(torch, name)

            def fail(*args, **kwargs):
                if kwargs.get("dtype") == dtype:
                    raise RuntimeError("out of memory")
                return allocate(*args, **kwargs)

            return in_the_module(**{name: fail})

        def refused(mpu, members):
            before = full_state(engine) if rank in members else {}
            errors = raised(Zero3Repartition(engine, mpu, budget=StagingBudget(bytes_per_peer=1)).execute)
            assert all("AffineTransferExecutionError" in e for e in errors), errors
            # Rank 1, which is in both layouts, has no room for its first new partitions, or for all that the move
            # needs, which is reserved as bytes.
            for name, dtype in (("zeros", torch.float32), ("empty", torch.uint8)):
                with out_of_memory(name, dtype) if rank == 1 else contextlib.nullcontext():
                    errors = raised(Zero3Repartition(engine, mpu).execute)
                assert all("AffineTransferExecutionError" in e for e in errors), errors
                assert "out of memory" in errors[1], errors
            changed = []
            if rank in members:
                after = full_state(engine)
                changed = [k for k in before if not torch.equal(after[k], before[k])]
            found = [None] * dist.get_world_size()
            dist.all_gather_object(found, (changed, Zero3Repartition.holds_state(engine), engine.dp_world_size))
            expected = [([], True, len(members)) if r in members else ([], False, 4) for r in range(4)]
            assert found == expected, found

        train(0, [0, 1, 2, 3])
        refused(b2, [0, 1, 2, 3])
        Zero3Repartition(engine, b2).execute()
        train(1, [0, 1])
        refused(b4, [0, 1])
        Zero3Repartition(engine, b4).execute()
        train(2, [0, 1, 2, 3])
        got, expected = full_state(engine), full_state(plain)
        for k in expected:
            torch.testing.assert_close(got[k], expected[k], rtol=1e-6, atol=1e-7, msg=lambda m: f"{k}: {m}")

    @pytest.mark.parametrize("dtype", ["fp32", "bf16"])
    @pytest.mark.parametrize("roomy", [True, False])
    def test_a_rank_that_stays_does_not_hold_both_layouts(self, dtype, roomy):
        # The partitions' memory at every allocation of the move, on the ranks in both layouts. Before it starts, the
        # move must also look for room for the whole new layout, and where that is missing, for no less and little more
        # than it needs beyond the old layout.
        rank = dist.get_rank()
        four, two = TrainerMPU([0, 1, 2, 3]), TrainerMPU([0, 1])
        model = IntegerGradients()
        config = dict(CONFIG, bf16={"enabled": dtype == "bf16"})
        engine = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config, mpu=four)[0]
        x = IntegerGradients.micro_batches(0)[rank]
        engine.backward(engine(x if dtype == "fp32" else x.bfloat16()))
        engine.step()

        def partitions():
            opt = engine.optimizer
            tensors = [*opt.lp_param_buffers.values(), *opt.grad_partitions_flat_buffers.values()]
            for flat in opt.fp32_partitioned_groups_flat:
                tensors += [flat, *(opt.optimizer.state[flat][k] for k in MOMENTS)]
            # A master that is the low-precision partition shares its storage.
            return list({t.untyped_storage()._cdata: t.untyped_storage() for t in tensors}.values())

        def held(storages):
            return sum(storage.nbytes() for storage in storages)

        budget = 16  # bytes staged per peer and direction, little beside the partitions
        problems = []
        for mpu in (two, four):
            storages, asked, most = partitions(), [], 0
            before = held(storages)

            def tracked_zeros(*args, **kwargs):
                nonlocal most
                buffer = torch.zeros(*args, **kwargs)
                if buffer.device.type != "meta":
                    storages.append(buffer.untyped_storage())
                    most = max(most, held(storages))
                return buffer

            def tracked_empty(*args, **kwargs):
                if kwargs.get("dtype") == torch.uint8:
                    asked.append(args[0])
                    if len(asked) == 1 and not roomy:
                        raise RuntimeError("no room for everything")
                return torch.empty(*args, **kwargs)

            with in_the_module(zeros=tracked_zeros, empty=tracked_empty):
                stats = Zero3Repartition(engine, mpu, budget=StagingBudget(budget)).execute()
            if rank < 2:
                after = held(partitions())
                master = held({flat.untyped_storage() for flat in engine.optimizer.fp32_partitioned_groups_flat})
                shards = [
                    zero_optimizer_storage_shard(p, k) for p in engine.module.parameters() for k in (None, *MOMENTS)
                ]
                # The grow holds the most during its first batch, which also stages.
                least = most - before + (budget if mpu is four else 0)
                bounds = [(after, after + 2 * 3 * budget)]
                if not roomy:
                    bounds.append((least, most - before + 2 * 3 * budget))
                found = {
                    "memory": most <= max(after, before + master),
                    "asked": [low <= size <= high for size, (low, high) in zip(asked, bounds)] == [True] * len(asked),
                    "times": len(asked) == len(bounds),
                    "stats": stats.received_bytes + stats.local_copy_bytes == sum(4 * s.numel() for s in shards)
                }
                if not all(found.values()):
                    problems.append((found, before, most, after, master, asked, stats))
        everyone = [None] * dist.get_world_size()
        dist.all_gather_object(everyone, problems)
        assert not any(everyone), everyone

    @pytest.mark.parametrize("batches", [1, 3])
    def test_a_move_that_fails_halfway_says_that_the_state_is_lost(self, batches):
        # The old master is freed when rank 1 finds no memory, for the moments or, after all three batches, for the
        # partitions that are not moved. No rank may take the engine for usable after that.
        rank = dist.get_rank()
        model = IntegerGradients()
        four, two = TrainerMPU([0, 1, 2, 3]), TrainerMPU([0, 1])
        engine = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=CONFIG, mpu=four)[0]
        x = IntegerGradients.micro_batches(0)[rank]
        engine.backward(engine(x))
        engine.step()
        prepared = []

        def zeros(*args, **kwargs):
            if rank == 1 and len(prepared) == batches and str(kwargs["device"]) != "meta":
                raise RuntimeError("out of memory")
            return torch.zeros(*args, **kwargs)

        def prepare(*args, **kwargs):
            handle = prepare_transfers(*args, **kwargs)
            prepared.append(handle)
            return handle

        with in_the_module(zeros=zeros), mock.patch.object(zero3_repartition, "prepare_transfers", prepare):
            errors = raised(Zero3Repartition(engine, two).execute)
        assert len(prepared) == batches
        assert all("state is lost" in e for e in errors), errors
        assert "out of memory" in errors[1], errors

        assert not Zero3Repartition.holds_state(engine)
        errors = raised(Zero3Repartition(engine, two).execute)
        assert all("no rank holds" in e for e in errors), errors

    @pytest.mark.parametrize("dtype", ["fp32", "bf16"])
    @pytest.mark.parametrize("batches", [1, 2, 3])
    def test_a_move_that_runs_out_of_memory_on_a_full_device_is_undone(self, batches, dtype):
        # Rank 1 has room for the move in turns but not for all of the new partitions beside the old ones. Memory it
        # frees may not come back to it, so it can still find none after some batches. Every rank must then have the
        # old layout again, with the same values, and train on as if nothing had happened.
        rank = dist.get_rank()
        four, two, c_mpu = (TrainerMPU(ranks) for ranks in ([0, 1, 2, 3], [0, 1], [0, 1, 2, 3]))
        config = dict(CONFIG, bf16={"enabled": dtype == "bf16"})
        engines = []
        for mpu in (four, c_mpu):
            model = IntegerGradients()
            engines.append(
                deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config, mpu=mpu)[0])
        engine, plain = engines

        def train(step, ranks):
            x = IntegerGradients.micro_batches(step)
            if dtype == "bf16":
                x = [batch.bfloat16() for batch in x]
            for e, members in ((engine, ranks), (plain, [0, 1, 2, 3])):
                if rank in members:
                    for k in range(members.index(rank), 4, len(members)):
                        e.backward(e(x[k]))
                        e.step()
                dist.barrier()

        train(0, [0, 1, 2, 3])
        before = full_state(engine)
        # The fp32 master, two moments and the gradients, and in bf16 the weights beside the master.
        partition_bytes = sum(-(-p.ds_numel // 2) for p in engine.module.parameters()) * 16
        prepared, asked = [], []

        def empty(*args, **kwargs):
            if kwargs.get("dtype") == torch.uint8:
                asked.append(args[0])
                if rank == 1 and args[0] >= partition_bytes:
                    raise RuntimeError("no room for everything")
            return torch.empty(*args, **kwargs)

        def zeros(*args, **kwargs):
            if rank == 1 and len(prepared) == batches and str(kwargs["device"]) != "meta":
                raise RuntimeError("out of memory")
            return torch.zeros(*args, **kwargs)

        def prepare(*args, **kwargs):
            handle = prepare_transfers(*args, **kwargs)
            prepared.append(handle)
            return handle

        with in_the_module(zeros=zeros, empty=empty), mock.patch.object(zero3_repartition, "prepare_transfers",
                                                                        prepare):
            errors = raised(Zero3Repartition(engine, two).execute)

        assert len(prepared) == batches
        assert all("as it was" in e for e in errors), errors
        assert "out of memory" in errors[1], errors
        after = full_state(engine)
        changed = [None] * dist.get_world_size()
        dist.all_gather_object(changed, [k for k in before if not torch.equal(after[k], before[k])])
        assert not any(changed), changed
        assert Zero3Repartition.holds_state(engine)

        train(1, [0, 1, 2, 3])
        # There is room now.
        assert not any(raised(Zero3Repartition(engine, two).execute))
        train(2, [0, 1])
        if rank in (0, 1):
            got = full_state(engine)
        expected = full_state(plain)
        differing = []
        if rank in (0, 1):
            differing = [k for k in expected if not torch.allclose(got[k], expected[k], rtol=1e-6, atol=1e-7)]
        dist.all_gather_object(changed, differing)
        assert not any(changed), changed

    def test_ranks_without_an_engine(self):
        # The engine is built on ranks 0 and 1 only; ranks 2 and 3 pass None and take part in every move. An engine that
        # cannot move (here an offloaded optimizer) must raise on them too, not leave them waiting.
        rank = dist.get_rank()
        both, one = TrainerMPU([0, 1]), TrainerMPU([1])

        def build(config):
            if rank not in both.ranks:
                return None
            model = IntegerGradients()
            return deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config, mpu=both)[0]

        offloaded = copy.deepcopy(CONFIG)
        offloaded["zero_optimization"]["offload_optimizer"] = {"device": "cpu"}
        errors = raised(Zero3Repartition(build(offloaded), one).execute)
        assert all("offloaded optimizer state" in e for e in errors), errors

        engine = build(CONFIG)
        x = IntegerGradients.micro_batches(0)

        def train(ranks):
            if rank in ranks:
                for k in range(ranks.index(rank), 2, len(ranks)):
                    engine.backward(engine(x[k]))
                    engine.step()

        train([0, 1])
        before = full_state(engine) if rank in (0, 1) else None
        assert not any(raised(Zero3Repartition(engine, one).execute))
        changed = []
        if rank == 1:
            after = full_state(engine)
            changed = [k for k in before if not torch.equal(after[k], before[k])]
        assert not any(raised(lambda: train([1])))
        assert not any(raised(Zero3Repartition(engine, both).execute))
        assert not any(raised(lambda: train([0, 1])))
        assert not changed, changed

    def test_different_data_on_every_rank(self):
        # Every micro-batch of a step is different, so a partition that is reduced, updated or moved at a wrong offset
        # shows, which equal gradients on every rank would hide. While ranks 2 and 3 sit out, the model also calls its
        # blocks in the opposite order: ranks 0 and 1 then hold another complete fetch trace than ranks 2 and 3, and
        # every member must start over after the grow, or the first step that leaves one of the traces hangs.
        rank = dist.get_rank()
        b4, b2, c_mpu = (TrainerMPU(ranks) for ranks in ([0, 1, 2, 3], [0, 1], [0, 1, 2, 3]))
        engines = []
        for mpu in (b4, c_mpu):
            model = IntegerGradients()
            engines.append(
                deepspeed.initialize(model=model, model_parameters=model.parameters(), config=CONFIG, mpu=mpu)[0])
        engine, plain = engines
        to_two, to_four = Zero3Repartition(engine, b2), Zero3Repartition(engine, b4)
        steps = 0

        def train(count, ranks, backwards=False):
            nonlocal steps
            for _ in range(count):
                x = IntegerGradients.micro_batches(steps)
                steps += 1
                for e, members in ((engine, ranks), (plain, [0, 1, 2, 3])):
                    if rank in members:
                        for k in range(members.index(rank), 4, len(members)):
                            e.backward(e(x[k], backwards=backwards))
                            e.step()
                    dist.barrier()

        def check_against_plain(where, ranks):
            expected = full_state(plain)
            got = full_state(engine) if rank in ranks else expected
            # Not bit for bit: Adam's update of a ragged partition's last elements may differ by an ulp (see
            # ScaledQwen3).
            bad = [k for k in expected if not torch.allclose(got[k], expected[k], rtol=1e-6, atol=1e-7)]
            everyone = [None] * dist.get_world_size()
            dist.all_gather_object(everyone, bad)
            assert not any(everyone), f"{where}: {everyone}"

        train(2, [0, 1, 2, 3])
        check_against_plain("on four ranks", [0, 1, 2, 3])
        to_two.execute()
        train(3, [0, 1], backwards=True)
        check_against_plain("on two ranks", [0, 1])
        to_four.execute()
        assert to_four.trace_restarted, "ranks with another fetch trace joined, and nobody restarted"
        train(3, [0, 1, 2, 3])
        check_against_plain("back on four ranks", [0, 1, 2, 3])

    @pytest.mark.parametrize("states", ["weights", "all"])
    def test_offload_states_around_moves(self, states):
        # An RL loop may offload the trainer during a rollout and also resize it. offload_states() makes its host copies
        # once, as large as the partitions, and keeps them after reload_states(), Adam's beside the moments in the
        # optimizer state. A move while states are offloaded must be refused, or the reload would bring back the old
        # layout's weights; a move after a reload must move the moments alone and forget the host copies, or the next
        # offload would copy into buffers of the old size. C trains on four ranks and never offloads.
        if not get_accelerator().is_bf16_supported():
            pytest.skip("bf16 is not supported")
        rank = dist.get_rank()
        config = copy.deepcopy(CONFIG)
        config["bf16"] = {"enabled": True}
        include = [
            OffloadStateTypeEnum.lp_params, OffloadStateTypeEnum.lp_grads, OffloadStateTypeEnum.contiguous_grad_buffer
        ]
        if states == "all":
            # The fp32 master and the moments are offloaded with FusedAdam only.
            if not deepspeed.ops.__compatible_ops__[FusedAdamBuilder.NAME]:
                pytest.skip("FusedAdam is not available")
            del config["optimizer"]["params"]["torch_adam"]
            include = None
        four, two = [0, 1, 2, 3], [0, 1]
        b4, b2, c_mpu = TrainerMPU(four), TrainerMPU(two), TrainerMPU(four)
        engines = []
        for mpu in (b4, c_mpu):
            model = IntegerGradients()
            engines.append(
                deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config, mpu=mpu)[0])
        engine, plain = engines
        opt = engine.optimizer
        to_two, to_four = Zero3Repartition(engine, b2), Zero3Repartition(engine, b4)

        def agree(where, problem):
            everyone = [None] * dist.get_world_size()
            dist.all_gather_object(everyone, problem)
            assert not any(everyone), f"{where}: {everyone}"

        def train(step, ranks):
            x = IntegerGradients.micro_batches(step)
            for e, members in ((engine, ranks), (plain, four)):
                if rank in members:
                    for k in range(members.index(rank), 4, len(members)):
                        e.backward(e(x[k]))
                        e.step()
                dist.barrier()

        def offload(ranks):
            agree("offload_states",
                  raised(lambda: engine.offload_states(include=include) if rank in ranks else None)[rank])

        def reload(ranks):
            agree("reload_states", raised(lambda: engine.reload_states() if rank in ranks else None)[rank])
            moments = Zero3Repartition._describe(engine)["moments"] if rank in ranks else list(MOMENTS)
            agree("the moments that would move", moments if moments != list(MOMENTS) else None)

        def move(repartition):
            agree("the move", raised(repartition.execute)[rank])
            held = [name for name in vars(opt) if name.endswith(("pin_buffer", "pin_buffers"))]
            held += [k for state in opt.optimizer.state.values() for k in state if k.endswith("offload_buffer")]
            agree("host copies of the old layout", held)

        def refused(repartition):
            errors = raised(repartition.execute)
            assert all("reload_states() first" in e for e in errors), errors

        def check(where, ranks):
            expected = full_state(plain)
            bad = []
            if rank in ranks:
                got = full_state(engine)
                bad = [k for k in expected if not torch.allclose(got[k], expected[k], rtol=1e-6, atol=1e-7)]
                # The gradients do not depend on the weights, so wrong bf16 weights would not show in the state.
                for name, p in engine.module.named_parameters():
                    with deepspeed.zero.GatheredParameters([p]):
                        if not torch.equal(p.data, got[f"fp32:{name}"].to(p.dtype)):
                            bad.append(f"weights:{name}")
            agree(where, bad)

        train(0, four)
        offload(four)
        refused(to_two)
        reload(four)
        check("after a refused shrink", four)
        move(to_two)
        check("after the shrink", two)
        train(1, two)
        offload(two)
        refused(to_four)
        reload(two)
        train(2, two)
        check("on two ranks", two)
        move(to_four)
        check("after the grow", four)
        train(3, four)
        offload(four)
        reload(four)
        train(4, four)
        check("back on four ranks", four)

    def test_batch_sizes_changed_while_ranks_sit_out(self):
        # The caller may change the batch sizes on the ranks that train; a rank that comes back must take them over, or it
        # accumulates over another number of micro-batches than the others. Its old sizes must not refuse a move either:
        # the engine's global batch of 4 at the start does not split over three ranks, the later one of 6 does.
        rank = dist.get_rank()
        four, two, three = (TrainerMPU(ranks) for ranks in ([0, 1, 2, 3], [0, 1], [0, 1, 2]))
        model = IntegerGradients()
        engine = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=CONFIG, mpu=four)[0]

        def check(ranks, train_batch, micro_batch, accumulation):
            sizes = (engine.train_batch_size(), engine.train_micro_batch_size_per_gpu(),
                     engine.gradient_accumulation_steps(), engine.optimizer.gradient_accumulation_steps)
            everyone = [None] * dist.get_world_size()
            dist.all_gather_object(everyone, sizes)
            assert [everyone[r]
                    for r in ranks] == [(train_batch, micro_batch, accumulation, accumulation)] * len(ranks)

        def move(mpu):
            errors = raised(Zero3Repartition(engine, mpu).execute)
            assert not any(errors), errors

        check([0, 1, 2, 3], 4, 1, 1)
        move(two)
        check([0, 1], 4, 1, 2)
        if rank in (0, 1):
            engine.set_train_batch_size(6)
        move(three)
        check([0, 1, 2], 6, 1, 2)
        if rank in (0, 1, 2):
            engine.set_train_batch_size(12)
            engine.set_train_micro_batch_size(2)
        move(four)
        check([0, 1, 2, 3], 24, 2, 3)
        for x in IntegerGradients.micro_batches(0)[:3]:
            engine.backward(engine(x))
            engine.step()
        steps = [None] * dist.get_world_size()
        dist.all_gather_object(steps, (engine.global_steps, engine.was_step_applied()))
        assert steps == [(1, True)] * 4, steps

    def test_trainer_mpu_serves_the_checkpoint_writer(self):
        # checkpoint.writer asks the mpu for its pipeline and tensor ranks when the engine is built.
        config = {**CONFIG, "checkpoint": {"writer": {"type": "python", "decoupled": False}}}
        os.environ.update(CROSS_SIZE="1", CROSS_RANK="0")  # the node count and rank, as DeepSpeed's launcher sets them
        model = torch.nn.Linear(8, 8)
        mpu = TrainerMPU([0, 1, 2, 3])
        engine = deepspeed.initialize(model=model, model_parameters=model.parameters(), config=config, mpu=mpu)[0]
        assert engine.checkpoint_engine.name == "FastCheckpointEngine"
