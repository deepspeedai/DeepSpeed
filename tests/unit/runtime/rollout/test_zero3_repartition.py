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

import copy

import pytest
import torch

import deepspeed
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
from deepspeed.runtime.rollout.zero3_repartition import TrainerMPU, Zero3Repartition
from deepspeed.utils import safe_get_full_fp32_param, safe_get_full_optimizer_state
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
        # fp16's dynamic loss scaler changes at optimizer steps: with a window of two clean steps its scale doubles
        # while ranks 2 and 3 sit out. After the grow every rank must scale by the staying ranks' scale and count from
        # their iteration, as the engine that stays on four ranks does; a rank that kept its own would scale its loss
        # and unscale its partition by another factor than the ranks it reduces with.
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

        def train(step, ranks):
            batch = torch.randint(1, 101, (4, 6), generator=torch.Generator().manual_seed(500 + step)).to(device)
            for e, members in ((engine, ranks), (plain, [0, 1, 2, 3])):
                if rank in members:
                    for _ in range(4 // len(members)):
                        e.backward(e(input_ids=batch).logits.float().mean())
                        e.step()
                dist.barrier()

        def check_scalers(where):
            expected = scaler_state(plain)
            everyone = [None] * dist.get_world_size()
            dist.all_gather_object(everyone, scaler_state(engine))
            assert all(got == expected for got in everyone), f"{where}: {everyone}, expected {expected}"

        to_two, to_four = Zero3Repartition(engine, b2), Zero3Repartition(engine, b4)
        for step in range(3):
            train(step, [0, 1, 2, 3])
        to_two.execute()
        for step in range(3, 5):
            train(step, [0, 1])
        assert scaler_state(plain)[0] > 2**8, "the scale never changed, so the test would not see a stale one"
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
