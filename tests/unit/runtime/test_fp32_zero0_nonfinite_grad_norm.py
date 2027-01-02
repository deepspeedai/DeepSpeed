# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

import math

import pytest
import torch
import deepspeed
import deepspeed.comm as dist
import deepspeed.runtime.utils as ds_utils
from deepspeed.accelerator import get_accelerator
from deepspeed.moe.layer import MoE
from deepspeed.moe.utils import is_moe_param, split_params_into_different_moe_groups_for_optimizer
from deepspeed.module_inject.layers import set_autotp_mode
from unit.common import DistributedTest
from unit.simple_model import SimpleModel


def _build_optimizer(model, kind, lr):
    if kind == "sgd_momentum":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    if kind == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    raise ValueError(f"Unsupported optimizer kind: {kind}")


def _snapshot_optimizer_state(optimizer):
    snapshot = {}
    for idx, group in enumerate(optimizer.param_groups):
        for p_idx, param in enumerate(group["params"]):
            state = optimizer.state.get(param, {})
            snapshot[(idx, p_idx)] = {k: v.detach().clone() if torch.is_tensor(v) else v for k, v in state.items()}
    return snapshot


class TestFP32Zero0NonFiniteGradNormSingleRank(DistributedTest):
    world_size = 1

    @pytest.mark.parametrize("nonfinite_value", [float("inf"), float("nan")])
    @pytest.mark.parametrize("optimizer_kind", ["sgd_momentum", "adamw"])
    def test_skips_nonfinite_step_preserves_state_and_recovers(self, nonfinite_value, optimizer_kind):
        hidden_dim = 8
        initial_lr = 0.05
        max_norm = 0.1
        device = torch.device(get_accelerator().current_device_name())

        gen = torch.Generator().manual_seed(1234)
        batches = [(torch.randn(2, hidden_dim,
                                generator=gen).to(device), torch.randint(0, hidden_dim, (2, ),
                                                                         generator=gen).to(device)) for _ in range(3)]

        def init_engine():
            torch.manual_seed(42)
            model = SimpleModel(hidden_dim)
            opt = _build_optimizer(model, optimizer_kind, initial_lr)
            sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
            config = {
                "train_micro_batch_size_per_gpu": 2,
                "gradient_clipping": max_norm,
                "zero_optimization": {
                    "stage": 0
                },
            }
            eng, _, _, _ = deepspeed.initialize(model=model, optimizer=opt, lr_scheduler=sched, config=config)
            return eng

        # Independent 2-step clean oracle over (batches[0], batches[2]).
        ref_engine = init_engine()
        try:
            for x, y in (batches[0], batches[2]):
                ref_engine.backward(ref_engine(x, y))
                ref_engine.step()
            ref_params = [p.detach().clone() for p in ref_engine.module.parameters()]
        finally:
            ref_engine.destroy()

        engine = init_engine()
        try:
            # Step 0: clean finite step.
            engine.backward(engine(*batches[0]))
            engine.step()
            assert engine.was_step_applied()
            assert engine.skipped_steps == 0
            assert math.isfinite(float(engine.get_global_grad_norm()))
            assert engine.get_lr()[0] == pytest.approx(initial_lr * 0.5)

            step0_params = [p.detach().clone() for p in engine.module.parameters()]
            step0_opt_state = _snapshot_optimizer_state(engine.optimizer)

            # Step 1: inject non-finite gradient after backward; step must be skipped cleanly.
            engine.backward(engine(*batches[1]))
            first_param = next(engine.module.parameters())
            first_param.grad.view(-1)[-1] = nonfinite_value
            engine.step()

            assert not math.isfinite(float(engine.get_global_grad_norm()))
            assert not engine.was_step_applied()
            assert engine.skipped_steps == 1
            assert engine.get_lr()[0] == pytest.approx(initial_lr * 0.5)
            for current, saved in zip(engine.module.parameters(), step0_params):
                assert torch.equal(current.detach(), saved)
                assert current.grad is None

            step1_opt_state = _snapshot_optimizer_state(engine.optimizer)
            assert step1_opt_state.keys() == step0_opt_state.keys()
            for key, saved_state in step0_opt_state.items():
                current_state = step1_opt_state[key]
                assert current_state.keys() == saved_state.keys()
                for state_key, saved_val in saved_state.items():
                    if torch.is_tensor(saved_val):
                        assert torch.equal(current_state[state_key], saved_val)
                    else:
                        assert current_state[state_key] == saved_val

            # Step 2: clean finite step must recover and match the 2-step clean oracle.
            engine.backward(engine(*batches[2]))
            engine.step()
            assert math.isfinite(float(engine.get_global_grad_norm()))
            assert engine.was_step_applied()
            assert engine.skipped_steps == 1
            assert engine.get_lr()[0] == pytest.approx(initial_lr * 0.25)
            for current, expected in zip(engine.module.parameters(), ref_params):
                torch.testing.assert_close(current.detach(), expected, rtol=1e-6, atol=1e-6)
        finally:
            engine.destroy()

    def test_torch_autocast_fp16_gradscaler_skips_nonfinite_clipped_step_and_recovers(self):
        hidden_dim = 8
        initial_lr = 0.05
        device = torch.device(get_accelerator().current_device_name())

        torch.manual_seed(7)
        model = SimpleModel(hidden_dim)
        opt = torch.optim.SGD(model.parameters(), lr=initial_lr, momentum=0.9)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
        config = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_clipping": 0.1,
            "zero_optimization": {
                "stage": 0
            },
            "torch_autocast": {
                "enabled": True,
                "dtype": "float16"
            },
        }
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=opt, lr_scheduler=sched, config=config)
        try:
            scaler = engine.torch_autocast_z0_gradscaler
            assert scaler is not None
            if not scaler.is_enabled():
                pytest.skip("GradScaler is not enabled on this accelerator")
            # Default init_scale (65536) exceeds float16 max (65504) when scaling a float16 loss on CPU autocast.
            scaler._init_scale = 128.0

            gen = torch.Generator().manual_seed(11)
            x = torch.randn(2, hidden_dim, generator=gen).to(device)
            y = torch.randint(0, hidden_dim, (2, ), generator=gen).to(device)

            # Step 0: clean finite step.
            engine.backward(engine(x, y))
            engine.step()
            assert engine.was_step_applied()
            assert engine.skipped_steps == 0
            scale_after_step0 = scaler.get_scale()
            step0_params = [p.detach().clone() for p in engine.module.parameters()]

            # Step 1: inject Inf gradient; GradScaler must back off and reset cleanly for next step.
            engine.backward(engine(x, y))
            next(engine.module.parameters()).grad.view(-1)[0] = float("inf")
            engine.step()
            assert not math.isfinite(float(engine.get_global_grad_norm()))
            assert not engine.was_step_applied()
            assert engine.skipped_steps == 1
            assert engine.get_lr()[0] == pytest.approx(initial_lr * 0.5)
            assert scaler.get_scale() == pytest.approx(scale_after_step0 * scaler.get_backoff_factor())
            for current, saved in zip(engine.module.parameters(), step0_params):
                assert torch.equal(current.detach(), saved)

            # Step 2: subsequent finite step must not raise from GradScaler state and must apply update.
            engine.backward(engine(x, y))
            engine.step()
            assert math.isfinite(float(engine.get_global_grad_norm()))
            assert engine.was_step_applied()
            assert engine.skipped_steps == 1
            assert engine.get_lr()[0] == pytest.approx(initial_lr * 0.25)
            assert all(bool(torch.isfinite(p).all()) for p in engine.module.parameters())
        finally:
            engine.destroy()


class TestFP32Zero0AutoTPNonFiniteGradNorm(DistributedTest):
    world_size = 2
    reuse_dist_env = False

    @pytest.mark.parametrize("nonfinite_value,target_slice,gas", [
        (float("inf"), "replicated_kv", 1),
        (float("nan"), "replicated_kv", 1),
        (float("inf"), "sharded_q", 1),
        (float("nan"), "sharded_q", 1),
        (float("inf"), "replicated_ln", 1),
        (float("inf"), "replicated_kv", 2),
    ])
    def test_autotp_single_rank_nonfinite_grad_skips_consistently_and_recovers(self, nonfinite_value, target_slice,
                                                                               gas):
        transformers = pytest.importorskip("transformers")
        rank = dist.get_rank()
        device = torch.device(get_accelerator().current_device_name())
        hidden, heads, lr = 32, 4, 0.2
        kv_rows = 2 * (hidden // heads)

        torch.manual_seed(0)
        model = transformers.GPTBigCodeForCausalLM(
            transformers.GPTBigCodeConfig(vocab_size=64,
                                          n_positions=32,
                                          n_embd=hidden,
                                          n_layer=2,
                                          n_head=heads,
                                          multi_query=True,
                                          attn_pdrop=0.0,
                                          resid_pdrop=0.0,
                                          embd_pdrop=0.0))
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
        config = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_accumulation_steps": gas,
            "gradient_clipping": 0.1,
            "tensor_parallel": {
                "autotp_size": 2
            },
            "zero_optimization": {
                "stage": 0
            },
        }

        engine = None
        try:
            try:
                engine, _, _, _ = deepspeed.initialize(model=model, optimizer=opt, lr_scheduler=sched, config=config)
                ids = torch.randint(0, 64, (2, 16), generator=torch.Generator().manual_seed(0)).to(device)
                block0 = engine.module.transformer.h[0]
                c_attn = block0.attn.c_attn

                # Step 0: clean accumulation window updates both ranks and keeps replicated K/V weights synchronized.
                for micro in range(gas):
                    engine.backward(engine(input_ids=ids, labels=ids).loss)
                    if micro < gas - 1:
                        engine.step()
                        assert not engine.was_step_applied()
                engine.step()
                assert math.isfinite(float(engine.get_global_grad_norm()))
                assert engine.was_step_applied()
                assert engine.skipped_steps == 0
                assert engine.get_lr()[0] == pytest.approx(lr * 0.5)

                step0_params = [p.detach().clone() for p in engine.module.parameters()]
                step0_opt_state = _snapshot_optimizer_state(engine.optimizer)
                kv_step0 = [None] * self.world_size
                dist.all_gather_object(kv_step0, c_attn.weight.detach()[-kv_rows:].cpu())
                assert torch.isfinite(kv_step0[0]).all()
                assert torch.equal(kv_step0[0], kv_step0[1])

                # Step 1: inject non-finite grad on rank 1 at the accumulation boundary.
                for micro in range(gas):
                    engine.backward(engine(input_ids=ids, labels=ids).loss)
                    if micro < gas - 1:
                        engine.step()
                if rank == 1:
                    if target_slice == "replicated_kv":
                        c_attn.weight.grad[-1, -1] = nonfinite_value
                    elif target_slice == "sharded_q":
                        c_attn.weight.grad[0, 0] = nonfinite_value
                    else:
                        block0.ln_1.weight.grad[0] = nonfinite_value
                engine.step()

                assert not math.isfinite(float(engine.get_global_grad_norm()))
                assert not engine.was_step_applied()
                assert engine.skipped_steps == 1
                assert engine.get_lr()[0] == pytest.approx(lr * 0.5)

                for current, saved in zip(engine.module.parameters(), step0_params):
                    assert torch.equal(current.detach(), saved)
                    assert current.grad is None
                step1_opt_state = _snapshot_optimizer_state(engine.optimizer)
                for key, saved_state in step0_opt_state.items():
                    for state_key, saved_val in saved_state.items():
                        if torch.is_tensor(saved_val):
                            assert torch.equal(step1_opt_state[key][state_key], saved_val)

                kv_step1 = [None] * self.world_size
                dist.all_gather_object(kv_step1, c_attn.weight.detach()[-kv_rows:].cpu())
                assert torch.equal(kv_step1[0], kv_step0[0])
                assert torch.equal(kv_step1[1], kv_step0[1])

                # Step 2: clean recovery window applies an identical finite update on both ranks.
                for micro in range(gas):
                    engine.backward(engine(input_ids=ids, labels=ids).loss)
                    if micro < gas - 1:
                        engine.step()
                engine.step()
                norm_step2 = float(engine.get_global_grad_norm())
                assert math.isfinite(norm_step2)
                norms_step2 = [None] * self.world_size
                dist.all_gather_object(norms_step2, norm_step2)
                assert norms_step2[0] == pytest.approx(norms_step2[1])
                assert engine.was_step_applied()
                assert engine.skipped_steps == 1
                assert engine.get_lr()[0] == pytest.approx(lr * 0.25)

                assert all(bool(torch.isfinite(p).all()) for p in engine.module.parameters())
                kv_step2 = [None] * self.world_size
                dist.all_gather_object(kv_step2, c_attn.weight.detach()[-kv_rows:].cpu())
                assert torch.equal(kv_step2[0], kv_step2[1])
                assert not torch.equal(kv_step2[0], kv_step0[0])
                ln_step2 = [None] * self.world_size
                dist.all_gather_object(ln_step2, block0.ln_1.weight.detach().cpu())
                assert torch.equal(ln_step2[0], ln_step2[1])
            finally:
                if engine is not None:
                    engine.destroy()
        finally:
            set_autotp_mode(training=False)


class TestFP32Zero0DataParallelNonFiniteGradNorm(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize("nonfinite_value", [float("inf"), float("nan")])
    def test_dp_single_rank_nonfinite_grad_skips_on_all_ranks_and_recovers(self, nonfinite_value):
        rank = dist.get_rank()
        device = torch.device(get_accelerator().current_device_name())
        hidden_dim = 8
        lr = 0.1

        torch.manual_seed(99)
        model = SimpleModel(hidden_dim)
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
        config = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_clipping": 0.1,
            "zero_optimization": {
                "stage": 0
            },
        }
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=opt, lr_scheduler=sched, config=config)
        try:
            gen = torch.Generator().manual_seed(200 + rank)
            x = torch.randn(2, hidden_dim, generator=gen).to(device)
            y = torch.randint(0, hidden_dim, (2, ), generator=gen).to(device)

            # Step 0: clean step.
            engine.backward(engine(x, y))
            engine.step()
            assert engine.was_step_applied()
            assert engine.skipped_steps == 0
            step0_params = [p.detach().clone() for p in engine.module.parameters()]

            # Step 1: asymmetric non-finite grad on rank 1 after backward must skip on all DP ranks.
            engine.backward(engine(x, y))
            if rank == 1:
                next(engine.module.parameters()).grad.view(-1)[0] = nonfinite_value
            engine.step()

            assert not math.isfinite(float(engine.get_global_grad_norm()))
            assert not engine.was_step_applied()
            assert engine.skipped_steps == 1
            assert engine.get_lr()[0] == pytest.approx(lr * 0.5)
            for current, saved in zip(engine.module.parameters(), step0_params):
                assert torch.equal(current.detach(), saved)

            # Step 2: clean recovery keeps DP replicas synchronized and finite.
            engine.backward(engine(x, y))
            engine.step()
            assert math.isfinite(float(engine.get_global_grad_norm()))
            assert engine.was_step_applied()
            assert engine.skipped_steps == 1
            assert engine.get_lr()[0] == pytest.approx(lr * 0.25)
            for p in engine.module.parameters():
                assert torch.isfinite(p).all()
                gathered = [None] * self.world_size
                dist.all_gather_object(gathered, p.detach().cpu())
                assert torch.equal(gathered[0], gathered[1])
        finally:
            engine.destroy()

    @pytest.mark.parametrize("empty_peer_grads", [False, True])
    def test_dp_torch_autocast_fp16_single_rank_overflow_syncs_gradscaler_and_recovers(self, empty_peer_grads):
        rank = dist.get_rank()
        device = torch.device(get_accelerator().current_device_name())
        hidden_dim = 8
        lr = 0.05

        torch.manual_seed(123)
        model = SimpleModel(hidden_dim)
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
        config = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_clipping": 0.1,
            "zero_optimization": {
                "stage": 0
            },
            "torch_autocast": {
                "enabled": True,
                "dtype": "float16"
            },
        }
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=opt, lr_scheduler=sched, config=config)
        try:
            scaler = engine.torch_autocast_z0_gradscaler
            assert scaler is not None
            if not scaler.is_enabled():
                pytest.skip("GradScaler is not enabled on this accelerator")
            # Default init_scale (65536) exceeds float16 max (65504) when scaling a float16 loss on CPU autocast.
            scaler._init_scale = 128.0

            gen = torch.Generator().manual_seed(300 + rank)
            x = torch.randn(2, hidden_dim, generator=gen).to(device)
            y = torch.randint(0, hidden_dim, (2, ), generator=gen).to(device)

            # Step 0: clean step.
            engine.backward(engine(x, y))
            engine.step()
            assert engine.was_step_applied()
            assert engine.skipped_steps == 0
            scale_after_step0 = scaler.get_scale()
            step0_params = [p.detach().clone() for p in engine.module.parameters()]

            # Step 1: rank 1 has Inf while rank 0 has finite or all-None grads; both must skip and back off scale.
            engine.backward(engine(x, y))
            if rank == 0 and empty_peer_grads:
                engine.zero_grad()
            elif rank == 1:
                next(engine.module.parameters()).grad.view(-1)[0] = float("inf")
            engine.step()

            assert not math.isfinite(float(engine.get_global_grad_norm()))
            assert not engine.was_step_applied()
            assert engine.skipped_steps == 1
            assert engine.get_lr()[0] == pytest.approx(lr * 0.5)
            assert scaler.get_scale() == pytest.approx(scale_after_step0 * scaler.get_backoff_factor())
            for current, saved in zip(engine.module.parameters(), step0_params):
                assert torch.equal(current.detach(), saved)

            # Step 2: clean recovery keeps GradScaler scale and parameters synchronized across ranks.
            engine.backward(engine(x, y))
            engine.step()
            assert math.isfinite(float(engine.get_global_grad_norm()))
            assert engine.was_step_applied()
            assert engine.skipped_steps == 1
            assert engine.get_lr()[0] == pytest.approx(lr * 0.25)
            assert scaler.get_scale() == pytest.approx(scale_after_step0 * scaler.get_backoff_factor())
            for p in engine.module.parameters():
                assert torch.isfinite(p).all()
                gathered = [None] * self.world_size
                dist.all_gather_object(gathered, p.detach().cpu())
                assert torch.equal(gathered[0], gathered[1])
        finally:
            engine.destroy()


class _DenseAndMoEModel(torch.nn.Module):

    def __init__(self, hidden_dim, ep_size):
        super().__init__()
        self.dense = torch.nn.Linear(hidden_dim, hidden_dim)
        expert = torch.nn.Linear(hidden_dim, hidden_dim)
        num_experts = max(2, ep_size)
        self.moe = MoE(hidden_size=hidden_dim,
                       expert=expert,
                       num_experts=num_experts,
                       ep_size=ep_size,
                       k=2,
                       capacity_factor=2.0)

    def forward(self, x):
        out, _, _ = self.moe(self.dense(x))
        return out.pow(2).mean()


class TestClipGradNormReturnOverflowPreScaling(DistributedTest):
    world_size = 1

    @pytest.mark.parametrize("nonfinite_value", [float("inf"), float("nan")])
    def test_return_overflow_skips_scaling_on_nonfinite_and_matches_torch_on_finite(self, nonfinite_value):
        device = torch.device(get_accelerator().current_device_name())
        max_norm = 0.1

        p_finite = torch.nn.Parameter(torch.ones(4, device=device))
        p_finite.grad = torch.full((4, ), 3.0, device=device)
        p_bad = torch.nn.Parameter(torch.ones(4, device=device))
        p_bad.grad = torch.tensor([1.0, 2.0, 3.0, nonfinite_value], device=device)
        saved_finite_grad = p_finite.grad.detach().clone()

        norm, overflow = ds_utils.clip_grad_norm_([p_finite, p_bad], max_norm=max_norm, return_overflow=True)
        assert overflow is True
        assert not math.isfinite(float(norm))
        # Pre-scaling detection must leave finite peer gradients untouched instead of launching mul_(0).
        assert torch.equal(p_finite.grad, saved_finite_grad)

        p_ref = [torch.nn.Parameter(torch.ones(4, device=device)) for _ in range(2)]
        p_plain = [torch.nn.Parameter(torch.ones(4, device=device)) for _ in range(2)]
        p_act = [torch.nn.Parameter(torch.ones(4, device=device)) for _ in range(2)]
        for idx, val in enumerate((3.0, 4.0)):
            p_ref[idx].grad = torch.full((4, ), val, device=device)
            p_plain[idx].grad = torch.full((4, ), val, device=device)
            p_act[idx].grad = torch.full((4, ), val, device=device)

        ref_norm = torch.nn.utils.clip_grad_norm_(p_ref, max_norm)
        plain_norm = ds_utils.clip_grad_norm_(p_plain, max_norm=max_norm)
        act_norm, act_overflow = ds_utils.clip_grad_norm_(p_act, max_norm=max_norm, return_overflow=True)
        assert act_overflow is False
        assert torch.equal(act_norm, plain_norm)
        assert float(act_norm) == pytest.approx(float(ref_norm))
        for expected_torch, expected_ds, actual in zip(p_ref, p_plain, p_act):
            assert torch.equal(actual.grad, expected_ds.grad)
            torch.testing.assert_close(actual.grad, expected_torch.grad)


class TestFP32Zero0MoENonFiniteGradNorm(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize("ep_size,target_kind,nonfinite_value", [
        (2, "dense", float("inf")),
        (2, "dense", float("nan")),
        (1, "expert", float("inf")),
        (1, "expert", float("nan")),
    ])
    def test_asymmetric_moe_nonfinite_grad_skips_across_all_ranks_and_recovers(self, ep_size, target_kind,
                                                                               nonfinite_value):
        rank = dist.get_rank()
        device = torch.device(get_accelerator().current_device_name())
        hidden_dim = 8
        lr = 0.05

        torch.manual_seed(21)
        model = _DenseAndMoEModel(hidden_dim, ep_size=ep_size)
        param_groups = split_params_into_different_moe_groups_for_optimizer({
            "params": list(model.parameters()),
            "name": "all"
        })
        opt = torch.optim.SGD(param_groups, lr=lr, momentum=0.9)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
        config = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_clipping": 0.1,
            "zero_optimization": {
                "stage": 0
            },
        }
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=opt, lr_scheduler=sched, config=config)
        try:
            gen = torch.Generator().manual_seed(400 + rank)
            x = torch.randn(2, 4, hidden_dim, generator=gen).to(device)

            # Step 0: clean finite step.
            engine.backward(engine(x))
            engine.step()
            step0_params = [p.detach().clone() for p in engine.module.parameters()]
            step0_opt_state = _snapshot_optimizer_state(engine.optimizer)

            # Step 1: inject non-finite gradient on rank 1 in either a dense or expert parameter.
            engine.backward(engine(x))
            if rank == 1:
                candidates = [
                    p for p in engine.module.parameters()
                    if p.grad is not None and (is_moe_param(p) if target_kind == "expert" else not is_moe_param(p))
                ]
                assert candidates
                candidates[0].grad.view(-1)[0] = nonfinite_value
            engine.step()

            step1_state = {
                "norm":
                float(engine.get_global_grad_norm()),
                "applied":
                engine.was_step_applied(),
                "skipped":
                engine.skipped_steps,
                "lr":
                engine.get_lr()[0],
                "dense": [p.detach().cpu() for p in engine.module.parameters() if not is_moe_param(p)],
                "grads_none":
                all(p.grad is None for p in engine.module.parameters()),
                "params_unchanged":
                all(torch.equal(cur.detach(), saved) for cur, saved in zip(engine.module.parameters(), step0_params)),
            }
            step1_opt_state = _snapshot_optimizer_state(engine.optimizer)
            gathered_step1 = [None] * self.world_size
            dist.all_gather_object(gathered_step1, step1_state)

            # Step 2: clean recovery step updates all ranks in lockstep.
            engine.backward(engine(x))
            engine.step()
            step2_state = {
                "norm":
                float(engine.get_global_grad_norm()),
                "applied":
                engine.was_step_applied(),
                "skipped":
                engine.skipped_steps,
                "lr":
                engine.get_lr()[0],
                "all_finite":
                all(bool(torch.isfinite(p).all()) for p in engine.module.parameters()),
                "replicated":
                [p.detach().cpu() for p in engine.module.parameters() if not is_moe_param(p) or ep_size == 1],
            }
            gathered_step2 = [None] * self.world_size
            dist.all_gather_object(gathered_step2, step2_state)

            for r_state in gathered_step1:
                assert not math.isfinite(r_state["norm"])
                assert r_state["applied"] is False
                assert r_state["skipped"] == 1
                assert r_state["lr"] == pytest.approx(lr * 0.5)
                assert r_state["grads_none"] is True
                assert r_state["params_unchanged"] is True
            for d0, d1 in zip(gathered_step1[0]["dense"], gathered_step1[1]["dense"]):
                assert torch.equal(d0, d1)
            for key, saved_state in step0_opt_state.items():
                for state_key, saved_val in saved_state.items():
                    if torch.is_tensor(saved_val):
                        assert torch.equal(step1_opt_state[key][state_key], saved_val)

            for r_state in gathered_step2:
                assert math.isfinite(r_state["norm"])
                assert r_state["applied"] is True
                assert r_state["skipped"] == 1
                assert r_state["lr"] == pytest.approx(lr * 0.25)
                assert r_state["all_finite"] is True
            for p0, p1 in zip(gathered_step2[0]["replicated"], gathered_step2[1]["replicated"]):
                assert torch.equal(p0, p1)
        finally:
            engine.destroy()


class TestFP32Zero0SequenceParallelMesh2RankNonFiniteGradNorm(DistributedTest):
    world_size = 2

    @pytest.mark.parametrize("nonfinite_value", [float("inf"), float("nan")])
    def test_sp_mesh_single_rank_nonfinite_grad_skips_across_sp_peers_and_recovers(self, nonfinite_value):
        rank = dist.get_rank()
        device = torch.device(get_accelerator().current_device_name())
        hidden_dim = 8
        lr = 0.1

        gen = torch.Generator().manual_seed(500 + rank)
        x = torch.randn(2, hidden_dim, generator=gen).to(device)
        y = torch.randint(0, hidden_dim, (2, ), generator=gen).to(device)

        def init_engine():
            torch.manual_seed(77)
            model = SimpleModel(hidden_dim)
            opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
            sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
            config = {
                "train_micro_batch_size_per_gpu": 2,
                "gradient_clipping": 0.1,
                "zero_optimization": {
                    "stage": 0
                },
            }
            eng, _, _, _ = deepspeed.initialize(model=model,
                                                optimizer=opt,
                                                lr_scheduler=sched,
                                                config=config,
                                                mesh_param=(1, 2))
            return eng

        # Independent 2-step clean oracle over the two finite updates.
        ref_engine = init_engine()
        try:
            for _ in range(2):
                ref_engine.backward(ref_engine(x, y))
                ref_engine.step()
            ref_params = [p.detach().clone() for p in ref_engine.module.parameters()]
        finally:
            ref_engine.destroy()

        engine = init_engine()
        try:
            engine.backward(engine(x, y))
            engine.step()
            step0_params = [p.detach().clone() for p in engine.module.parameters()]
            step0_opt_state = _snapshot_optimizer_state(engine.optimizer)
            assert any(step0_opt_state.values())

            engine.backward(engine(x, y))
            if rank == 1:
                next(engine.module.parameters()).grad.view(-1)[0] = nonfinite_value
            engine.step()

            step1_opt_state = _snapshot_optimizer_state(engine.optimizer)

            step1_state = {
                "norm":
                float(engine.get_global_grad_norm()),
                "applied":
                engine.was_step_applied(),
                "skipped":
                engine.skipped_steps,
                "lr":
                engine.get_lr()[0],
                "unchanged":
                all(torch.equal(cur.detach(), saved) for cur, saved in zip(engine.module.parameters(), step0_params)),
            }
            gathered_step1 = [None] * self.world_size
            dist.all_gather_object(gathered_step1, step1_state)

            engine.backward(engine(x, y))
            engine.step()
            step2_state = {
                "norm": float(engine.get_global_grad_norm()),
                "applied": engine.was_step_applied(),
                "skipped": engine.skipped_steps,
                "lr": engine.get_lr()[0],
                "params": [p.detach().cpu() for p in engine.module.parameters()],
            }
            gathered_step2 = [None] * self.world_size
            dist.all_gather_object(gathered_step2, step2_state)

            assert step1_opt_state.keys() == step0_opt_state.keys()
            for key, saved_state in step0_opt_state.items():
                current_state = step1_opt_state[key]
                assert current_state.keys() == saved_state.keys()
                for state_key, saved_val in saved_state.items():
                    if torch.is_tensor(saved_val):
                        assert torch.equal(current_state[state_key], saved_val)
                    else:
                        assert current_state[state_key] == saved_val

            for r_state in gathered_step1:
                assert not math.isfinite(r_state["norm"])
                assert r_state["applied"] is False
                assert r_state["skipped"] == 1
                assert r_state["lr"] == pytest.approx(lr * 0.5)
                assert r_state["unchanged"] is True

            for r_state in gathered_step2:
                assert math.isfinite(r_state["norm"])
                assert r_state["applied"] is True
                assert r_state["skipped"] == 1
                assert r_state["lr"] == pytest.approx(lr * 0.25)
            for p0, p1 in zip(gathered_step2[0]["params"], gathered_step2[1]["params"]):
                assert torch.isfinite(p0).all()
                assert torch.equal(p0, p1)
            for current, expected in zip(engine.module.parameters(), ref_params):
                torch.testing.assert_close(current.detach(), expected, rtol=1e-6, atol=1e-6)
        finally:
            engine.destroy()


class TestFP32Zero0SequenceParallelMesh4RankNonFiniteGradNorm(DistributedTest):
    world_size = 4

    def test_2d_dp_sp_mesh_single_rank_inf_skips_all_four_ranks_and_recovers(self):
        rank = dist.get_rank()
        device = torch.device(get_accelerator().current_device_name())
        hidden_dim = 8
        lr = 0.1

        torch.manual_seed(88)
        model = SimpleModel(hidden_dim)
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
        config = {
            "train_micro_batch_size_per_gpu": 2,
            "gradient_clipping": 0.1,
            "zero_optimization": {
                "stage": 0
            },
        }
        engine, _, _, _ = deepspeed.initialize(model=model,
                                               optimizer=opt,
                                               lr_scheduler=sched,
                                               config=config,
                                               mesh_param=(2, 2))
        try:
            gen = torch.Generator().manual_seed(600 + rank)
            x = torch.randn(2, hidden_dim, generator=gen).to(device)
            y = torch.randint(0, hidden_dim, (2, ), generator=gen).to(device)

            engine.backward(engine(x, y))
            engine.step()
            step0_params = [p.detach().clone() for p in engine.module.parameters()]

            engine.backward(engine(x, y))
            if rank == 3:
                next(engine.module.parameters()).grad.view(-1)[0] = float("inf")
            engine.step()

            step1_state = {
                "norm":
                float(engine.get_global_grad_norm()),
                "applied":
                engine.was_step_applied(),
                "skipped":
                engine.skipped_steps,
                "lr":
                engine.get_lr()[0],
                "unchanged":
                all(torch.equal(cur.detach(), saved) for cur, saved in zip(engine.module.parameters(), step0_params)),
            }
            gathered_step1 = [None] * self.world_size
            dist.all_gather_object(gathered_step1, step1_state)

            engine.backward(engine(x, y))
            engine.step()
            step2_state = {
                "norm": float(engine.get_global_grad_norm()),
                "applied": engine.was_step_applied(),
                "skipped": engine.skipped_steps,
                "lr": engine.get_lr()[0],
                "params": [p.detach().cpu() for p in engine.module.parameters()],
            }
            gathered_step2 = [None] * self.world_size
            dist.all_gather_object(gathered_step2, step2_state)

            for r_state in gathered_step1:
                assert not math.isfinite(r_state["norm"])
                assert r_state["applied"] is False
                assert r_state["skipped"] == 1
                assert r_state["lr"] == pytest.approx(lr * 0.5)
                assert r_state["unchanged"] is True

            for r_state in gathered_step2:
                assert math.isfinite(r_state["norm"])
                assert r_state["applied"] is True
                assert r_state["skipped"] == 1
                assert r_state["lr"] == pytest.approx(lr * 0.25)
            for idx in range(len(gathered_step2[0]["params"])):
                p0 = gathered_step2[0]["params"][idx]
                assert torch.isfinite(p0).all()
                for peer in range(1, self.world_size):
                    assert torch.equal(p0, gathered_step2[peer]["params"][idx])
        finally:
            engine.destroy()
