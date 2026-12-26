# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

import math

import pytest
import torch
import deepspeed
import deepspeed.comm as dist
from deepspeed.accelerator import get_accelerator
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
