# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

import copy
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Thread
from time import monotonic
import warnings
import torch
import numpy as np
import pytest
from cpuinfo import get_cpu_info

import deepspeed
from deepspeed.accelerator import get_accelerator
from deepspeed.ops.adagrad import DeepSpeedCPUAdagrad
from deepspeed.ops.adam import DeepSpeedCPUAdam, FusedAdam
from deepspeed.ops.lion import DeepSpeedCPULion
from deepspeed.ops.op_builder import CPUAdagradBuilder, CPUAdamBuilder, CPULionBuilder, FusedAdamBuilder
from unit.common import DistributedTest

if not deepspeed.ops.__compatible_ops__[CPUAdamBuilder.NAME]:
    pytest.skip("cpu-adam is not compatible", allow_module_level=True)

pytest.cpu_vendor = get_cpu_info().get("vendor_id_raw", "").lower()


def check_equal(first, second, atol=1e-2, verbose=False):
    x = first.detach().float().numpy()
    y = second.detach().float().numpy()
    print("ATOL", atol)
    if verbose:
        print("x = {}".format(x.flatten()))
        print("y = {}".format(y.flatten()))
        print('-' * 80)
    np.testing.assert_allclose(x, y, err_msg="param-update mismatch!", atol=atol)


def _compare_optimizers(model_size, param1, optimizer1, param2, optimizer2):
    for i in range(10):
        param1.grad = torch.randn(model_size, device=param1.device).to(param1.dtype)
        param2.grad = param1.grad.clone().detach().to(device=param2.device, dtype=param2.dtype)

        optimizer1.step()
        optimizer2.step()

    tolerance = param1.float().norm().detach().numpy() * 1e-2
    check_equal(param1.float().norm(), param2.float().cpu().norm(), atol=tolerance, verbose=True)


def _reference_adam_step(param, grad, exp_avg, exp_avg_sq, step, lr, betas, eps, weight_decay, adamw_mode,
                         bias_correction):
    beta1, beta2 = betas
    adjusted_grad = grad
    if weight_decay > 0 and not adamw_mode:
        adjusted_grad = grad.add(param, alpha=weight_decay)

    exp_avg.mul_(beta1).add_(adjusted_grad, alpha=1 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(adjusted_grad, adjusted_grad, value=1 - beta2)

    if bias_correction:
        bias_correction1 = 1 - beta1**step
        bias_correction2 = 1 / math.sqrt(1 - beta2**step)
    else:
        bias_correction1 = 1
        bias_correction2 = 1

    if weight_decay > 0 and adamw_mode:
        param.add_(param, alpha=-lr * weight_decay)
    denominator = exp_avg_sq.sqrt().mul_(bias_correction2).add_(eps)
    param.addcdiv_(exp_avg, denominator, value=-lr / bias_correction1)


@pytest.mark.parametrize('model_size', [3, 4, 5, 15, 16, 17, 511, 512, 513, 524287, 524288, 524289])
@pytest.mark.parametrize('adamw_mode,weight_decay,bias_correction', [
    (True, 0.0, True),
    (True, 0.07, True),
    (False, 0.07, True),
    (True, 0.07, False),
])
def test_cpu_adam_strict_state_updates(model_size, adamw_mode, weight_decay, bias_correction):
    from deepspeed.ops.adam import DeepSpeedCPUAdam

    generator = torch.Generator().manual_seed(model_size)
    initial = torch.rand(model_size, generator=generator).mul_(1.5).sub_(0.75)
    cpu_param = torch.nn.Parameter(initial.clone())
    ref_param = initial.clone()
    ref_exp_avg = torch.zeros_like(ref_param)
    ref_exp_avg_sq = torch.zeros_like(ref_param)
    lr = 7e-4
    betas = (0.85, 0.97)
    eps = 1e-7

    optimizer = DeepSpeedCPUAdam([cpu_param],
                                 lr=lr,
                                 betas=betas,
                                 eps=eps,
                                 weight_decay=weight_decay,
                                 adamw_mode=adamw_mode,
                                 bias_correction=bias_correction)

    for step in range(1, 6):
        grad = torch.rand(model_size, generator=generator).mul_(1.5).sub_(0.75)
        cpu_param.grad = grad
        optimizer.step()
        _reference_adam_step(ref_param, grad, ref_exp_avg, ref_exp_avg_sq, step, lr, betas, eps, weight_decay,
                             adamw_mode, bias_correction)

        state = optimizer.state[cpu_param]
        assert state['step'] == step
        torch.testing.assert_close(cpu_param, ref_param, rtol=3e-5, atol=2e-6)
        torch.testing.assert_close(state['exp_avg'], ref_exp_avg, rtol=3e-5, atol=2e-6)
        torch.testing.assert_close(state['exp_avg_sq'], ref_exp_avg_sq, rtol=3e-5, atol=2e-6)


@pytest.mark.parametrize('fused', [False, True])
def test_cpu_adam_concurrent_updates(fused):
    from deepspeed.ops.adam import DeepSpeedCPUAdam

    if fused and get_accelerator().device_name() != 'cpu':
        pytest.skip("requires the CPU fused Adam implementation")

    barrier = Barrier(2)
    cases = []
    for index in range(2):
        generator = torch.Generator().manual_seed(71 + index)
        parameter = torch.nn.Parameter(torch.randn(1048579, generator=generator))
        reference = torch.nn.Parameter(parameter.detach().clone())
        options = dict(lr=0.001 + index * 0.004,
                       betas=(0.85 - index * 0.1, 0.97 - index * 0.03),
                       eps=1e-7,
                       weight_decay=0.07)
        optimizer = (FusedAdam if fused else DeepSpeedCPUAdam)([parameter], **options)
        expected = torch.optim.AdamW([reference], foreach=False, **options)
        gradients = [torch.randn(parameter.shape, generator=generator) for _ in range(4)]
        cases.append((parameter, reference, optimizer, expected, gradients))

    def update(case):
        parameter, reference, optimizer, expected, gradients = case
        for gradient in gradients:
            parameter.grad = gradient
            reference.grad = gradient
            barrier.wait(timeout=30)
            optimizer.step()
            expected.step()
            torch.testing.assert_close(parameter, reference, rtol=3e-5, atol=2e-6)
            for key in ('exp_avg', 'exp_avg_sq'):
                torch.testing.assert_close(optimizer.state[parameter][key],
                                           expected.state[reference][key],
                                           rtol=3e-5,
                                           atol=2e-6)

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(update, cases))


def test_cpu_adam_concurrent_grad_scale_same_optimizer():
    params = [torch.zeros(1 << 18, device='cpu', dtype=torch.float32) for _ in range(2)]
    beta1, beta2 = 0.5, 0.75
    optimizer = DeepSpeedCPUAdam(params, betas=(beta1, beta2))
    if not optimizer.grad_scale_supported():
        pytest.skip("this CPU Adam build cannot apply grad_scale")

    op = optimizer.ds_opt_adam
    barrier = Barrier(2)
    steps = 4

    def update(param, grad_scale):
        grad = torch.ones_like(param)
        exp_avg = torch.zeros_like(param)
        exp_avg_sq = torch.zeros_like(param)
        for step in range(1, steps + 1):
            args = (optimizer.opt_id, step, 1e-3, beta1, beta2, 1e-8, 0.0, True, param, grad, exp_avg, exp_avg_sq)
            barrier.wait(timeout=30)
            if grad_scale == 1.0:
                op.adam_update(*args)
            else:
                op.adam_update_scaled(*args, grad_scale)

        torch.testing.assert_close(exp_avg, torch.full_like(param, grad_scale * (1 - beta1**steps)))
        torch.testing.assert_close(exp_avg_sq, torch.full_like(param, grad_scale**2 * (1 - beta2**steps)))

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(update, params, (1.0, 0.25)))


@pytest.mark.parametrize('fused', [False, True])
def test_cpu_adam_native_update_releases_gil(fused):
    if fused and get_accelerator().device_name() != 'cpu':
        pytest.skip("requires the CPU fused Adam implementation")

    parameter = torch.nn.Parameter(torch.ones(16 * 1024 * 1024))
    parameter.grad = torch.ones_like(parameter)
    optimizer = (FusedAdam if fused else DeepSpeedCPUAdam)([parameter])
    optimizer.step()
    state = optimizer.state[parameter]
    if fused:
        native_update = optimizer.multi_tensor_adam
        args = (65536, optimizer._dummy_overflow_buf, [[parameter.grad], [parameter], [state['exp_avg']],
                                                       [state['exp_avg_sq']]], 0.001, 0.9, 0.999, 1e-8, 2, 1, 1, 0.0)
    else:
        native_update = optimizer.ds_opt_adam.adam_update
        args = (optimizer.opt_id, 2, 0.001, 0.9, 0.999, 1e-8, 0.0, True, parameter, parameter.grad, state['exp_avg'],
                state['exp_avg_sq'])

    ready = Event()
    stop = Event()
    progressed = Event()
    updating = False

    def observe():
        ready.set()
        while not stop.wait(0.001):
            if updating:
                progressed.set()
                return

    observer = Thread(target=observe, daemon=True)
    switch_interval = sys.getswitchinterval()
    observer.start()
    try:
        assert ready.wait(timeout=5), "Python observer did not start"
        # Exclude interpreter scheduling between the flag changes and the native call.
        # All tensors and arguments are prepared before this interval.
        sys.setswitchinterval(60)
        deadline = monotonic() + 5
        for _ in range(20):
            updating = True
            native_update(*args)
            updating = False
            if progressed.is_set() or monotonic() >= deadline:
                break
        assert progressed.is_set(), "Python thread made no progress during native Adam updates"
    finally:
        updating = False
        sys.setswitchinterval(switch_interval)
        stop.set()
        observer.join(timeout=5)
    assert not observer.is_alive()


@pytest.mark.parametrize('model_size', [3, 17, 513, 524289])
@pytest.mark.parametrize('adamw_mode,weight_decay', [(True, 0.0), (True, 0.07), (False, 0.07)])
@pytest.mark.parametrize('grad_scale', [0.37, 1.0])
def test_cpu_adam_grad_scale_matches_scaling_in_place(model_size, adamw_mode, weight_decay, grad_scale):
    """step(grad_scale=s) multiplies each gradient by s as the kernel loads it: the parameters and moments must be
    bitwise equal to grad.mul_(s) followed by step(), and the gradient itself must be left unchanged. Sizes cover the
    vectorized blocks and the scalar remainder."""
    from deepspeed.ops.adam import DeepSpeedCPUAdam

    generator = torch.Generator().manual_seed(model_size)
    initial = torch.rand(model_size, generator=generator).mul_(1.5).sub_(0.75)
    fused_param = torch.nn.Parameter(initial.clone())
    in_place_param = torch.nn.Parameter(initial.clone())
    kwargs = dict(lr=7e-4, betas=(0.85, 0.97), eps=1e-7, weight_decay=weight_decay, adamw_mode=adamw_mode)
    fused = DeepSpeedCPUAdam([fused_param], **kwargs)
    in_place = DeepSpeedCPUAdam([in_place_param], **kwargs)
    if grad_scale != 1.0 and not fused.grad_scale_supported():
        pytest.skip("this CPU Adam build cannot apply grad_scale (RVV)")

    for _ in range(4):
        grad = torch.rand(model_size, generator=generator).mul_(3.0).sub_(1.5)
        fused_param.grad = grad.clone()
        fused.step(grad_scale=grad_scale)
        assert torch.equal(fused_param.grad, grad)
        in_place_param.grad = grad.clone().mul_(grad_scale)
        in_place.step()

        assert torch.equal(fused_param, in_place_param)
        assert torch.equal(fused.state[fused_param]['exp_avg'], in_place.state[in_place_param]['exp_avg'])
        assert torch.equal(fused.state[fused_param]['exp_avg_sq'], in_place.state[in_place_param]['exp_avg_sq'])


@pytest.mark.parametrize('model_size', [3, 17, 513, 524289])
@pytest.mark.parametrize('piece_numel', [1000, 1 << 20])
@pytest.mark.parametrize('grad_scale', [0.37, 1.0])
def test_cpu_adam_bf16_copy_matches_step(model_size, piece_numel, grad_scale):
    """step(bf16_copy=...) updates in pieces and writes a bfloat16 copy of each updated piece in the same kernel pass:
    the parameters and moments must be bitwise equal to step(grad_scale=...), and the copy bitwise equal to casting the
    updated parameters with torch. A requested piece size of 1000 is rounded down to a multiple of the kernel's
    widest vector block (aligned_piece_numel); the last piece of 524289 elements still ends in the scalar loop."""
    from deepspeed.ops.adam import DeepSpeedCPUAdam

    generator = torch.Generator().manual_seed(model_size)
    initial = torch.rand(model_size, generator=generator).mul_(1.5).sub_(0.75)
    pieces_param = torch.nn.Parameter(initial.clone())
    step_param = torch.nn.Parameter(initial.clone())
    kwargs = dict(lr=7e-4, betas=(0.85, 0.97), eps=1e-7, weight_decay=0.07, adamw_mode=True)
    pieces = DeepSpeedCPUAdam([pieces_param], **kwargs)
    reference = DeepSpeedCPUAdam([step_param], **kwargs)
    if not pieces.copy_supported():
        pytest.skip("this CPU Adam build cannot write the bfloat16 copy")

    for _ in range(3):
        grad = torch.rand(model_size, generator=generator).mul_(3.0).sub_(1.5)
        pieces_param.grad = grad.clone()
        step_param.grad = grad.clone()
        copy = torch.full((model_size, ), float('nan'), dtype=torch.bfloat16)
        seen = []

        def before_piece(param, start, count):
            return torch.empty(count, dtype=torch.bfloat16)

        def after_piece(param, start, count, out):
            assert param is pieces_param
            seen.append((start, count))
            copy[start:start + count] = out

        pieces.step(grad_scale=grad_scale, bf16_copy=(piece_numel, before_piece, after_piece))
        reference.step(grad_scale=grad_scale)

        piece = pieces.aligned_piece_numel(piece_numel)
        assert piece <= piece_numel or piece == pieces.aligned_piece_numel(1)
        assert seen == [(s, min(piece, model_size - s)) for s in range(0, model_size, piece)]
        assert torch.equal(pieces_param.grad, grad)
        assert torch.equal(pieces_param, step_param)
        assert torch.equal(pieces.state[pieces_param]['exp_avg'], reference.state[step_param]['exp_avg'])
        assert torch.equal(pieces.state[pieces_param]['exp_avg_sq'], reference.state[step_param]['exp_avg_sq'])
        assert torch.equal(copy, step_param.detach().to(torch.bfloat16))


def test_cpu_adam_bf16_copy_runs_step_hooks():
    """step(bf16_copy=...) is still torch's wrapped Optimizer.step: step hooks run, and a learning-rate scheduler on
    the optimizer sees the step (no "lr_scheduler.step() before optimizer.step()" warning)."""
    from deepspeed.ops.adam import DeepSpeedCPUAdam

    param = torch.nn.Parameter(torch.ones(256))
    optimizer = DeepSpeedCPUAdam([param], lr=1e-3)
    if not optimizer.copy_supported():
        pytest.skip("this CPU Adam build cannot write the bfloat16 copy")
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
    calls = []
    optimizer.register_step_pre_hook(lambda opt, args, kwargs: calls.append("pre"))
    optimizer.register_step_post_hook(lambda opt, args, kwargs: calls.append("post"))
    param.grad = torch.full((256, ), 0.5)
    copy = torch.empty(256, dtype=torch.bfloat16)
    optimizer.step(grad_scale=0.5, bf16_copy=(256, lambda p, start, count: copy[start:start + count], lambda *a: None))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scheduler.step()

    assert calls == ["pre", "post"]
    assert not [w for w in caught if "optimizer.step()" in str(w.message)]
    assert torch.equal(copy, param.detach().to(torch.bfloat16))


def test_cpu_adam_updates_non_contiguous_param():
    from deepspeed.ops.adam import DeepSpeedCPUAdam

    initial = torch.randn(6, 5).t()
    cpu_param = torch.nn.Parameter(initial.clone(memory_format=torch.preserve_format))
    assert not cpu_param.is_contiguous()
    ref_param = initial.clone()
    ref_exp_avg = torch.zeros_like(ref_param)
    ref_exp_avg_sq = torch.zeros_like(ref_param)
    optimizer = DeepSpeedCPUAdam([cpu_param], lr=1e-2, weight_decay=0.01)

    for step in range(1, 4):
        grad = torch.randn_like(ref_param)
        cpu_param.grad = grad
        optimizer.step()
        _reference_adam_step(ref_param, grad, ref_exp_avg, ref_exp_avg_sq, step, 1e-2, (0.9, 0.999), 1e-8, 0.01, True,
                             True)

    state = optimizer.state[cpu_param]
    torch.testing.assert_close(cpu_param, ref_param, rtol=3e-5, atol=2e-6)
    torch.testing.assert_close(state['exp_avg'], ref_exp_avg, rtol=3e-5, atol=2e-6)
    torch.testing.assert_close(state['exp_avg_sq'], ref_exp_avg_sq, rtol=3e-5, atol=2e-6)


def test_cpu_adam_rejects_amsgrad():
    from deepspeed.ops.adam import DeepSpeedCPUAdam

    with pytest.raises(RuntimeError, match="AMSGrad"):
        DeepSpeedCPUAdam([torch.nn.Parameter(torch.zeros(4))], amsgrad=True)

    optimizer = DeepSpeedCPUAdam([torch.nn.Parameter(torch.zeros(4))])
    with pytest.raises(RuntimeError, match="AMSGrad"):
        optimizer.add_param_group({'params': [torch.nn.Parameter(torch.zeros(4))], 'amsgrad': True})
    assert len(optimizer.param_groups) == 1


@pytest.mark.parametrize("resume", [True, False], ids=["resume", "different_group_betas"])
def test_cpu_adam_bias_correction_independent_of_history(resume):
    # The same parameter and gradients must give the same update after a restart
    # or when an unrelated parameter group uses different betas.
    param = torch.nn.Parameter(torch.zeros(1024))
    other = torch.nn.Parameter(param.detach().clone())
    reference = DeepSpeedCPUAdam([param])
    groups = [dict(params=[other])]
    if not resume:
        extra = torch.nn.Parameter(torch.zeros_like(param))
        extra.grad = torch.zeros_like(extra)
        groups.append(dict(params=[extra], betas=(0.9, 0.99)))
    optimizer = DeepSpeedCPUAdam(groups)

    for step in range(6):
        if resume and step == 5:
            state = copy.deepcopy(optimizer.state_dict())
            optimizer = DeepSpeedCPUAdam([other])
            optimizer.load_state_dict(state)
        param.grad = torch.ones_like(param)
        other.grad = param.grad.clone()
        reference.step()
        optimizer.step()
        assert torch.equal(param, other)


@pytest.mark.parametrize('fp32_optimizer_states', [True, False])
@pytest.mark.parametrize('optimizer_class, builder', [(DeepSpeedCPUAdam, CPUAdamBuilder),
                                                      (DeepSpeedCPULion, CPULionBuilder),
                                                      (DeepSpeedCPUAdagrad, CPUAdagradBuilder)],
                         ids=['adam', 'lion', 'adagrad'])
def test_cpu_optimizer_load_state_dict_keeps_state_dtype(optimizer_class, builder, fp32_optimizer_states):
    """Resuming from a state_dict must keep the states in the dtype step() uses for them, so that the resumed
    optimizer takes the same step as the one that was saved."""
    if not deepspeed.ops.__compatible_ops__[builder.NAME]:
        pytest.skip(f"{builder.NAME} is not compatible")

    generator = torch.Generator().manual_seed(0)
    param = torch.nn.Parameter(torch.randn(1024, generator=generator).to(torch.bfloat16))
    optimizer = optimizer_class([param], fp32_optimizer_states=fp32_optimizer_states)
    for _ in range(3):
        param.grad = torch.randn(1024, generator=generator).to(torch.bfloat16)
        optimizer.step()

    resumed_param = torch.nn.Parameter(param.detach().clone())
    resumed = optimizer_class([resumed_param], fp32_optimizer_states=fp32_optimizer_states)
    # A deep copy stands in for a checkpoint, so that the two optimizers do not share state tensors.
    resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))

    state_dtype = torch.float32 if fp32_optimizer_states else torch.bfloat16
    for key, value in optimizer.state[param].items():
        if torch.is_tensor(value):
            assert resumed.state[resumed_param][key].dtype == state_dtype
            assert torch.equal(resumed.state[resumed_param][key], value)

    grad = torch.randn(1024, generator=generator).to(torch.bfloat16)
    param.grad = grad
    resumed_param.grad = grad.clone()
    optimizer.step()
    resumed.step()
    assert torch.equal(resumed_param, param)


@pytest.mark.parametrize('dtype', [torch.half, torch.bfloat16, torch.float], ids=["fp16", "bf16", "fp32"])
@pytest.mark.parametrize('model_size',
                         [
                             (64),
                             (22),
                             (128),
                             (1024),
                             (1048576),
                         ]) # yapf: disable
class TestCPUAdam(DistributedTest):
    world_size = 1
    reuse_dist_env = True
    requires_cuda_env = False
    if not get_accelerator().is_available():
        init_distributed = False
        set_dist_env = False

    @pytest.mark.skipif(not get_accelerator().is_available(), reason="only supported in CUDA environments.")
    @pytest.mark.skipif(not deepspeed.ops.__compatible_ops__[FusedAdamBuilder.NAME],
                        reason="FusedAdam is not compatible")
    def test_fused_adam_equal(self, dtype, model_size):
        if dtype not in get_accelerator().supported_dtypes():
            pytest.skip(f"dtype {dtype} not supported in current accelerator")

        if ("amd" in pytest.cpu_vendor) and (dtype == torch.half):
            pytest.skip("cpu-adam with half precision not supported on AMD CPUs")

        from deepspeed.ops.adam import DeepSpeedCPUAdam

        cpu_data = torch.randn(model_size, device='cpu').to(dtype)
        cpu_param = torch.nn.Parameter(cpu_data)
        cuda_param = torch.nn.Parameter(cpu_data.to(get_accelerator().device_name()))

        cpu_optimizer = DeepSpeedCPUAdam([cpu_param])
        cuda_optimizer = FusedAdam([cuda_param])

        _compare_optimizers(model_size=model_size,
                            param1=cpu_param,
                            optimizer1=cpu_optimizer,
                            param2=cuda_param,
                            optimizer2=cuda_optimizer)

    def test_torch_adamw_equal(self, dtype, model_size):
        if get_accelerator().is_available():
            if dtype == torch.half:
                pytest.skip("torch.optim.AdamW with half precision inf/nan output.")
            if ("amd" in pytest.cpu_vendor) and (dtype == torch.half):
                pytest.skip("cpu-adam with half precision not supported on AMD CPUs")
            ref_param_device = get_accelerator().device_name()
        else:
            if dtype == torch.half:
                pytest.skip("torch.optim.AdamW with half precision only supported in CUDA environments.")
            ref_param_device = 'cpu'

        from deepspeed.ops.adam import DeepSpeedCPUAdam

        cpu_data = torch.randn(model_size, device='cpu').to(dtype)
        cpu_param = torch.nn.Parameter(cpu_data)
        ref_param = torch.nn.Parameter(cpu_data.to(ref_param_device))

        cpu_optimizer = DeepSpeedCPUAdam([cpu_param])
        ref_optimizer = torch.optim.AdamW([ref_param])

        _compare_optimizers(model_size=model_size,
                            param1=cpu_param,
                            optimizer1=cpu_optimizer,
                            param2=ref_param,
                            optimizer2=ref_optimizer)


class TestCPUAdamBf16OptimizerStates(DistributedTest):
    world_size = 1
    reuse_dist_env = True
    requires_cuda_env = False
    if not get_accelerator().is_available():
        init_distributed = False
        set_dist_env = False

    @pytest.mark.parametrize('model_size', [64, 1024])
    def test_bf16_optimizer_states_dtype(self, model_size):
        """fp32_optimizer_states=False keeps the Adam moments in the bf16 parameter precision."""
        from deepspeed.ops.adam import DeepSpeedCPUAdam

        param = torch.nn.Parameter(torch.randn(model_size, device='cpu', dtype=torch.bfloat16))
        optimizer = DeepSpeedCPUAdam([param], fp32_optimizer_states=False)
        param.grad = torch.randn(model_size, device='cpu', dtype=torch.bfloat16)
        optimizer.step()

        state = optimizer.state[param]
        assert state['exp_avg'].dtype == torch.bfloat16
        assert state['exp_avg_sq'].dtype == torch.bfloat16
        assert state['exp_avg'].device == torch.device('cpu')
        assert state['exp_avg_sq'].device == torch.device('cpu')

    @pytest.mark.parametrize('model_size', [64, 1024])
    def test_bf16_optimizer_states_match_fp32(self, model_size):
        """bf16 moments should track fp32 moments within bf16 tolerance over several steps."""
        from deepspeed.ops.adam import DeepSpeedCPUAdam

        torch.manual_seed(0)
        base = torch.randn(model_size, device='cpu', dtype=torch.float32).to(torch.bfloat16)
        param_fp32_states = torch.nn.Parameter(base.clone())
        param_bf16_states = torch.nn.Parameter(base.clone())

        opt_fp32_states = DeepSpeedCPUAdam([param_fp32_states], fp32_optimizer_states=True)
        opt_bf16_states = DeepSpeedCPUAdam([param_bf16_states], fp32_optimizer_states=False)

        for _ in range(10):
            grad = torch.randn(model_size, device='cpu', dtype=torch.bfloat16)
            param_fp32_states.grad = grad.clone()
            param_bf16_states.grad = grad.clone()
            opt_fp32_states.step()
            opt_bf16_states.step()

        assert opt_fp32_states.state[param_fp32_states]['exp_avg'].dtype == torch.float32
        assert opt_bf16_states.state[param_bf16_states]['exp_avg'].dtype == torch.bfloat16

        # bf16 moments round every Adam update to an 8-bit mantissa, so over 10 steps they
        # diverge from fp32 moments more than the same-precision comparison in _compare_optimizers
        # (1e-2). A wider 5% band keeps this stable while still catching gross errors; the dtype
        # assertions above guard the precision itself. Norm comparison follows _compare_optimizers.
        tolerance = param_fp32_states.float().norm().detach().numpy() * 5e-2
        check_equal(param_fp32_states.float().norm(), param_bf16_states.float().norm(), atol=tolerance)


def _zenflow_adam_proc_worker(param, g0, g1, ea0, ea1, eq0, eq1, stale, ctrl, ready, affinity):
    op = CPUAdamBuilder().load()
    op.create_adam(0, 1e-3, 0.9, 0.999, 1e-8, 0.0, True, False)
    handle = op.zenflow_adam_create(0, affinity)
    op.zenflow_adam_register_group(handle, param, g0, g1, ea0, ea1, eq0, eq1, stale)
    ready.set()
    op.zenflow_adam_run_worker(handle, ctrl.data_ptr())  # blocks until the exit command
    op.zenflow_adam_destroy(handle)
    op.destroy_adam(0)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="cross-process ZenFlowAdam is Linux-only")
def test_zenflow_adam_cross_process():
    """The optimizer-process driver (shared-memory semaphore control + native worker, the
    production path for ZenFlow stage 1/2 overlap) must match a per-parameter adam_update
    reference bit-for-bit with alternating double buffers. Run as a plain test, not
    DistributedTest, so the pytest process (non-daemonic) can spawn the optimizer process."""
    import torch.multiprocessing as mp

    op = CPUAdamBuilder().load()
    if not hasattr(op, "zenflow_adam_ctrl_size"):
        pytest.skip("cross-process ZenFlowAdam not available in this build")

    lr, beta1, beta2, eps, wd = 1e-3, 0.9, 0.999, 1e-8, 0.0
    n = 100003  # non-SIMD-aligned, exercises the scalar tail
    affinity = list(range(min(4, os.cpu_count() or 1)))

    ctrl = torch.zeros(op.zenflow_adam_ctrl_size(), dtype=torch.uint8).share_memory_()
    op.zenflow_adam_ctrl_init(ctrl.data_ptr(), 1)

    torch.manual_seed(0)
    param = torch.randn(n).share_memory_()
    g = [torch.zeros(n).share_memory_(), torch.zeros(n).share_memory_()]
    ea = [torch.zeros(n).share_memory_(), torch.zeros(n).share_memory_()]
    eq = [torch.zeros(n).share_memory_(), torch.zeros(n).share_memory_()]
    stale = torch.zeros(n).share_memory_()

    op.create_adam(1, lr, beta1, beta2, eps, wd, True, False)
    p_ref = param.clone()
    ea_ref = [ea[0].clone(), ea[1].clone()]
    eq_ref = [eq[0].clone(), eq[1].clone()]
    st_ref = stale.clone()

    ctx = mp.get_context("spawn")
    ready = ctx.Event()
    proc = ctx.Process(target=_zenflow_adam_proc_worker,
                       args=(param, g[0], g[1], ea[0], ea[1], eq[0], eq[1], stale, ctrl, ready, affinity))
    proc.start()
    try:
        assert ready.wait(timeout=60), "optimizer process did not start"
        # With no step submitted yet, a bounded wait must time out (return False) rather than
        # block -- this is what lets the training side notice a dead optimizer process.
        assert op.zenflow_adam_wait(ctrl.data_ptr(), 0.05) is False, "wait should time out when no step is pending"
        for step in range(1, 6):
            now = step & 1
            grad = torch.randn(n)
            g[now].copy_(grad)
            op.zenflow_adam_submit(ctrl.data_ptr(), now, step, [lr], [beta1], [beta2], [eps], [wd], [1])
            assert op.zenflow_adam_wait(ctrl.data_ptr(), 60.0), f"wait timed out step {step}"
            # Reference: single-tensor adam_update on the mirror, then snapshot the updated
            # param into the stale buffer -- exactly what the native worker does per group.
            op.adam_update(1, step, lr, beta1, beta2, eps, wd, True, p_ref, grad.clone(), ea_ref[now], eq_ref[now])
            st_ref.copy_(p_ref)
            assert torch.equal(param, p_ref), f"param mismatch step {step}"
            assert torch.equal(ea[now], ea_ref[now]), f"exp_avg mismatch step {step}"
            assert torch.equal(eq[now], eq_ref[now]), f"exp_avg_sq mismatch step {step}"
            assert torch.equal(stale, st_ref), f"stale mismatch step {step}"
        op.zenflow_adam_ctrl_exit(ctrl.data_ptr())
        proc.join(timeout=10)
    finally:
        if proc.is_alive():
            proc.terminate()
            proc.join(timeout=5)
        op.destroy_adam(1)


class TestCPUAdamGPUError(DistributedTest):

    # The assertion under test can only fire for a param on a discrete accelerator;
    # on the cpu accelerator step() returns normally and the rank pool deadlocks.
    @pytest.mark.skipif(get_accelerator().device_name() == 'cpu', reason="requires a discrete accelerator device")
    def test_cpu_adam_gpu_error(self):
        model_size = 64
        from deepspeed.ops.adam import DeepSpeedCPUAdam
        device = get_accelerator().device_name(0)  # 'cuda:0' or 'xpu:0'
        param = torch.nn.Parameter(torch.randn(model_size, device=device))
        optimizer = DeepSpeedCPUAdam([param])

        param.grad = torch.randn(model_size, device=device)
        with pytest.raises(AssertionError):
            optimizer.step()


class TestCPUAdamSubgroup(DistributedTest):
    world_size = 1
    reuse_dist_env = True
    requires_cuda_env = False
    if not get_accelerator().is_available():
        init_distributed = False
        set_dist_env = False

    @pytest.mark.parametrize('dtype', [torch.half, torch.bfloat16], ids=["fp16", "bf16"])
    @pytest.mark.parametrize('model_size', [64, 128, 1024])
    def test_step_subgroup_basic(self, dtype, model_size):
        """Test basic functionality of step_subgroup method."""
        if ("amd" in pytest.cpu_vendor) and (dtype == torch.half):
            pytest.skip("cpu-adam with half precision not supported on AMD CPUs")

        from deepspeed.ops.adam import DeepSpeedCPUAdam

        # Create parameters
        cpu_data = torch.randn(model_size, device='cpu').to(dtype)
        param = torch.nn.Parameter(cpu_data)
        optimizer = DeepSpeedCPUAdam([param])

        # Set gradient
        param.grad = torch.randn(model_size, device='cpu').to(dtype)

        # Store initial parameter values
        initial_param = param.data.clone()

        # Test step_subgroup with subgroup_id=0
        subgroup_id = 0
        optimizer.step_subgroup(subgroup_id)

        # Verify parameter was updated
        assert not torch.equal(param.data, initial_param), "Parameters should be updated after step_subgroup"

        # Verify optimizer state was created for subgroup
        assert subgroup_id in optimizer.state, "Optimizer state should be created for subgroup"
        assert optimizer.state[subgroup_id]['step'] == 1, "Step count should be 1"
        assert 'exp_avg' in optimizer.state[subgroup_id], "exp_avg should be in state"
        assert 'exp_avg_sq' in optimizer.state[subgroup_id], "exp_avg_sq should be in state"

    @pytest.mark.parametrize('dtype', [torch.half, torch.bfloat16], ids=["fp16", "bf16"])
    def test_step_subgroup_multiple_calls(self, dtype):
        """Test multiple calls to step_subgroup increment step count correctly."""
        if ("amd" in pytest.cpu_vendor) and (dtype == torch.half):
            pytest.skip("cpu-adam with half precision not supported on AMD CPUs")

        from deepspeed.ops.adam import DeepSpeedCPUAdam

        model_size = 64
        cpu_data = torch.randn(model_size, device='cpu').to(dtype)
        param = torch.nn.Parameter(cpu_data)
        optimizer = DeepSpeedCPUAdam([param])

        subgroup_id = 0

        # Perform multiple steps
        for step in range(1, 4):
            param.grad = torch.randn(model_size, device='cpu').to(dtype)
            optimizer.step_subgroup(subgroup_id)

            # Verify step count increments
            assert optimizer.state[subgroup_id]['step'] == step, f"Step count should be {step}"

    @pytest.mark.parametrize('dtype', [torch.half, torch.bfloat16], ids=["fp16", "bf16"])
    def test_rollback_subgroup_basic(self, dtype):
        """Test basic functionality of rollback_subgroup method."""
        if ("amd" in pytest.cpu_vendor) and (dtype == torch.half):
            pytest.skip("cpu-adam with half precision not supported on AMD CPUs")

        from deepspeed.ops.adam import DeepSpeedCPUAdam

        model_size = 64
        cpu_data = torch.randn(model_size, device='cpu').to(dtype)
        param = torch.nn.Parameter(cpu_data)
        optimizer = DeepSpeedCPUAdam([param])

        subgroup_id = 0
        param.grad = torch.randn(model_size, device='cpu').to(dtype)

        # First, perform a step to initialize state
        optimizer.step_subgroup(subgroup_id)
        assert optimizer.state[subgroup_id]['step'] == 1

        # Store parameter state after step
        param_after_step = param.data.clone()
        exp_avg_after_step = optimizer.state[subgroup_id]['exp_avg'].clone()
        exp_avg_sq_after_step = optimizer.state[subgroup_id]['exp_avg_sq'].clone()

        # Now rollback
        optimizer.rollback_subgroup(subgroup_id)

        # Verify step count decremented
        assert optimizer.state[subgroup_id]['step'] == 0, "Step count should be decremented after rollback"

    def test_rollback_of_first_step_keeps_exp_avg_sq_non_negative(self):
        """exp_avg_sq is 0 before the first step. Rolling that step back must not leave it negative, because sqrt()
        of a negative value in the next step turns the parameter into NaN."""
        from deepspeed.ops.adam import DeepSpeedCPUAdam

        model_size = 4096
        param = torch.nn.Parameter(torch.randn(model_size, device='cpu'))
        optimizer = DeepSpeedCPUAdam([param])
        param.grad = torch.randn(model_size, device='cpu')

        optimizer.step_subgroup(0)
        optimizer.rollback_subgroup(0)
        assert (optimizer.state[0]['exp_avg_sq'] >= 0).all()

        optimizer.step_subgroup(0)
        assert torch.isfinite(param.data).all()

    def test_rollback_subgroup_uninitialized_error(self):
        """Test that rollback_subgroup raises error for uninitialized subgroup."""
        from deepspeed.ops.adam import DeepSpeedCPUAdam

        model_size = 64
        param = torch.nn.Parameter(torch.randn(model_size, device='cpu'))
        optimizer = DeepSpeedCPUAdam([param])

        # Try to rollback uninitialized subgroup
        with pytest.raises(RuntimeError, match="Cannot rollback optimizer state for sub_group_id 0"):
            optimizer.rollback_subgroup(0)

    def test_rollback_subgroup_zero_step_error(self):
        """Test that rollback_subgroup raises error when step count is already 0."""
        from deepspeed.ops.adam import DeepSpeedCPUAdam

        model_size = 64
        param = torch.nn.Parameter(torch.randn(model_size, device='cpu'))
        optimizer = DeepSpeedCPUAdam([param])

        subgroup_id = 0
        param.grad = torch.randn(model_size, device='cpu')

        # Initialize state by doing one step
        optimizer.step_subgroup(subgroup_id)

        # Rollback once (step should become 0)
        optimizer.rollback_subgroup(subgroup_id)
        assert optimizer.state[subgroup_id]['step'] == 0

        # Try to rollback again - should raise error
        with pytest.raises(RuntimeError, match="Cannot rollback sub_group_id 0: step count is 0"):
            optimizer.rollback_subgroup(subgroup_id)

    @pytest.mark.parametrize('dtype', [torch.half, torch.bfloat16], ids=["fp16", "bf16"])
    def test_step_rollback_sequence(self, dtype):
        """Test sequence of step_subgroup and rollback_subgroup operations."""
        if ("amd" in pytest.cpu_vendor) and (dtype == torch.half):
            pytest.skip("cpu-adam with half precision not supported on AMD CPUs")

        from deepspeed.ops.adam import DeepSpeedCPUAdam

        model_size = 64
        cpu_data = torch.randn(model_size, device='cpu').to(dtype)
        param = torch.nn.Parameter(cpu_data)
        optimizer = DeepSpeedCPUAdam([param])

        subgroup_id = 0
        param.grad = torch.randn(model_size, device='cpu').to(dtype)

        # Perform multiple steps
        for step in range(1, 4):
            optimizer.step_subgroup(subgroup_id)
            assert optimizer.state[subgroup_id]['step'] == step

        # Rollback steps one by one
        for step in range(2, -1, -1):
            optimizer.rollback_subgroup(subgroup_id)
            assert optimizer.state[subgroup_id]['step'] == step

    def test_multiple_subgroups(self):
        """Test that different subgroups maintain independent state."""
        from deepspeed.ops.adam import DeepSpeedCPUAdam

        model_size = 64
        param = torch.nn.Parameter(torch.randn(model_size, device='cpu'))
        optimizer = DeepSpeedCPUAdam([param])

        param.grad = torch.randn(model_size, device='cpu')

        # Step different subgroups
        optimizer.step_subgroup(0)
        optimizer.step_subgroup(1)
        optimizer.step_subgroup(0)  # Step subgroup 0 again

        # Verify independent step counts
        assert optimizer.state[0]['step'] == 2, "Subgroup 0 should have step count 2"
        assert optimizer.state[1]['step'] == 1, "Subgroup 1 should have step count 1"

        # Rollback subgroup 0 only
        optimizer.rollback_subgroup(0)
        assert optimizer.state[0]['step'] == 1, "Subgroup 0 step count should be decremented"
        assert optimizer.state[1]['step'] == 1, "Subgroup 1 step count should be unchanged"

    def test_step_subgroup_same_step_idempotent_across_subgroups(self):
        """Repeated same-step subgroup updates should remain bit-identical."""
        from deepspeed.ops.adam import DeepSpeedCPUAdam

        model_size = 128
        steps = 4
        base = torch.randn(model_size, device='cpu', dtype=torch.float32)
        param_a = torch.nn.Parameter(base.clone())
        param_b = torch.nn.Parameter(base.clone())

        optimizer = DeepSpeedCPUAdam([param_a])
        for logical_step in range(1, steps + 1):
            grad = torch.randn(model_size, device='cpu', dtype=torch.float32)

            optimizer.param_groups[0]['params'] = [param_a]
            param_a.grad = grad.clone()
            optimizer.step_subgroup(0)

            optimizer.param_groups[0]['params'] = [param_b]
            param_b.grad = grad.clone()
            optimizer.step_subgroup(1)

            assert optimizer.state[0]['step'] == logical_step
            assert optimizer.state[1]['step'] == logical_step
            assert torch.equal(param_a.data, param_b.data)
            assert torch.equal(optimizer.state[0]['exp_avg'], optimizer.state[1]['exp_avg'])
            assert torch.equal(optimizer.state[0]['exp_avg_sq'], optimizer.state[1]['exp_avg_sq'])

    def test_step_same_step_idempotent_across_param_keys(self):
        """Repeated optimizer.step() with swapped param keys should be deterministic."""
        from deepspeed.ops.adam import DeepSpeedCPUAdam

        model_size = 128
        steps = 4
        base = torch.randn(model_size, device='cpu', dtype=torch.float32)
        param_a = torch.nn.Parameter(base.clone())
        param_b = torch.nn.Parameter(base.clone())

        optimizer = DeepSpeedCPUAdam([param_a])
        for logical_step in range(1, steps + 1):
            grad = torch.randn(model_size, device='cpu', dtype=torch.float32)

            optimizer.param_groups[0]['params'] = [param_a]
            param_a.grad = grad.clone()
            optimizer.step()

            optimizer.param_groups[0]['params'] = [param_b]
            param_b.grad = grad.clone()
            optimizer.step()

            assert optimizer.state[param_a]['step'] == logical_step
            assert optimizer.state[param_b]['step'] == logical_step
            assert torch.equal(param_a.data, param_b.data)
            assert torch.equal(optimizer.state[param_a]['exp_avg'], optimizer.state[param_b]['exp_avg'])
            assert torch.equal(optimizer.state[param_a]['exp_avg_sq'], optimizer.state[param_b]['exp_avg_sq'])
