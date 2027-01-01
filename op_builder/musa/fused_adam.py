# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team
"""MUSA fused Adam adapter.

Selects the fused Adam path exposed by torch_musa (legacy custom ops or
PyTorch native fused) without checking version numbers. is_compatible() is
allocation-free; the native path is validated with a one-time tiny probe when
load() runs, after the engine has selected its device, because a dispatch
registration can point at a throwing stub. bias_correction=False is rejected
because both kernels always apply bias correction.
"""

from functools import lru_cache

try:
    import torch
except ImportError:
    torch = None

from .builder import MUSAOpBuilder


@lru_cache(maxsize=None)
def _backend_ops():
    if torch is None:
        return None, None
    try:
        import torch_musa
        if not torch.musa.is_available():
            return None, None
    except Exception:
        return None, None
    try:
        import torch_musa.optim  # noqa: F401  # registers the legacy custom ops
    except ModuleNotFoundError as exc:
        # The module may be absent on a newer build that uses only native ops.
        if exc.name != "torch_musa.optim":
            return None, None
    except Exception:
        # The module exists but failed to import.
        return None, None
    musa_ops = getattr(getattr(torch, "ops", None), "musa", None)
    adam = getattr(musa_ops, "_fused_adam_", None) if musa_ops is not None else None
    adamw = getattr(musa_ops, "_fused_adamw_", None) if musa_ops is not None else None
    if adam is not None and adamw is not None:
        return "legacy", (adam, adamw)
    if adam is not None or adamw is not None:
        return None, None
    try:
        from torch.optim.adam import adam
        from torch.optim.adamw import adamw
    except Exception:
        return None, None
    aten_ops = getattr(getattr(torch, "ops", None), "aten", None)
    if (aten_ops is not None and hasattr(aten_ops, "_fused_adam_") and hasattr(aten_ops, "_fused_adamw_")
            and _has_musa_aten_kernel("aten::_fused_adam_") and _has_musa_aten_kernel("aten::_fused_adamw_")):
        return "native", (adam, adamw)
    return None, None


def _has_musa_aten_kernel(op_name):
    # torch_musa registers native kernels under PrivateUse1; some builds also alias MUSA.
    dispatch_check = getattr(getattr(torch, "_C", None), "_dispatch_has_kernel_for_dispatch_key", None)
    if dispatch_check is None:
        return False
    try:
        if dispatch_check(op_name, "PrivateUse1"):
            return True
        return bool(dispatch_check(op_name, "MUSA"))
    except Exception:
        return False


def _native_fused_adam_is_usable(adam, adamw, device=None):
    # Dispatch registration alone can point at a throwing MUSA stub in older
    # torch_musa builds. Run one tiny step through the same native entry point
    # the adapter uses and cache the result in _backend_ops().
    if torch is None:
        return False
    device = device if device is not None else torch.device("musa")
    try:
        param = torch.ones(1, dtype=torch.float32, device=device)
        grad = torch.ones_like(param)
        exp_avg = torch.zeros_like(param)
        exp_avg_sq = torch.zeros_like(param)
        step = torch.zeros((), dtype=torch.float32, device=device)
        for fn in (adam, adamw):
            fn([param], [grad], [exp_avg], [exp_avg_sq], [], [step],
               foreach=False,
               capturable=False,
               differentiable=False,
               fused=True,
               grad_scale=None,
               found_inf=None,
               has_complex=False,
               amsgrad=False,
               beta1=0.9,
               beta2=0.999,
               lr=0.001,
               weight_decay=0.0,
               eps=1e-8,
               maximize=False)
        return True
    except Exception:
        return False


@lru_cache(maxsize=None)
def _native_fused_adam_works():
    backend, ops = _backend_ops()
    if backend != "native":
        return True
    return _native_fused_adam_is_usable(ops[0], ops[1])


def _state_steps(params, step, device):
    # DeepSpeed passes a 1-based step; both backends increment state_steps before use.
    if not params:
        return []
    steps = torch.full((len(params), ), max(float(step) - 1.0, 0.0), dtype=torch.float32, device=device)
    return list(steps.unbind(0))


class MUSAFusedAdam:

    @staticmethod
    def multi_tensor_adam(chunk_size, noop_flag_buffer, tensor_lists, lr, beta1, beta2, epsilon, step, adam_w_mode,
                          bias_correction, weight_decay, *args):
        if not bias_correction:
            raise RuntimeError("MUSA fused Adam only supports bias_correction=True because the kernels always apply "
                               "bias correction; remove bias_correction=False or use a custom optimizer.")
        if len(tensor_lists) != 4:
            raise RuntimeError("MUSA fused Adam expects [grads, params, exp_avgs, exp_avg_sqs].")
        grads, params, exp_avgs, exp_avg_sqs = tensor_lists
        if not (len(grads) == len(params) == len(exp_avgs) == len(exp_avg_sqs)):
            raise RuntimeError("MUSA fused Adam expects equal-length grads/params/exp_avgs/exp_avg_sqs.")
        if not params:
            return
        backend, ops = _backend_ops()
        if backend is None:
            raise RuntimeError("MUSA fused Adam is not available in this torch_musa build.")
        lr = lr if torch.is_tensor(lr) else float(lr)
        if backend == "legacy":
            op = ops[1] if adam_w_mode else ops[0]
            if torch.is_tensor(lr):
                tensor_lr = getattr(op, "tensor_lr", None)
                if tensor_lr is None:
                    raise RuntimeError("torch_musa fused Adam does not expose the tensor_lr overload.")
                op = tensor_lr
            with torch.no_grad():
                op(params,
                   grads,
                   exp_avgs,
                   exp_avg_sqs, [],
                   _state_steps(params, step, "cpu"),
                   lr,
                   False,
                   False,
                   None,
                   None,
                   False,
                   amsgrad=False,
                   beta1=beta1,
                   beta2=beta2,
                   weight_decay=weight_decay,
                   eps=epsilon,
                   maximize=False)
        else:
            fn = ops[1] if adam_w_mode else ops[0]
            with torch.no_grad():
                fn(params,
                   grads,
                   exp_avgs,
                   exp_avg_sqs, [],
                   _state_steps(params, step, params[0].device),
                   foreach=False,
                   capturable=False,
                   differentiable=False,
                   fused=True,
                   grad_scale=None,
                   found_inf=None,
                   has_complex=False,
                   amsgrad=False,
                   beta1=beta1,
                   beta2=beta2,
                   lr=lr,
                   weight_decay=weight_decay,
                   eps=epsilon,
                   maximize=False)


class FusedAdamBuilder(MUSAOpBuilder):
    BUILD_VAR = "DS_BUILD_FUSED_ADAM"
    NAME = "fused_adam"

    def __init__(self):
        super().__init__(name=self.NAME)

    def absolute_name(self):
        return f'deepspeed.ops.adam.{self.NAME}_op'

    def sources(self):
        return []

    def include_paths(self):
        return []

    def is_compatible(self, verbose=False):
        # Setup imports the top-level op_builder namespace; this bridge is runtime-only.
        if not __name__.startswith("deepspeed."):
            return False
        return _backend_ops()[0] is not None

    def load(self, verbose=True):
        backend, ops = _backend_ops()
        if backend is None:
            raise RuntimeError("MUSA fused Adam is not available in this torch_musa build; "
                               "use optimizer.params.torch_adam: true or pass a torch.optim optimizer instance.")
        if backend == "native" and not _native_fused_adam_works():
            raise RuntimeError("MUSA native fused Adam entry points are not usable in this torch_musa build; "
                               "use optimizer.params.torch_adam: true or pass a torch.optim optimizer instance.")
        return MUSAFusedAdam
