# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
"""Fused Hugging Face RMSNorm with the cast-before-gamma order of Llama-style models."""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from deepspeed.ops.triton_ops._triton import _TRITON_AVAILABLE, triton, tl
from deepspeed.utils import logger

SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
# Classes whose forward is confirmed to compute ``weight * normalized.to(input_dtype)`` with FP32 statistics, the
# expression the kernels reproduce. Hugging Face classes with the same name suffix and attributes, such as
# GptOssRMSNorm, multiply by the weight before that cast, so a class name and attributes are not enough.
SUPPORTED_RMS_NORM_CLASSES = (
    "transformers.models.deepseek_v2.modeling_deepseek_v2.DeepseekV2RMSNorm",
    "transformers.models.deepseek_v3.modeling_deepseek_v3.DeepseekV3RMSNorm",
    "transformers.models.llama.modeling_llama.LlamaRMSNorm",
    "transformers.models.mistral.modeling_mistral.MistralRMSNorm",
    "transformers.models.mixtral.modeling_mixtral.MixtralRMSNorm",
    "transformers.models.phi3.modeling_phi3.Phi3RMSNorm",
    "transformers.models.qwen2.modeling_qwen2.Qwen2RMSNorm",
    "transformers.models.qwen2_moe.modeling_qwen2_moe.Qwen2MoeRMSNorm",
    "transformers.models.qwen3.modeling_qwen3.Qwen3RMSNorm",
    "transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeRMSNorm",
)
_MAX_FORWARD_BLOCK = 32768
_DWEIGHT_BLOCK_M = 16
_DWEIGHT_BLOCK_N = 256
# Norms at most this wide, such as the 128-wide query and key norms, give each program several rows: one row per
# program leaves most of a program idle, and the backward reads each row once for both gradients.
_NARROW_MAX_COLS = 128
_NARROW_BLOCK_ELEMENTS = 4096
_FUSED_INSTANCE_ATTRIBUTE = "_deepspeed_use_fused_rms_norm"
# Class descriptors bind to the current receiver after copying or replication and are not stored in model pickles.
_FUSED_CLASS_FORWARDS = {}


class _FusedInstanceOptIn:
    """Live copies keep opting in, but full-model checkpoints explicitly opt out."""

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        return bool, (False, )


_FUSED_INSTANCE_OPT_IN = _FusedInstanceOptIn()

if _TRITON_AVAILABLE:

    @triton.jit
    def _rms_norm_forward_kernel(
        hidden_ptr,
        weight_ptr,
        out_ptr,
        rstd_ptr,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offsets = tl.arange(0, BLOCK_N)
        mask = offsets < n_cols

        hidden = tl.load(hidden_ptr + row * n_cols + offsets, mask=mask, other=0.0).to(tl.float32)
        variance = tl.sum(hidden * hidden, axis=0) / n_cols
        rstd = tl.rsqrt(variance + eps)
        tl.store(rstd_ptr + row, rstd)

        normalized = (hidden * rstd).to(out_ptr.dtype.element_ty)
        weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0)
        tl.store(out_ptr + row * n_cols + offsets, normalized * weight, mask=mask)

    @triton.jit
    def _rms_norm_dx_kernel(
        grad_out_ptr,
        hidden_ptr,
        weight_ptr,
        rstd_ptr,
        grad_hidden_ptr,
        n_cols: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offsets = tl.arange(0, BLOCK_N)
        mask = offsets < n_cols

        grad_out = tl.load(grad_out_ptr + row * n_cols + offsets, mask=mask, other=0.0).to(tl.float32)
        hidden = tl.load(hidden_ptr + row * n_cols + offsets, mask=mask, other=0.0).to(tl.float32)
        weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + row).to(tl.float32)

        # Mirror the eager autograd graph step by step so values round where the eager backward rounds them.
        grad_norm = (grad_out * weight).to(grad_hidden_ptr.dtype.element_ty).to(tl.float32)
        grad_scaled = grad_norm * rstd
        grad_rstd = tl.sum(grad_norm * hidden, axis=0)
        grad_variance = (-0.5 * grad_rstd) * (rstd * rstd * rstd)
        grad_hidden = grad_scaled + (grad_variance / n_cols) * (2.0 * hidden)
        tl.store(grad_hidden_ptr + row * n_cols + offsets, grad_hidden, mask=mask)

    @triton.jit
    def _rms_norm_dweight_partial_kernel(
        grad_out_ptr,
        hidden_ptr,
        rstd_ptr,
        partial_ptr,
        n_rows,
        n_cols: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row_block = tl.program_id(0).to(tl.int64)
        col_block = tl.program_id(1).to(tl.int64)
        row_offsets = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
        col_offsets = col_block * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = (row_offsets[:, None] < n_rows) & (col_offsets[None, :] < n_cols)

        hidden = tl.load(
            hidden_ptr + row_offsets[:, None] * n_cols + col_offsets[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        grad_out = tl.load(
            grad_out_ptr + row_offsets[:, None] * n_cols + col_offsets[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        rstd = tl.load(rstd_ptr + row_offsets, mask=row_offsets < n_rows, other=0.0).to(tl.float32)
        normalized = (hidden * rstd[:, None]).to(hidden_ptr.dtype.element_ty).to(tl.float32)
        # Eager computes the gamma-gradient product in the input dtype before reducing it.
        product = (grad_out * normalized).to(hidden_ptr.dtype.element_ty).to(tl.float32)
        partial = tl.sum(product, axis=0)
        tl.store(partial_ptr + row_block * n_cols + col_offsets, partial, mask=col_offsets < n_cols)

    @triton.jit
    def _rms_norm_narrow_forward_kernel(
        hidden_ptr,
        weight_ptr,
        out_ptr,
        rstd_ptr,
        n_rows,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        rows = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.arange(0, BLOCK_N)
        row_mask = rows < n_rows
        mask = row_mask[:, None] & (cols[None, :] < n_cols)
        offsets = rows[:, None] * n_cols + cols[None, :]

        hidden = tl.load(hidden_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        variance = tl.sum(hidden * hidden, axis=1) / n_cols
        rstd = tl.rsqrt(variance + eps)
        tl.store(rstd_ptr + rows, rstd, mask=row_mask)

        normalized = (hidden * rstd[:, None]).to(out_ptr.dtype.element_ty)
        weight = tl.load(weight_ptr + cols, mask=cols < n_cols, other=0.0)
        tl.store(out_ptr + offsets, normalized * weight[None, :], mask=mask)

    @triton.jit
    def _rms_norm_narrow_backward_kernel(
        grad_out_ptr,
        hidden_ptr,
        weight_ptr,
        rstd_ptr,
        grad_hidden_ptr,
        partial_ptr,
        n_rows,
        n_cols: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row_block = tl.program_id(0).to(tl.int64)
        rows = row_block * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = tl.arange(0, BLOCK_N)
        row_mask = rows < n_rows
        col_mask = cols < n_cols
        mask = row_mask[:, None] & col_mask[None, :]
        offsets = rows[:, None] * n_cols + cols[None, :]

        grad_out = tl.load(grad_out_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        hidden = tl.load(hidden_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        weight = tl.load(weight_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0).to(tl.float32)

        # The same steps as the row kernels, so values round where the eager backward rounds them.
        grad_norm = (grad_out * weight[None, :]).to(grad_hidden_ptr.dtype.element_ty).to(tl.float32)
        grad_scaled = grad_norm * rstd[:, None]
        grad_rstd = tl.sum(grad_norm * hidden, axis=1)
        grad_variance = (-0.5 * grad_rstd) * (rstd * rstd * rstd)
        grad_hidden = grad_scaled + (grad_variance / n_cols)[:, None] * (2.0 * hidden)
        tl.store(grad_hidden_ptr + offsets, grad_hidden, mask=mask)

        normalized = (hidden * rstd[:, None]).to(hidden_ptr.dtype.element_ty).to(tl.float32)
        product = (grad_out * normalized).to(hidden_ptr.dtype.element_ty).to(tl.float32)
        tl.store(partial_ptr + row_block * n_cols + cols, tl.sum(product, axis=0), mask=col_mask)


def is_available() -> bool:
    """Whether this build can run the fused RMSNorm kernels."""
    return _TRITON_AVAILABLE


_HELION_RMSNORM_RESOLVED = False
_HELION_RMSNORM = None


def _helion_rmsnorm():
    """The ``deepspeed.ops.helion_ops`` rmsnorm callable when this device prefers it.

    Returns None (keep Triton/eager) unless the accelerator opts in per-op
    (validated on ROCm/gfx950, where the Helion kernel is the preferred
    backend), Helion is installed, and the op is validated for this backend.
    Resolved once.
    """
    global _HELION_RMSNORM_RESOLVED, _HELION_RMSNORM
    if not _HELION_RMSNORM_RESOLVED:
        _HELION_RMSNORM_RESOLVED = True
        try:
            import deepspeed
            if deepspeed.HAS_HELION:
                from deepspeed.accelerator import get_accelerator
                if get_accelerator().prefer_helion("rmsnorm"):
                    from deepspeed.ops.helion_ops import rmsnorm
                    _HELION_RMSNORM = rmsnorm
        except Exception:
            _HELION_RMSNORM = None
    return _HELION_RMSNORM


def _helion_module_forward(self, hidden_states, eager_forward, rmsnorm_fn):
    from deepspeed.ops.helion_ops.kernels.rmsnorm import assert_supported as helion_assert_supported
    try:
        helion_assert_supported(hidden_states, self.weight, self.variance_epsilon)
    except RuntimeError as unsupported:
        logger.warning_once(f"{unsupported} Running eager {type(self).__name__} instead.")
        return eager_forward(self, hidden_states)
    original_shape = hidden_states.shape
    weight = self.weight if self.weight.is_contiguous() else self.weight.contiguous()
    hidden_2d = hidden_states.reshape(-1, original_shape[-1]).contiguous()
    return rmsnorm_fn(hidden_2d, weight, self.variance_epsilon).reshape(original_shape)


def assert_supported(hidden: torch.Tensor, weight: torch.Tensor) -> None:
    """Reject unsupported inputs before the fused path runs."""
    if not _TRITON_AVAILABLE:
        raise RuntimeError(f"fused RMSNorm needs Triton, which is not installed in this environment.")
    if hidden.dtype not in SUPPORTED_DTYPES:
        raise RuntimeError(
            f"fused RMSNorm supports bfloat16 and float16 tensors, but hidden has dtype {hidden.dtype}.")
    if hidden.device.type != "cuda":
        raise RuntimeError(f'fused RMSNorm runs CUDA kernels but hidden is on device "{hidden.device.type}".')
    if hidden.device != weight.device:
        raise RuntimeError(
            f"fused RMSNorm needs hidden and weight on the same device, got {hidden.device} and {weight.device}.")
    if hidden.dtype != weight.dtype:
        raise RuntimeError(
            f"fused RMSNorm needs hidden and weight to have the same dtype, got {hidden.dtype} and {weight.dtype}.")
    if hidden.shape[-1] != weight.numel():
        raise RuntimeError(f"fused RMSNorm expected hidden last dimension {weight.numel()}, got {hidden.shape[-1]}.")
    if hidden.shape[-1] > _MAX_FORWARD_BLOCK:
        raise RuntimeError(
            f"fused RMSNorm supports normalized dimensions up to {_MAX_FORWARD_BLOCK}, got {hidden.shape[-1]}.")


def _block_n(n_cols: int) -> int:
    return max(16, triton.next_power_of_2(n_cols))


def _num_warps(n_cols: int) -> int:
    # The row kernels hold a whole row in one program, so wider rows are spread over more threads.
    if n_cols <= 2048:
        return 4
    return 8


def _narrow_block_m(n_rows: int, n_cols: int):
    """Rows per narrow program, capped to the input, or None when unused."""
    if n_rows == 0 or n_cols > _NARROW_MAX_COLS:
        return None
    max_rows = _NARROW_BLOCK_ELEMENTS // _block_n(n_cols)
    return min(max_rows, triton.next_power_of_2(n_rows))


class _FusedRMSNorm(torch.autograd.Function):
    """RMSNorm autograd with FP32 reductions and a rounded pre-gamma value."""

    @staticmethod
    def forward(ctx, hidden, weight, eps):
        n_rows, n_cols = hidden.shape
        out = torch.empty_like(hidden)
        rstd = torch.empty((n_rows, ), dtype=torch.float32, device=hidden.device)

        ctx.save_for_backward(hidden, weight, rstd)
        ctx.n_cols = n_cols

        block_m = _narrow_block_m(n_rows, n_cols)
        if n_rows > 0 and block_m is not None:
            _rms_norm_narrow_forward_kernel[(triton.cdiv(n_rows, block_m), )](
                hidden,
                weight,
                out,
                rstd,
                n_rows,
                n_cols,
                eps,
                BLOCK_M=block_m,
                BLOCK_N=_block_n(n_cols),
            )
        elif n_rows > 0:
            _rms_norm_forward_kernel[(n_rows, )](
                hidden,
                weight,
                out,
                rstd,
                n_cols,
                eps,
                BLOCK_N=_block_n(n_cols),
                num_warps=_num_warps(n_cols),
            )
        return out

    # Autograd cannot see inside the Triton kernels, so differentiating this backward again would silently drop
    # the op's second derivative; once_differentiable makes that raise instead.
    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out):
        hidden, weight, rstd = ctx.saved_tensors
        n_rows, n_cols = hidden.shape
        grad_out = grad_out.contiguous()
        grad_hidden = torch.empty_like(hidden)

        if n_rows == 0:
            return grad_hidden, torch.zeros_like(weight), None

        block_m = _narrow_block_m(n_rows, n_cols)
        if block_m is not None:
            n_row_blocks = triton.cdiv(n_rows, block_m)
            partial = torch.empty((n_row_blocks, n_cols), dtype=torch.float32, device=hidden.device)
            _rms_norm_narrow_backward_kernel[(n_row_blocks, )](
                grad_out,
                hidden,
                weight,
                rstd,
                grad_hidden,
                partial,
                n_rows,
                n_cols,
                BLOCK_M=block_m,
                BLOCK_N=_block_n(n_cols),
            )
            return grad_hidden, partial.sum(dim=0).to(weight.dtype), None

        _rms_norm_dx_kernel[(n_rows, )](
            grad_out,
            hidden,
            weight,
            rstd,
            grad_hidden,
            n_cols,
            BLOCK_N=_block_n(n_cols),
            num_warps=_num_warps(n_cols),
        )

        dweight_block_n = min(_DWEIGHT_BLOCK_N, _block_n(n_cols))
        n_row_blocks = triton.cdiv(n_rows, _DWEIGHT_BLOCK_M)
        n_col_blocks = triton.cdiv(n_cols, dweight_block_n)
        partial = torch.empty((n_row_blocks, n_cols), dtype=torch.float32, device=hidden.device)
        _rms_norm_dweight_partial_kernel[(n_row_blocks, n_col_blocks)](
            grad_out,
            hidden,
            rstd,
            partial,
            n_rows,
            n_cols,
            BLOCK_M=_DWEIGHT_BLOCK_M,
            BLOCK_N=dweight_block_n,
        )
        grad_weight = partial.sum(dim=0).to(weight.dtype)
        return grad_hidden, grad_weight, None


def fused_rms_norm(hidden: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Apply Hugging Face RMSNorm with fused Triton kernels.

    The variance and normalization are computed in FP32, the normalized value is
    rounded once to the input dtype, and the module weight is multiplied after
    that rounding. ``hidden`` and ``weight`` must be bfloat16 or float16 CUDA
    tensors of the same dtype, and the normalized (last) dimension must be at
    most 32768.

    The kernels read hidden rows and the weight as dense arrays, so
    non-contiguous tensors of either kind are copied explicitly before they
    run, and arbitrary leading shapes are handled without relying on strided
    address reconstruction inside the kernels. The output and the gradient
    produced for ``hidden`` are contiguous whatever the input strides.
    Gradients are first order only: differentiating them again raises.

    Unsupported inputs raise. Modules installed by ``replace_rms_norm`` run
    their eager forward for such inputs instead.
    """
    assert_supported(hidden, weight)
    return _run_kernels(hidden, weight, eps)


def _run_kernels(hidden: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    original_shape = hidden.shape
    if not hidden.is_contiguous():
        hidden = hidden.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    hidden_2d = hidden.reshape(-1, original_shape[-1])
    out = _FusedRMSNorm.apply(hidden_2d, weight, eps)
    return out.reshape(original_shape)


def _qualified_name(obj) -> str:
    return f"{getattr(obj, '__module__', None)}.{getattr(obj, '__qualname__', None)}"


def _runs_supported_rms_norm_forward(module: torch.nn.Module) -> bool:
    module_class = type(module)
    class_name = _qualified_name(module_class)
    if class_name not in SUPPORTED_RMS_NORM_CLASSES:
        return False
    class_forward_is_ours = module_class.forward is _FUSED_CLASS_FORWARDS.get(module_class)
    # Only the class's own forward, or our dispatcher around that exact forward, has the known expression.
    class_forward_patched = (not class_forward_is_ours
                             and _qualified_name(module_class.forward) != f"{class_name}.forward")
    # functools.wraps copies the original's module and qualified name onto a wrapper, so a wrapper passes the check
    # above; the __wrapped__ attribute that functools.wraps also sets gives it away.
    class_forward_wrapped = not class_forward_is_ours and hasattr(module_class.forward, "__wrapped__")
    instance_forward_patched = "forward" in vars(module)
    if class_forward_patched or class_forward_wrapped or instance_forward_patched:
        return False
    if class_forward_is_ours and getattr(module, _FUSED_INSTANCE_ATTRIBUTE, False) is _FUSED_INSTANCE_OPT_IN:
        return False
    weight = getattr(module, "weight", None)
    eps = getattr(module, "variance_epsilon", None)
    return isinstance(weight, torch.nn.Parameter) and weight.dim() == 1 and isinstance(eps, float)


def _fused_module_forward(self, hidden_states, eager_forward):
    helion = _helion_rmsnorm()
    if helion is not None:
        return _helion_module_forward(self, hidden_states, eager_forward, helion)
    try:
        assert_supported(hidden_states, self.weight)
    except RuntimeError as unsupported:
        # The class's own forward is the eager computation the kernels stand in for, so the result is exactly eager's.
        logger.warning_once(f"{unsupported} Running eager {type(self).__name__} instead.")
        return eager_forward(self, hidden_states)
    return _run_kernels(hidden_states, self.weight, self.variance_epsilon)


def _install_fused_class_forward(module_class) -> None:
    eager_forward = module_class.forward

    def forward(self, hidden_states):
        if getattr(self, _FUSED_INSTANCE_ATTRIBUTE, False) is not _FUSED_INSTANCE_OPT_IN:
            return eager_forward(self, hidden_states)
        return _fused_module_forward(self, hidden_states, eager_forward)

    _FUSED_CLASS_FORWARDS[module_class] = forward
    module_class.forward = forward


def replace_rms_norm(module: torch.nn.Module) -> int:
    """Run the fused kernels in place of each supported RMSNorm module's eager forward.

    A module is replaced if its exact class is listed in
    ``SUPPORTED_RMS_NORM_CLASSES``, it still runs that class's own forward, and
    it is at most 32768 wide. Subclasses, modules whose forward was patched or
    wrapped, by another installer or by an earlier call, and wider modules are
    left untouched. Replaced modules keep their own weight Parameter and
    ``variance_epsilon``.

    A replaced module runs the kernels when ``assert_supported`` accepts its
    input and weight: bfloat16 or float16 CUDA tensors of the same dtype, with
    Triton available. For any other input it runs its class's own eager
    forward, so the result is exactly eager's, and logs a warning once. Modules
    can therefore be replaced before the model moves to the GPU.

    The class-level dispatcher is process-wide, but only explicitly replaced
    instances opt in. Copies and DataParallel replicas use their own weights
    and epsilon and retain their live opt-in. Full-model checkpoints keep the
    original HF classes and state-dict keys but clear the opt-in on loading,
    even if this process already has a dispatcher for that class. Call this
    installer again to enable fusion on the loaded model.

    Returns the number of modules replaced.
    """
    count = 0
    helion = _helion_rmsnorm()
    for child in module.modules():
        if not _runs_supported_rms_norm_forward(child):
            continue
        # The Triton kernels hold a whole row in one block, so wider norms keep their eager forward.
        # The Helion kernels tile rows in chunks and have no width cap.
        if helion is None and child.weight.numel() > _MAX_FORWARD_BLOCK:
            continue
        module_class = type(child)
        if module_class.forward is not _FUSED_CLASS_FORWARDS.get(module_class):
            _install_fused_class_forward(module_class)
        setattr(child, _FUSED_INSTANCE_ATTRIBUTE, _FUSED_INSTANCE_OPT_IN)
        count += 1
    if count and helion is not None:
        logger.warning_once(f"fused RMSNorm replaced {count} modules on the Helion kernel backend "
                            f"(deepspeed.ops.helion_ops). Assign deepspeed.HAS_HELION = False before "
                            f"installing to keep the eager forward on this device.")
    elif count and not is_available():
        logger.warning(f"fused RMSNorm replaced {count} modules, but its kernels need Triton, which is not "
                       f"available, so those modules will run their eager forward.")
    return count
