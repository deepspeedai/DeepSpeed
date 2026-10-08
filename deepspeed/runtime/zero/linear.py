# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0

# DeepSpeed Team

#Linear Module to use with ZeRO Stage 3 to allow for parameter memory release
#after the module execution during forward
#Instead of saving variables using save_for_backward, we save variable ids
#Allowing us to retrieve the variable without creating pointer to it
#Which allows for underlying tensor to be garbage collected
#When partitioned as needed by the Zero Stage 3 optimizer
#TODO instead of patching Linear module, we could patch the ctx.save_for_backward
#ctx.saved_tensors so that this approach works for all nn modules that are built upon
#torch.nn.function. However the issue is that many modules uses C++ implementations
#which does not have pytorch implementation. Eg torch.addmm which acts as a functional
#when implemented outside of torch.autograd.Function

import math
import functools

import torch
from torch import Tensor
from torch.nn.parameter import Parameter
from torch.nn import init
from torch.nn.modules.module import Module
from deepspeed.runtime.utils import noop_decorator
from deepspeed.runtime.zero.utils import is_zero_param
from deepspeed import comm as dist
from deepspeed.accelerator import get_accelerator


def print_rank_0(message, debug=False, force=False):
    if dist.get_rank() == 0 and (debug or force):
        print(message)


def _get_legacy_autocast_decorators(device_type):
    legacy_amp = getattr(getattr(torch, device_type, None), 'amp', None)
    custom_fwd = getattr(legacy_amp, 'custom_fwd', None)
    custom_bwd = getattr(legacy_amp, 'custom_bwd', None)
    if custom_fwd is not None and custom_bwd is not None:
        return custom_fwd, custom_bwd
    return noop_decorator, noop_decorator


def _get_autocast_decorators():
    amp = getattr(torch, 'amp', None)
    custom_fwd = getattr(amp, 'custom_fwd', None)
    custom_bwd = getattr(amp, 'custom_bwd', None)
    if custom_fwd is not None and custom_bwd is not None:
        device_type = get_accelerator().device_name()
        return functools.partial(custom_fwd, device_type=device_type), functools.partial(custom_bwd,
                                                                                         device_type=device_type)
    return _get_legacy_autocast_decorators(get_accelerator().device_name())


autocast_custom_fwd, autocast_custom_bwd = _get_autocast_decorators()


def _is_autocast_enabled(device_type):
    try:
        return torch.is_autocast_enabled(device_type)
    except (AttributeError, TypeError):
        legacy_names = (("is_autocast_cuda_enabled", "is_autocast_gpu_enabled") if device_type == "cuda" else
                        (f"is_autocast_{device_type}_enabled", ))
        legacy_getter = next(
            (getattr(torch, name, None) for name in legacy_names if getattr(torch, name, None) is not None), None)
        if legacy_getter is not None:
            return legacy_getter()
        return torch.is_autocast_enabled()


def _get_autocast_dtype(device_type):
    try:
        return torch.get_autocast_dtype(device_type)
    except (AttributeError, TypeError):
        legacy_names = (("get_autocast_gpu_dtype", "get_autocast_cuda_dtype") if device_type == "cuda" else
                        (f"get_autocast_{device_type}_dtype", ))
        legacy_getter = next(
            (getattr(torch, name, None) for name in legacy_names if getattr(torch, name, None) is not None), None)
        if legacy_getter is not None:
            return legacy_getter()
        return None


def _get_autocast_device_type(tensor):
    # Autocast state is per device type and only applies to ops on tensors of that type, so it
    # must follow the operands (e.g. CPU autocast on a CUDA machine), not the accelerator.
    device_type = tensor.device.type
    is_autocast_available = getattr(torch.amp, 'is_autocast_available', None)
    if is_autocast_available is not None and not is_autocast_available(device_type):
        return get_accelerator().device_name()
    return device_type


def _zero_param_needs_gather(param):
    return (param is not None and is_zero_param(param) and getattr(param.ds_status, "name", None) == "NOT_AVAILABLE")


def zero3_gathered_param(param):
    """All-gather a partitioned ZeRO-3 Parameter before a view/kernel uses it."""
    if _zero_param_needs_gather(param):
        param.all_gather()
    return param


class LinearFunctionForZeroStage3(torch.autograd.Function):

    generate_vmap_rule = True

    @staticmethod
    # bias is an optional argument
    def forward(input, weight, bias=None):
        # Rematerialize may run Linear without a module pre-hook. Gather here
        # so silu(gate(x))*up(x) cannot see an emptied intermediate_size dim.
        gathered = []
        if _zero_param_needs_gather(weight):
            weight.all_gather()
            gathered.append(weight)
        if _zero_param_needs_gather(bias):
            bias.all_gather()
            gathered.append(bias)
        try:
            if input.dim() == 2 and bias is not None:
                # fused op is marginally faster
                ret = torch.addmm(bias, input, weight.t())
            else:
                output = input.matmul(weight.t())
                if bias is not None:
                    output += bias
                ret = output
            return ret
        finally:
            for param in gathered:
                param.partition()

    @staticmethod
    def setup_context(ctx, inputs, output):
        device_type = _get_autocast_device_type(inputs[0])
        ctx._autocast_device_type = device_type
        ctx._dtype = _get_autocast_dtype(device_type)
        ctx._fwd_used_autocast = _is_autocast_enabled(device_type)
        input, weight, bias = inputs[0], inputs[1], inputs[2] if len(inputs) > 2 else None
        # Only the activation is checkpointed via save_for_backward. Parameters are
        # stashed as live references instead: save_for_backward returns a plain
        # snapshot that drops the ds_id and, under DeepSpeed activation-checkpoint
        # recompute, can alias the parameter's partitioned (size-0) storage, so
        # backward would neither recognize nor be able to re-gather the ZeRO-3 weight.
        ctx.save_for_backward(input)
        ctx.weight = weight
        ctx.bias = bias

    # This function has only a single output, so it gets only one gradient
    @staticmethod
    def backward(ctx, grad_output):
        # Match @custom_bwd semantics: always run backward under the same
        # autocast state as forward — including explicitly disabling autocast
        # when forward did not use it, to guard against outer autocast regions.
        with torch.autocast(device_type=ctx._autocast_device_type, enabled=ctx._fwd_used_autocast, dtype=ctx._dtype):
            input, = ctx.saved_tensors
            weight = ctx.weight
            bias = ctx.bias

            grad_input = grad_weight = grad_bias = None
            gathered = []
            if _zero_param_needs_gather(weight):
                weight.all_gather()
                gathered.append(weight)
            if _zero_param_needs_gather(bias):
                bias.all_gather()
                gathered.append(bias)

            try:
                dim = grad_output.dim()
                if ctx.needs_input_grad[0]:
                    grad_input = grad_output.matmul(weight)
                if ctx.needs_input_grad[1]:
                    if dim > 2:
                        grad_weight = grad_output.reshape(-1, grad_output.shape[-1]).t().matmul(
                            input.reshape(-1, input.shape[-1]))
                    elif dim == 1:
                        grad_weight = grad_output.unsqueeze(-1) * input.unsqueeze(0)
                    else:
                        grad_weight = grad_output.t().matmul(input)
                if bias is not None and ctx.needs_input_grad[2]:
                    if dim > 2:
                        grad_bias = grad_output.sum([i for i in range(dim - 1)])
                    elif dim == 1:
                        grad_bias = grad_output
                    else:
                        grad_bias = grad_output.sum(0)
                return grad_input, grad_weight, grad_bias
            finally:
                for param in gathered:
                    # A trainable weight we just gathered still owes its gradient
                    # to AccumulateGrad and ZeRO's grad-reduction hook, which run
                    # after this backward returns and require the full-size param.
                    # Partitioning it here would shrink it to numel 0 before
                    # AccumulateGrad and corrupt the gradient; the reduction hook
                    # releases it instead. Frozen params have no such hook, so we
                    # free them ourselves.
                    if not param.requires_grad:
                        param.partition()


def zero3_linear_wrap(input, weight, bias=None):
    return LinearFunctionForZeroStage3.apply(input, weight, bias)


def zero3_linear_module_forward(self, input, *unused_args, **unused_kwargs):
    # Catch nn.Linear.forward that calls aten::linear instead of F.linear.
    return LinearFunctionForZeroStage3.apply(input, self.weight, self.bias)


class LinearModuleForZeroStage3(Module):
    r"""Applies a linear transformation to the incoming data: :math:`y = xA^T + b`.
    The weights are pre-transposed and stored as A^T instead of transposing during each
    forward. Memory savings proportional to the parameter size.

    Args:
        in_features: size of each input sample
        out_features: size of each output sample
        bias: If set to ``False``, the layer will not learn an additive bias.
            Default: ``True``

    Shape:
        - Input: :math:`(N, *, H_{in})` where :math:`*` means any number of
          additional dimensions and :math:`H_{in} = \text{in\_features}`
        - Output: :math:`(N, *, H_{out})` where all but the last dimension
          are the same shape as the input and :math:`H_{out} = \text{out\_features}`.

    Attributes:
        weight: the learnable weights of the module of shape
            :math:`(\text{out\_features}, \text{in\_features})`. The values are
            initialized from :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})`, where
            :math:`k = \frac{1}{\text{in\_features}}`
        bias:   the learnable bias of the module of shape :math:`(\text{out\_features})`.
                If :attr:`bias` is ``True``, the values are initialized from
                :math:`\mathcal{U}(-\sqrt{k}, \sqrt{k})` where
                :math:`k = \frac{1}{\text{in\_features}}`

    Examples::

        >>> m = nn.Linear(20, 30)
        >>> input = torch.randn(128, 20)
        >>> output = m(input)
        >>> print(output.size())
        torch.Size([128, 30])
    """
    __constants__ = ['in_features', 'out_features']
    in_features: int
    out_features: int
    weight: Tensor

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super(LinearModuleForZeroStage3, self).__init__()
        print("Building ZeRO module")
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            init.uniform_(self.bias, -bound, bound)

    def forward(self, input: Tensor) -> Tensor:
        return LinearFunctionForZeroStage3.apply(input, self.weight, self.bias)

    def extra_repr(self) -> str:
        return 'in_features={}, out_features={}, bias={}'.format(self.in_features, self.out_features, self.bias
                                                                 is not None)
