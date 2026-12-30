# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team

from abc import abstractmethod

import torch

from .low_precision import AdamWLowPrecision
from .zipsr import ZipSRA2OAdamW, ZeroExclusiveAdamW, stream_key


class CPUAdamWLowPrecision(AdamWLowPrecision):
    """CPU execution contract for low-precision AdamW recipes.

    Recipes share logical layouts and typed checkpoints with device optimizers,
    but supply their own native update rather than inheriting ordinary CPUAdam.
    """

    @abstractmethod
    def _step_segments(self, items, group, step):
        pass


class CPUZipSRA2OAdamW(ZipSRA2OAdamW, CPUAdamWLowPrecision):
    """CPU-native zipsr_a2o with packed moments and optional BF16 writeback."""

    def __init__(self, params, *args, backend="auto", **kwargs):
        if backend not in ("auto", "cpu_native", "reference"):
            raise ValueError("CPUZipSRA2OAdamW backend must be auto, cpu_native or reference")
        super().__init__(params, *args, backend="reference", **kwargs)
        self.backend = "reference" if backend == "reference" else "cpu_native"
        self._native = None

    def set_gradient(self, param, gradient, *, scale=1.0):
        if self.backend == "reference" or gradient.dtype != torch.float32:
            return super().set_gradient(param, gradient, scale=scale)
        super().set_gradient(param, gradient)
        self._gradient_scales[param] = scale
        if scale != 1.0:
            # Native updates visit only logical spans; flat-buffer padding must
            # retain the same mutation as scaling the entire partition.
            begin = 0
            flat = gradient.view(-1)
            for span in self._layouts[param]:
                flat[begin:span.start].mul_(scale)
                begin = span.start + span.numel
            flat[begin:].mul_(scale)

    def _step_segments(self, items, group, step):
        if any(param.device.type != "cpu" or gradient.device.type != "cpu" for param, gradient, _ in items):
            raise ValueError("CPUZipSRA2OAdamW requires CPU weights and gradients")
        if self.backend == "reference":
            return super()._step_segments(items, group, step)
        if self._native is None:
            from deepspeed.ops.op_builder.cpu.adamw_low_precision import CPUAdamWLowPrecisionBuilder
            self._native = CPUAdamWLowPrecisionBuilder().load()
        weights, gradients = [], []
        first_moments, second_moments = [], []
        first_scales, second_scales = [], []
        keys, offsets, gradient_scales = [], [], []
        first_segment = items[0][2]
        compressed = "m_q" in first_segment
        cautious = group["use_cautious"] and first_segment["cautious"]
        for param, gradient, segment in items:
            start, count = segment["start"], segment["numel"]
            weights.append(param.view(-1).narrow(0, start, count))
            gradients.append(gradient.view(-1).narrow(0, start, count))
            m = segment["m_q"] if compressed else segment["exp_avg"]
            v = segment["v_q"] if compressed else segment["exp_avg_sq"]
            first_moments.append(m)
            second_moments.append(v)
            first_scales.append(segment.get("m_scale", m))
            second_scales.append(segment.get("v_scale", v))
            keys.append(
                [stream_key(self.seed, segment["identity"], segment["rank"], operation) for operation in range(3)])
            offsets.append(segment["offset"])
            gradient_scales.append(self._gradient_scales.get(param, 1.0))
        update = self._native.update_many_zero_exclusive if self.zero_exclusive_variance else self._native.update_many
        update(weights, gradients, first_moments, second_moments, first_scales, second_scales, compressed, cautious,
               group["m_stochastic"], keys, step, offsets, group["lr"], *group["betas"], group["eps"],
               group["weight_decay"], gradient_scales)


class CPUZeroExclusiveAdamW(CPUZipSRA2OAdamW, ZeroExclusiveAdamW):
    """CPU-native zero_exclusive_v4 using the shared partition/checkpoint contract."""
