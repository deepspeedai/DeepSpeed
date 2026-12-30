# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
# Adapted from ZipSR-AdamW, Copyright 2026 ZipSR-AdamW Authors (Apache-2.0).
# Source: a2o-labs/zipsr-adamw, 7f3f520804529d2f323e4f6cb4257cb5af5e12eb.

import math

import torch

from .low_precision import AdamWLowPrecision

BLOCK_SIZE = 128
NF4 = (-1.0, -0.6961928, -0.5250731, -0.3949175, -0.2844414, -0.1847734, -0.09105, 0.0, 0.0795803, 0.1609302,
       0.2461123, 0.3379152, 0.4407098, 0.562617, 0.7229568, 1.0)
DYN4 = (0.0, 0.00325, 0.00775, 0.02125, 0.04375, 0.06625, 0.08875, 0.15625, 0.26875, 0.38125, 0.49375, 0.60625,
        0.71875, 0.83125, 0.94375, 1.0)


def stream_key(seed, identity, rank, stream):
    return (seed + identity * 0x9E3779B97F4A7C15 + rank * 0xBB67AE8584CAA73B + stream * 0xD2511F53) & ((1 << 64) - 1)


def uniform_random(seed, identity, rank, step, offset, count, device, stream):
    """Philox-4x32-7 with logical offsets and independent operation streams."""
    key = stream_key(seed, identity, rank, stream)
    counters = torch.arange(offset // 4, (offset + count + 3) // 4, dtype=torch.int64, device=device)
    mask = 0xFFFFFFFF
    c0, c1 = counters & mask, (counters >> 32) & mask
    c2, c3 = torch.full_like(c0, step & mask), torch.full_like(c0, step >> 32)
    k0, k1 = key & mask, key >> 32
    for _ in range(7):
        p0, p1 = c0 * 0xD2511F53, c2 * 0xCD9E8D57
        c0, c1, c2, c3 = ((p1 >> 32) ^ c1 ^ k0) & mask, p1 & mask, ((p0 >> 32) ^ c3 ^ k1) & mask, p0 & mask
        k0, k1 = (k0 + 0x9E3779B9) & mask, (k1 + 0xBB67AE85) & mask
    words = torch.stack((c0, c1, c2, c3), dim=1).flatten()
    return (words[offset % 4:offset % 4 + count] >> 8).float() * (1.0 / 16777216)


def stochastic_bf16(value, uniform):
    bits = value.contiguous().view(torch.int32).to(torch.int64)
    noise = (uniform * 65536).to(torch.int64)
    rounded = ((bits + noise) & -65536).to(torch.int32).view(torch.float32)
    # Preserve infinities/NaNs rather than overflowing their mantissas.
    return torch.where(torch.isfinite(value), rounded, value).to(torch.bfloat16)


def pack_uint4(codes):
    codes = codes.flatten().to(torch.uint8)
    return codes[::2] | (codes[1::2] << 4)


def dequantize(packed, scales, codebook):
    codes = torch.stack((packed & 15, packed >> 4), dim=1).flatten().long()
    table = torch.tensor(codebook, dtype=torch.float32, device=packed.device)
    return (table[codes].view(-1, BLOCK_SIZE) * scales[:, None]).flatten()


def dyn4_quantize(value, scale, bias_correction, eps, uniform):
    """Sample the stored variance with an unbiased reciprocal denominator."""
    levels = torch.tensor(DYN4, dtype=torch.float32, device=value.device)
    normalized = (value / scale).clamp(0, 1)
    low = (torch.bucketize(normalized.contiguous(), levels, right=False) - 1).clamp(0, 14)
    lo, hi = levels[low], levels[low + 1]
    sqrt_scale = scale.sqrt() / math.sqrt(bias_correction)
    root_lo, root_hi = lo.sqrt(), hi.sqrt()
    root_value = value.sqrt() / math.sqrt(bias_correction)
    denominator = root_value + eps
    left_den, right_den = root_lo * sqrt_scale + eps, root_hi * sqrt_scale + eps
    # This algebra matches the source's no-elementwise-division formulation.
    probability = ((left_den / denominator) * ((root_hi * sqrt_scale - root_value) / (root_hi - root_lo)) /
                   sqrt_scale.clamp_min(1e-30))
    probability = torch.where((sqrt_scale > 1e-30) & (right_den > left_den), probability.clamp(0, 1), 1.0)
    probability = torch.where((normalized <= lo) | (value <= lo * scale), 1.0, probability)
    probability = torch.where((normalized >= hi) | (value >= hi * scale), 0.0, probability)
    return torch.where(uniform < probability, low, low + 1).to(torch.uint8)


class ZipSRA2OAdamW(AdamWLowPrecision):
    """Native NF4/Dyn4 AdamW with optional stochastic BF16 weight writeback.

    Matrices of at least 4096 elements use packed moments for full logical
    blocks. Biases, norms, partial blocks and fp32_state groups use FP32 moments.
    The current update uses fresh FP32 moments; quantization affects later steps.
    """

    flavor = "zipsr_a2o"
    # Schema 2 consumes all four Philox words without coupling operation streams.
    schema = 2
    zero_exclusive_variance = False

    def __init__(self,
                 params,
                 lr=1e-3,
                 betas=(0.9, 0.999),
                 eps=1e-8,
                 weight_decay=0.01,
                 *,
                 use_cautious=False,
                 m_stochastic=False,
                 seed=0,
                 backend="auto",
                 rounding="bf16_sr_noeco"):
        if lr < 0 or eps <= 0 or weight_decay < 0:
            raise ValueError("ZipSRA2OAdamW requires lr >= 0, eps > 0 and weight_decay >= 0")
        if len(betas) != 2 or not all(0 <= beta < 1 for beta in betas):
            raise ValueError("ZipSRA2OAdamW betas must be in [0, 1)")
        if backend not in ("auto", "reference", "triton"):
            raise ValueError("ZipSRA2OAdamW backend must be auto, reference or triton")
        if rounding != "bf16_sr_noeco":
            raise ValueError("ZipSRA2OAdamW supports only rounding='bf16_sr_noeco'")
        if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**63:
            raise ValueError("ZipSRA2OAdamW seed must be an integer in [0, 2**63)")
        defaults = dict(lr=lr,
                        betas=betas,
                        eps=eps,
                        weight_decay=weight_decay,
                        use_cautious=use_cautious,
                        m_stochastic=m_stochastic)
        super().__init__(params, defaults, seed=seed, backend=backend)
        self._triton_cache = {}

    def _init_state(self, param):
        segments = []
        for span in self._layouts[param]:
            end = span.offset + span.numel
            quantizable = len(span.shape) >= 2 and math.prod(span.shape) >= 4096 and not span.fp32_state
            aligned_start = min(end, ((span.offset + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE)
            aligned_end = max(aligned_start, (end // BLOCK_SIZE) * BLOCK_SIZE)
            ranges = [(span.offset, end, False)]
            if quantizable:
                ranges = [(span.offset, aligned_start, False), (aligned_start, aligned_end, True),
                          (aligned_end, end, False)]
            for begin, finish, compressed in ranges:
                if finish <= begin:
                    continue
                count = finish - begin
                segment = dict(start=span.start + begin - span.offset,
                               numel=count,
                               offset=begin,
                               identity=span.identity,
                               rank=span.rank,
                               cautious=len(span.shape) >= 2 and math.prod(span.shape) % BLOCK_SIZE == 0
                               and begin % BLOCK_SIZE == 0 and count % BLOCK_SIZE == 0)
                if compressed:
                    segment.update(m_q=torch.full((count // 2, ), 0x77, dtype=torch.uint8, device=param.device),
                                   v_q=torch.zeros(count // 2, dtype=torch.uint8, device=param.device),
                                   m_scale=torch.zeros(count // BLOCK_SIZE, dtype=torch.float32, device=param.device),
                                   v_scale=torch.zeros(count // BLOCK_SIZE, dtype=torch.float32, device=param.device))
                else:
                    segment.update(exp_avg=torch.zeros(count, dtype=torch.float32, device=param.device),
                                   exp_avg_sq=torch.zeros(count, dtype=torch.float32, device=param.device))
                segments.append(segment)
        self.state[param].update(step=0, segments=segments)

    def _random(self, segment, step, device, stream):
        return uniform_random(self.seed, segment["identity"], segment["rank"], step, segment["offset"],
                              segment["numel"], device, stream)

    def _reference_step(self, weight, gradient, segment, group, step):
        b1, b2 = group["betas"]
        bc1, bc2 = 1 - b1**step, 1 - b2**step
        compressed = "m_q" in segment
        if compressed:
            m = dequantize(segment["m_q"], segment["m_scale"], NF4)
            v = dequantize(segment["v_q"], segment["v_scale"], DYN4)
        else:
            m, v = segment["exp_avg"], segment["exp_avg_sq"]
        gradient = gradient.float()
        m = b1 * m + (1 - b1) * gradient
        v = b2 * v + (1 - b2) * gradient.square()
        update = (m / bc1) / ((v / bc2).sqrt() + group["eps"])
        if group["use_cautious"] and segment["cautious"]:
            mask = ((m * gradient) > 0).float().view(-1, BLOCK_SIZE)
            update = (update.view(-1, BLOCK_SIZE) * mask *
                      (BLOCK_SIZE / mask.sum(-1, keepdim=True).clamp_min(1))).flatten()
        ideal = weight.float() * (1 - group["lr"] * group["weight_decay"]) - group["lr"] * update
        if weight.dtype == torch.bfloat16:
            weight.copy_(stochastic_bf16(ideal, self._random(segment, step, weight.device, 2)))
        else:
            weight.copy_(ideal)
        if not compressed:
            segment["exp_avg"].copy_(m)
            segment["exp_avg_sq"].copy_(v)
            return
        m_blocks, v_blocks = m.view(-1, BLOCK_SIZE), v.view(-1, BLOCK_SIZE)
        max_float = torch.finfo(torch.float32).max
        m_scale = m_blocks.abs().amax(-1).clamp(1e-12, max_float)
        v_scale = v_blocks.amax(-1).clamp(0 if self.zero_exclusive_variance else 1e-12, max_float)
        table = torch.tensor(NF4, dtype=torch.float32, device=weight.device)
        normalized = (m_blocks / m_scale[:, None]).clamp(-1, 1)
        if group["m_stochastic"]:
            low = (torch.bucketize(normalized.contiguous(), table, right=False) - 1).clamp(0, 14)
            probability = ((normalized - table[low]) / (table[low + 1] - table[low])).clamp(0, 1)
            uniform = self._random(segment, step, weight.device, 0).view_as(normalized)
            m_codes = torch.where(uniform < probability, low + 1, low)
        else:
            midpoints = (table[:-1] + table[1:]) * 0.5
            m_codes = torch.bucketize(normalized.contiguous(), midpoints, right=True)
        if self.zero_exclusive_variance:
            levels = torch.tensor(DYN4, dtype=torch.float32, device=weight.device)
            denominator = torch.where(v_scale > 0, v_scale, 1)[:, None]
            normalized_v = (v_blocks / denominator).clamp(0, 1)
            midpoints = (levels[:-1] + levels[1:]) * 0.5
            v_codes = torch.bucketize(normalized_v.contiguous(), midpoints, right=True).clamp_min(1)
        else:
            v_codes = dyn4_quantize(v_blocks, v_scale[:, None], bc2, group["eps"],
                                    self._random(segment, step, weight.device, 1).view_as(v_blocks))
        segment["m_q"].copy_(pack_uint4(m_codes))
        segment["v_q"].copy_(pack_uint4(v_codes))
        segment["m_scale"].copy_(m_scale)
        segment["v_scale"].copy_(v_scale)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        try:
            if self.backend == "triton":
                for group in self.param_groups:
                    for param in group["params"]:
                        if self._gradients.get(param, param.grad) is not None and param.device.type != "cuda":
                            raise ValueError("The Triton backend requires CUDA parameters")
            for group in self.param_groups:
                buckets = {}
                for param in group["params"]:
                    gradient = self._gradients.get(param, param.grad)
                    if gradient is None:
                        continue
                    if param.dtype not in (torch.float32, torch.bfloat16) or not param.is_contiguous():
                        raise ValueError("ZipSRA2OAdamW requires contiguous FP32 or BF16 parameters")
                    if gradient.is_sparse:
                        raise ValueError("ZipSRA2OAdamW does not support sparse gradients")
                    if not self.state[param]:
                        self._init_state(param)
                    state = self.state[param]
                    state["step"] += 1
                    for segment in state["segments"]:
                        key = (param.device, param.dtype, gradient.dtype, "m_q" in segment, group["use_cautious"]
                               and segment["cautious"], state["step"])
                        buckets.setdefault(key, []).append((param, gradient, segment))
                for key, items in buckets.items():
                    self._step_segments(items, group, key[-1])
        finally:
            self._gradients.clear()
            self._gradient_scales.clear()
        return loss

    def _step_segments(self, items, group, step):
        if self.backend == "triton" or (self.backend == "auto" and items[0][0].device.type == "cuda"):
            from .zipsr_triton import step_segments
            return step_segments(items, group, step, self.seed, self._triton_cache, self.zero_exclusive_variance)
        for param, gradient, segment in items:
            start, count = segment["start"], segment["numel"]
            weight = param.view(-1).narrow(0, start, count)
            grad = gradient.view(-1).narrow(0, start, count)
            self._reference_step(weight, grad, segment, group, step)


class ZeroExclusiveAdamW(ZipSRA2OAdamW):
    """NF4 first moments and nearest positive Dyn4 second moments.

    Zero variance blocks retain zero scales; positive blocks exclude code zero.
    This is a distinct numerical recipe, not a change to zipsr_a2o.
    """

    flavor = "zero_exclusive_v4"
    zero_exclusive_variance = True
