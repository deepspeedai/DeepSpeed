# SPDX-License-Identifier: Apache-2.0
# DeepSpeed Team
# Adapted from ZipSR-AdamW, Copyright 2026 ZipSR-AdamW Authors (Apache-2.0).
# Source: a2o-labs/zipsr-adamw, 7f3f520804529d2f323e4f6cb4257cb5af5e12eb.

import triton
import triton.language as tl
import torch

from .zipsr import NF4, DYN4, stream_key

_TABLES = {}
_VARIANCE_LEVELS = torch.tensor(DYN4, dtype=torch.float32)
_VARIANCE_MIDPOINTS = (0.0, ) + tuple(((_VARIANCE_LEVELS[:-1] + _VARIANCE_LEVELS[1:]) * 0.5).tolist())


def _tables(device):
    if device not in _TABLES:
        roots = torch.tensor(DYN4, dtype=torch.float32).sqrt()
        inverse_spans = torch.cat((1.0 / (roots[1:] - roots[:-1]), torch.zeros(1, dtype=torch.float32)))
        _TABLES[device] = torch.cat((torch.tensor((*NF4, *DYN4),
                                                  dtype=torch.float32), roots, inverse_spans)).to(device)
    return _TABLES[device]


@triton.jit
def _lookup(code, LUT, BASE: tl.constexpr):
    return tl.load(LUT + BASE + code, cache_modifier=".ca")


@triton.jit
def _bucket(value, TABLE: tl.constexpr, INCLUSIVE: tl.constexpr):
    if INCLUSIVE:
        bit3 = value >= TABLE[8]
    else:
        bit3 = value > TABLE[8]
    t2 = tl.where(bit3, TABLE[12], TABLE[4])
    if INCLUSIVE:
        bit2 = value >= t2
    else:
        bit2 = value > t2
    t1 = tl.where(bit3, tl.where(bit2, TABLE[14], TABLE[10]), tl.where(bit2, TABLE[6], TABLE[2]))
    if INCLUSIVE:
        bit1 = value >= t1
    else:
        bit1 = value > t1
    t0 = tl.where(bit3, tl.where(bit2, tl.where(bit1, TABLE[15], TABLE[13]), tl.where(bit1, TABLE[11], TABLE[9])),
                  tl.where(bit2, tl.where(bit1, TABLE[7], TABLE[5]), tl.where(bit1, TABLE[3], TABLE[1])))
    if INCLUSIVE:
        bit0 = value >= t0
    else:
        bit0 = value > t0
    return bit3.to(tl.int32) * 8 + bit2.to(tl.int32) * 4 + bit1.to(tl.int32) * 2 + bit0.to(tl.int32)


@triton.jit
def _philox(k0, k1, counters, step):
    c0 = counters.to(tl.uint32)
    c1 = (counters.to(tl.uint64) >> 32).to(tl.uint32)
    c2 = tl.full(counters.shape, 0, tl.uint32) + tl.cast(step, tl.uint32)
    c3 = tl.full(counters.shape, 0, tl.uint32) + (tl.cast(step, tl.uint64) >> 32).to(tl.uint32)
    k0, k1 = tl.cast(k0, tl.uint32), tl.cast(k1, tl.uint32)
    for _ in tl.static_range(7):
        hi0 = tl.umulhi(c0, tl.full(counters.shape, 0xD2511F53, tl.uint32))
        hi1 = tl.umulhi(c2, tl.full(counters.shape, 0xCD9E8D57, tl.uint32))
        lo0, lo1 = c0 * 0xD2511F53, c2 * 0xCD9E8D57
        c0, c1, c2, c3 = hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0
        k0, k1 = k0 + 0x9E3779B9, k1 + 0xBB67AE85
    return c0, c1, c2, c3


@triton.jit
def _uniform(k0, k1, base, step, TILES: tl.constexpr, ALIGNED: tl.constexpr):
    if ALIGNED:
        counters = base // 4 + tl.arange(0, 32)[None, :]
        c0, c1, c2, c3 = _philox(k0, k1, counters, step)
        # Interleave in logical-element order: c0, c1, c2, c3 per counter.
        words = tl.reshape(tl.join(tl.join(c0, c2), tl.join(c1, c3)), (TILES, 128))
    else:
        offsets = base + tl.arange(0, 128)[None, :]
        c0, c1, c2, c3 = _philox(k0, k1, offsets // 4, step)
        word = offsets % 4
        words = tl.where(word == 0, c0, tl.where(word == 1, c1, tl.where(word == 2, c2, c3)))
    return (words >> 8).to(tl.float32) * (1.0 / 16777216)


@triton.jit
def _step_kernel(W,
                 G,
                 MQ,
                 VQ,
                 MS,
                 VS,
                 M,
                 V,
                 COUNT,
                 OFFSET,
                 STEP,
                 LR,
                 B1,
                 B2,
                 BC1,
                 BC2,
                 EPS,
                 WD,
                 MK0,
                 MK1,
                 VK0,
                 VK1,
                 WK0,
                 WK1,
                 LUT,
                 COMPRESSED: tl.constexpr,
                 BF16: tl.constexpr,
                 CAUTIOUS: tl.constexpr,
                 M_STOCHASTIC: tl.constexpr,
                 ZERO_EXCLUSIVE: tl.constexpr,
                 B1_COMPLEMENT: tl.constexpr,
                 B2_COMPLEMENT: tl.constexpr,
                 NF4_TABLE: tl.constexpr,
                 DYN4_TABLE: tl.constexpr,
                 MIDPOINTS: tl.constexpr,
                 V_MIDPOINTS: tl.constexpr,
                 TILES: tl.constexpr,
                 LOOPS: tl.constexpr = 1,
                 MULTI: tl.constexpr = False,
                 WTYPE: tl.constexpr = tl.float32,
                 GTYPE: tl.constexpr = tl.float32,
                 PROGRAM_MAP=None):
    program = tl.program_id(0)
    if MULTI:
        descriptors = W
        left = tl.load(PROGRAM_MAP + program)
        row = descriptors + left * 16
        start = tl.load(row - 16 + 14, left > 0, 0)
        program -= start
        W = tl.cast(tl.load(row), tl.pointer_type(WTYPE))
        G = tl.cast(tl.load(row + 1), tl.pointer_type(GTYPE))
        if COMPRESSED:
            MQ = tl.cast(tl.load(row + 2), tl.pointer_type(tl.uint8))
            VQ = tl.cast(tl.load(row + 3), tl.pointer_type(tl.uint8))
            MS = tl.cast(tl.load(row + 4), tl.pointer_type(tl.float32))
            VS = tl.cast(tl.load(row + 5), tl.pointer_type(tl.float32))
        else:
            M = tl.cast(tl.load(row + 2), tl.pointer_type(tl.float32))
            V = tl.cast(tl.load(row + 3), tl.pointer_type(tl.float32))
        COUNT, OFFSET = tl.load(row + 6), tl.load(row + 7)
        MK0, MK1, VK0, VK1 = tl.load(row + 8), tl.load(row + 9), tl.load(row + 10), tl.load(row + 11)
        WK0, WK1 = tl.load(row + 12), tl.load(row + 13)
    # Reuse registers across logical blocks without changing their reductions or RNG.
    for iteration in range(LOOPS):
        block = program * (TILES * LOOPS) + iteration * TILES + tl.arange(0, TILES)[:, None]
        lane = tl.arange(0, 128)[None, :]
        index = block * 128 + lane
        valid = index < COUNT
        gradient = tl.load(G + index, valid, 0).to(tl.float32)
        weight = tl.load(W + index, valid, 0).to(tl.float32)
        if COMPRESSED:
            byte_offsets = block * 64 + tl.arange(0, 64)[None, :]
            m_packed = tl.load(MQ + byte_offsets, byte_offsets < COUNT // 2, 0)
            v_packed = tl.load(VQ + byte_offsets, byte_offsets < COUNT // 2, 0)
            m_code = tl.reshape(tl.join(m_packed & 15, m_packed >> 4), (TILES, 128))
            v_code = tl.reshape(tl.join(v_packed & 15, v_packed >> 4), (TILES, 128))
            m = _lookup(m_code, LUT, 0) * tl.load(MS + block, block * 128 < COUNT, 0)
            v = _lookup(v_code, LUT, 16) * tl.load(VS + block, block * 128 < COUNT, 0)
        else:
            m = tl.load(M + index, valid, 0)
            v = tl.load(V + index, valid, 0)
        if ZERO_EXCLUSIVE:
            m = B1 * m + B1_COMPLEMENT * gradient
            v = B2 * v + B2_COMPLEMENT * (gradient * gradient)
        else:
            m = B1 * m + (1.0 - B1) * gradient
            v = B2 * v + (1.0 - B2) * gradient * gradient
        root_value = tl.sqrt(v / BC2)
        denominator = root_value + EPS
        update = (m / BC1) / denominator
        if CAUTIOUS:
            mask = (m * gradient > 0).to(tl.float32)
            update = update * mask * (128.0 / tl.maximum(tl.sum(mask, 1, keep_dims=True), 1.0))
        ideal = weight * (1.0 - LR * WD) - LR * update
        base = tl.cast(OFFSET, tl.uint64) + block.to(tl.uint64) * 128
        if BF16:
            noise = (_uniform(WK0, WK1, base, STEP, TILES, COMPRESSED) * 65536.0).to(tl.uint32)
            bits = ideal.to(tl.uint32, bitcast=True)
            rounded = ((bits + noise) & 0xFFFF0000).to(tl.float32, bitcast=True)
            ideal = tl.where(tl.abs(ideal) < float("inf"), rounded, ideal)
        tl.store(W + index, ideal, valid)
        if COMPRESSED:
            m_scale = tl.minimum(tl.maximum(tl.max(tl.abs(m), 1, keep_dims=True), 1e-12), 3.4028234663852886e38)
            v_scale = tl.minimum(tl.maximum(tl.max(v, 1, keep_dims=True), 0.0 if ZERO_EXCLUSIVE else 1e-12),
                                 3.4028234663852886e38)
            normalized_m = tl.minimum(tl.maximum(m / m_scale, -1.0), 1.0)
            if M_STOCHASTIC:
                m_code = tl.minimum(_bucket(normalized_m, NF4_TABLE, False), 14)
                lo, hi = _lookup(m_code, LUT, 0), _lookup(m_code + 1, LUT, 0)
                probability = tl.minimum(tl.maximum((normalized_m - lo) / (hi - lo), 0.0), 1.0)
                m_code += (_uniform(MK0, MK1, base, STEP, TILES, True) < probability).to(tl.int32)
            else:
                m_code = _bucket(normalized_m, MIDPOINTS, True)
            if ZERO_EXCLUSIVE:
                # Approximate division can select the wrong side of an exact boundary.
                normalized_v = tl.minimum(tl.maximum(tl.div_rn(v, tl.where(v_scale > 0, v_scale, 1.0)), 0.0), 1.0)
                v_code = tl.maximum(_bucket(normalized_v, V_MIDPOINTS, True), 1)
            else:
                normalized_v = tl.minimum(tl.maximum(v / v_scale, 0.0), 1.0)
                low = tl.minimum(_bucket(normalized_v, DYN4_TABLE, False), 14)
                lo, hi = _lookup(low, LUT, 16), _lookup(low + 1, LUT, 16)
                root_lo, root_hi = _lookup(low, LUT, 32), _lookup(low + 1, LUT, 32)
                inverse_span = _lookup(low, LUT, 48)
                root_scale = tl.sqrt(v_scale) / tl.sqrt(BC2)
                left_den, right_den = root_lo * root_scale + EPS, root_hi * root_scale + EPS
                probability = ((left_den / denominator) * ((root_hi * root_scale - root_value) * inverse_span) /
                               tl.maximum(root_scale, 1e-30))
                probability = tl.where((root_scale > 1e-30) & (right_den > left_den),
                                       tl.minimum(tl.maximum(probability, 0.0), 1.0), 1.0)
                probability = tl.where((normalized_v <= lo) | (v <= lo * v_scale), 1.0, probability)
                probability = tl.where((normalized_v >= hi) | (v >= hi * v_scale), 0.0, probability)
                v_code = tl.where(_uniform(VK0, VK1, base, STEP, TILES, True) < probability, low, low + 1)
            m_even, m_odd = tl.split(tl.reshape(m_code, (TILES, 64, 2)))
            v_even, v_odd = tl.split(tl.reshape(v_code, (TILES, 64, 2)))
            packed_m, packed_v = m_even | (m_odd << 4), v_even | (v_odd << 4)
            tl.store(MQ + byte_offsets, packed_m.to(tl.uint8), byte_offsets < COUNT // 2)
            tl.store(VQ + byte_offsets, packed_v.to(tl.uint8), byte_offsets < COUNT // 2)
            tl.store(MS + block, m_scale, block * 128 < COUNT)
            tl.store(VS + block, v_scale, block * 128 < COUNT)
        else:
            tl.store(M + index, m, valid)
            tl.store(V + index, v, valid)


def step_segment(weight, gradient, state, group, step, seed, zero_exclusive=False):
    if weight.device.type != "cuda":
        raise ValueError("ZipSRA2OAdamW Triton execution requires CUDA tensors")
    keys = []
    for stream in range(3):
        key = stream_key(seed, state["identity"], state["rank"], stream)
        keys.extend((key & 0xFFFFFFFF, key >> 32))
    b1, b2 = group["betas"]
    compressed = "m_q" in state
    _step_kernel[(triton.cdiv(weight.numel(),
                              128), )](weight,
                                       gradient,
                                       state.get("m_q", weight),
                                       state.get("v_q", weight),
                                       state.get("m_scale", weight),
                                       state.get("v_scale", weight),
                                       state.get("exp_avg", weight),
                                       state.get("exp_avg_sq", weight),
                                       weight.numel(),
                                       state["offset"],
                                       step,
                                       group["lr"],
                                       b1,
                                       b2,
                                       1 - b1**step,
                                       1 - b2**step,
                                       group["eps"],
                                       group["weight_decay"],
                                       *keys,
                                       _tables(weight.device),
                                       COMPRESSED=compressed,
                                       BF16=weight.dtype.is_floating_point and weight.element_size() == 2,
                                       CAUTIOUS=group["use_cautious"] and state["cautious"],
                                       M_STOCHASTIC=group["m_stochastic"],
                                       ZERO_EXCLUSIVE=zero_exclusive,
                                       B1_COMPLEMENT=1 - b1,
                                       B2_COMPLEMENT=1 - b2,
                                       NF4_TABLE=NF4,
                                       DYN4_TABLE=DYN4,
                                       MIDPOINTS=(0.0, ) + tuple((NF4[i] + NF4[i + 1]) * 0.5 for i in range(15)),
                                       V_MIDPOINTS=_VARIANCE_MIDPOINTS,
                                       TILES=1,
                                       num_warps=1,
                                       enable_fp_fusion=False)


def step_segments(items, group, step, seed, cache, zero_exclusive=False):
    """Batch homogeneous logical spans without changing their RNG identities."""
    if len(items) == 1:
        param, gradient, state = items[0]
        start, count = state["start"], state["numel"]
        return step_segment(
            param.view(-1).narrow(0, start, count),
            gradient.view(-1).narrow(0, start, count), state, group, step, seed, zero_exclusive)
    compressed = "m_q" in items[0][2]
    tiles = 2 if compressed and items[0][0].dtype == torch.bfloat16 else 1
    loops = 8 if tiles == 2 else 16
    warps = 1
    if zero_exclusive and compressed and items[0][0].dtype == torch.float32 and torch.version.hip is None:
        # Measured on full-model H200 spans; retain the native geometry elsewhere.
        if torch.cuda.get_device_capability(items[0][0].device) == (9, 0):  #ignore-cuda
            tiles, loops, warps = 2, 16, 2
    moments = ("m_q", "v_q") if compressed else ("exp_avg", "exp_avg_sq")
    signature = (seed, tiles, loops, warps, items[0][0].device,
                 tuple((param.data_ptr(), gradient.data_ptr(), param.element_size(), gradient.element_size(),
                        state[moments[0]].data_ptr(), state[moments[1]].data_ptr(),
                        state["m_scale"].data_ptr() if compressed else 0,
                        state["v_scale"].data_ptr() if compressed else 0, state["start"], state["numel"],
                        state["offset"], state["identity"], state["rank"]) for param, gradient, state in items))
    cached = cache.get(signature)
    if cached is None:
        rows = []
        program_segments = []
        programs = 0
        for segment_index, (param, gradient, state) in enumerate(items):
            keys = []
            for stream in range(3):
                key = stream_key(seed, state["identity"], state["rank"], stream)
                keys.extend((key & 0xFFFFFFFF, key >> 32))
            segment_programs = triton.cdiv(state["numel"], 128 * tiles * loops)
            programs += segment_programs
            program_segments.extend([segment_index] * segment_programs)
            rows.append((param.data_ptr() + state["start"] * param.element_size(),
                         gradient.data_ptr() + state["start"] * gradient.element_size(), state[moments[0]].data_ptr(),
                         state[moments[1]].data_ptr(), state["m_scale"].data_ptr() if compressed else 0,
                         state["v_scale"].data_ptr() if compressed else 0, state["numel"], state["offset"], *keys,
                         programs, 0))
        # Only descriptors are retained: gradients and restored moment tensors
        # remain owned by the caller, and changed pointers miss this bounded cache.
        descriptors = torch.tensor(rows, dtype=torch.int64, device=param.device)
        program_map = torch.tensor(program_segments, dtype=torch.int32, device=param.device)
        if len(cache) >= 8:
            cache.pop(next(iter(cache)))
        cache[signature] = descriptors, programs, program_map
    else:
        descriptors, programs, program_map = cached
    param, gradient, state = items[0]
    b1, b2 = group["betas"]
    dtype = {torch.float32: tl.float32, torch.bfloat16: tl.bfloat16}
    _step_kernel[(programs, )](descriptors,
                               descriptors,
                               descriptors,
                               descriptors,
                               descriptors,
                               descriptors,
                               descriptors,
                               descriptors,
                               0,
                               0,
                               step,
                               group["lr"],
                               b1,
                               b2,
                               1 - b1**step,
                               1 - b2**step,
                               group["eps"],
                               group["weight_decay"],
                               0,
                               0,
                               0,
                               0,
                               0,
                               0,
                               _tables(param.device),
                               COMPRESSED=compressed,
                               BF16=param.dtype == torch.bfloat16,
                               CAUTIOUS=group["use_cautious"] and state["cautious"],
                               M_STOCHASTIC=group["m_stochastic"],
                               ZERO_EXCLUSIVE=zero_exclusive,
                               B1_COMPLEMENT=1 - b1,
                               B2_COMPLEMENT=1 - b2,
                               NF4_TABLE=NF4,
                               DYN4_TABLE=DYN4,
                               MIDPOINTS=(0.0, ) + tuple((NF4[i] + NF4[i + 1]) * 0.5 for i in range(15)),
                               V_MIDPOINTS=_VARIANCE_MIDPOINTS,
                               TILES=tiles,
                               LOOPS=loops,
                               MULTI=True,
                               WTYPE=dtype[param.dtype],
                               GTYPE=dtype[gradient.dtype],
                               PROGRAM_MAP=program_map,
                               num_warps=warps,
                               enable_fp_fusion=False)
