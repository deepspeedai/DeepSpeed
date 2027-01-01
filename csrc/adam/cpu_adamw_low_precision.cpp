// SPDX-License-Identifier: Apache-2.0
// DeepSpeed Team
// ZipSR equations/codebooks adapted from a2o-labs/zipsr-adamw (Apache-2.0).
// Copyright 2026 ZipSR-AdamW Authors. See THIRD_PARTY_NOTICES.md.

#include <ATen/ATen.h>
#include <torch/csrc/utils/pybind.h>
#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
#include <immintrin.h>
#endif

namespace {
constexpr int block_size = 128;
constexpr float nf4[16] = {-1.0f,
                           -0.6961928f,
                           -0.5250731f,
                           -0.3949175f,
                           -0.2844414f,
                           -0.1847734f,
                           -0.09105f,
                           0.0f,
                           0.0795803f,
                           0.1609302f,
                           0.2461123f,
                           0.3379152f,
                           0.4407098f,
                           0.562617f,
                           0.7229568f,
                           1.0f};
constexpr float dyn4[16] = {0.0f,
                            0.00325f,
                            0.00775f,
                            0.02125f,
                            0.04375f,
                            0.06625f,
                            0.08875f,
                            0.15625f,
                            0.26875f,
                            0.38125f,
                            0.49375f,
                            0.60625f,
                            0.71875f,
                            0.83125f,
                            0.94375f,
                            1.0f};

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
template <bool WeightBits = false>
void random_vector_block(uint64_t key, uint64_t step, uint64_t offset, float* out)
{
    const __m512i lanes = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    const __m512i mul0 = _mm512_set1_epi32(0xD2511F53u), mul1 = _mm512_set1_epi32(0xCD9E8D57u);
    const uint64_t step_product = uint64_t(uint32_t(step)) * 0xCD9E8D57u;
    const __m512i first_c0 = _mm512_set1_epi64((step_product >> 32) ^ uint32_t(key));
    const __m512i first_c2 = _mm512_set1_epi64(uint32_t(step >> 32) ^ uint32_t(key >> 32));
    __m512i c0[4], c1[4], c2[4], c3[4];
    for (int part = 0; part < 4; ++part) {
        const __m512i counters = _mm512_add_epi64(_mm512_set1_epi64(offset / 4 + part * 8), lanes);
        const __m512i product = _mm512_mul_epu32(counters, mul0);
        c0[part] = _mm512_xor_si512(_mm512_srli_epi64(counters, 32), first_c0);
        c1[part] = _mm512_set1_epi64(uint32_t(step_product));
        c2[part] = _mm512_xor_si512(_mm512_srli_epi64(product, 32), first_c2);
        c3[part] = product;
    }
    uint32_t k0 = uint32_t(key) + 0x9E3779B9u, k1 = uint32_t(key >> 32) + 0xBB67AE85u;
    // Use the low word of each 64-bit lane; discarded high words need no packing.
#pragma GCC unroll 6
    for (int round = 0; round < 6; ++round) {
        for (int part = 0; part < 4; ++part) {
            const __m512i p0 = _mm512_mul_epu32(c0[part], mul0);
            const __m512i p1 = _mm512_mul_epu32(c2[part], mul1);
            c0[part] = _mm512_ternarylogic_epi64(
                _mm512_srli_epi64(p1, 32), c1[part], _mm512_set1_epi64(k0), 0x96);
            c1[part] = p1;
            c2[part] = _mm512_ternarylogic_epi64(
                _mm512_srli_epi64(p0, 32), c3[part], _mm512_set1_epi64(k1), 0x96);
            c3[part] = p0;
        }
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    for (int part = 0; part < 4; ++part) {
        const __m512i a = _mm512_mask_mov_epi32(c0[part], 0xaaaa, _mm512_slli_epi64(c1[part], 32));
        const __m512i b = _mm512_mask_mov_epi32(c2[part], 0xaaaa, _mm512_slli_epi64(c3[part], 32));
        const __m512i order0 =
            _mm512_setr_epi32(0, 1, 16, 17, 2, 3, 18, 19, 4, 5, 20, 21, 6, 7, 22, 23);
        const __m512i order1 =
            _mm512_setr_epi32(8, 9, 24, 25, 10, 11, 26, 27, 12, 13, 28, 29, 14, 15, 30, 31);
        const __m512i words[2] = {_mm512_permutex2var_epi32(a, order0, b),
                                  _mm512_permutex2var_epi32(a, order1, b)};
        for (int i = 0; i < 2; ++i) {
            if constexpr (WeightBits)
                _mm512_storeu_si512(out + part * 32 + i * 16, _mm512_srli_epi32(words[i], 16));
            else
                _mm512_storeu_ps(out + part * 32 + i * 16,
                                 _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(words[i], 8)),
                                               _mm512_set1_ps(1.0f / 16777216)));
        }
    }
}
#endif

void random_values(uint64_t key, uint64_t step, uint64_t offset, int count, float* out)
{
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
    if (count == block_size && offset % 4 == 0) {
        random_vector_block<>(key, step, offset, out);
        return;
    }
#endif
    const uint64_t first = offset / 4;
    const int counters = (offset % 4 + count + 3) / 4;
    alignas(64) uint32_t c0[33], c1[33], c2[33], c3[33];
#pragma omp simd
    for (int i = 0; i < counters; ++i) {
        const uint64_t counter = first + i;
        c0[i] = counter;
        c1[i] = counter >> 32;
        c2[i] = step;
        c3[i] = step >> 32;
    }
    uint32_t k0 = key, k1 = key >> 32;
    // Independent counters run across SIMD lanes; the seven rounds remain
    // ordered within each counter and preserve all four original output words.
    for (int round = 0; round < 7; ++round) {
#pragma omp simd
        for (int i = 0; i < counters; ++i) {
            const uint64_t p0 = uint64_t(c0[i]) * 0xD2511F53u;
            const uint64_t p1 = uint64_t(c2[i]) * 0xCD9E8D57u;
            c0[i] = (p1 >> 32) ^ c1[i] ^ k0;
            c1[i] = p1;
            c2[i] = (p0 >> 32) ^ c3[i] ^ k1;
            c3[i] = p0;
        }
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
#pragma omp simd
    for (int i = 0; i < count; ++i) {
        const int index = i + offset % 4;
        const uint32_t words[4] = {c0[index / 4], c1[index / 4], c2[index / 4], c3[index / 4]};
        out[i] = float(words[index % 4] >> 8) * (1.0f / 16777216);
    }
}

at::BFloat16 stochastic_weight(float value, float uniform)
{
    if (!std::isfinite(value)) return at::BFloat16(value);
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += uint32_t(uniform * 65536);
    return at::BFloat16(uint16_t(bits >> 16), at::BFloat16::from_bits());
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
struct CodebookTables {
    std::array<float, 16> roots{}, inverse_root_gaps{}, inverse_nf_gaps{}, midpoints{},
        variance_midpoints{};
    std::array<int32_t, 32> nearest_seed{}, stochastic_seed{};
    std::array<int32_t, 64> variance_seed{};
    std::array<uint8_t, 64> variance_bytes{};

    CodebookTables()
    {
        for (int i = 0; i < 16; ++i) roots[i] = std::sqrt(dyn4[i]);
        for (int i = 0; i < 15; ++i) {
            inverse_root_gaps[i] = 1 / (roots[i + 1] - roots[i]);
            inverse_nf_gaps[i] = 1 / (nf4[i + 1] - nf4[i]);
            midpoints[i + 1] = (nf4[i] + nf4[i + 1]) * 0.5f;
            variance_midpoints[i + 1] = (dyn4[i] + dyn4[i + 1]) * 0.5f;
        }
        for (int bucket = 0; bucket < 32; ++bucket) {
            const float left = bucket / 16.0f - 1;
            for (int level = 1; level < 16; ++level)
                nearest_seed[bucket] += left >= midpoints[level];
            for (int level = 1; level < 15; ++level) stochastic_seed[bucket] += left > nf4[level];
        }
        for (uint32_t bucket = 0; bucket < 64; ++bucket) {
            const uint32_t bits = 0x3b000000u + (bucket << 21);
            float left;
            std::memcpy(&left, &bits, sizeof(left));
            for (int level = 1; level < 15; ++level) variance_seed[bucket] += left > dyn4[level];
            variance_bytes[bucket] = variance_seed[bucket];
        }
    }
};
const CodebookTables codebooks;

__m512 reciprocal(__m512 denominator)
{
    const __m512 one = _mm512_set1_ps(1);
    const __m512 initial = _mm512_rcp14_ps(denominator);
    // Refine the hardware estimate to FP32 accuracy, retaining IEEE division
    // for zero, subnormal and nonfinite denominators.
    const __m512 residual = _mm512_fnmadd_ps(denominator, initial, one);
    __m512 result = _mm512_fmadd_ps(initial, residual, initial);
    const __m512 magnitude = _mm512_abs_ps(denominator);
    const __mmask16 regular = _mm512_cmp_ps_mask(magnitude, _mm512_set1_ps(FLT_MIN), _CMP_GE_OQ) &
                              _mm512_cmp_ps_mask(magnitude, _mm512_set1_ps(FLT_MAX), _CMP_LE_OQ);
    if (regular != 0xffff) result = _mm512_mask_div_ps(result, ~regular, one, denominator);
    return result;
}

template <typename T>
__m512 load_values(const T* values)
{
    if constexpr (std::is_same<T, float>::value)
        return _mm512_loadu_ps(values);
    else
        return _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(values))),
            16));
}

__m512i unpack_codes(const uint8_t* values)
{
    const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(values));
    const __m512i expanded = _mm512_cvtepu8_epi64(bytes);
    const __m512i pairs = _mm512_or_si512(expanded, _mm512_slli_epi64(expanded, 28));
    return _mm512_and_si512(pairs, _mm512_set1_epi32(15));
}

void pack_codes(uint8_t* values, __m512i codes)
{
    const __m128i bytes = _mm512_cvtepi32_epi8(codes);
    const __m128i pairs = _mm_maddubs_epi16(bytes, _mm_set1_epi16(0x1001));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(values), _mm_packus_epi16(pairs, pairs));
}

__m512i code_index(__m512 values, __m512 table, bool nearest)
{
    __m512i index = _mm512_setzero_si512();
    // Four dependent table lookups replace fifteen scalar comparisons per value.
    for (int stride : {8, 4, 2, 1}) {
        const __m512i candidate = _mm512_add_epi32(index, _mm512_set1_epi32(stride));
        const __m512 boundary = _mm512_permutexvar_ps(candidate, table);
        const __mmask16 valid =
            _mm512_cmp_epi32_mask(candidate, _mm512_set1_epi32(nearest ? 16 : 15), _MM_CMPINT_LT);
        const __mmask16 selected = nearest ? _mm512_cmp_ps_mask(values, boundary, _CMP_GE_OQ)
                                           : _mm512_cmp_ps_mask(values, boundary, _CMP_GT_OQ);
        index = _mm512_mask_mov_epi32(index, valid & selected, candidate);
    }
    return index;
}

template <bool Nearest>
__m512i nf_code_index(__m512 values, __m512 table)
{
    // A bucket is narrower than every NF4 interval, so one exact comparison
    // corrects its seed without changing the boundary convention.
    const auto& seeds = Nearest ? codebooks.nearest_seed : codebooks.stochastic_seed;
    __m512i bucket = _mm512_cvttps_epi32(
        _mm512_mul_ps(_mm512_add_ps(values, _mm512_set1_ps(1)), _mm512_set1_ps(16)));
    bucket =
        _mm512_min_epi32(_mm512_set1_epi32(31), _mm512_max_epi32(_mm512_setzero_si512(), bucket));
    __m512i index = _mm512_permutex2var_epi32(
        _mm512_loadu_si512(seeds.data()), bucket, _mm512_loadu_si512(seeds.data() + 16));
    const __m512i candidate = _mm512_add_epi32(index, _mm512_set1_epi32(1));
    const __m512 boundary = _mm512_permutexvar_ps(candidate, table);
    const __mmask16 valid =
        _mm512_cmp_epi32_mask(candidate, _mm512_set1_epi32(Nearest ? 16 : 15), _MM_CMPINT_LT);
    const __mmask16 selected = Nearest ? _mm512_cmp_ps_mask(values, boundary, _CMP_GE_OQ)
                                       : _mm512_cmp_ps_mask(values, boundary, _CMP_GT_OQ);
    return _mm512_mask_mov_epi32(index, valid & selected, candidate);
}

__m512i variance_code_index(__m512 values, __m512 table)
{
    // Exponent-aware buckets stay narrower than each Dyn4 interval.
    const __m512 bounded = _mm512_max_ps(values, _mm512_set1_ps(1.0f / 512));
    const __m512i bucket = _mm512_sub_epi32(_mm512_srli_epi32(_mm512_castps_si512(bounded), 21),
                                            _mm512_set1_epi32(0x3b000000u >> 21));
#if defined(__AVX512VBMI__)
    // Indices fit in the low byte; the other bytes select the zero-valued seed.
    __m512i seed =
        _mm512_permutexvar_epi8(bucket, _mm512_loadu_si512(codebooks.variance_bytes.data()));
#else
    __m512i seed =
        _mm512_permutex2var_epi32(_mm512_loadu_si512(codebooks.variance_seed.data()),
                                  bucket,
                                  _mm512_loadu_si512(codebooks.variance_seed.data() + 16));
    seed = _mm512_mask_mov_epi32(
        seed,
        _mm512_cmp_epi32_mask(bucket, _mm512_set1_epi32(32), _MM_CMPINT_GE),
        _mm512_permutexvar_epi32(bucket, _mm512_loadu_si512(codebooks.variance_seed.data() + 32)));
#endif
    const __m512i candidate = _mm512_add_epi32(seed, _mm512_set1_epi32(1));
    const __m512 boundary = _mm512_permutexvar_ps(candidate, table);
    const __mmask16 valid = _mm512_cmp_epi32_mask(candidate, _mm512_set1_epi32(15), _MM_CMPINT_LT);
    return _mm512_mask_mov_epi32(
        seed, valid & _mm512_cmp_ps_mask(values, boundary, _CMP_GT_OQ), candidate);
}

template <typename Weight, typename Gradient, bool StandardCompressed, bool ZeroExclusive>
void update_vector_block(Weight* weights,
                         Gradient* grads,
                         void* m_storage,
                         void* v_storage,
                         float* m_scales,
                         float* v_scales,
                         int64_t begin,
                         int64_t block,
                         bool compressed,
                         bool cautious,
                         bool m_stochastic,
                         const float* ur_m,
                         const float* ur_v,
                         const float* ur_w,
                         float lr,
                         float b1,
                         float b2,
                         float eps,
                         float weight_factor,
                         float bc1,
                         float bc2,
                         float complement_b1,
                         float complement_b2,
                         float gradient_scale)
{
    if constexpr (StandardCompressed) {
        compressed = true;
        cautious = false;
        m_stochastic = false;
    }
    const __m512 zero = _mm512_setzero_ps(), one = _mm512_set1_ps(1);
    const __m512 nf = _mm512_loadu_ps(nf4), dyn = _mm512_loadu_ps(dyn4);
    const __m512 roots = _mm512_loadu_ps(codebooks.roots.data());
    const __m512 mid = _mm512_loadu_ps(codebooks.midpoints.data());
    const __m512 vb1 = _mm512_set1_ps(b1), vb2 = _mm512_set1_ps(b2);
    const __m512 cb1 = _mm512_set1_ps(complement_b1), cb2 = _mm512_set1_ps(complement_b2);
    const __m512 inv_bc1 = _mm512_set1_ps(1 / bc1);
    const __m512 veps = _mm512_set1_ps(eps);
    const float root_bc2 = std::sqrt(bc2);
    const __m512 inv_root_bc2 = _mm512_set1_ps(1 / root_bc2);
    __m512 m[8], v[8];
    __mmask16 positive[8];
    __m512 max_m = _mm512_set1_ps(1e-12f);
    __m512 max_v = ZeroExclusive ? zero : max_m;
    int mask_count = 0;
    for (int lane = 0; lane < 8; ++lane) {
        const int64_t index = begin + lane * 16;
        __m512 old_m, old_v;
        if (compressed) {
            old_m =
                _mm512_mul_ps(_mm512_permutexvar_ps(
                                  unpack_codes(static_cast<uint8_t*>(m_storage) + index / 2), nf),
                              _mm512_set1_ps(m_scales[block]));
            old_v =
                _mm512_mul_ps(_mm512_permutexvar_ps(
                                  unpack_codes(static_cast<uint8_t*>(v_storage) + index / 2), dyn),
                              _mm512_set1_ps(v_scales[block]));
        } else {
            old_m = _mm512_loadu_ps(static_cast<float*>(m_storage) + index);
            old_v = _mm512_loadu_ps(static_cast<float*>(v_storage) + index);
        }
        __m512 gradient = load_values(grads + index);
        if constexpr (std::is_same<Gradient, float>::value) {
            if (gradient_scale != 1.0f) {
                gradient = _mm512_mul_ps(gradient, _mm512_set1_ps(gradient_scale));
                _mm512_storeu_ps(grads + index, gradient);
            }
        }
        m[lane] = _mm512_fmadd_ps(vb1, old_m, _mm512_mul_ps(cb1, gradient));
        v[lane] =
            _mm512_fmadd_ps(vb2, old_v, _mm512_mul_ps(cb2, _mm512_mul_ps(gradient, gradient)));
        if (cautious) {
            positive[lane] = _mm512_cmp_ps_mask(_mm512_mul_ps(m[lane], gradient), zero, _CMP_GT_OQ);
            mask_count += __builtin_popcount(positive[lane]);
        }
        max_m = _mm512_max_ps(max_m, _mm512_abs_ps(m[lane]));
        max_v = _mm512_max_ps(max_v, v[lane]);
    }
    const float m_scale = std::min(_mm512_reduce_max_ps(max_m), FLT_MAX);
    const float v_scale = std::min(_mm512_reduce_max_ps(max_v), FLT_MAX);
    const float sqrt_scale = std::sqrt(v_scale) / root_bc2;
    const __m512 vs = _mm512_set1_ps(v_scale);
    const __m512 inv_ms = _mm512_set1_ps(1 / m_scale), inv_vs = _mm512_set1_ps(1 / v_scale);
    const __m512 inv_sqrt_scale = _mm512_set1_ps(1 / std::max(sqrt_scale, 1e-30f));
    const __m512 ss = _mm512_set1_ps(sqrt_scale);
    const __m512 scaled_roots = _mm512_mul_ps(roots, ss);
    const __m512 denominators = _mm512_add_ps(scaled_roots, veps);
    const __m512 inverse_gaps =
        _mm512_mul_ps(_mm512_loadu_ps(codebooks.inverse_root_gaps.data()), inv_sqrt_scale);
    const __m512 mask_scale = _mm512_set1_ps(float(block_size) / std::max(1, mask_count));
    for (int lane = 0; lane < 8; ++lane) {
        const int i = lane * 16;
        const int64_t index = begin + i;
        const __m512 root_value = _mm512_mul_ps(_mm512_sqrt_ps(v[lane]), inv_root_bc2);
        const __m512 inverse_denominator = reciprocal(_mm512_add_ps(root_value, veps));
        __m512 delta = _mm512_mul_ps(_mm512_mul_ps(m[lane], inv_bc1), inverse_denominator);
        if (cautious) {
            delta = _mm512_mul_ps(_mm512_maskz_mov_ps(positive[lane], delta), mask_scale);
        }
        const __m512 ideal = _mm512_fnmadd_ps(
            _mm512_set1_ps(lr),
            delta,
            _mm512_mul_ps(load_values(weights + index), _mm512_set1_ps(weight_factor)));
        if constexpr (std::is_same<Weight, float>::value) {
            _mm512_storeu_ps(weights + index, ideal);
        } else {
            const __m512i bits = _mm512_castps_si512(ideal);
            const __m512i random = _mm512_load_si512(ur_w + i);
            const __m512i magnitude = _mm512_and_si512(bits, _mm512_set1_epi32(0x7fffffff));
            const __mmask16 finite =
                _mm512_cmp_epi32_mask(magnitude, _mm512_set1_epi32(0x7f800000), _MM_CMPINT_LT);
            __m512i rounded =
                _mm512_srli_epi32(_mm512_mask_add_epi32(bits, finite, bits, random), 16);
            const __mmask16 nan =
                _mm512_cmp_epi32_mask(magnitude, _mm512_set1_epi32(0x7f800000), _MM_CMPINT_GT);
            rounded = _mm512_mask_mov_epi32(rounded, nan, _mm512_set1_epi32(0x7fc0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(weights + index),
                                _mm512_cvtepi32_epi16(rounded));
        }
        if (!compressed) {
            _mm512_storeu_ps(static_cast<float*>(m_storage) + index, m[lane]);
            _mm512_storeu_ps(static_cast<float*>(v_storage) + index, v[lane]);
            continue;
        }
        const __m512 norm_m =
            _mm512_min_ps(one, _mm512_max_ps(_mm512_set1_ps(-1), _mm512_mul_ps(m[lane], inv_ms)));
        __m512i mc = m_stochastic ? nf_code_index<false>(norm_m, nf)
                                  : nf_code_index<true>(norm_m, mid);
        if (m_stochastic) {
            const __m512 lower = _mm512_permutexvar_ps(mc, nf);
            const __m512 inverse_gap =
                _mm512_permutexvar_ps(mc, _mm512_loadu_ps(codebooks.inverse_nf_gaps.data()));
            const __m512 prob = _mm512_min_ps(
                one, _mm512_max_ps(zero, _mm512_mul_ps(_mm512_sub_ps(norm_m, lower), inverse_gap)));
            mc = _mm512_mask_add_epi32(
                mc,
                _mm512_cmp_ps_mask(_mm512_load_ps(ur_m + i), prob, _CMP_LT_OQ),
                mc,
                _mm512_set1_epi32(1));
        }
        __m512i vc;
        if constexpr (ZeroExclusive) {
            const __m512 normalized = _mm512_min_ps(
                one,
                _mm512_max_ps(zero,
                              _mm512_div_ps(v[lane], _mm512_set1_ps(v_scale > 0 ? v_scale : 1))));
            vc = _mm512_max_epi32(
                _mm512_set1_epi32(1),
                code_index(normalized, _mm512_loadu_ps(codebooks.variance_midpoints.data()), true));
        } else {
            const __m512 normalized =
                _mm512_min_ps(one, _mm512_max_ps(zero, _mm512_mul_ps(v[lane], inv_vs)));
            const __m512i low = variance_code_index(normalized, dyn);
            const __m512i high = _mm512_add_epi32(low, _mm512_set1_epi32(1));
            const __m512 root_hi = _mm512_permutexvar_ps(high, scaled_roots);
            const __m512 inverse_gap = _mm512_permutexvar_ps(low, inverse_gaps);
            const __m512 left_den = _mm512_permutexvar_ps(low, denominators);
            const __m512 right_den = _mm512_permutexvar_ps(high, denominators);
            __m512 prob =
                _mm512_mul_ps(_mm512_mul_ps(left_den, inverse_denominator),
                              _mm512_mul_ps(_mm512_sub_ps(root_hi, root_value), inverse_gap));
            prob = sqrt_scale > 1e-30f
                       ? _mm512_mask_mov_ps(one,
                                            _mm512_cmp_ps_mask(right_den, left_den, _CMP_GT_OQ),
                                            _mm512_min_ps(one, _mm512_max_ps(zero, prob)))
                       : one;
            const __m512 lower = _mm512_permutexvar_ps(low, dyn),
                         upper = _mm512_permutexvar_ps(high, dyn);
            prob = _mm512_mask_mov_ps(
                prob,
                _mm512_cmp_ps_mask(normalized, lower, _CMP_LE_OQ) |
                    _mm512_cmp_ps_mask(v[lane], _mm512_mul_ps(lower, vs), _CMP_LE_OQ),
                one);
            prob = _mm512_mask_mov_ps(
                prob,
                _mm512_cmp_ps_mask(normalized, upper, _CMP_GE_OQ) |
                    _mm512_cmp_ps_mask(v[lane], _mm512_mul_ps(upper, vs), _CMP_GE_OQ),
                zero);
            vc = _mm512_mask_add_epi32(
                low,
                ~_mm512_cmp_ps_mask(_mm512_load_ps(ur_v + i), prob, _CMP_LT_OQ),
                low,
                _mm512_set1_epi32(1));
        }
        pack_codes(static_cast<uint8_t*>(m_storage) + index / 2, mc);
        pack_codes(static_cast<uint8_t*>(v_storage) + index / 2, vc);
    }
    if (compressed) {
        m_scales[block] = m_scale;
        v_scales[block] = v_scale;
    }
}
#endif

template <typename Weight, typename Gradient, bool StandardCompressed, bool ZeroExclusive>
void update_blocks(Weight* weights,
                   Gradient* grads,
                   void* m_storage,
                   void* v_storage,
                   float* m_scales,
                   float* v_scales,
                   int64_t count,
                   bool compressed,
                   bool cautious,
                   bool m_stochastic,
                   const std::vector<uint64_t>& keys,
                   uint64_t step,
                   uint64_t offset,
                   float lr,
                   float b1,
                   float b2,
                   float eps,
                   float weight_factor,
                   float bc1,
                   float bc2,
                   float complement_b1,
                   float complement_b2,
                   float gradient_scale,
                   int64_t first_block,
                   int64_t last_block)
{
    if constexpr (StandardCompressed) {
        compressed = true;
        cautious = false;
        m_stochastic = false;
    }
    const float root_bc2 = std::sqrt(bc2);
    for (int64_t block = first_block; block < last_block; ++block) {
        const int64_t begin = block * block_size;
        const int n = std::min<int64_t>(block_size, count - begin);
        alignas(64) float m[block_size], v[block_size], update[block_size];
        alignas(64) float ur_m[block_size], ur_v[block_size], ur_w[block_size];
        float m_scale = 1e-12f, v_scale = ZeroExclusive ? 0.0f : 1e-12f;
        int mask_count = 0;
        if (compressed) {
            if constexpr (!ZeroExclusive) random_values(keys[1], step, offset + begin, n, ur_v);
            if (m_stochastic) random_values(keys[0], step, offset + begin, n, ur_m);
        }
        if constexpr (std::is_same<Weight, at::BFloat16>::value) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
            if (n == block_size && (offset + begin) % 4 == 0) {
                random_vector_block<true>(keys[2], step, offset + begin, ur_w);
            } else {
#endif
                random_values(keys[2], step, offset + begin, n, ur_w);
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
                if (n == block_size) {
                    for (int i = 0; i < n; ++i) {
                        const uint32_t bits = uint32_t(ur_w[i] * 65536);
                        std::memcpy(ur_w + i, &bits, sizeof(bits));
                    }
                }
            }
#endif
        }
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
        if (n == block_size) {
            update_vector_block<Weight, Gradient, StandardCompressed, ZeroExclusive>(
                weights,
                grads,
                m_storage,
                v_storage,
                m_scales,
                v_scales,
                begin,
                block,
                compressed,
                cautious,
                m_stochastic,
                ur_m,
                ur_v,
                ur_w,
                lr,
                b1,
                b2,
                eps,
                weight_factor,
                bc1,
                bc2,
                complement_b1,
                complement_b2,
                gradient_scale);
            continue;
        }
#endif
        const auto* mq = static_cast<const uint8_t*>(m_storage);
        const auto* vq = static_cast<const uint8_t*>(v_storage);
        const auto* mf = static_cast<const float*>(m_storage);
        const auto* vf = static_cast<const float*>(v_storage);
#pragma omp simd reduction(max : m_scale, v_scale) reduction(+ : mask_count)
        for (int i = 0; i < n; ++i) {
            const int64_t index = begin + i;
            const int shift = (i % 2) * 4;
            const float old_m = compressed ? nf4[(mq[index / 2] >> shift) & 15] * m_scales[block]
                                           : mf[index];
            const float old_v = compressed ? dyn4[(vq[index / 2] >> shift) & 15] * v_scales[block]
                                           : vf[index];
            if constexpr (std::is_same<Gradient, float>::value) {
                if (gradient_scale != 1.0f) grads[index] *= gradient_scale;
            }
            const float g = float(grads[index]);
            m[i] = b1 * old_m + complement_b1 * g;
            v[i] = b2 * old_v + complement_b2 * (g * g);
            update[i] = (m[i] / bc1) / (std::sqrt(v[i] / bc2) + eps);
            mask_count += m[i] * g > 0;
            m_scale = std::max(m_scale, std::abs(m[i]));
            v_scale = std::max(v_scale, v[i]);
        }
        m_scale = std::min(m_scale, FLT_MAX);
        v_scale = std::min(v_scale, FLT_MAX);
        const float mask_scale = float(block_size) / std::max(1, mask_count);
        const float sqrt_scale = std::sqrt(v_scale) / root_bc2;
        uint8_t mc[block_size], vc[block_size];
#pragma omp simd
        for (int i = 0; i < n; ++i) {
            const int64_t index = begin + i;
            float delta = update[i];
            if (cautious) delta = delta * float(m[i] * float(grads[index]) > 0) * mask_scale;
            const float ideal = float(weights[index]) * weight_factor - lr * delta;
            if constexpr (std::is_same<Weight, at::BFloat16>::value)
                weights[index] = stochastic_weight(ideal, ur_w[i]);
            else
                weights[index] = ideal;
            if (!compressed) {
                static_cast<float*>(m_storage)[index] = m[i];
                static_cast<float*>(v_storage)[index] = v[i];
                continue;
            }
            const float norm_m = std::clamp(m[i] / m_scale, -1.0f, 1.0f);
            int m_code = 0;
            if (m_stochastic) {
                int low = 0;
                for (int level = 1; level < 15; ++level) low += norm_m > nf4[level];
                const float prob =
                    std::clamp((norm_m - nf4[low]) / (nf4[low + 1] - nf4[low]), 0.0f, 1.0f);
                m_code = low + (ur_m[i] < prob);
            } else {
                for (int level = 0; level < 15; ++level)
                    m_code += norm_m >= (nf4[level] + nf4[level + 1]) * 0.5f;
            }
            mc[i] = m_code;
            if constexpr (ZeroExclusive) {
                const float normalized = std::clamp(v[i] / (v_scale > 0 ? v_scale : 1), 0.0f, 1.0f);
                int code = 1;
                for (int level = 1; level < 15; ++level)
                    code += normalized >= (dyn4[level] + dyn4[level + 1]) * 0.5f;
                vc[i] = code;
                continue;
            }
            const float normalized = std::clamp(v[i] / v_scale, 0.0f, 1.0f);
            int low = 0;
            for (int level = 1; level < 15; ++level) low += normalized > dyn4[level];
            const float root_lo = std::sqrt(dyn4[low]);
            const float root_hi = std::sqrt(dyn4[low + 1]);
            const float root_value = std::sqrt(v[i]) / root_bc2;
            const float left_den = root_lo * sqrt_scale + eps;
            const float right_den = root_hi * sqrt_scale + eps;
            float prob = (left_den / (root_value + eps)) *
                         ((root_hi * sqrt_scale - root_value) / (root_hi - root_lo)) /
                         std::max(sqrt_scale, 1e-30f);
            prob = sqrt_scale > 1e-30f && right_den > left_den ? std::clamp(prob, 0.0f, 1.0f)
                                                               : 1.0f;
            if (normalized <= dyn4[low] || v[i] <= dyn4[low] * v_scale) prob = 1.0f;
            if (normalized >= dyn4[low + 1] || v[i] >= dyn4[low + 1] * v_scale) prob = 0.0f;
            vc[i] = low + !(ur_v[i] < prob);
        }
        if (compressed) {
            auto* out_m = static_cast<uint8_t*>(m_storage);
            auto* out_v = static_cast<uint8_t*>(v_storage);
#pragma omp simd
            for (int i = 0; i < block_size / 2; ++i) {
                out_m[begin / 2 + i] = mc[2 * i] | (mc[2 * i + 1] << 4);
                out_v[begin / 2 + i] = vc[2 * i] | (vc[2 * i + 1] << 4);
            }
            m_scales[block] = m_scale;
            v_scales[block] = v_scale;
        }
    }
}

template <bool ZeroExclusive>
void update_many(const std::vector<at::Tensor>& weights,
                 const std::vector<at::Tensor>& grads,
                 const std::vector<at::Tensor>& m,
                 const std::vector<at::Tensor>& v,
                 const std::vector<at::Tensor>& m_scale,
                 const std::vector<at::Tensor>& v_scale,
                 bool compressed,
                 bool cautious,
                 bool m_stochastic,
                 const std::vector<std::vector<uint64_t>>& keys,
                 uint64_t step,
                 const std::vector<uint64_t>& offsets,
                 double lr,
                 double beta1,
                 double beta2,
                 double eps,
                 double decay,
                 const std::vector<float>& gradient_scales)
{
    const auto segments = weights.size();
    TORCH_CHECK(segments > 0 && grads.size() == segments && m.size() == segments &&
                    v.size() == segments && m_scale.size() == segments &&
                    v_scale.size() == segments && keys.size() == segments &&
                    offsets.size() == segments && gradient_scales.size() == segments && step > 0,
                "CPU optimizer requires matching nonempty segment lists and a positive step");
    const auto dtype = weights[0].scalar_type(), gdtype = grads[0].scalar_type();
    TORCH_CHECK((dtype == at::kFloat || dtype == at::kBFloat16) &&
                    (gdtype == at::kFloat || gdtype == at::kBFloat16),
                "CPU optimizer requires FP32 or BF16 inputs");
    std::vector<int64_t> block_ends;
    int64_t blocks = 0, elements = 0;
    for (size_t i = 0; i < segments; ++i) {
        for (const auto& tensor : {weights[i], grads[i], m[i], v[i], m_scale[i], v_scale[i]})
            TORCH_CHECK(tensor.device().is_cpu() && tensor.is_contiguous(),
                        "CPU optimizer tensors must be contiguous CPU tensors");
        TORCH_CHECK(weights[i].scalar_type() == dtype && grads[i].scalar_type() == gdtype &&
                        weights[i].numel() == grads[i].numel() && keys[i].size() == 3,
                    "CPU optimizer segment type, gradient size or RNG stream mismatch");
        const auto count = weights[i].numel();
        if (compressed) {
            TORCH_CHECK(count % block_size == 0 && offsets[i] % block_size == 0 &&
                            m[i].scalar_type() == at::kByte && v[i].scalar_type() == at::kByte &&
                            m[i].numel() == count / 2 && v[i].numel() == count / 2 &&
                            m_scale[i].numel() == count / block_size &&
                            v_scale[i].numel() == count / block_size,
                        "Invalid packed CPU optimizer state");
        } else {
            TORCH_CHECK(m[i].scalar_type() == at::kFloat && v[i].scalar_type() == at::kFloat &&
                            m[i].numel() == count && v[i].numel() == count,
                        "Invalid FP32 CPU optimizer state");
        }
        TORCH_CHECK(
            m_scale[i].scalar_type() == at::kFloat && v_scale[i].scalar_type() == at::kFloat,
            "CPU optimizer scales must be FP32");
        blocks += (count + block_size - 1) / block_size;
        elements += count;
        block_ends.push_back(blocks);
    }
    const float bc1 = 1.0 - std::pow(beta1, step);
    const float bc2 = 1.0 - std::pow(beta2, step);
#define RUN_IMPL(W, G, STANDARD)                                               \
    update_blocks<W, G, STANDARD, ZeroExclusive>(weights[i].data_ptr<W>(),     \
                                                 grads[i].data_ptr<G>(),       \
                                                 m[i].data_ptr(),              \
                                                 v[i].data_ptr(),              \
                                                 m_scale[i].data_ptr<float>(), \
                                                 v_scale[i].data_ptr<float>(), \
                                                 weights[i].numel(),           \
                                                 compressed,                   \
                                                 cautious,                     \
                                                 m_stochastic,                 \
                                                 keys[i],                      \
                                                 step,                         \
                                                 offsets[i],                   \
                                                 lr,                           \
                                                 beta1,                        \
                                                 beta2,                        \
                                                 eps,                          \
                                                 1 - lr * decay,               \
                                                 bc1,                          \
                                                 bc2,                          \
                                                 1 - beta1,                    \
                                                 1 - beta2,                    \
                                                 gradient_scales[i],           \
                                                 begin - segment_start,        \
                                                 end - segment_start)
#define RUN(W, G)                                   \
    if (compressed && !cautious && !m_stochastic) { \
        RUN_IMPL(W, G, true);                       \
    } else {                                        \
        RUN_IMPL(W, G, false);                      \
    }
    // Divide the whole bucket once, allowing threads to span logical parameters
    // without creating an OpenMP team for every owned segment.
#pragma omp parallel if (elements >= 32768)
    {
        int64_t thread = 0, threads = 1;
#ifdef _OPENMP
        thread = omp_get_thread_num();
        threads = omp_get_num_threads();
#endif
        int64_t begin = blocks * thread / threads;
        const int64_t limit = blocks * (thread + 1) / threads;
        size_t i =
            std::upper_bound(block_ends.begin(), block_ends.end(), begin) - block_ends.begin();
        while (begin < limit) {
            const int64_t segment_start = i == 0 ? 0 : block_ends[i - 1];
            const int64_t end = std::min(limit, block_ends[i]);
            if (dtype == at::kFloat && gdtype == at::kFloat) {
                RUN(float, float);
            } else if (dtype == at::kFloat) {
                RUN(float, at::BFloat16);
            } else if (gdtype == at::kFloat) {
                RUN(at::BFloat16, float);
            } else {
                RUN(at::BFloat16, at::BFloat16);
            }
            begin = end;
            ++i;
        }
    }
#undef RUN
#undef RUN_IMPL
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("update_many",
          &update_many<false>,
          "Batched CPU low-precision AdamW update",
          pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("update_many_zero_exclusive",
          &update_many<true>,
          "Batched CPU zero-exclusive variance AdamW update",
          pybind11::call_guard<pybind11::gil_scoped_release>());
}
