// Copyright (c) DeepSpeed Team.
// SPDX-License-Identifier: Apache-2.0

// DeepSpeed Team

/*
CRC-32 (the polynomial of zlib, gzip and zip) of a buffer, optionally fused with copying it, at the
speed of the memory: about 8 GiB/s per core, against 2 GiB/s for zlib.crc32. Zip files need a CRC-32
of every byte of every tensor, so for checkpoint writes the checksum, not the I/O, is what limits a
save.

The folding of 64 bytes per step with carry-less multiplication is the algorithm of Gopal et al.,
"Fast CRC Computation for Generic Polynomials Using PCLMULQDQ Instruction" (Intel, 2009), as in
zlib's crc32_simd.c. It is x86-64 only: elsewhere crc32_supported() is false and the callers use
zlib.
*/

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) && defined(__GNUC__)

#include <immintrin.h>

// The DeepNVMe op is built without optimization (its I/O threads wait on the disk), but this code
// is the computation of a save. The pragma alone leaves the loads and stores of fold() as calls at
// -O0, half the speed, so they are always_inline. clang ignores the optimize pragma (and warns about
// it), so under clang the kernel is only as fast as the translation unit's own flags: see
// crc32_supported().
#if !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("O3")
#endif

#define DS_CRC32_TARGET __attribute__((target("pclmul,sse4.1")))
#define DS_CRC32_INLINE __attribute__((always_inline)) inline

namespace ds_crc32 {

DS_CRC32_INLINE __m128i load(const uint8_t* p)
{
    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
}

template <bool NT>
DS_CRC32_INLINE void store(uint8_t* p, const __m128i v)
{
    if (NT) {
        _mm_stream_si128(reinterpret_cast<__m128i*>(p), v);
    } else {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v);
    }
}

// `len` is at least 64 and a multiple of 16. `crc` is the inverted running state. With COPY, the
// bytes are also stored to `dst`.
template <bool COPY, bool NT>
DS_CRC32_TARGET inline uint32_t fold(const uint8_t* buf,
                                     size_t len,
                                     const uint32_t crc,
                                     uint8_t* dst)
{
    alignas(16) static const uint64_t k1k2[] = {0x0154442bd4ULL, 0x01c6e41596ULL};
    alignas(16) static const uint64_t k3k4[] = {0x01751997d0ULL, 0x00ccaa009eULL};
    alignas(16) static const uint64_t k5k0[] = {0x0163cd6124ULL, 0x0000000000ULL};
    alignas(16) static const uint64_t poly[] = {0x01db710641ULL, 0x01f7011641ULL};

    __m128i x1 = load(buf + 0x00);
    __m128i x2 = load(buf + 0x10);
    __m128i x3 = load(buf + 0x20);
    __m128i x4 = load(buf + 0x30);
    if (COPY) {
        store<NT>(dst + 0x00, x1);
        store<NT>(dst + 0x10, x2);
        store<NT>(dst + 0x20, x3);
        store<NT>(dst + 0x30, x4);
        dst += 64;
    }
    x1 = _mm_xor_si128(x1, _mm_cvtsi32_si128(crc));
    __m128i x0 = _mm_load_si128(reinterpret_cast<const __m128i*>(k1k2));
    buf += 64;
    len -= 64;

    while (len >= 64) {
        const __m128i x5 = _mm_clmulepi64_si128(x1, x0, 0x00);
        const __m128i x6 = _mm_clmulepi64_si128(x2, x0, 0x00);
        const __m128i x7 = _mm_clmulepi64_si128(x3, x0, 0x00);
        const __m128i x8 = _mm_clmulepi64_si128(x4, x0, 0x00);
        x1 = _mm_clmulepi64_si128(x1, x0, 0x11);
        x2 = _mm_clmulepi64_si128(x2, x0, 0x11);
        x3 = _mm_clmulepi64_si128(x3, x0, 0x11);
        x4 = _mm_clmulepi64_si128(x4, x0, 0x11);
        const __m128i y5 = load(buf + 0x00);
        const __m128i y6 = load(buf + 0x10);
        const __m128i y7 = load(buf + 0x20);
        const __m128i y8 = load(buf + 0x30);
        if (COPY) {
            store<NT>(dst + 0x00, y5);
            store<NT>(dst + 0x10, y6);
            store<NT>(dst + 0x20, y7);
            store<NT>(dst + 0x30, y8);
            dst += 64;
        }
        x1 = _mm_xor_si128(_mm_xor_si128(x1, x5), y5);
        x2 = _mm_xor_si128(_mm_xor_si128(x2, x6), y6);
        x3 = _mm_xor_si128(_mm_xor_si128(x3, x7), y7);
        x4 = _mm_xor_si128(_mm_xor_si128(x4, x8), y8);
        buf += 64;
        len -= 64;
    }

    // fold the four lanes into one
    x0 = _mm_load_si128(reinterpret_cast<const __m128i*>(k3k4));
    __m128i x5 = _mm_clmulepi64_si128(x1, x0, 0x00);
    x1 = _mm_clmulepi64_si128(x1, x0, 0x11);
    x1 = _mm_xor_si128(_mm_xor_si128(x1, x2), x5);
    x5 = _mm_clmulepi64_si128(x1, x0, 0x00);
    x1 = _mm_clmulepi64_si128(x1, x0, 0x11);
    x1 = _mm_xor_si128(_mm_xor_si128(x1, x3), x5);
    x5 = _mm_clmulepi64_si128(x1, x0, 0x00);
    x1 = _mm_clmulepi64_si128(x1, x0, 0x11);
    x1 = _mm_xor_si128(_mm_xor_si128(x1, x4), x5);

    while (len >= 16) {
        x2 = load(buf);
        if (COPY) {
            store<NT>(dst, x2);
            dst += 16;
        }
        x5 = _mm_clmulepi64_si128(x1, x0, 0x00);
        x1 = _mm_clmulepi64_si128(x1, x0, 0x11);
        x1 = _mm_xor_si128(_mm_xor_si128(x1, x2), x5);
        buf += 16;
        len -= 16;
    }

    // reduce 128 bits to 64, then to 32 (Barrett reduction)
    x2 = _mm_clmulepi64_si128(x1, x0, 0x10);
    x3 = _mm_setr_epi32(~0, 0, ~0, 0);
    x1 = _mm_srli_si128(x1, 8);
    x1 = _mm_xor_si128(x1, x2);
    x0 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(k5k0));
    x2 = _mm_srli_si128(x1, 4);
    x1 = _mm_and_si128(x1, x3);
    x1 = _mm_clmulepi64_si128(x1, x0, 0x00);
    x1 = _mm_xor_si128(x1, x2);
    x0 = _mm_load_si128(reinterpret_cast<const __m128i*>(poly));
    x2 = _mm_and_si128(x1, x3);
    x2 = _mm_clmulepi64_si128(x2, x0, 0x10);
    x2 = _mm_and_si128(x2, x3);
    x2 = _mm_clmulepi64_si128(x2, x0, 0x00);
    x1 = _mm_xor_si128(x1, x2);
    if (COPY && NT) { _mm_sfence(); }
    return static_cast<uint32_t>(_mm_extract_epi32(x1, 1));
}

// The bytes that do not fill a 16-byte fold, one bit at a time.
inline uint32_t crc32_tail(uint32_t crc, const uint8_t* p, size_t n)
{
    while (n--) {
        crc ^= *p++;
        for (int k = 0; k < 8; ++k) { crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u))); }
    }
    return crc;
}

#if !defined(__clang__)
#pragma GCC pop_options
#endif

inline bool crc32_supported()
{
#if defined(__clang__) && !defined(__OPTIMIZE__)
    // Built without optimization and without the pragma that recovers it (GCC only): the kernel
    // would run at half the speed of zlib's crc32, so report it as unsupported and let the callers
    // use zlib.
    return false;
#else
    return __builtin_cpu_supports("pclmul") && __builtin_cpu_supports("sse4.1");
#endif
}

// zlib.crc32(data, crc) of `n` bytes at `p`, which are also copied to `dst` unless it is null. With
// `nt` (and a 16-byte aligned `dst`) the copy is done with non-temporal stores, which do not evict
// the source from the cache: the destination is a buffer that is written to a device next. Needs
// crc32_supported().
inline uint32_t crc32_update(const uint8_t* p,
                             const size_t n,
                             const uint32_t crc,
                             uint8_t* dst,
                             const bool nt)
{
    uint32_t state = ~crc;
    const size_t body = n >= 64 ? (n & ~size_t(15)) : 0;
    if (body) {
        if (dst == nullptr) {
            state = fold<false, false>(p, body, state, nullptr);
        } else if (nt && (reinterpret_cast<uintptr_t>(dst) % 16) == 0) {
            state = fold<true, true>(p, body, state, dst);
        } else {
            state = fold<true, false>(p, body, state, dst);
        }
    }
    if (dst != nullptr && n > body) { std::memcpy(dst + body, p + body, n - body); }
    return ~crc32_tail(state, p + body, n - body);
}

}  // namespace ds_crc32

#else

namespace ds_crc32 {

inline bool crc32_supported() { return false; }

inline uint32_t crc32_update(const uint8_t*, const size_t, const uint32_t, uint8_t*, const bool)
{
    return 0;
}

}  // namespace ds_crc32

#endif
