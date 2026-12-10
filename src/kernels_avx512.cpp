/*
 * kernels_avx512.cpp - AVX-512 wide chunk prefix kernels.
 *
 * This translation unit is compiled with -mavx512f -mavx512dq -mavx512vl and
 * the entry points are only called after a runtime CPU check, so the rest of
 * the library remains portable x86-64 + AVX2/scalar.
 *
 * The arithmetic order is the same fixed Hillis-Steele chunk association as
 * the AVX2 kernel (chunk width 8 here); it is independent of thread count.
 */
#include "kernels.h"

#include <cstring>
#include <immintrin.h>

// This TU only contains AVX-512 entry points that are called after a runtime
// CPU check; the pragma makes the intrinsics available even when the build
// does not pass -mavx512* explicitly (e.g. the ASan single-TU rule).
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,avx512vl")

namespace ss {

namespace {

inline double lane7_pd(__m512d p) {
    __m256d hi4 = _mm512_extractf64x4_pd(p, 1); // lanes 4..7
    __m128d last2 = _mm256_extractf128_pd(hi4, 1); // lanes 6,7
    return _mm_cvtsd_f64(_mm_unpackhi_pd(last2, last2));
}

inline uint64_t lane7_epi64(__m512i p) {
    __m256i hi4 = _mm512_extracti64x4_epi64(p, 1);
    __m128i last2 = _mm256_extracti128_si256(hi4, 1);
    uint64_t v;
    std::memcpy(&v, reinterpret_cast<char *>(&last2) + 8, 8);
    return v;
}

} // namespace

bool avx512_reduce_f32(const float *p, size_t n, double *sum) {
    size_t i = 0;
    __m512d a0 = _mm512_setzero_pd(), a1 = _mm512_setzero_pd();
    __m512d a2 = _mm512_setzero_pd(), a3 = _mm512_setzero_pd();
    for (; i + 32 <= n; i += 32) {
        a0 = _mm512_add_pd(a0, _mm512_cvtps_pd(_mm256_loadu_ps(p + i + 0)));
        a1 = _mm512_add_pd(a1, _mm512_cvtps_pd(_mm256_loadu_ps(p + i + 8)));
        a2 = _mm512_add_pd(a2, _mm512_cvtps_pd(_mm256_loadu_ps(p + i + 16)));
        a3 = _mm512_add_pd(a3, _mm512_cvtps_pd(_mm256_loadu_ps(p + i + 24)));
    }
    __m512d s = _mm512_add_pd(_mm512_add_pd(a0, a1), _mm512_add_pd(a2, a3));
    double total = _mm512_reduce_add_pd(s);
    for (; i < n; ++i) total += static_cast<double>(p[i]);
    *sum = total;
    return true;
}

bool avx512_reduce_i64(const int64_t *p, size_t n, uint64_t *sum) {
    size_t i = 0;
    __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
    for (; i + 16 <= n; i += 16) {
        a0 = _mm512_add_epi64(a0, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p + i)));
        a1 = _mm512_add_epi64(a1, _mm512_loadu_si512(reinterpret_cast<const __m512i *>(p + i + 8)));
    }
    __m512i s = _mm512_add_epi64(a0, a1);
    // Manual horizontal reduction with unsigned modulo-2^64 wrap (avoid the
    // signed-long-long overflow inside _mm512_reduce_add_epi64, which is UB
    // under UBSan even though the hardware wraps correctly).
    __m256i lo4 = _mm512_castsi512_si256(s);
    __m256i hi4 = _mm512_extracti64x4_epi64(s, 1);
    __m256i sum4 = _mm256_add_epi64(lo4, hi4);
    __m128i lo2 = _mm256_castsi256_si128(sum4);
    __m128i hi2 = _mm256_extracti128_si256(sum4, 1);
    __m128i sum2 = _mm_add_epi64(lo2, hi2);
    uint64_t total = 0;
    std::memcpy(&total, &sum2, 8);
    uint64_t high = 0;
    std::memcpy(&high, reinterpret_cast<const char *>(&sum2) + 8, 8);
    total += high;
    for (; i < n; ++i) total += static_cast<uint64_t>(p[i]);
    *sum = total;
    return true;
}

struct F32ScanConst {
    __m512i idx1, idx2, idx4;
    __mmask8 m1, m2, m4;
};

static inline void scan_f32_range_avx512(const float *in, float *out, size_t n,
                                         double base, int mode,
                                         const F32ScanConst &c) {
    double acc = base;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512d v = _mm512_cvtps_pd(_mm256_loadu_ps(in + i));
        __m512d p = v;
        p = _mm512_add_pd(p, _mm512_maskz_mov_pd(c.m1, _mm512_permutexvar_pd(c.idx1, p)));
        p = _mm512_add_pd(p, _mm512_maskz_mov_pd(c.m2, _mm512_permutexvar_pd(c.idx2, p)));
        p = _mm512_add_pd(p, _mm512_maskz_mov_pd(c.m4, _mm512_permutexvar_pd(c.idx4, p)));

        __m512d accv = _mm512_set1_pd(acc);
        __m512d res;
        if (mode == 0) {
            res = _mm512_add_pd(accv, p);
        } else {
            __m512d pre = _mm512_maskz_mov_pd(c.m1, _mm512_permutexvar_pd(c.idx1, p));
            res = _mm512_add_pd(accv, pre);
        }
        _mm256_storeu_ps(out + i, _mm512_cvtpd_ps(res));
        acc += lane7_pd(p);
    }
    for (; i < n; ++i) {
        double x = static_cast<double>(in[i]);
        if (mode == 1) {
            out[i] = static_cast<float>(acc);
            acc += x;
        } else {
            acc += x;
            out[i] = static_cast<float>(acc);
        }
    }
}

static F32ScanConst make_f32_const() {
    // For shift S, perm lane i maps to source lane i-S for i >= S; the low S
    // lanes are masked to zero.
    return F32ScanConst{
        _mm512_setr_epi64(0, 0, 1, 2, 3, 4, 5, 6),
        _mm512_setr_epi64(0, 0, 0, 1, 2, 3, 4, 5),
        _mm512_setr_epi64(0, 0, 0, 0, 0, 1, 2, 3),
        0xfeu, 0xfcu, 0xf0u};
}

bool avx512_scan_f32(const float *in, float *out, size_t n,
                     double base, int mode) {
    F32ScanConst c = make_f32_const();
    scan_f32_range_avx512(in, out, n, base, mode, c);
    return true;
}

bool avx512_scan_segmented_f32(const float *in, float *out, size_t n,
                                const uint8_t *flags, int mode,
                                double carryBase, bool firstRangeCarried,
                                bool implicitHead0) {
    F32ScanConst c = make_f32_const();
    size_t segStart = 0;
    bool carried = firstRangeCarried;
    bool headAt0 = implicitHead0 || (n > 0 && flags[0] != 0);
    if (headAt0) carried = false;
    auto run = [&](size_t a, size_t z, bool car) {
        scan_f32_range_avx512(in + a, out + a, z - a,
                              car ? carryBase : 0.0, mode, c);
    };
    for (size_t j = 1; j < n; ++j) {
        if (flags[j] != 0) {
            run(segStart, j, carried);
            segStart = j;
            carried = false;
        }
    }
    run(segStart, n, carried);
    return true;
}

bool avx512_scan_i64(const int64_t *in, int64_t *out, size_t n,
                     uint64_t base, int mode) {
    const __m512i idx1 = _mm512_setr_epi64(0, 0, 1, 2, 3, 4, 5, 6);
    const __m512i idx2 = _mm512_setr_epi64(0, 0, 0, 1, 2, 3, 4, 5);
    const __m512i idx4 = _mm512_setr_epi64(0, 0, 0, 0, 0, 1, 2, 3);
    const __mmask8 m1 = 0xfeu;
    const __mmask8 m2 = 0xfcu;
    const __mmask8 m4 = 0xf0u;

    uint64_t acc = base;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m512i v = _mm512_loadu_si512(reinterpret_cast<const __m512i *>(in + i));
        __m512i p = v;
        p = _mm512_add_epi64(p, _mm512_maskz_mov_epi64(m1, _mm512_permutexvar_epi64(idx1, p)));
        p = _mm512_add_epi64(p, _mm512_maskz_mov_epi64(m2, _mm512_permutexvar_epi64(idx2, p)));
        p = _mm512_add_epi64(p, _mm512_maskz_mov_epi64(m4, _mm512_permutexvar_epi64(idx4, p)));

        __m512i accv = _mm512_set1_epi64(static_cast<int64_t>(acc));
        __m512i res;
        if (mode == 0) {
            res = _mm512_add_epi64(accv, p);
        } else {
            __m512i pre = _mm512_maskz_mov_epi64(m1, _mm512_permutexvar_epi64(idx1, p));
            res = _mm512_add_epi64(accv, pre);
        }
        _mm512_storeu_si512(reinterpret_cast<__m512i *>(out + i), res);
        acc += lane7_epi64(p);
    }
    for (; i < n; ++i) {
        uint64_t x = static_cast<uint64_t>(in[i]);
        if (mode == 1) {
            out[i] = static_cast<int64_t>(acc);
            acc += x;
        } else {
            acc += x;
            out[i] = static_cast<int64_t>(acc);
        }
    }
    return true;
}

} // namespace ss
