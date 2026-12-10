/*
 * kernels.cpp - scalar + AVX2 numeric kernels with runtime dispatch.
 * AVX-512 kernels live in kernels_avx512.cpp (compiled with target attrs).
 */
#include "kernels.h"

#include <cmath>
#include <cstring>
#include <immintrin.h>

namespace ss {

bool cpu_has_avx2() {
    static const bool v = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx2") &&
               __builtin_cpu_supports("fma");
    }();
    return v;
}
bool cpu_has_avx512() {
    static const bool v = [] {
        __builtin_cpu_init();
        return __builtin_cpu_supports("avx512f") &&
               __builtin_cpu_supports("avx512dq") &&
               __builtin_cpu_supports("avx512vl");
    }();
    return v;
}

static inline uint32_t bits_f32(const float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return u;
}
static inline uint64_t bits_f64(const double x) {
    uint64_t u;
    std::memcpy(&u, &x, 8);
    return u;
}
static inline float f32_from_bits(uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static inline double f64_from_bits(uint64_t u) {
    double d;
    std::memcpy(&d, &u, 8);
    return d;
}

// ---------------------------------------------------------------------------
// Event scanners.  The common (no-special) path is a vectorized presence
// check; if any special bit pattern exists the whole block is classified
// scalar so the reported mask is exact.
// ---------------------------------------------------------------------------

// Vectorized special-presence check (common no-special path).  The exact
// event mask is always computed by the scalar classifier when needed.
#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static bool event_present_f32_avx2(const float *p, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + i));
        __m256i exp = _mm256_and_si256(_mm256_srli_epi32(u, 23),
                                        _mm256_set1_epi32(0xff));
        __m256i cmp = _mm256_cmpeq_epi32(exp, _mm256_set1_epi32(0xff));
        if (_mm256_movemask_ps(_mm256_castsi256_ps(cmp)) != 0) return true;
    }
    for (; i < n; ++i)
        if (spec_state_from_bits_f32(bits_f32(p[i])) != SPEC_FINITE) return true;
    return false;
}

__attribute__((target("avx2")))
static bool event_present_f64_avx2(const double *p, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + i));
        __m256i exp = _mm256_and_si256(_mm256_srli_epi64(u, 52),
                                        _mm256_set1_epi64x(0x7ff));
        __m256i cmp = _mm256_cmpeq_epi64(exp, _mm256_set1_epi64x(0x7ff));
        if (_mm256_movemask_pd(_mm256_castsi256_pd(cmp)) != 0) return true;
    }
    for (; i < n; ++i)
        if (spec_state_from_bits_f64(bits_f64(p[i])) != SPEC_FINITE) return true;
    return false;
}
#endif

static bool event_present_f32_scalar(const float *p, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (spec_state_from_bits_f32(bits_f32(p[i])) != SPEC_FINITE) return true;
    return false;
}
static bool event_present_f64_scalar(const double *p, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (spec_state_from_bits_f64(bits_f64(p[i])) != SPEC_FINITE) return true;
    return false;
}

uint32_t spec_events_f32(const float *p, size_t n) {
    bool any =
#if defined(__x86_64__) || defined(_M_X64)
        cpu_has_avx2() ? event_present_f32_avx2(p, n) :
#endif
        event_present_f32_scalar(p, n);
    if (!any) return 0;
    uint32_t ev = 0;
    for (size_t j = 0; j < n; ++j) {
        switch (spec_state_from_bits_f32(bits_f32(p[j]))) {
            case SPEC_NAN: ev |= EV_NAN; break;
            case SPEC_POS: ev |= EV_PINF; break;
            case SPEC_NEG: ev |= EV_NINF; break;
            default: break;
        }
    }
    return ev;
}

uint32_t spec_events_f64(const double *p, size_t n) {
    bool any =
#if defined(__x86_64__) || defined(_M_X64)
        cpu_has_avx2() ? event_present_f64_avx2(p, n) :
#endif
        event_present_f64_scalar(p, n);
    if (!any) return 0;
    uint32_t ev = 0;
    for (size_t j = 0; j < n; ++j) {
        switch (spec_state_from_bits_f64(bits_f64(p[j]))) {
            case SPEC_NAN: ev |= EV_NAN; break;
            case SPEC_POS: ev |= EV_PINF; break;
            case SPEC_NEG: ev |= EV_NINF; break;
            default: break;
        }
    }
    return ev;
}

// ---------------------------------------------------------------------------
// Block totals (cross-block bases).  Accuracy here only needs to be far inside
// the output tolerance; the per-position scan kernels do the accuracy-critical
// work.  The f64 total uses 80-bit long double so extreme finite blocks cannot
// overflow the base machinery and cancellation stays exact-ish.
// ---------------------------------------------------------------------------

__attribute__((target("avx2")))
static double reduce_f32_avx2(const float *p, size_t n) {
    size_t i = 0;
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
    for (; i + 16 <= n; i += 16) {
        a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_loadu_ps(p + i + 0)));
        a1 = _mm256_add_pd(a1, _mm256_cvtps_pd(_mm_loadu_ps(p + i + 4)));
        a2 = _mm256_add_pd(a2, _mm256_cvtps_pd(_mm_loadu_ps(p + i + 8)));
        a3 = _mm256_add_pd(a3, _mm256_cvtps_pd(_mm_loadu_ps(p + i + 12)));
    }
    __m256d s = _mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3));
    __m128d lo = _mm256_castpd256_pd128(s);
    __m128d hi = _mm256_extractf128_pd(s, 1);
    __m128d t = _mm_add_pd(lo, hi);
    t = _mm_add_sd(t, _mm_unpackhi_pd(t, t));
    double sum = _mm_cvtsd_f64(t);
    for (; i < n; ++i) sum += static_cast<double>(p[i]);
    return sum;
}

double reduce_sum_f32(const float *p, size_t n) {
    if (n == 0) return 0.0;
    if (cpu_has_avx512()) {
        double s = 0.0;
        if (avx512_reduce_f32(p, n, &s)) return s;
    }
    if (cpu_has_avx2()) return reduce_f32_avx2(p, n);
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) s += static_cast<double>(p[i]);
    return s;
}

long double reduce_sum_f64_wide(const double *p, size_t n) {
    long double s0 = 0.0L, s1 = 0.0L, s2 = 0.0L, s3 = 0.0L;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += static_cast<long double>(p[i + 0]);
        s1 += static_cast<long double>(p[i + 1]);
        s2 += static_cast<long double>(p[i + 2]);
        s3 += static_cast<long double>(p[i + 3]);
    }
    long double s = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) s += static_cast<long double>(p[i]);
    return s;
}

__attribute__((target("avx2")))
static uint64_t reduce_i64_avx2(const int64_t *p, size_t n) {
    size_t i = 0;
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
    for (; i + 8 <= n; i += 8) {
        a0 = _mm256_add_epi64(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + i)));
        a1 = _mm256_add_epi64(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + i + 4)));
    }
    __m256i s = _mm256_add_epi64(a0, a1);
    __m128i lo = _mm256_castsi256_si128(s);
    __m128i hi = _mm256_extracti128_si256(s, 1);
    __m128i t = _mm_add_epi64(lo, hi);
    t = _mm_add_epi64(t, _mm_unpackhi_epi64(t, t));
    uint64_t sum;
    std::memcpy(&sum, &t, 8);
    for (; i < n; ++i) sum += static_cast<uint64_t>(p[i]);
    return sum;
}

uint64_t reduce_sum_i64(const int64_t *p, size_t n) {
    if (n == 0) return 0;
    if (cpu_has_avx512()) {
        uint64_t s = 0;
        if (avx512_reduce_i64(p, n, &s)) return s;
    }
    if (cpu_has_avx2()) return reduce_i64_avx2(p, n);
    uint64_t s = 0;
    for (size_t i = 0; i < n; ++i) s += static_cast<uint64_t>(p[i]);
    return s;
}

// ---------------------------------------------------------------------------
// Special-value emission.  `num` is the numeric result of the wide chain;
// when the prefix state is special the canonical IEEE bit pattern is used.
// ---------------------------------------------------------------------------

static inline float emit_f32(uint8_t st, float num) {
    switch (st) {
        case SPEC_POS: return f32_from_bits(0x7f800000u);
        case SPEC_NEG: return f32_from_bits(0xff800000u);
        case SPEC_NAN: return f32_from_bits(0x7fc00000u);
        default: return num;
    }
}
static inline double emit_f64(uint8_t st, double num) {
    switch (st) {
        case SPEC_POS: return f64_from_bits(0x7ff0000000000000ull);
        case SPEC_NEG: return f64_from_bits(0xfff0000000000000ull);
        case SPEC_NAN: return f64_from_bits(0x7ff8000000000000ull);
        default: return num;
    }
}

// ---------------------------------------------------------------------------
// f32 range scan: AVX2 chunk prefix, f64-wide accumulator.
// ---------------------------------------------------------------------------

__attribute__((target("avx2")))
static void scan_f32_avx2(const float *in, float *out, size_t n,
                          double base, int mode) {
    double acc = base;
    size_t i = 0;
    const __m256d zero = _mm256_setzero_pd();
    for (; i + 4 <= n; i += 4) {
        __m256d v = _mm256_cvtps_pd(_mm_loadu_ps(in + i));
        // Hillis-Steele prefix over 4 f64 lanes with fixed association.
        __m256d p = v;
        {
            // shift right 1: [0, p0, p1, p2]
            __m256d perm = _mm256_permute4x64_pd(p, 0x90);
            __m256d sh = _mm256_blend_pd(zero, perm, 0b1110);
            p = _mm256_add_pd(p, sh);
        }
        {
            // shift right 2: [0, 0, p0, p1]
            __m256d perm = _mm256_permute4x64_pd(p, 0x40);
            __m256d sh = _mm256_blend_pd(zero, perm, 0b1100);
            p = _mm256_add_pd(p, sh);
        }
        __m256d accv = _mm256_set1_pd(acc);
        __m256d res;
        if (mode == 0) {
            res = _mm256_add_pd(accv, p);
        } else {
            // exclusive: lane l gets acc + prefix of lanes [0, l-1] = shift1(p)
            __m256d perm = _mm256_permute4x64_pd(p, 0x90);
            __m256d pre = _mm256_blend_pd(zero, perm, 0b1110);
            res = _mm256_add_pd(accv, pre);
        }
        _mm_storeu_ps(out + i, _mm256_cvtpd_ps(res));
        __m128d hi = _mm256_extractf128_pd(p, 1);
        acc += _mm_cvtsd_f64(_mm_unpackhi_pd(hi, hi));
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

// Scalar state-machine kernel for ranges containing (or preceded by) special
// IEEE values.  The wide chain still runs so numeric positions before the
// first special are computed with the same precision policy.
static void scan_f32_spec(const float *in, float *out, size_t n,
                          double base, int mode, uint8_t spec_in) {
    double acc = base;
    uint8_t st = spec_in;
    for (size_t i = 0; i < n; ++i) {
        uint8_t xs = spec_state_from_bits_f32(bits_f32(in[i]));
        if (mode == 1) out[i] = emit_f32(st, static_cast<float>(acc));
        st = combine_spec(st, xs);
        acc += static_cast<double>(in[i]);
        if (mode == 0) out[i] = emit_f32(st, static_cast<float>(acc));
    }
}

void scan_range_f32(const float *in, float *out, size_t n,
                    double base, int mode, uint8_t spec_in, uint32_t evt) {
    if (n == 0) return;
    if (evt == EVT_AUTO) evt = spec_events_f32(in, n);
    if (spec_in == SPEC_FINITE && evt == 0) {
        if (cpu_has_avx512() && avx512_scan_f32(in, out, n, base, mode)) return;
        if (cpu_has_avx2()) {
            scan_f32_avx2(in, out, n, base, mode);
            return;
        }
        // Scalar numeric-only path (same order as the AVX2 tail chain).
        double acc = base;
        for (size_t i = 0; i < n; ++i) {
            double x = static_cast<double>(in[i]);
            if (mode == 1) { out[i] = static_cast<float>(acc); acc += x; }
            else { acc += x; out[i] = static_cast<float>(acc); }
        }
        return;
    }
    scan_f32_spec(in, out, n, base, mode, spec_in);
}

// ---------------------------------------------------------------------------
// f64 range scan: 80-bit long double canonical chain.  This gives ~64-bit
// mantissa accumulation (error far inside 5e-16) and a range up to ~1e4932,
// so finite inputs that overflow binary64 along the way still recover.
// ---------------------------------------------------------------------------

static void scan_f64_ld_fast(const double *in, double *out, size_t n,
                             long double base, int mode) {
    long double acc = base;
    if (mode == 0) {
        for (size_t i = 0; i < n; ++i) {
            acc += static_cast<long double>(in[i]);
            out[i] = static_cast<double>(acc);
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            out[i] = static_cast<double>(acc);
            acc += static_cast<long double>(in[i]);
        }
    }
}

static void scan_f64_spec(const double *in, double *out, size_t n,
                          long double base, int mode, uint8_t spec_in) {
    long double acc = base;
    uint8_t st = spec_in;
    for (size_t i = 0; i < n; ++i) {
        uint8_t xs = spec_state_from_bits_f64(bits_f64(in[i]));
        if (mode == 1) out[i] = emit_f64(st, static_cast<double>(acc));
        st = combine_spec(st, xs);
        acc += static_cast<long double>(in[i]);
        if (mode == 0) out[i] = emit_f64(st, static_cast<double>(acc));
    }
}

void scan_range_f64(const double *in, double *out, size_t n,
                    long double base, int mode, uint8_t spec_in, uint32_t evt) {
    if (n == 0) return;
    if (evt == EVT_AUTO) evt = spec_events_f64(in, n);
    if (spec_in == SPEC_FINITE && evt == 0) {
        scan_f64_ld_fast(in, out, n, base, mode);
    } else {
        scan_f64_spec(in, out, n, base, mode, spec_in);
    }
}

// ---------------------------------------------------------------------------
// i64 range scan: modulo 2^64 is associative/commutative, so any fixed order
// yields identical bits; AVX2 chunk prefix is used for speed.
// ---------------------------------------------------------------------------

__attribute__((target("avx2")))
static void scan_i64_avx2(const int64_t *in, int64_t *out, size_t n,
                           uint64_t base, int mode) {
    uint64_t acc = base;
    size_t i = 0;
    const __m256i zero = _mm256_setzero_si256();
    for (; i + 4 <= n; i += 4) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(in + i));
        // Hillis-Steele prefix over 4 lanes with a fixed association.
        __m256i p = v;
        {
            // shift right 1 lane: perm = [v0, v0, v1, v2], zero lane 0.
            __m256i perm = _mm256_permute4x64_epi64(p, 0x90);
            __m256i sh = _mm256_blend_epi32(zero, perm, 0b11111100);
            p = _mm256_add_epi64(p, sh);
        }
        {
            // shift right 2 lanes: perm = [p0, p0, p0, p1], zero lanes 0,1.
            __m256i perm = _mm256_permute4x64_epi64(p, 0x40);
            __m256i sh = _mm256_blend_epi32(zero, perm, 0b11110000);
            p = _mm256_add_epi64(p, sh);
        }
        __m256i accv = _mm256_set1_epi64x(static_cast<int64_t>(acc));
        __m256i res;
        if (mode == 0) {
            res = _mm256_add_epi64(accv, p);
        } else {
            __m256i perm = _mm256_permute4x64_epi64(p, 0x90);
            __m256i pre = _mm256_blend_epi32(zero, perm, 0b11111100);
            res = _mm256_add_epi64(accv, pre);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(out + i), res);
        uint64_t ptot;
        __m128i hi = _mm256_extracti128_si256(p, 1);
        std::memcpy(&ptot, reinterpret_cast<char *>(&hi) + 8, 8);
        acc += ptot;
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
}

void scan_range_i64(const int64_t *in, int64_t *out, size_t n,
                     uint64_t base, int mode) {
    if (n == 0) return;
    if (cpu_has_avx512() && avx512_scan_i64(in, out, n, base, mode)) return;
    if (cpu_has_avx2()) {
        scan_i64_avx2(in, out, n, base, mode);
        return;
    }
    uint64_t acc = base;
    for (size_t i = 0; i < n; ++i) {
        uint64_t x = static_cast<uint64_t>(in[i]);
        if (mode == 1) { out[i] = static_cast<int64_t>(acc); acc += x; }
        else { acc += x; out[i] = static_cast<int64_t>(acc); }
    }
}

// ---------------------------------------------------------------------------
// Segment flag summary + fused segmented f32 block (all-finite fast path).
// ---------------------------------------------------------------------------

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx2")))
static FlagSummary scan_flags_avx2(const uint8_t *flags, size_t n) {
    uint64_t count = 0;
    uint32_t last = 0xffffffffu;
    size_t i = 0;
    const __m256i zero = _mm256_setzero_si256();
    for (; i + 32 <= n; i += 32) {
        __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(flags + i));
        __m256i eq = _mm256_cmpeq_epi8(v, zero);
        unsigned eqm = static_cast<unsigned>(_mm256_movemask_epi8(eq));
        unsigned nz = (~eqm) & 0xffffffffu;
        if (nz) {
            count += static_cast<uint64_t>(__builtin_popcount(nz));
            last = static_cast<uint32_t>(i + 31 - __builtin_clz(nz));
        }
    }
    for (; i < n; ++i) {
        if (flags[i] != 0) { ++count; last = static_cast<uint32_t>(i); }
    }
    return {last, count};
}
#endif

FlagSummary scan_flags(const uint8_t *flags, size_t n, bool implicitHead0) {
    FlagSummary fs{0xffffffffu, 0};
#if defined(__x86_64__) || defined(_M_X64)
    if (cpu_has_avx2()) fs = scan_flags_avx2(flags, n);
    else
#endif
    {
        for (size_t i = 0; i < n; ++i)
            if (flags[i] != 0) { ++fs.headCount; fs.lastHead = static_cast<uint32_t>(i); }
    }
    if (implicitHead0 && n > 0 && flags[0] == 0) {
        ++fs.headCount; // position 0 starts the first segment
        if (fs.lastHead == 0xffffffffu) fs.lastHead = 0;
    }
    return fs;
}

// Enumerate flag-delimited runs of one block.  Callback signature:
//   emit(a, z, carried)  where [a,z) is the run and `carried` says whether
//   its initial accumulator is the cross-block carry (only the first run).
template <class F>
static void for_each_segment_run(const uint8_t *flags, size_t n,
                                 bool implicitHead0, bool firstRangeCarried,
                                 F &&emit) {
    size_t segStart = 0;
    bool carried = firstRangeCarried;
    bool headAt0 = implicitHead0 || (n > 0 && flags[0] != 0);
    if (headAt0) carried = false;
    for (size_t j = 1; j < n; ++j) {
        if (flags[j] != 0) {
            emit(segStart, j, carried);
            segStart = j;
            carried = false;
        }
    }
    emit(segStart, n, carried);
}

void scan_segmented_block_f32(const float *in, float *out, size_t n,
                             const uint8_t *flags, int mode,
                             double carryBase, bool firstRangeCarried,
                             bool implicitHead0) {
    if (n == 0) return;
    if (cpu_has_avx512() &&
        avx512_scan_segmented_f32(in, out, n, flags, mode, carryBase,
                                 firstRangeCarried, implicitHead0))
        return;
    if (cpu_has_avx2()) {
        for_each_segment_run(flags, n, implicitHead0, firstRangeCarried,
            [&](size_t a, size_t z, bool carried) {
                scan_f32_avx2(in + a, out + a, z - a,
                               carried ? carryBase : 0.0, mode);
            });
        return;
    }
    for_each_segment_run(flags, n, implicitHead0, firstRangeCarried,
        [&](size_t a, size_t z, bool carried) {
            double acc = carried ? carryBase : 0.0;
            for (size_t i = a; i < z; ++i) {
                double x = static_cast<double>(in[i]);
                if (mode == 1) { out[i] = static_cast<float>(acc); acc += x; }
                else { acc += x; out[i] = static_cast<float>(acc); }
            }
        });
}

} // namespace ss
