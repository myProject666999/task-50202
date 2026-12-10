/*
 * kernels.h - internal numeric kernels for stable_scan.
 *
 * All kernels are deterministic: for a given (range length, base, mode,
 * input bits) they perform one fixed sequence of IEEE operations.  The
 * parallel layer only decides WHICH block a worker processes; it never
 * changes the arithmetic order inside a range.
 */
#ifndef SS_KERNELS_H
#define SS_KERNELS_H

#include <cstddef>
#include <cstdint>

namespace ss {

// Prefix classification state of an input prefix (see stable_scan.h semantics).
constexpr uint8_t SPEC_FINITE = 0; // no NaN and no input infinity seen
constexpr uint8_t SPEC_POS   = 1; // only +Inf seen (so far)
constexpr uint8_t SPEC_NEG   = 2; // only -Inf seen (so far)
constexpr uint8_t SPEC_NAN   = 3; // NaN seen, or both Inf signs seen

// Event mask returned by the event scanners.
constexpr uint32_t EV_NAN  = 1u << 0;
constexpr uint32_t EV_PINF = 1u << 1;
constexpr uint32_t EV_NINF = 1u << 2;

// Passed as `evt` to a range scan to ask the kernel to detect special events
// itself (used by segmented sub-ranges that have no precomputed block mask).
constexpr uint32_t EVT_AUTO = 0xffffffffu;

// Classify one raw float bit pattern.
inline uint8_t spec_state_from_bits_f32(uint32_t u) {
    uint32_t exp = (u >> 23) & 0xffu;
    uint32_t frac = u & 0x7fffffu;
    if (exp == 0xffu) {
        if (frac != 0) return SPEC_NAN;
        return (u & 0x80000000u) ? SPEC_NEG : SPEC_POS;
    }
    return SPEC_FINITE;
}
inline uint8_t spec_state_from_bits_f64(uint64_t u) {
    uint32_t exp = (uint32_t)((u >> 52) & 0x7ffull);
    uint64_t frac = u & 0x000fffffffffffffull;
    if (exp == 0x7ffu) {
        if (frac != 0) return SPEC_NAN;
        return (u & 0x8000000000000000ull) ? SPEC_NEG : SPEC_POS;
    }
    return SPEC_FINITE;
}

// Monoid combine of two prefix classification states (event-set union).
inline uint8_t combine_spec(uint8_t a, uint8_t b) {
    if (a == SPEC_NAN || b == SPEC_NAN) return SPEC_NAN;
    if ((a == SPEC_POS && b == SPEC_NEG) || (a == SPEC_NEG && b == SPEC_POS))
        return SPEC_NAN;
    if (a == SPEC_POS || b == SPEC_POS) return SPEC_POS;
    if (a == SPEC_NEG || b == SPEC_NEG) return SPEC_NEG;
    return SPEC_FINITE;
}

// State represented by a block-local event mask.
inline uint8_t spec_state_from_events(uint32_t ev) {
    if (ev & EV_NAN) return SPEC_NAN;
    bool p = (ev & EV_PINF) != 0;
    bool n = (ev & EV_NINF) != 0;
    if (p && n) return SPEC_NAN;
    if (p) return SPEC_POS;
    if (n) return SPEC_NEG;
    return SPEC_FINITE;
}

uint32_t spec_events_f32(const float *p, size_t n);
uint32_t spec_events_f64(const double *p, size_t n);

// Fast block totals.  The floating totals are accumulated in wider precision
// and are only used as cross-block bases; the per-position kernels carry the
// accuracy-critical scan.
double      reduce_sum_f32(const float *p, size_t n);   // f64 accumulation
long double reduce_sum_f64_wide(const double *p, size_t n); // 80-bit, unrolled
uint64_t    reduce_sum_i64(const int64_t *p, size_t n); // modulo 2^64

// Canonical range scans.  `base` is the wide sum of all elements before the
// range (0 for a segment head / first block).  `spec_in` is the classification
// state of that preceding prefix.  `evt` is the event mask of THIS range.
// mode: 0 = inclusive (out[i] includes in[i]), 1 = exclusive.
//
// When spec_in == SPEC_FINITE and evt == 0 the vector fast path is used;
// otherwise a scalar state-machine kernel emits the IEEE-defined special
// values while still running the wide numeric accumulation.
void scan_range_f32(const float *in, float *out, size_t n,
                    double base, int mode, uint8_t spec_in, uint32_t evt);
void scan_range_f64(const double *in, double *out, size_t n,
                    long double base, int mode, uint8_t spec_in, uint32_t evt);
void scan_range_i64(const int64_t *in, int64_t *out, size_t n,
                    uint64_t base, int mode);

// Vectorized segment-flag summary for one block.  `implicitHead0` treats
// position 0 as a segment head even when flags[0] == 0 (the first array
// position always starts the first segment).  Returns the offset of the last
// head (UINT32_MAX if none) and the total head count.
struct FlagSummary {
    uint32_t lastHead;
    uint64_t headCount;
};
FlagSummary scan_flags(const uint8_t *flags, size_t n, bool implicitHead0);

// Fused segmented f32 block scan for the all-finite common case.  The block
// is split at flagged positions internally; each run uses the fixed chunk
// prefix association.  `carryBase` is the f64 sum of the open segment before
// this block; it is used for the first run only when firstRangeCarried is
// true (position 0 of the block is not itself a head).
void scan_segmented_block_f32(const float *in, float *out, size_t n,
                              const uint8_t *flags, int mode,
                              double carryBase, bool firstRangeCarried,
                              bool implicitHead0);

// AVX-512 implementations (defined in kernels_avx512.cpp, runtime guarded).
// Returns true if the AVX-512 path handled the range.
bool avx512_scan_f32(const float *in, float *out, size_t n,
                     double base, int mode);
bool avx512_reduce_f32(const float *p, size_t n, double *sum);
bool avx512_scan_i64(const int64_t *in, int64_t *out, size_t n,
                     uint64_t base, int mode);
bool avx512_reduce_i64(const int64_t *p, size_t n, uint64_t *sum);
bool avx512_scan_segmented_f32(const float *in, float *out, size_t n,
                              const uint8_t *flags, int mode,
                              double carryBase, bool firstRangeCarried,
                              bool implicitHead0);

// CPU feature detection (cached).
bool cpu_has_avx2();
bool cpu_has_avx512();

} // namespace ss

#endif // SS_KERNELS_H
