/*
 * stable_scan.h - Deterministic, thread-count-independent stable cumulative sums.
 *
 * The component computes prefix (cumulative) sums over one-dimensional arrays
 * for three element types:
 *
 *   SS_F32 : IEEE-754 binary32 (float)
 *   SS_F64 : IEEE-754 binary64 (double)
 *   SS_I64 : signed 64-bit integers; the sum is taken modulo 2^64
 *            (bit-identical to unsigned uint64_t wraparound)
 *
 * Two output conventions are available:
 *
 *   SS_INCLUSIVE : out[i] = sum_{k=0..i} x[k]
 *   SS_EXCLUSIVE : out[i] = sum_{k=0..i-1} x[k], with out[0] = +0.0
 *
 * Guarantees (see README.md for the algorithm and the exact error analysis):
 *
 *  - Bit-identical output for every thread count / scheduling choice.  The
 *    arithmetic order is a fixed function of the input length and block size;
 *    worker threads only execute independent blocks.
 *  - Per-position error against the exact real sum of the input values,
 *    scaled by S_i = sum_{k<=i} |x[k]|:
 *        float : |err| <= 1.5e-7 * S_i
 *        double: |err| <= 5.0e-16 * S_i
 *  - Finite inputs whose true prefix sum leaves the representable range are
 *    reported as +/-Infinity at exactly those positions; later positions are
 *    again computed from the true (possibly back in range) sum.  The
 *    implementation never latches an overflow infinity.
 *  - Input NaN / Inf propagation follows the prefix rule: a position is NaN
 *    if a NaN has appeared in the input prefix or both Inf signs have
 *    appeared; it is the single seen Inf sign if only one sign appeared.
 *    Infinities produced by accumulation overflow are not input infinities.
 *  - Subnormal inputs participate at their exact value.
 *  - Segmented scans (optional byte flags) restart the accumulator at every
 *    flagged position.
 *  - in and out may point at the same memory.
 *
 * Thread safety: all scan entry points are reentrant and may be called
 * concurrently from many service threads.  Parallel calls share one process
 * wide worker pool; per-call temporary storage is released when the call
 * returns.  Callers that want fully inline execution pass threads == 1.
 *
 * This is a C ABI header; the library is implemented in C++17.
 */
#ifndef STABLE_SCAN_H
#define STABLE_SCAN_H

#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
extern "C" {
#endif

#define SS_API_VERSION_MAJOR 1
#define SS_API_VERSION_MINOR 0
#define SS_API_VERSION_PATCH 0

typedef enum ss_type {
    SS_F32 = 0,
    SS_F64 = 1,
    SS_I64 = 2
} ss_type_t;

typedef enum ss_mode {
    SS_INCLUSIVE = 0, /* out[i] contains x[i] */
    SS_EXCLUSIVE = 1 /* out[i] excludes x[i]; out[0] is positive zero */
} ss_mode_t;

/*
 * Options passed to ss_scan / ss_scan_rows.  Pass NULL for defaults.
 * All fields are copied by the call; the struct may be reused/freed after
 * the call returns.
 */
typedef struct ss_options {
    /*
     * Parallelism hint for this call:
     *   0  : use the process-global worker pool (sized by ss_set_global_threads
     *        or the SS_THREADS environment variable, else hardware concurrency)
     *   1  : run the whole pipeline on the calling thread (no pool dispatch);
     *        this is the "single core" measurement mode and the fastest path
     *        for very short arrays
     *   >1 : behave like 0 (the global pool is shared); the value is recorded
     *        for diagnostics and may be used as a per-call task cap
     */
    int32_t threads;

    /*
     * Segmented scan: if segmented != 0, flags must point to n bytes.
     * flags[i] != 0 marks position i as the first element of a new segment.
     * The flag at index 0 is implicitly treated as a segment head even if zero.
     * flags may be NULL when segmented == 0.
     */
    int32_t segmented;
    const uint8_t *flags;

    /* Reserved for future use; zero-initialize. */
    int32_t reserved[4];
} ss_options;

/*
 * Scan one array of n elements.
 *
 *   type  : element type of both in and out (out elements have the same type)
 *   mode  : inclusive or exclusive prefix
 *   in    : input array, n elements of `type`
 *   out   : output array, n elements of `type`; may alias in
 *   n     : element count; n == 0 is valid (no writes)
 *   opt   : options or NULL
 *
 * Returns 0 on success, a negative ss_error code on invalid arguments /
 * resource failure.  The function never throws across the C boundary.
 */
int ss_scan(ss_type_t type, ss_mode_t mode,
            const void *in, void *out, size_t n,
            const ss_options *opt);

/* Typed convenience wrappers (thin inline wrappers around ss_scan). */
static inline int ss_scan_f32(ss_mode_t mode, const float *in, float *out,
                              size_t n, const ss_options *opt) {
    return ss_scan(SS_F32, mode, in, out, n, opt);
}
static inline int ss_scan_f64(ss_mode_t mode, const double *in, double *out,
                             size_t n, const ss_options *opt) {
    return ss_scan(SS_F64, mode, in, out, n, opt);
}
static inline int ss_scan_i64(ss_mode_t mode, const int64_t *in, int64_t *out,
                             size_t n, const ss_options *opt) {
    return ss_scan(SS_I64, mode, in, out, n, opt);
}

/*
 * Scan `rows` independent rows of `row_len` elements each.
 *
 * The data is a flat array with element stride `stride_elems` between row
 * starts (stride_elems >= row_len; pass 0 to mean stride_elems == row_len,
 * i.e. tightly packed).  Row r starts at in  + r * stride_elems and the
 * output row r starts at out + r * stride_elems.  Each row is accumulated
 * independently; rows may be distributed across worker threads.
 *
 * Batch scans are never segmented (pass segmented == 0 in opt; flags ignored).
 * This is the entry point for the large-vocabulary sampling workload
 * (256 rows x 152,000 float32 values).
 *
 * Returns 0 on success.
 */
int ss_scan_rows(ss_type_t type, ss_mode_t mode,
                 const void *in_flat, void *out_flat,
                 size_t rows, size_t row_len, size_t stride_elems,
                 const ss_options *opt);

/*
 * Configure the process-global worker pool.  May be called once at startup
 * (or before the first parallel call); calling with n == 0 restores the
 * default (hardware concurrency, capped at 64).  n == 1 effectively makes all
 * pool-dispatched calls run inline-ish (the pool still has one worker).
 *
 * The pool is shared by all concurrent ss_scan calls; worker thread scratch
 * is bounded (64 KiB per worker) and all per-call temporary memory is freed
 * when each call returns.  ss_shutdown() joins and destroys the pool and
 * releases every worker's scratch.
 */
int ss_set_global_threads(int n);
int ss_global_threads(void);
void ss_shutdown(void);

/* Returns a static version string, e.g. "1.0.0". */
const char *ss_version(void);

/* Returns the fixed block size (elements) used by the canonical pipeline.
 * Stable across builds? It is part of the deterministic arithmetic contract
 * only insofar as output bits never depend on the thread count; the value is
 * exposed for diagnostics. */
size_t ss_block_size(ss_type_t type);

/* Error codes. */
enum ss_error {
    SS_OK = 0,
    SS_E_BAD_TYPE = -1,
    SS_E_BAD_MODE = -2,
    SS_E_NULL_PTR = -3,
    SS_E_BAD_OPT = -4,
    SS_E_ALLOC = -5,
    SS_E_INTERNAL = -6
};

#if defined(__cplusplus)
} /* extern "C" */
#endif

#endif /* STABLE_SCAN_H */
