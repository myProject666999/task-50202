/*
 * stable_scan.cpp - deterministic stable cumulative-sum component.
 *
 * Architecture
 * ------------
 * Every scan is executed by one fixed, thread-count-independent blocked
 * pipeline (block size BLOCK elements):
 *
 *   Phase 1 (parallel over blocks): each block reduces its input to a small
 *   canonical block total and classifies special input events.  For segmented
 *   scans it additionally records the last segment head inside the block and
 *   the summary of the segment open at the block end.
 *
 *   Phase 2 (caller thread, O(number of blocks)): a deterministic sequential
 *   sweep turns block totals into per-block bases (the exact-ish wide sum of
 *   all preceding blocks / the carried segment state) and propagates the
 *   IEEE special-value prefix state.
 *
 *   Phase 3 (parallel over blocks): each block runs the canonical range scan
 *   over its elements starting from its fixed base, writing the final output.
 *   The arithmetic association inside a range is fixed (see kernels.cpp);
 *   worker threads only execute disjoint ranges.  Hence output bits are
 *   identical for 1, 2, 12 or 16 threads.
 *
 * Input/output aliasing is safe because Phase 1 only reads the input and
 * Phase 3 reads each element before writing it at the same address.
 */
#include "stable_scan.h"
#include "kernels.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace ss {

static constexpr size_t BLOCK = 4096;

// Per-block metadata.  Kept compact; total metadata for a 1e8-element call
// is well under 1 MiB even for the f64 (long-double base) path.
struct BlockInfo {
    uint32_t evt;        // ordinary: block event mask; segmented: suffix event mask
    int32_t  lastHead;   // segmented: offset of last flag in block (-1 if none)
    uint8_t  tailSpec;   // segmented: state of final open segment at block end
    uint8_t  carrySpec;  // sweep result: special state before the block's first range
    uint8_t  pad[2];
};

// ---------------------------------------------------------------------------
// Shared worker pool.  Tasks are POD descriptors; run_all blocks until every
// task of the phase has completed.  The pool is process-global and shared by
// all concurrent calls; per-call state lives on the caller's stack/heap and
// is released when the call returns.
// ---------------------------------------------------------------------------

struct Task {
    void (*fn)(void *ctx, uint32_t id);
    void *ctx;
    uint32_t id;
    std::atomic<uint32_t> *remaining;
};

class Pool {
public:
    Pool() = default;
    ~Pool() { shutdown(); }

    void ensure(size_t n) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (stop_) return;
        if (workers_.empty()) {
            n = std::max<size_t>(1, std::min<size_t>(n, 256));
            wanted_ = n;
            workers_.reserve(n);
            for (size_t i = 0; i < n; ++i)
                workers_.emplace_back([this] { workerLoop(); });
        } else if (n > workers_.size()) {
            for (size_t i = workers_.size(); i < n; ++i)
                workers_.emplace_back([this] { workerLoop(); });
        }
    }

    size_t size() {
        std::lock_guard<std::mutex> lk(mtx_);
        return workers_.size();
    }

    void runAll(void *ctx, void (*fn)(void *, uint32_t), size_t count) {
        if (count == 0) return;
        std::atomic<uint32_t> remaining(static_cast<uint32_t>(count));
        {
            std::lock_guard<std::mutex> lk(mtx_);
            for (uint32_t id = 0; id < count; ++id)
                queue_.push_back(Task{fn, ctx, id, &remaining});
            cv_.notify_all();
        }
        // The submitting thread also drains the shared queue: this avoids
        // condvar wake-up latency for small phases and lets many concurrent
        // callers share the pool fairly.  Tasks are independent and never
        // block on another pool phase, so draining arbitrary tasks (including
        // those belonging to other calls) cannot deadlock.
        for (;;) {
            if (remaining.load(std::memory_order_acquire) == 0) return;
            Task t{};
            bool got = false;
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (!queue_.empty()) {
                    t = queue_.front();
                    queue_.pop_front();
                    got = true;
                }
            }
            if (got) {
                t.fn(t.ctx, t.id);
                completeTask(t);
            } else {
                // Queue empty: the phase's tasks are in flight on workers.
                std::unique_lock<std::mutex> lk(doneMtx_);
                doneCv_.wait(lk, [&] {
                    return remaining.load(std::memory_order_acquire) == 0;
                });
                return;
            }
        }
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            if (stop_) return;
            stop_ = true;
            cv_.notify_all();
        }
        for (auto &t : workers_)
            if (t.joinable()) t.join();
        workers_.clear();
        std::lock_guard<std::mutex> lk(mtx_);
        queue_.clear();
    }

private:
    void workerLoop() {
        for (;;) {
            Task t{};
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) return;
                t = queue_.front();
                queue_.pop_front();
            }
            t.fn(t.ctx, t.id);
            completeTask(t);
        }
    }

    void completeTask(Task &t) {
        if (t.remaining->fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lk(doneMtx_);
            doneCv_.notify_all();
        }
    }

    std::mutex mtx_;
    std::condition_variable cv_;
    std::deque<Task> queue_;
    std::vector<std::thread> workers_;
    bool stop_ = false;
    size_t wanted_ = 1;

    std::mutex doneMtx_;
    std::condition_variable doneCv_;
};

static Pool &globalPool() {
    static Pool p; // destroyed at exit; ~Pool() calls shutdown()
    return p;
}

static int defaultThreads() {
    const char *e = std::getenv("SS_THREADS");
    if (e && *e) {
        int v = std::atoi(e);
        if (v >= 1) return std::min(v, 256);
    }
    unsigned h = std::thread::hardware_concurrency();
    return h ? static_cast<int>(std::min<unsigned>(h, 64)) : 1;
}

// ---------------------------------------------------------------------------
// Per-call pipeline.  One template instantiation per element type.
// ---------------------------------------------------------------------------

struct Pipeline {
    ss_type_t type;
    ss_mode_t mode;
    const void *in;
    void *out;
    size_t n;
    bool segmented;
    const uint8_t *flags;
    size_t nb;
    int threads; // effective parallelism hint (1 = inline)

    std::vector<double>    baseF;
    std::vector<long double> baseD;
    std::vector<uint64_t>  baseI;
    std::vector<BlockInfo> info;
    std::vector<uint32_t>  wholeEvt; // segmented: event mask of the whole block

    std::atomic<uint64_t> headsTotal{0}; // segmented: total segment heads (incl. implicit 0)

    int rc = SS_OK;

    Pipeline(ss_type_t t, ss_mode_t m, const void *i, void *o, size_t n_,
             bool seg, const uint8_t *fl, int th)
        : type(t), mode(m), in(i), out(o), n(n_), segmented(seg),
          flags(fl), nb((n_ + BLOCK - 1) / BLOCK), threads(th) {
        info.resize(nb);
        wholeEvt.resize(nb, 0);
        if (t == SS_F32) baseF.resize(nb);
        else if (t == SS_F64) baseD.resize(nb);
        else baseI.resize(nb);
        for (auto &bi : info) { bi.evt = 0; bi.lastHead = -1;
                               bi.tailSpec = SPEC_FINITE; bi.carrySpec = SPEC_FINITE; }
    }

    size_t blockL(size_t b) const { return b * BLOCK; }
    size_t blockR(size_t b) const { return std::min(n, (b + 1) * BLOCK); }

    // ---- Phase 1 ----------------------------------------------------------

    void phase1Ordinary(uint32_t b) {
        size_t L = blockL(b), R = blockR(b), len = R - L;
        if (type == SS_F32) {
            const float *p = static_cast<const float *>(in) + L;
            baseF[b] = reduce_sum_f32(p, len);
            info[b].evt = spec_events_f32(p, len);
        } else if (type == SS_F64) {
            const double *p = static_cast<const double *>(in) + L;
            baseD[b] = reduce_sum_f64_wide(p, len);
            info[b].evt = spec_events_f64(p, len);
        } else {
            const int64_t *p = static_cast<const int64_t *>(in) + L;
            baseI[b] = reduce_sum_i64(p, len);
            info[b].evt = 0;
        }
    }

    void phase1Segmented(uint32_t b) {
        size_t L = blockL(b), R = blockR(b), len = R - L;
        bool implicit0 = (b == 0);
        FlagSummary fs = scan_flags(flags + L, len, implicit0);
        info[b].lastHead = (fs.lastHead == 0xffffffffu) ? -1 : (int32_t)fs.lastHead;
        headsTotal.fetch_add(fs.headCount, std::memory_order_relaxed);

        // One whole-block event scan feeds both the Phase-3 fast decision and
        // the no-head / head-at-start tail classification.
        if (type == SS_F32)
            wholeEvt[b] = spec_events_f32(static_cast<const float *>(in) + L, len);
        else if (type == SS_F64)
            wholeEvt[b] = spec_events_f64(static_cast<const double *>(in) + L, len);
        info[b].evt = wholeEvt[b];
        uint8_t wholeSpec = (type == SS_I64)
                                ? SPEC_FINITE
                                : spec_state_from_events(wholeEvt[b]);

        if (info[b].lastHead <= 0) {
            // No head inside the block, or a head exactly at its first
            // position: the segment open at block end is the whole block.
            if (type == SS_F32)
                baseF[b] = reduce_sum_f32(static_cast<const float *>(in) + L, len);
            else if (type == SS_F64)
                baseD[b] = reduce_sum_f64_wide(static_cast<const double *>(in) + L, len);
            else
                baseI[b] = reduce_sum_i64(static_cast<const int64_t *>(in) + L, len);
            info[b].tailSpec = wholeSpec;
        } else {
            // The final segment starts at the last flagged offset; its summary
            // is what the sweep carries into the next block.
            size_t s = L + static_cast<size_t>(info[b].lastHead);
            size_t slen = R - s;
            if (type == SS_F32) {
                const float *p = static_cast<const float *>(in) + s;
                baseF[b] = reduce_sum_f32(p, slen);
                info[b].tailSpec =
                    spec_state_from_events(spec_events_f32(p, slen));
            } else if (type == SS_F64) {
                const double *p = static_cast<const double *>(in) + s;
                baseD[b] = reduce_sum_f64_wide(p, slen);
                info[b].tailSpec =
                    spec_state_from_events(spec_events_f64(p, slen));
            } else {
                baseI[b] = reduce_sum_i64(static_cast<const int64_t *>(in) + s, slen);
                info[b].tailSpec = SPEC_FINITE;
            }
        }
    }

    void phase1(uint32_t b) {
        if (segmented) phase1Segmented(b);
        else phase1Ordinary(b);
    }

    // ---- Phase 2: deterministic block-base sweep --------------------------

    void sweepOrdinary() {
        uint8_t spec = SPEC_FINITE;
        if (type == SS_F32) {
            double acc = 0.0;
            for (size_t b = 0; b < nb; ++b) {
                double mb = baseF[b];
                info[b].carrySpec = spec;
                baseF[b] = acc;
                acc += mb;
                spec = combine_spec(spec, spec_state_from_events(info[b].evt));
            }
        } else if (type == SS_F64) {
            // Neumaier-compensated sweep in 80-bit precision so the cross
            // block base stays far inside the 5e-16 budget.
            long double s = 0.0L, e = 0.0L;
            for (size_t b = 0; b < nb; ++b) {
                long double mb = baseD[b];
                info[b].carrySpec = spec;
                baseD[b] = s + e;
                long double t = s + mb;
                if (fabsl(s) >= fabsl(mb)) e += (s - t) + mb;
                else                          e += (mb - t) + s;
                s = t;
                spec = combine_spec(spec, spec_state_from_events(info[b].evt));
            }
        } else {
            uint64_t acc = 0;
            for (size_t b = 0; b < nb; ++b) {
                uint64_t mb = baseI[b];
                info[b].carrySpec = SPEC_FINITE;
                baseI[b] = acc;
                acc += mb; // modulo 2^64
            }
        }
    }

    void sweepSegmented() {
        if (type == SS_F32) {
            double carry = 0.0;
            uint8_t carrySpec = SPEC_FINITE;
            for (size_t b = 0; b < nb; ++b) {
                double mb = baseF[b];
                info[b].carrySpec = carrySpec;
                baseF[b] = carry;
                if (info[b].lastHead >= 0) {
                    carry = mb; // final segment starts inside this block
                    carrySpec = info[b].tailSpec;
                } else {
                    carry += mb;
                    carrySpec = combine_spec(carrySpec, info[b].tailSpec);
                }
            }
        } else if (type == SS_F64) {
            long double cs = 0.0L, ce = 0.0L;
            uint8_t carrySpec = SPEC_FINITE;
            for (size_t b = 0; b < nb; ++b) {
                long double mb = baseD[b];
                info[b].carrySpec = carrySpec;
                baseD[b] = cs + ce;
                if (info[b].lastHead >= 0) {
                    cs = mb;
                    ce = 0.0L;
                    carrySpec = info[b].tailSpec;
                } else {
                    long double t = cs + mb;
                    if (fabsl(cs) >= fabsl(mb)) ce += (cs - t) + mb;
                    else                          ce += (mb - t) + cs;
                    cs = t;
                    carrySpec = combine_spec(carrySpec, info[b].tailSpec);
                }
            }
        } else {
            uint64_t carry = 0;
            for (size_t b = 0; b < nb; ++b) {
                uint64_t mb = baseI[b];
                info[b].carrySpec = SPEC_FINITE;
                baseI[b] = carry;
                if (info[b].lastHead >= 0) carry = mb;
                else carry += mb;
            }
        }
    }

    void sweep() {
        if (segmented) sweepSegmented();
        else sweepOrdinary();
    }

    // ---- Phase 3 -----------------------------------------------------------

    void scanSubRangeF32(size_t a, size_t z, double base,
                         uint8_t specIn, uint32_t evt) {
        scan_range_f32(static_cast<const float *>(in) + a,
                        static_cast<float *>(out) + a, z - a,
                        base, static_cast<int>(mode), specIn, evt);
    }
    void scanSubRangeF64(size_t a, size_t z, long double base,
                         uint8_t specIn, uint32_t evt) {
        scan_range_f64(static_cast<const double *>(in) + a,
                        static_cast<double *>(out) + a, z - a,
                        base, static_cast<int>(mode), specIn, evt);
    }
    void scanSubRangeI64(size_t a, size_t z, uint64_t base) {
        scan_range_i64(static_cast<const int64_t *>(in) + a,
                        static_cast<int64_t *>(out) + a, z - a,
                        base, static_cast<int>(mode));
    }

    // Extreme "every position is its own segment": each output is just the
    // single input element (inclusive) or positive zero (exclusive).  A plain
    // copy / zero fill is bit-exact for every type and all IEEE patterns.
    void phase3AllHeads(uint32_t b) {
        size_t L = blockL(b), R = blockR(b), len = R - L;
        size_t esz = (type == SS_F32) ? 4u : 8u;
        if (mode == SS_EXCLUSIVE) {
            std::memset(static_cast<char *>(out) + L * esz, 0, len * esz);
            return;
        }
        void *dst = static_cast<char *>(out) + L * esz;
        const void *src = static_cast<const char *>(in) + L * esz;
        if (dst != src) std::memcpy(dst, src, len * esz);
    }

    void phase3Ordinary(uint32_t b) {
        size_t L = blockL(b), R = blockR(b);
        if (type == SS_F32)
            scan_range_f32(static_cast<const float *>(in) + L,
                            static_cast<float *>(out) + L, R - L,
                            baseF[b], mode, info[b].carrySpec, info[b].evt);
        else if (type == SS_F64)
            scan_range_f64(static_cast<const double *>(in) + L,
                            static_cast<double *>(out) + L, R - L,
                            baseD[b], mode, info[b].carrySpec, info[b].evt);
        else
            scan_range_i64(static_cast<const int64_t *>(in) + L,
                            static_cast<int64_t *>(out) + L, R - L,
                            baseI[b], mode);
    }

    void phase3Segmented(uint32_t b) {
        // With exactly one segment the segmented sweep produced the same
        // bases/state as the ordinary pipeline; use that kernel directly.
        if (headsTotal.load(std::memory_order_acquire) == 1) {
            phase3Ordinary(b);
            return;
        }
        size_t L = blockL(b), R = blockR(b);
        bool lIsHead = (b == 0) || (flags[L] != 0);
        bool firstCarried = !lIsHead; // first sub-range continues prior segment

        // Common all-finite f32 case: one fused block kernel walks the flag
        // runs internally, building SIMD constants once per block instead of
        // dispatching a kernel per segment.
        bool blockNumeric = (type == SS_I64) ||
                             (wholeEvt[b] == 0 &&
                              info[b].carrySpec == SPEC_FINITE);
        if (type == SS_F32 && blockNumeric) {
            scan_segmented_block_f32(
                static_cast<const float *>(in) + L,
                static_cast<float *>(out) + L, R - L, flags + L,
                static_cast<int>(mode), baseF[b], firstCarried, b == 0);
            return;
        }

        size_t segStart = L;
        bool carried = firstCarried;

        auto emit = [&](size_t a, size_t z, bool isCarried) {
            if (z <= a) return;
            uint8_t spec = isCarried ? info[b].carrySpec : SPEC_FINITE;
            uint32_t evt = blockNumeric ? 0u : EVT_AUTO;
            if (type == SS_F32) {
                scanSubRangeF32(a, z, isCarried ? baseF[b] : 0.0, spec, evt);
            } else if (type == SS_F64) {
                scanSubRangeF64(a, z, isCarried ? baseD[b] : 0.0L, spec, evt);
            } else {
                scanSubRangeI64(a, z, isCarried ? baseI[b] : 0);
            }
        };

        for (size_t j = L + 1; j < R; ++j) {
            if (flags[j] != 0) {
                emit(segStart, j, segStart == L && carried);
                segStart = j;
                carried = false;
            }
        }
        emit(segStart, R, segStart == L && carried);
    }

    void phase3(uint32_t b) {
        if (!segmented) {
            phase3Ordinary(b);
        } else if (headsTotal.load(std::memory_order_acquire) == n) {
            phase3AllHeads(b);
        } else {
            phase3Segmented(b);
        }
    }

    // ---- Execution modes --------------------------------------------------

    static bool phaseTimingEnabled() {
        static const bool on = [] {
            const char *e = std::getenv("SS_PHASE_TIME");
            return e != nullptr && *e != '\0';
        }();
        return on;
    }

    void runInline() {
        auto t0 = std::chrono::steady_clock::now();
        for (uint32_t b = 0; b < nb; ++b) phase1(b);
        auto t1 = std::chrono::steady_clock::now();
        sweep();
        auto t2 = std::chrono::steady_clock::now();
        for (uint32_t b = 0; b < nb; ++b) phase3(b);
        auto t3 = std::chrono::steady_clock::now();
        if (phaseTimingEnabled()) {
            auto ms = [](auto a, auto b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            std::fprintf(stderr,
                "[phase n=%zu seg=%d heads=%llu] p1=%.1f sweep=%.2f p3=%.1f total=%.1f\n",
                n, (int)segmented, (unsigned long long)headsTotal.load(),
                ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t0, t3));
        }
    }

    static void task1(void *ctx, uint32_t id) {
        static_cast<Pipeline *>(ctx)->phase1(id);
    }
    static void task3(void *ctx, uint32_t id) {
        static_cast<Pipeline *>(ctx)->phase3(id);
    }

    void runParallel(Pool &pool) {
        auto t0 = std::chrono::steady_clock::now();
        pool.runAll(this, &Pipeline::task1, nb);
        auto t1 = std::chrono::steady_clock::now();
        sweep();
        auto t2 = std::chrono::steady_clock::now();
        pool.runAll(this, &Pipeline::task3, nb);
        auto t3 = std::chrono::steady_clock::now();
        if (phaseTimingEnabled()) {
            auto ms = [](auto a, auto b) {
                return std::chrono::duration<double, std::milli>(b - a).count();
            };
            std::fprintf(stderr,
                "[pphase n=%zu seg=%d] p1par=%.1f sweep=%.2f p3par=%.1f total=%.1f\n",
                n, (int)segmented, ms(t0, t1), ms(t1, t2), ms(t2, t3), ms(t0, t3));
        }
    }

    int execute() {
        if (n == 0) return SS_OK;
        bool usePool = (threads != 1) && nb >= 4;
        if (usePool) {
            Pool &pool = globalPool();
            pool.ensure(static_cast<size_t>(threads > 1 ? threads : defaultThreads()));
            runParallel(pool);
        } else {
            runInline();
        }
        return rc;
    }
};

// ---------------------------------------------------------------------------
// Batch rows: parallelism across rows (no nested pool dispatch).  Each row is
// executed by one worker via the inline pipeline.
// ---------------------------------------------------------------------------

struct RowJob {
    ss_type_t type;
    ss_mode_t mode;
    const void *inBase;
    void *outBase;
    size_t rowLen;
    size_t stride;
    int *rcOut; // one return code per row (distinct slots -> no shared write)
};

static void rowTask(void *ctx, uint32_t id) {
    RowJob *j = static_cast<RowJob *>(ctx);
    size_t esz = (j->type == SS_F32) ? 4u : 8u;
    const char *inRow = static_cast<const char *>(j->inBase) +
                        static_cast<size_t>(id) * j->stride * esz;
    void *outRow = static_cast<char *>(j->outBase) +
                   static_cast<size_t>(id) * j->stride * esz;
    ss_options local{};
    local.threads = 1; // each row runs its blocked pipeline inline
    local.segmented = 0;
    j->rcOut[id] = ss_scan(j->type, j->mode, inRow, outRow, j->rowLen, &local);
}

} // namespace ss

// ---------------------------------------------------------------------------
// C ABI
// ---------------------------------------------------------------------------

using namespace ss;

extern "C" int ss_scan(ss_type_t type, ss_mode_t mode,
                       const void *in, void *out, size_t n,
                       const ss_options *opt) {
    try {
        if (type != SS_F32 && type != SS_F64 && type != SS_I64) return SS_E_BAD_TYPE;
        if (mode != SS_INCLUSIVE && mode != SS_EXCLUSIVE) return SS_E_BAD_MODE;
        if (n != 0) {
            if (in == nullptr || out == nullptr) return SS_E_NULL_PTR;
        }
        int threads = 0;
        bool segmented = false;
        const uint8_t *flags = nullptr;
        if (opt != nullptr) {
            if (opt->threads < 0) return SS_E_BAD_OPT;
            threads = opt->threads;
            segmented = opt->segmented != 0;
            flags = opt->flags;
            if (segmented && n != 0 && flags == nullptr) return SS_E_BAD_OPT;
        }
        if (n == 0) return SS_OK;

        Pipeline p(type, mode, in, out, n, segmented, flags, threads);
        return p.execute();
    } catch (const std::bad_alloc &) {
        return SS_E_ALLOC;
    } catch (...) {
        return SS_E_INTERNAL;
    }
}

extern "C" int ss_scan_rows(ss_type_t type, ss_mode_t mode,
                            const void *in_flat, void *out_flat,
                            size_t rows, size_t row_len, size_t stride_elems,
                            const ss_options *opt) {
    try {
        if (type != SS_F32 && type != SS_F64 && type != SS_I64) return SS_E_BAD_TYPE;
        if (mode != SS_INCLUSIVE && mode != SS_EXCLUSIVE) return SS_E_BAD_MODE;
        if (rows == 0 || row_len == 0) return SS_OK;
        if (in_flat == nullptr || out_flat == nullptr) return SS_E_NULL_PTR;
        if (stride_elems == 0) stride_elems = row_len;
        if (stride_elems < row_len) return SS_E_BAD_OPT;

        int threads = opt ? opt->threads : 0;
        // Single-core / explicit inline: rows sequentially on the caller.
        if (threads == 1) {
            ss_options local{};
            local.threads = 1;
            for (size_t r = 0; r < rows; ++r) {
                size_t esz = (type == SS_F32) ? 4 : 8;
                const char *ir = static_cast<const char *>(in_flat) + r * stride_elems * esz;
                char *orr = static_cast<char *>(out_flat) + r * stride_elems * esz;
                int rc = ss_scan(type, mode, ir, orr, row_len, &local);
                if (rc != SS_OK) return rc;
            }
            return SS_OK;
        }

        std::vector<int> rowRc(rows, SS_OK);
        RowJob job{type, mode, in_flat, out_flat, row_len, stride_elems,
                   rowRc.data()};
        Pool &pool = globalPool();
        pool.ensure(static_cast<size_t>(threads > 1 ? threads : defaultThreads()));
        pool.runAll(&job, &rowTask, rows);
        for (int rc : rowRc)
            if (rc != SS_OK) return rc;
        return SS_OK;
    } catch (const std::bad_alloc &) {
        return SS_E_ALLOC;
    } catch (...) {
        return SS_E_INTERNAL;
    }
}

extern "C" int ss_set_global_threads(int n) {
    try {
        if (n <= 0) n = defaultThreads();
        globalPool().ensure(static_cast<size_t>(n));
        return SS_OK;
    } catch (...) {
        return SS_E_INTERNAL;
    }
}

extern "C" int ss_global_threads(void) {
    return static_cast<int>(globalPool().size());
}

extern "C" void ss_shutdown(void) {
    globalPool().shutdown();
}

extern "C" const char *ss_version(void) {
    return "1.0.0";
}

extern "C" size_t ss_block_size(ss_type_t /*type*/) {
    return BLOCK;
}
