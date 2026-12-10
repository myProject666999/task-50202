/*
 * test_stable_scan.cpp - correctness, determinism and robustness tests for
 * libstable_scan.  The rigorous exact-arithmetic differential oracle lives in
 * tests/oracle_test.py (Python, ctypes + Fraction/Decimal).
 */
#include "stable_scan.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

static int g_fail = 0;
static int g_pass = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (cond) { ++g_pass; }                                                \
        else {                                                                 \
            ++g_fail;                                                          \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);        \
        }                                                                      \
    } while (0)

static uint32_t f32bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static uint64_t f64bits(double d) { uint64_t u; std::memcpy(&u, &d, 8); return u; }
static float f32from(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static double f64from(uint64_t u) { double d; std::memcpy(&d, &u, 8); return d; }

// ---------------------------------------------------------------------------
// Naive references (independent, simple order).
// ---------------------------------------------------------------------------

static std::vector<float> ref_inc_f32(const std::vector<float>& x) {
    std::vector<float> y(x.size());
    long double s = 0;
    for (size_t i = 0; i < x.size(); ++i) { s += (long double)x[i]; y[i] = (float)s; }
    return y;
}
static std::vector<double> ref_inc_f64(const std::vector<double>& x) {
    std::vector<double> y(x.size());
    long double s = 0;
    for (size_t i = 0; i < x.size(); ++i) { s += (long double)x[i]; y[i] = (double)s; }
    return y;
}
static std::vector<int64_t> ref_inc_i64(const std::vector<int64_t>& x) {
    std::vector<int64_t> y(x.size());
    uint64_t s = 0;
    for (size_t i = 0; i < x.size(); ++i) { s += (uint64_t)x[i]; y[i] = (int64_t)s; }
    return y;
}

static bool bytes_equal(const void* a, const void* b, size_t bytes) {
    if (bytes == 0) return true;
    return std::memcmp(a, b, bytes) == 0;
}

// Run one scan with explicit threads and return output bytes as vector.
template <class T>
static std::vector<T> run_scan(ss_type_t ty, ss_mode_t mode,
                               const std::vector<T>& in, int threads,
                               const std::vector<uint8_t>* flags = nullptr) {
    std::vector<T> out(in.size());
    ss_options opt{};
    opt.threads = threads;
    if (flags) { opt.segmented = 1; opt.flags = flags->data(); }
    int rc = ss_scan(ty, mode, in.data(), out.data(), in.size(), &opt);
    CHECK(rc == SS_OK);
    return out;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

static void test_basic_typed() {
    std::mt19937_64 rng(12345);
    const size_t n = 300000;

    // f32 inclusive vs long-double reference with the spec scale bound.
    {
        std::vector<float> x(n);
        std::uniform_real_distribution<float> ud(-1000.f, 1000.f);
        for (auto& v : x) v = ud(rng);
        auto got = run_scan(SS_F32, SS_INCLUSIVE, x, 1);
        auto ref = ref_inc_f32(x);
        long double S = 0;
        double worst = 0;
        for (size_t i = 0; i < n; ++i) {
            S += fabsl((long double)x[i]);
            long double exact = 0; // recompute exact-ish via ref chain is enough here
            (void)exact;
            double err = std::fabs((double)((long double)got[i] - (long double)ref[i]));
            double bound = 1.5e-7 * (double)S;
            if (err > worst) worst = err;
            CHECK(err <= bound + 1e-12);
        }
        std::printf("  f32 basic max-vs-ldref err=%.3g (bound scale end=%.3g)\n",
                    worst, 1.5e-7 * (double)S);
        // exclusive must equal shifted inclusive with +0 at index 0.
        auto exc = run_scan(SS_F32, SS_EXCLUSIVE, x, 1);
        CHECK(f32bits(exc[0]) == 0x00000000u); // +0
        for (size_t i = 1; i < n; ++i) CHECK(f32bits(exc[i]) == f32bits(got[i - 1]));
    }

    // f64.
    {
        std::vector<double> x(n);
        std::uniform_real_distribution<double> ud(-1e6, 1e6);
        for (auto& v : x) v = ud(rng);
        auto got = run_scan(SS_F64, SS_INCLUSIVE, x, 1);
        auto ref = ref_inc_f64(x);
        long double S = 0;
        for (size_t i = 0; i < n; ++i) {
            S += fabsl((long double)x[i]);
            double err = std::fabs(got[i] - ref[i]);
            CHECK(err <= 5e-16 * (double)S + 1e-30);
        }
        auto exc = run_scan(SS_F64, SS_EXCLUSIVE, x, 1);
        CHECK(f64bits(exc[0]) == 0x0000000000000000ull);
        for (size_t i = 1; i < n; ++i) CHECK(f64bits(exc[i]) == f64bits(got[i - 1]));
    }

    // i64 exact wrap.
    {
        std::vector<int64_t> x(n);
        std::uniform_int_distribution<int64_t> id(-(1LL << 60), (1LL << 60));
        for (auto& v : x) v = id(rng);
        auto got = run_scan(SS_I64, SS_INCLUSIVE, x, 1);
        auto ref = ref_inc_i64(x);
        CHECK(bytes_equal(got.data(), ref.data(), n * sizeof(int64_t)));
        auto exc = run_scan(SS_I64, SS_EXCLUSIVE, x, 1);
        CHECK(exc[0] == 0);
        for (size_t i = 1; i < n; ++i)
            CHECK((uint64_t)exc[i] == (uint64_t)got[i - 1]);
        // explicit wrap: INT64_MAX + 1 wraps to INT64_MIN bit pattern.
        std::vector<int64_t> w = {INT64_MAX, 1};
        auto wg = run_scan(SS_I64, SS_INCLUSIVE, w, 1);
        CHECK((uint64_t)wg[0] == (uint64_t)INT64_MAX);
        CHECK((uint64_t)wg[1] == 0x8000000000000000ull);
    }
}

static void test_determinism_threads() {
    const size_t n = 1'000'000;
    ss_set_global_threads(16);
    std::vector<float> xf(n);
    std::vector<double> xd(n);
    std::vector<int64_t> xi(n);
    std::mt19937_64 rng(777);
    for (size_t i = 0; i < n; ++i) {
        xf[i] = (float)((int)(rng() % 2000000) - 1000000) * 1e-3f;
        xd[i] = (double)((int64_t)(rng() % 4000000000LL) - 2000000000LL) * 0.001;
        xi[i] = (int64_t)(rng() & 0xffffffffffff) - (1LL << 47);
    }
    int threadCounts[] = {1, 2, 3, 7, 12, 16};
    std::vector<float> refFinc, refFexc;
    std::vector<double> refD;
    std::vector<int64_t> refI;
    for (int tc : threadCounts) {
        auto a = run_scan(SS_F32, SS_INCLUSIVE, xf, tc);
        auto b = run_scan(SS_F32, SS_EXCLUSIVE, xf, tc);
        auto c = run_scan(SS_F64, SS_INCLUSIVE, xd, tc);
        auto d = run_scan(SS_I64, SS_INCLUSIVE, xi, tc);
        if (tc == 1) {
            refFinc = a; refFexc = b; refD = c; refI = d;
        } else {
            CHECK(bytes_equal(a.data(), refFinc.data(), n * 4));
            CHECK(bytes_equal(b.data(), refFexc.data(), n * 4));
            CHECK(bytes_equal(c.data(), refD.data(), n * 8));
            CHECK(bytes_equal(d.data(), refI.data(), n * 8));
        }
    }
    std::printf("  determinism: %d thread counts bit-identical for 1e6 x 3 types\n",
                (int)(sizeof(threadCounts) / sizeof(threadCounts[0])));
}

static void test_special_values() {
    const float FINF = f32from(0x7f800000u), FNINF = f32from(0xff800000u);
    const float FNAN = f32from(0x7fc00000u);
    const double DINF = f64from(0x7ff0000000000000ull);
    const double DNINF = f64from(0xfff0000000000000ull);
    const double DNAN = f64from(0x7ff8000000000000ull);

    // f32: [1, +inf, 2, -inf, 3, nan, 4]
    {
        std::vector<float> x = {1.f, FINF, 2.f, FNINF, 3.f, FNAN, 4.f};
        auto y = run_scan(SS_F32, SS_INCLUSIVE, x, 1);
        CHECK(f32bits(y[0]) == f32bits(1.f));       // 1
        CHECK(f32bits(y[1]) == 0x7f800000u);        // +inf seen -> +inf
        CHECK(f32bits(y[2]) == 0x7f800000u);
        CHECK(f32bits(y[3]) == 0x7fc00000u);       // both signs -> NaN
        CHECK(f32bits(y[4]) == 0x7fc00000u);
        CHECK(f32bits(y[5]) == 0x7fc00000u);        // NaN -> NaN
        CHECK(f32bits(y[6]) == 0x7fc00000u);
        // exclusive shifts the classification by one position.
        auto e = run_scan(SS_F32, SS_EXCLUSIVE, x, 1);
        CHECK(f32bits(e[0]) == 0x00000000u);
        CHECK(f32bits(e[1]) == f32bits(1.f));       // excl[1] = incl[0]
        CHECK(f32bits(e[2]) == 0x7f800000u);        // excl[2] = incl[1]
        CHECK(f32bits(e[3]) == 0x7f800000u);
        CHECK(f32bits(e[4]) == 0x7fc00000u);
    }
    // only -inf sign
    {
        std::vector<double> x = {1.0, 2.0, DNINF, 3.0};
        auto y = run_scan(SS_F64, SS_INCLUSIVE, x, 1);
        CHECK(std::fabs(y[0] - 1.0) < 1e-12);
        CHECK(std::fabs(y[1] - 3.0) < 1e-12);
        CHECK(f64bits(y[2]) == 0xfff0000000000000ull);
        CHECK(f64bits(y[3]) == 0xfff0000000000000ull);
        auto yt = run_scan(SS_F64, SS_INCLUSIVE, x, 16);
        CHECK(bytes_equal(y.data(), yt.data(), x.size() * 8));
    }
    // signaling-ish NaN payload input still yields NaN
    {
        std::vector<float> x = {f32from(0x7f800001u)}; // NaN with payload
        auto y = run_scan(SS_F32, SS_INCLUSIVE, x, 1);
        CHECK(std::isnan(y[0]));
    }
    (void)FNAN; (void)DNAN;
}

static void test_overflow_recovery() {
    // f32: finite inputs whose true prefix leaves the f32 range at position 1
    // (output +Inf from accumulation), then a -MAX bring the true sum back.
    // All literals here are finite float32 values (no input infinities).
    {
        const float M = std::numeric_limits<float>::max(); // ~3.4028e38
        std::vector<float> x = {M, M, -M, 1.0f};
        auto y = run_scan(SS_F32, SS_INCLUSIVE, x, 1);
        CHECK(std::isfinite(y[0]));             // M
        CHECK(std::isinf(y[1]) && y[1] > 0);     // 2M -> +inf output
        CHECK(std::isfinite(y[2]));              // 2M - M = M recovered
        CHECK(std::fabs((double)y[2] - (double)M) <= 0.01 * (double)M);
        CHECK(std::isfinite(y[3]));
        // thread invariance on this pattern
        auto y16 = run_scan(SS_F32, SS_INCLUSIVE, x, 16);
        CHECK(bytes_equal(y.data(), y16.data(), x.size() * 4));
        std::printf("  f32 overflow/recovery bits: %08x %08x %08x %08x\n",
                    f32bits(y[0]), f32bits(y[1]), f32bits(y[2]), f32bits(y[3]));
    }
    // f64 extreme: two ~1e308 finite values overflow binary64 on accumulation,
    // then -1e308 recovers to a finite ~1e308.  Use values strictly below max.
    {
        const double A = 1e308; // finite (< DBL_MAX ~1.7977e308)
        std::vector<double> x = {A, A, -A, 7.0};
        auto y = run_scan(SS_F64, SS_INCLUSIVE, x, 1);
        CHECK(std::isfinite(y[0]));
        CHECK(std::isinf(y[1]) && y[1] > 0);      // 2e308 overflows f64
        CHECK(std::isfinite(y[2]));              // recovered to ~A
        CHECK(std::fabs(y[2] - A) <= 0.01 * A);
        CHECK(std::isfinite(y[3]));
        auto y16 = run_scan(SS_F64, SS_INCLUSIVE, x, 16);
        CHECK(bytes_equal(y.data(), y16.data(), x.size() * 8));
        std::printf("  f64 overflow/recovery bits: %016llx %016llx %016llx %016llx\n",
                    (unsigned long long)f64bits(y[0]),
                    (unsigned long long)f64bits(y[1]),
                    (unsigned long long)f64bits(y[2]),
                    (unsigned long long)f64bits(y[3]));
    }
    // Subnormals participate: many tiny values accumulate past subnormal range.
    {
        std::vector<float> x(100000, f32from(0x00000001u)); // smallest subnormal ~1.4e-45
        auto y = run_scan(SS_F32, SS_INCLUSIVE, x, 1);
        // 100000 * 1.401298e-45 ≈ 1.4e-40, still subnormal/normal boundary;
        // our f64 chain is exact enough; just check monotonic non-decreasing
        // and no NaN/Inf.
        bool mono = true;
        for (size_t i = 1; i < x.size(); ++i)
            if (f32bits(y[i]) < f32bits(y[i - 1])) mono = false;
        CHECK(mono);
        CHECK(std::isfinite(y.back()));
    }
}

// Naive segmented reference: restart at every flagged position.
template <class T>
static std::vector<T> ref_segmented(ss_type_t ty, const std::vector<T>& x,
                                    const std::vector<uint8_t>& flags,
                                    ss_mode_t mode) {
    std::vector<T> y(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        size_t h = i;
        while (h > 0 && flags[h] == 0) --h;
        // h is the nearest head at or before i (index 0 implicit).
        long double s = 0;
        uint64_t su = 0;
        if (ty == SS_I64) {
            for (size_t k = h; k <= i; ++k) su += (uint64_t)x[k];
            y[i] = (T)(mode == SS_INCLUSIVE ? (int64_t)su : 0);
            if (mode == SS_EXCLUSIVE && i > h) {
                uint64_t before = 0;
                for (size_t k = h; k < i; ++k) before += (uint64_t)x[k];
                y[i] = (int64_t)before;
            }
        } else if (ty == SS_F32) {
            for (size_t k = h; k <= i; ++k) s += (long double)x[k];
            if (mode == SS_EXCLUSIVE) {
                s = 0;
                for (size_t k = h; k < i; ++k) s += (long double)x[k];
            }
            y[i] = (T)s;
        } else {
            for (size_t k = h; k <= i; ++k) s += (long double)x[k];
            if (mode == SS_EXCLUSIVE) {
                s = 0;
                for (size_t k = h; k < i; ++k) s += (long double)x[k];
            }
            y[i] = (T)s;
        }
    }
    return y;
}

static void test_segmented() {
    const size_t n = 200000;
    std::mt19937_64 rng(999);
    // Pattern A: ~1000 random segments.
    std::vector<uint8_t> flags(n, 0);
    std::uniform_int_distribution<size_t> gap(1, 400);
    for (size_t p = 0; p < n; p += gap(rng)) flags[p] = 1;
    flags[0] = 1;

    std::vector<float> xf(n);
    std::vector<double> xd(n);
    std::vector<int64_t> xi(n);
    for (size_t i = 0; i < n; ++i) {
        xf[i] = (float)((int)(rng() % 10000) - 5000) * 0.5f;
        xd[i] = (double)((int64_t)(rng() % 1000000) - 500000) * 0.25;
        xi[i] = (int64_t)(rng() % 1000000000) - 500000000;
    }
    for (ss_mode_t mode : {SS_INCLUSIVE, SS_EXCLUSIVE}) {
        auto gf = run_scan(SS_F32, mode, xf, 1, &flags);
        auto rf = ref_segmented(SS_F32, xf, flags, mode);
        for (size_t i = 0; i < n; ++i)
            CHECK(std::fabs((double)gf[i] - (double)rf[i]) <=
                  1.5e-7 * (double)std::fabs((double)rf[i]) + 1e-6);
        auto gd = run_scan(SS_F64, mode, xd, 1, &flags);
        auto rd = ref_segmented(SS_F64, xd, flags, mode);
        for (size_t i = 0; i < n; ++i)
            CHECK(std::fabs(gd[i] - rd[i]) <= 5e-16 * std::fabs(rd[i]) + 1e-12);
        auto gi = run_scan(SS_I64, mode, xi, 1, &flags);
        auto ri = ref_segmented(SS_I64, xi, flags, mode);
        CHECK(bytes_equal(gi.data(), ri.data(), n * 8));
        // thread invariance
        auto gf16 = run_scan(SS_F32, mode, xf, 16, &flags);
        auto gd16 = run_scan(SS_F64, mode, xd, 16, &flags);
        auto gi16 = run_scan(SS_I64, mode, xi, 16, &flags);
        CHECK(bytes_equal(gf.data(), gf16.data(), n * 4));
        CHECK(bytes_equal(gd.data(), gd16.data(), n * 8));
        CHECK(bytes_equal(gi.data(), gi16.data(), n * 8));
    }

    // Extreme B: every position is a segment.
    {
        std::vector<uint8_t> all(n, 1);
        auto gf = run_scan(SS_F32, SS_INCLUSIVE, xf, 1, &all);
        for (size_t i = 0; i < n; ++i) CHECK(f32bits(gf[i]) == f32bits(xf[i]));
        auto ge = run_scan(SS_F32, SS_EXCLUSIVE, xf, 1, &all);
        for (size_t i = 0; i < n; ++i) CHECK(f32bits(ge[i]) == 0x00000000u);
        auto gi = run_scan(SS_I64, SS_INCLUSIVE, xi, 16, &all);
        CHECK(bytes_equal(gi.data(), xi.data(), n * 8));
    }
    // Extreme C: only the first position is a head -> equals ordinary scan.
    {
        std::vector<uint8_t> one(n, 0);
        one[0] = 1;
        auto sf = run_scan(SS_F32, SS_INCLUSIVE, xf, 1, &one);
        auto of = run_scan(SS_F32, SS_INCLUSIVE, xf, 1);
        CHECK(bytes_equal(sf.data(), of.data(), n * 4));
        auto sd = run_scan(SS_F64, SS_EXCLUSIVE, xd, 16, &one);
        auto od = run_scan(SS_F64, SS_EXCLUSIVE, xd, 16);
        CHECK(bytes_equal(sd.data(), od.data(), n * 8));
        auto si = run_scan(SS_I64, SS_INCLUSIVE, xi, 16, &one);
        auto oi = run_scan(SS_I64, SS_INCLUSIVE, xi, 16);
        CHECK(bytes_equal(si.data(), oi.data(), n * 8));
    }
    std::printf("  segmented: random / all-heads / only-first patterns OK\n");
}

static void test_inplace() {
    const size_t n = 500000;
    std::mt19937_64 rng(31337);
    std::vector<float> x(n), y(n);
    for (auto& v : x) v = (float)((int)(rng() % 100000) - 50000) * 0.01f;
    y = x;
    std::vector<float> expect = run_scan(SS_F32, SS_INCLUSIVE, x, 1);
    int rc = ss_scan(SS_F32, SS_INCLUSIVE, y.data(), y.data(), n, nullptr);
    CHECK(rc == SS_OK);
    CHECK(bytes_equal(y.data(), expect.data(), n * 4));

    // in-place segmented
    std::vector<uint8_t> flags(n, 0);
    for (size_t p = 0; p < n; p += 77) flags[p] = 1;
    flags[0] = 1;
    std::vector<float> z = x;
    auto expSeg = run_scan(SS_F32, SS_INCLUSIVE, x, 1, &flags);
    ss_options opt{}; opt.threads = 1; opt.segmented = 1; opt.flags = flags.data();
    rc = ss_scan(SS_F32, SS_INCLUSIVE, z.data(), z.data(), n, &opt);
    CHECK(rc == SS_OK);
    CHECK(bytes_equal(z.data(), expSeg.data(), n * 4));

    // f64 in-place with 16 threads
    std::vector<double> d(n), d2(n);
    for (auto& v : d) v = (double)((int64_t)(rng() % 1000000) - 500000);
    d2 = d;
    auto expD = run_scan(SS_F64, SS_INCLUSIVE, d, 16);
    rc = ss_scan(SS_F64, SS_INCLUSIVE, d2.data(), d2.data(), n, nullptr);
    CHECK(rc == SS_OK);
    CHECK(bytes_equal(d2.data(), expD.data(), n * 8));
    std::printf("  in-place aliasing OK (ordinary + segmented, f32/f64)\n");
}

static void test_batch_rows() {
    const size_t rows = 256, rowLen = 152000, stride = rowLen;
    std::vector<float> in(rows * stride), out(rows * stride);
    std::mt19937_64 rng(2024);
    for (auto& v : in) v = (float)((int)(rng() % 20000) - 10000) * 0.01f;
    ss_options opt1{}; opt1.threads = 1;
    int rc = ss_scan_rows(SS_F32, SS_INCLUSIVE, in.data(), out.data(),
                          rows, rowLen, stride, &opt1);
    CHECK(rc == SS_OK);
    // Verify sampled rows against an independent long-double reference using
    // the spec error scale (the library's blocked association is allowed to
    // differ by rounding; bit-exactness is checked across thread counts).
    for (size_t r : {0u, 1u, 7u, 127u, 255u}) {
        const float* rp = in.data() + r * stride;
        long double s = 0, S = 0;
        for (size_t i = 0; i < rowLen; ++i) {
            s += (long double)rp[i];
            S += fabsl((long double)rp[i]);
            float ref = (float)s;
            float got = out.data()[r * stride + i];
            double err = std::fabs((double)got - (double)ref);
            CHECK(err <= 1.5e-7 * (double)S + 1e-3);
        }
    }
    // 16-thread batch must be bit-identical to single-thread batch.
    std::vector<float> out16(rows * stride);
    ss_set_global_threads(16);
    ss_options opt16{}; opt16.threads = 16;
    rc = ss_scan_rows(SS_F32, SS_INCLUSIVE, in.data(), out16.data(),
                      rows, rowLen, stride, &opt16);
    CHECK(rc == SS_OK);
    CHECK(bytes_equal(out.data(), out16.data(), rows * stride * 4));
    // Padded stride support.
    const size_t sp = 152032;
    std::vector<float> inp(rows * sp, 0.f), outp(rows * sp, -1.f);
    for (size_t r = 0; r < rows; ++r)
        for (size_t i = 0; i < rowLen; ++i)
            inp[r * sp + i] = in[r * rowLen + i];
    rc = ss_scan_rows(SS_F32, SS_INCLUSIVE, inp.data(), outp.data(),
                      rows, rowLen, sp, &opt16);
    CHECK(rc == SS_OK);
    for (size_t r = 0; r < rows; ++r)
        CHECK(bytes_equal(outp.data() + r * sp, out16.data() + r * rowLen, rowLen * 4));
    std::printf("  batch rows 256x152000 + padded stride OK\n");
}

static void test_concurrent_calls() {
    const int NTHREADS = 100;
    const size_t n = 152000;
    std::vector<float> base(n);
    std::mt19937_64 rng(55);
    for (auto& v : base) v = (float)((int)(rng() % 10000) - 5000) * 0.01f;
    // Deterministic single-thread reference of the SAME library: concurrent
    // pool calls must produce bit-identical results and never corrupt state.
    std::vector<float> ref(n);
    ss_options refOpt{}; refOpt.threads = 1;
    CHECK(ss_scan(SS_F32, SS_INCLUSIVE, base.data(), ref.data(), n, &refOpt) == SS_OK);

    std::atomic<int> ok{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < NTHREADS; ++t) {
        ts.emplace_back([&, t] {
            std::vector<float> out(n);
            ss_options opt{}; opt.threads = 0; // shared pool
            int rc = ss_scan(SS_F32, SS_INCLUSIVE, base.data(), out.data(), n, &opt);
            if (rc == SS_OK && bytes_equal(out.data(), ref.data(), n * 4))
                ok.fetch_add(1);
            (void)t;
        });
    }
    for (auto& th : ts) th.join();
    CHECK(ok.load() == NTHREADS);
    std::printf("  concurrent: %d simultaneous calls all bit-identical\n", NTHREADS);
}

static void test_small_sizes_and_zero() {
    for (size_t n = 0; n <= 20; ++n) {
        std::vector<float> x(n, 1.0f), y(n, 0.f);
        ss_options opt{}; opt.threads = 1;
        int rc = ss_scan(SS_F32, SS_INCLUSIVE, x.data(), y.data(), n, &opt);
        CHECK(rc == SS_OK);
        if (n > 0) {
            for (size_t i = 0; i < n; ++i) CHECK(y[i] == (float)(i + 1));
        }
        // both thread modes
        ss_options opt16{}; opt16.threads = 16;
        std::vector<float> y2(n);
        rc = ss_scan(SS_F32, SS_INCLUSIVE, x.data(), y2.data(), n, &opt16);
        CHECK(rc == SS_OK);
        CHECK(bytes_equal(y.data(), y2.data(), n * 4));
    }
    // NULL handling
    CHECK(ss_scan(SS_F32, SS_INCLUSIVE, nullptr, nullptr, 0, nullptr) == SS_OK);
    CHECK(ss_scan(SS_F32, SS_INCLUSIVE, nullptr, nullptr, 10, nullptr) == SS_E_NULL_PTR);
    CHECK(ss_scan((ss_type_t)99, SS_INCLUSIVE, nullptr, nullptr, 1, nullptr) == SS_E_BAD_TYPE);
    CHECK(ss_scan(SS_F32, (ss_mode_t)99, nullptr, nullptr, 1, nullptr) == SS_E_BAD_MODE);
    // segmented without flags
    ss_options bad{}; bad.segmented = 1;
    float dummy[4] = {1,2,3,4}; float out[4];
    CHECK(ss_scan(SS_F32, SS_INCLUSIVE, dummy, out, 4, &bad) == SS_E_BAD_OPT);
}

int main() {
    std::printf("stable_scan C++ test suite (version %s, block=%zu)\n",
                ss_version(), ss_block_size(SS_F32));
    test_small_sizes_and_zero();
    test_basic_typed();
    test_determinism_threads();
    test_special_values();
    test_overflow_recovery();
    test_segmented();
    test_inplace();
    test_batch_rows();
    test_concurrent_calls();
    ss_shutdown();
    std::printf("\n==== %d passed, %d failed ====\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
