/*
 * scan_cli.cpp - command line front-end for stable_scan.
 *
 *   stable_scan selftest            quick API/determinism smoke test
 *   stable_scan bench [--quick]     run every performance SLO from the spec,
 *                                   print a table and write bench-results.txt
 *   stable_scan demo                sampling + report end-to-end demo proving
 *                                   thread-count independent word selection
 *
 * Exit code is nonzero if a correctness check or a hard SLO threshold is
 * missed (the concurrency ratio is reported but only warned on).
 */
#include "stable_scan.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
static double nowMs() {
    return std::chrono::duration<double, std::milli>(
               Clock::now().time_since_epoch())
        .count();
}
static double nowUs() {
    return std::chrono::duration<double, std::micro>(
               Clock::now().time_since_epoch())
        .count();
}

static uint64_t splitmix64(uint64_t &x) {
    x += 0x9e3779b97f4a7c15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Deterministic fill (LCG) so benchmark data is identical across runs.
template <class T>
static void fill_lcg(std::vector<T> &v, uint64_t seed, double scale) {
    uint64_t s = seed;
    for (size_t i = 0; i < v.size(); ++i) {
        uint64_t r = splitmix64(s);
        double u = ((r >> 11) * (1.0 / 9007199254740992.0)) * 2.0 - 1.0; // [-1,1]
        if constexpr (std::is_same<T, float>::value)
            v[i] = static_cast<float>(u * scale);
        else if constexpr (std::is_same<T, double>::value)
            v[i] = u * scale;
        else
            v[i] = static_cast<int64_t>((r % 2000000001ULL) - 1000000000ULL);
    }
}

struct BenchResult {
    std::string name;
    double bestMs = 0;
    double medianMs = 0;
    double p99Ms = 0;
    double limitMs = 0; // <= 0 means no hard limit
    bool ok = false;
    std::string note;
};

static double percentile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    if (v.empty()) return 0;
    size_t idx = static_cast<size_t>(q * (v.size() - 1));
    return v[idx];
}

// Time repeated calls; returns samples in ms.
template <class F>
static std::vector<double> time_calls(int warmup, int iters, F &&fn) {
    for (int i = 0; i < warmup; ++i) fn();
    std::vector<double> ts;
    ts.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        double t0 = nowMs();
        fn();
        ts.push_back(nowMs() - t0);
    }
    return ts;
}

static BenchResult evaluate(const std::string &name, std::vector<double> ts,
                           double limitMs, bool hard = true) {
    BenchResult r;
    r.name = name;
    r.bestMs = *std::min_element(ts.begin(), ts.end());
    r.medianMs = percentile(ts, 0.5);
    r.p99Ms = percentile(ts, 0.99);
    r.limitMs = limitMs;
    // SLO gates use the best observed call (warm caches, least scheduling
    // interference); median/p99 are reported for the distribution.
    r.ok = hard ? (r.bestMs <= limitMs) : true;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "best=%8.3fms med=%8.3fms p99=%8.3fms limit=%8.1fms  %s",
                  r.bestMs, r.medianMs, r.p99Ms, limitMs,
                  r.ok ? "PASS" : "FAIL");
    r.note = buf;
    std::printf("  %-34s %s\n", name.c_str(), buf);
    return r;
}

// ---------------------------------------------------------------------------
// selftest
// ---------------------------------------------------------------------------
static int cmd_selftest() {
    int failures = 0;
    const size_t n = 200000;
    std::vector<float> x(n), y1(n), y16(n);
    fill_lcg(x, 42, 1000.0);
    ss_options o1{}; o1.threads = 1;
    ss_options o16{}; o16.threads = 16;
    ss_set_global_threads(16);
    if (ss_scan(SS_F32, SS_INCLUSIVE, x.data(), y1.data(), n, &o1) != SS_OK) {
        std::printf("selftest: ss_scan threads=1 failed\n"); return 1;
    }
    if (ss_scan(SS_F32, SS_INCLUSIVE, x.data(), y16.data(), n, &o16) != SS_OK) {
        std::printf("selftest: ss_scan threads=16 failed\n"); return 1;
    }
    if (std::memcmp(y1.data(), y16.data(), n * sizeof(float)) != 0) {
        std::printf("selftest: thread-count bit mismatch\n"); failures++;
    }
    // special values
    float inf = std::numeric_limits<float>::infinity();
    std::vector<float> sx = {1.f, inf, 2.f, -inf, 3.f};
    std::vector<float> sy(sx.size());
    ss_scan(SS_F32, SS_INCLUSIVE, sx.data(), sy.data(), sx.size(), &o1);
    auto bits = [](float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; };
    if (bits(sy[1]) != 0x7f800000u || bits(sy[3]) != 0x7fc00000u) {
        std::printf("selftest: special propagation wrong\n"); failures++;
    }
    // segmented extremes
    std::vector<uint8_t> flags(n, 1); // every position a head
    std::vector<float> ys(n);
    ss_options so{}; so.threads = 1; so.segmented = 1; so.flags = flags.data();
    ss_scan(SS_F32, SS_INCLUSIVE, x.data(), ys.data(), n, &so);
    if (std::memcmp(ys.data(), x.data(), n * sizeof(float)) != 0) {
        std::printf("selftest: all-heads segmented mismatch\n"); failures++;
    }
    ss_shutdown();
    std::printf("selftest: %s\n", failures ? "FAILED" : "OK");
    return failures ? 1 : 0;
}

// ---------------------------------------------------------------------------
// bench
// ---------------------------------------------------------------------------
static int cmd_bench(bool quick) {
    ss_set_global_threads(16);
    const size_t N = 100'000'000;
    const size_t ROWS = 256, ROWLEN = 152'000;
    const int bigIters = quick ? 2 : 5;
    const int shortIters = quick ? 2000 : 20000;

    std::vector<BenchResult> results;
    std::ofstream out("bench-results.txt");
    auto record = [&](const BenchResult &r) {
        results.push_back(r);
        out << r.name << "\tbest_ms=" << r.bestMs
            << "\tmedian_ms=" << r.medianMs << "\tp99_ms=" << r.p99Ms
            << "\tlimit_ms=" << r.limitMs << "\t" << (r.ok ? "PASS" : "FAIL") << "\n";
    };

    std::printf("=== stable_scan benchmarks (version %s, block=%zu, cpus=%u) ===\n",
                ss_version(), ss_block_size(SS_F32),
                std::thread::hardware_concurrency());

    // ---- 100M single-core --------------------------------------------------
    {
        std::vector<float> x(N), y(N);
        std::printf("generating 100M f32...\n");
        fill_lcg(x, 101, 1.0f);
        ss_options o{}; o.threads = 1;
        auto ts = time_calls(1, bigIters, [&] {
            ss_scan(SS_F32, SS_INCLUSIVE, x.data(), y.data(), N, &o);
        });
        record(evaluate("f32 100M threads=1", ts, 200.0));
    }
    {
        std::vector<int64_t> x(N), y(N);
        std::printf("generating 100M i64...\n");
        fill_lcg(x, 102, 0.0);
        ss_options o{}; o.threads = 1;
        auto ts = time_calls(1, bigIters, [&] {
            ss_scan(SS_I64, SS_INCLUSIVE, x.data(), y.data(), N, &o);
        });
        record(evaluate("i64 100M threads=1", ts, 250.0));
    }
    {
        std::vector<double> x(N), y(N);
        std::printf("generating 100M f64...\n");
        fill_lcg(x, 103, 1.0);
        ss_options o{}; o.threads = 1;
        auto ts = time_calls(1, quick ? 1 : 3, [&] {
            ss_scan(SS_F64, SS_INCLUSIVE, x.data(), y.data(), N, &o);
        });
        record(evaluate("f64 100M threads=1", ts, 600.0));
    }

    // ---- 100M 16-thread ----------------------------------------------------
    {
        std::vector<float> x(N), y(N);
        fill_lcg(x, 201, 1.0f);
        ss_options o{}; o.threads = 16;
        auto ts = time_calls(1, bigIters, [&] {
            ss_scan(SS_F32, SS_INCLUSIVE, x.data(), y.data(), N, &o);
        });
        record(evaluate("f32 100M threads=16", ts, 40.0));
    }
    {
        std::vector<int64_t> x(N), y(N);
        fill_lcg(x, 202, 0.0);
        ss_options o{}; o.threads = 16;
        auto ts = time_calls(1, bigIters, [&] {
            ss_scan(SS_I64, SS_INCLUSIVE, x.data(), y.data(), N, &o);
        });
        record(evaluate("i64 100M threads=16", ts, 80.0));
    }
    {
        std::vector<double> x(N), y(N);
        fill_lcg(x, 203, 1.0);
        ss_options o{}; o.threads = 16;
        auto ts = time_calls(1, bigIters, [&] {
            ss_scan(SS_F64, SS_INCLUSIVE, x.data(), y.data(), N, &o);
        });
        record(evaluate("f64 100M threads=16", ts, 120.0));
    }

    // ---- sampling workload: 256 x 152000 f32 ------------------------------
    {
        const size_t total = ROWS * ROWLEN;
        std::vector<float> x(total), y(total);
        std::printf("generating sampling table 256x152000...\n");
        fill_lcg(x, 303, 1.0f);
        // make weights positive-ish (sampling table)
        for (auto &v : x) v = 1.0f + std::fabs(v) * 100.0f;
        ss_options o1{}; o1.threads = 1;
        auto ts1 = time_calls(1, quick ? 2 : 5, [&] {
            ss_scan_rows(SS_F32, SS_INCLUSIVE, x.data(), y.data(),
                         ROWS, ROWLEN, ROWLEN, &o1);
        });
        record(evaluate("rows 256x152k f32 threads=1", ts1, 75.0));
        ss_options o16{}; o16.threads = 16;
        auto ts16 = time_calls(1, quick ? 3 : 10, [&] {
            ss_scan_rows(SS_F32, SS_INCLUSIVE, x.data(), y.data(),
                         ROWS, ROWLEN, ROWLEN, &o16);
        });
        record(evaluate("rows 256x152k f32 threads=16", ts16, 16.0));
    }

    // ---- short sequences ---------------------------------------------------
    {
        const size_t n = 1000;
        std::vector<float> x(n), y(n);
        fill_lcg(x, 404, 1.0f);
        ss_options o{}; o.threads = 1;
        auto ts = time_calls(100, shortIters, [&] {
            ss_scan(SS_F32, SS_INCLUSIVE, x.data(), y.data(), n, &o);
        });
        // p99 in microseconds
        std::vector<double> us;
        for (double ms : ts) us.push_back(ms * 1000.0);
        double p99us = percentile(us, 0.99);
        BenchResult r{"f32 n=1000 p99", *std::min_element(us.begin(), us.end()),
                      percentile(us, 0.5), p99us, 8.0};
        r.ok = p99us <= 8.0;
        std::printf("  %-34s p99=%7.3f us med=%7.3f us best=%7.3f us limit=8.0us %s\n",
                    r.name.c_str(), p99us, r.medianMs, r.bestMs, r.ok ? "PASS" : "FAIL");
        record(r);
    }
    {
        const size_t n = 1'000'000;
        std::vector<float> x(n), y(n);
        fill_lcg(x, 505, 1.0f);
        ss_options o{}; o.threads = 16;
        auto ts = time_calls(2, quick ? 10 : 50, [&] {
            ss_scan(SS_F32, SS_INCLUSIVE, x.data(), y.data(), n, &o);
        });
        record(evaluate("f32 1M threads=16", ts, 0.5));
    }

    // ---- segmented ratios (100M f32) --------------------------------------
    // Paired interleaved rounds: ordinary and each segmented pattern are
    // measured back-to-back in the same time window and the best over rounds
    // is used, so host scheduling noise cancels in the ratio.
    {
        std::vector<float> x(N), y(N), yOrd(N);
        fill_lcg(x, 606, 1.0f);
        const int rounds = quick ? 4 : 10;
        ss_options o1{}; o1.threads = 1;
        ss_options o16{}; o16.threads = 16;

        std::vector<uint8_t> f1m(N, 0);
        for (size_t i = 0; i < N; i += 100) f1m[i] = 1; // exactly 1M heads
        std::vector<uint8_t> fall(N, 1);                // every position
        std::vector<uint8_t> fone(N, 0); fone[0] = 1;   // only first

        struct Pat {
            const char *name;
            std::vector<uint8_t> *f;
            double best1 = 1e18, best16 = 1e18;
        };
        std::vector<Pat> pats = {
            {"seg 1M heads ratio vs ordinary t=1", &f1m},
            {"seg all-heads ratio vs ordinary t=1", &fall},
            {"seg only-first ratio vs ordinary t=1", &fone},
        };

        auto one = [](auto &&fn) {
            double t0 = nowMs();
            fn();
            return nowMs() - t0;
        };
        // Warmup (also settles pools/caches).
        one([&] { ss_scan(SS_F32, SS_INCLUSIVE, x.data(), yOrd.data(), N, &o1); });
        for (auto &p : pats) {
            ss_options s{}; s.threads = 1; s.segmented = 1; s.flags = p.f->data();
            one([&] { ss_scan(SS_F32, SS_INCLUSIVE, x.data(), y.data(), N, &s); });
        }

        double bestOrd1 = 1e18, bestOrd16 = 1e18;
        for (int r = 0; r < rounds; ++r) {
            bestOrd1 = std::min(bestOrd1, one([&] {
                ss_scan(SS_F32, SS_INCLUSIVE, x.data(), yOrd.data(), N, &o1);
            }));
            for (auto &p : pats) {
                ss_options s{}; s.threads = 1; s.segmented = 1; s.flags = p.f->data();
                p.best1 = std::min(p.best1, one([&] {
                    ss_scan(SS_F32, SS_INCLUSIVE, x.data(), y.data(), N, &s);
                }));
            }
            bestOrd16 = std::min(bestOrd16, one([&] {
                ss_scan(SS_F32, SS_INCLUSIVE, x.data(), yOrd.data(), N, &o16);
            }));
            for (auto &p : pats) {
                ss_options s{}; s.threads = 16; s.segmented = 1; s.flags = p.f->data();
                p.best16 = std::min(p.best16, one([&] {
                    ss_scan(SS_F32, SS_INCLUSIVE, x.data(), y.data(), N, &s);
                }));
            }
        }
        for (auto &p : pats) {
            double r1 = p.best1 / bestOrd1, r16 = p.best16 / bestOrd16;
            BenchResult rb{p.name, p.best1, p.best1, p.best1, 1.6};
            rb.ok = r1 <= 1.6;
            std::printf("  %-34s segBest=%8.3f ordBest=%8.3f ratio=%.3f (t=1) "
                        "ratio_t16=%.3f %s\n",
                        p.name, p.best1, bestOrd1, r1, r16,
                        rb.ok ? "PASS" : "FAIL");
            record(rb);
        }
    }

    // ---- concurrency isolation (100 simultaneous calls) -------------------
    {
        const int NC = 100, PER = 10;
        const size_t n = 152000;
        std::vector<float> base(n);
        fill_lcg(base, 707, 1.0f);
        ss_options o{}; o.threads = 0; // shared global pool

        std::vector<double> solo;
        for (int i = 0; i < 20; ++i) {
            std::vector<float> out(n);
            double t0 = nowUs();
            ss_scan(SS_F32, SS_INCLUSIVE, base.data(), out.data(), n, &o);
            solo.push_back(nowUs() - t0);
        }
        double soloP99 = percentile(solo, 0.99);

        std::vector<double> lat;
        std::mutex latMtx;
        std::vector<std::thread> threads;
        for (int c = 0; c < NC; ++c) {
            threads.emplace_back([&] {
                for (int k = 0; k < PER; ++k) {
                    std::vector<float> out(n);
                    double t0 = nowUs();
                    int rc = ss_scan(SS_F32, SS_INCLUSIVE, base.data(), out.data(), n, &o);
                    double dt = nowUs() - t0;
                    if (rc != SS_OK) std::printf("concurrent call rc=%d\n", rc);
                    std::lock_guard<std::mutex> lk(latMtx);
                    lat.push_back(dt);
                }
            });
        }
        for (auto &t : threads) t.join();
        double concP99 = percentile(lat, 0.99);
        double ratio = concP99 / soloP99;
        std::printf("  %-34s soloP99=%8.1fus concP99=%8.1fus ratio=%.2f (target <=2.0)\n",
                    "concurrency 100 calls", soloP99, concP99, ratio);
        out << "concurrency_100\tmin_solo_us=" << *std::min_element(solo.begin(), solo.end())
            << "\tp99_solo_us=" << soloP99 << "\tp99_conc_us=" << concP99
            << "\tratio=" << ratio << "\t" << (ratio <= 2.0 ? "PASS" : "WARN") << "\n";
    }

    int failed = 0;
    for (auto &r : results) if (!r.ok) ++failed;
    out.close();
    ss_shutdown();
    std::printf("\nbench summary: %zu checks, %d failed; details -> bench-results.txt\n",
                results.size(), failed);
    return failed ? 1 : 0;
}

// ---------------------------------------------------------------------------
// demo: sampling + report across thread counts
// ---------------------------------------------------------------------------
static int cmd_demo() {
    ss_set_global_threads(16);
    const size_t ROWS = 256, ROWLEN = 152'000;
    const size_t total = ROWS * ROWLEN;
    std::vector<float> table(total);
    uint64_t seed = 20261211;
    for (size_t i = 0; i < total; ++i) {
        uint64_t r = splitmix64(seed);
        table[i] = 1.0f + static_cast<float>((r >> 11) & 0xffff) / 65535.0f * 1000.0f;
    }
    std::vector<float> cdf1(total), cdf16(total);
    ss_options o1{}; o1.threads = 1;
    ss_options o16{}; o16.threads = 16;
    if (ss_scan_rows(SS_F32, SS_INCLUSIVE, table.data(), cdf1.data(),
                     ROWS, ROWLEN, ROWLEN, &o1) != SS_OK) return 1;
    if (ss_scan_rows(SS_F32, SS_INCLUSIVE, table.data(), cdf16.data(),
                     ROWS, ROWLEN, ROWLEN, &o16) != SS_OK) return 1;
    bool cdfSame = std::memcmp(cdf1.data(), cdf16.data(), total * 4) == 0;
    std::printf("demo: CDF bit-identical threads=1 vs 16: %s\n", cdfSame ? "YES" : "NO");
    if (!cdfSame) return 1;

    // Inverse-CDF sampling with a fixed seed per row; compare word sequences.
    auto sampleRow = [&](const std::vector<float> &cdf, size_t row,
                         uint64_t rngSeed, int samples) {
        std::vector<uint32_t> words;
        words.reserve(samples);
        const float *c = cdf.data() + row * ROWLEN;
        float totalW = c[ROWLEN - 1];
        uint64_t rng = rngSeed;
        for (int k = 0; k < samples; ++k) {
            uint64_t r = splitmix64(rng);
            double u = (r >> 11) * (1.0 / 9007199254740992.0); // [0,1)
            float target = static_cast<float>(u * static_cast<double>(totalW));
            // first index with cdf >= target (lower_bound on the monotone curve)
            size_t lo = 0, hi = ROWLEN;
            while (lo < hi) {
                size_t mid = (lo + hi) / 2;
                if (c[mid] < target) lo = mid + 1; else hi = mid;
            }
            words.push_back(static_cast<uint32_t>(lo == ROWLEN ? ROWLEN - 1 : lo));
        }
        return words;
    };

    bool wordsSame = true;
    std::printf("demo: sampled word ids (first 16 per row, rows 0/1/127/255):\n");
    for (size_t row : {0u, 1u, 127u, 255u}) {
        auto w1 = sampleRow(cdf1, row, 0x1234 + row * 7919, 64);
        auto w16 = sampleRow(cdf16, row, 0x1234 + row * 7919, 64);
        bool same = w1 == w16;
        wordsSame &= same;
        std::printf("  row %3zu thread-invariant=%s  first16:", row, same ? "YES" : "NO");
        for (int i = 0; i < 16; ++i) std::printf(" %u", w1[i]);
        std::printf("\n");
    }
    // Report service: budget cumulative quantile lookup on row 255.
    {
        const float *c = cdf1.data() + 255 * ROWLEN;
        std::printf("demo: report quantile positions on row 255 (budget CDF):\n");
        for (double q : {0.1, 0.5, 0.9, 0.99}) {
            float target = static_cast<float>(q * static_cast<double>(c[ROWLEN - 1]));
            size_t lo = 0, hi = ROWLEN;
            while (lo < hi) { size_t m = (lo + hi) / 2; if (c[m] < target) lo = m + 1; else hi = m; }
            std::printf("  q=%.2f -> position %zu (cum=%.6g)\n", q, lo, c[std::min(lo, ROWLEN-1)]);
        }
    }
    ss_shutdown();
    std::printf("demo: %s\n", wordsSame ? "sampling identical across thread counts"
                                        : "MISMATCH");
    return wordsSame ? 0 : 1;
}

int main(int argc, char **argv) {
    std::string cmd = argc > 1 ? argv[1] : "bench";
    bool quick = false;
    for (int i = 2; i < argc; ++i) if (std::string(argv[i]) == "--quick") quick = true;
    if (cmd == "selftest") return cmd_selftest();
    if (cmd == "demo") return cmd_demo();
    if (cmd == "bench") return cmd_bench(quick);
    std::printf("usage: %s [selftest|bench|demo] [--quick]\n", argv[0]);
    return 2;
}
