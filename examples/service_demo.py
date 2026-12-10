#!/usr/bin/env python3
"""
service_demo.py - end-to-end demonstration for the two services that consume
stable_scan:

  1. Sampling service  : 256 vocabulary rows x 152,000 float32 weights.
     Each row is turned into a stable cumulative distribution (CDF); a fixed
     seed drives inverse-CDF word sampling.  Because the scan output is
     bit-identical for every thread count, the same seed selects the same
     words whether the CDF was built with 1 or 16 threads (and the library's
     fixed canonical order keeps the curve stable across machines running the
     same build).

  2. Report service    : budget cumulative curve -> quantile position lookup
     via binary search (lower_bound), the "分位点查找" use case.

It also runs a 100-concurrent-call service simulation and reports p99 latency
isolation.  Pure standard library + the ctypes binding in python/stable_scan.py.

Run:  python3 -I examples/service_demo.py
"""
from __future__ import annotations

import array
import random
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import stable_scan as ss  # noqa: E402

ROWS = 256
ROW_LEN = 152_000
SAMPLES_PER_ROW = 64
CONCURRENT_CALLS = 100


def splitmix64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF, state


def build_table() -> array.array:
    """Deterministic positive weight table (same bytes on every machine)."""
    rng = random.Random(20261211)
    table = array.array("f")
    # Chunked extend keeps memory simple; weights in [1, 1001].
    chunk = [1.0 + rng.random() * 1000.0 for _ in range(ROWS * ROW_LEN)]
    table.extend(chunk)
    return table


def sample_words(cdf: array.array, row: int, seed: int, n: int) -> list[int]:
    """Inverse-CDF sampling with a deterministic splitmix64 stream."""
    base = row * ROW_LEN
    total_w = cdf[base + ROW_LEN - 1]
    state = seed
    words = []
    for _ in range(n):
        r, state = splitmix64(state)
        u = (r >> 11) * (1.0 / 9007199254740992.0)  # [0, 1)
        target = u * total_w
        # lower_bound on the monotone CDF segment
        lo, hi = 0, ROW_LEN
        while lo < hi:
            mid = (lo + hi) // 2
            if cdf[base + mid] < target:
                lo = mid + 1
            else:
                hi = mid
        words.append(ROW_LEN - 1 if lo == ROW_LEN else lo)
    return words


def quantile_position(cdf: array.array, row: int, q: float) -> int:
    base = row * ROW_LEN
    target = q * cdf[base + ROW_LEN - 1]
    lo, hi = 0, ROW_LEN
    while lo < hi:
        mid = (lo + hi) // 2
        if cdf[base + mid] < target:
            lo = mid + 1
        else:
            hi = mid
    return min(lo, ROW_LEN - 1)


def main() -> int:
    print(f"stable_scan service demo (lib {ss.version()}, block {ss.block_size()})")
    ss.set_threads(16)

    t0 = time.perf_counter()
    table = build_table()
    print(f"built table {ROWS}x{ROW_LEN} f32 in {time.perf_counter()-t0:.2f}s "
          f"({len(table)*4/1e6:.0f} MB)")

    cdf1 = ss.cumsum_rows(table, ROWS, ROW_LEN, ROW_LEN, mode="inc", threads=1)
    cdf16 = ss.cumsum_rows(table, ROWS, ROW_LEN, ROW_LEN, mode="inc", threads=16)
    same = cdf1.tobytes() == cdf16.tobytes()
    print(f"[sampling] CDF threads=1 vs 16 bit-identical: {same}")
    if not same:
        print("ERROR: CDF curves diverge across thread counts")
        return 1

    # Same seed -> same words regardless of the CDF build thread count.
    all_same = True
    preview = {}
    for row in (0, 1, 127, 255):
        w1 = sample_words(cdf1, row, seed=0x1234 + row * 7919, n=SAMPLES_PER_ROW)
        w16 = sample_words(cdf16, row, seed=0x1234 + row * 7919, n=SAMPLES_PER_ROW)
        ok = w1 == w16
        all_same &= ok
        preview[row] = w1[:12]
    print(f"[sampling] same seed yields identical word sequences: {all_same}")
    for row, w in preview.items():
        print(f"           row {row:3d} first12 words: {w}")

    # Report service: quantile lookup on the budget curve of row 255.
    print("[report] budget-CDF quantile positions (row 255):")
    for q in (0.1, 0.5, 0.9, 0.99, 0.999):
        pos = quantile_position(cdf1, 255, q)
        print(f"           q={q:<6} -> position {pos:6d} "
              f"(cum={cdf1[255*ROW_LEN+pos]:.6g})")

    # Concurrent service simulation: 100 threads each serving 10 sampling
    # requests against the shared read-only CDF (the realistic service path:
    # scans are built once; requests are lock-free lookups).
    lat = []
    lock = threading.Lock()

    def serve():
        for _ in range(10):
            row = threading.get_ident() % ROWS
            seed = int(time.time_ns()) & 0xFFFFFFFFFFFFFFFF
            t0 = time.perf_counter()
            sample_words(cdf1, row, seed, 16)
            dt = (time.perf_counter() - t0) * 1e6
            with lock:
                lat.append(dt)

    threads = [threading.Thread(target=serve) for _ in range(CONCURRENT_CALLS)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = (time.perf_counter() - t0) * 1000
    lat.sort()
    p99 = lat[int(0.99 * (len(lat) - 1))]
    print(f"[service] {CONCURRENT_CALLS} concurrent sampling calls "
          f"(10 lookups each): wall={wall:.1f}ms p99={p99:.1f}us "
          f"max={lat[-1]:.1f}us (read-only CDF, no contention on data)")

    # Concurrent *scan* calls through the shared pool (isolation/correctness).
    base = array.array("f", [1.0 + (i % 97) * 0.01 for i in range(152000)])
    ref = ss.cumsum(base[:], "inc", threads=1)
    errors = []

    def scan_call():
        out = array.array("f", [0.0]) * len(base)
        ss.cumsum(base, "inc", threads=0, out=out)
        if out.tobytes() != ref.tobytes():
            errors.append(1)

    ts = [threading.Thread(target=scan_call) for _ in range(CONCURRENT_CALLS)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    print(f"[service] {CONCURRENT_CALLS} concurrent scans all correct: "
          f"{not errors}")

    ss.shutdown()
    ok = same and all_same and not errors
    print("service_demo:", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
