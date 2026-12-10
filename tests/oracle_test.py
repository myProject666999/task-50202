#!/usr/bin/env python3
"""
oracle_test.py - independent differential / exact-oracle tests for the
stable_scan C library through the ctypes binding.

Runs with the isolated interpreter:  python3 -I tests/oracle_test.py

Covers:
  * exact per-position error bound against Fraction-exact prefix sums
    (float32 <= 1.5e-7 * S_i, float64 <= 5e-16 * S_i) on random and
    adversarial inputs;
  * bit-identical output across thread counts (1/2/4/16) for all types and
    segmented flags;
  * IEEE-754 NaN/Inf prefix propagation semantics;
  * overflow -> Inf -> recovery for finite extreme inputs;
  * segmented scans against a naive per-segment reference and extremes;
  * in-place aliasing;
  * 100 concurrent calls correctness.
"""
from __future__ import annotations

import array
import math
import os
import random
import struct
import sys
import threading
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import stable_scan as ss  # noqa: E402

FAILS = []
PASSES = 0


def check(cond: bool, msg: str) -> None:
    global PASSES
    if cond:
        PASSES += 1
    else:
        FAILS.append(msg)
        print(f"  FAIL: {msg}")


def bits_of(x: float, type_id: int) -> int:
    if type_id == ss.SS_F32:
        return struct.unpack("<I", struct.pack("<f", x))[0]
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def value_from_bits(u: int, type_id: int) -> float:
    if type_id == ss.SS_F32:
        return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]
    return struct.unpack("<d", struct.pack("<Q", u & 0xFFFFFFFFFFFFFFFF))[0]


def round_to_type(f: Fraction, type_id: int) -> float:
    """Round an exact Fraction to the nearest even value of the type."""
    fl = float(f)
    if type_id == ss.SS_F32:
        return struct.unpack("<f", struct.pack("<f", fl))[0]
    return fl


# ---------------------------------------------------------------------------
# 1. Exact error bounds
# ---------------------------------------------------------------------------

F32_TOL = Fraction(3, 20_000_000)          # 1.5e-7
F64_TOL = Fraction(5, 10_000_000_000_000_000)  # 5e-16


def exact_bound_case(type_id: int, values, label: str, tol: Fraction):
    code = ss._TYPE_CODE[type_id][0]
    # Round inputs to the target type and read back exact represented values.
    arr = array.array(code, values)
    xs = list(arr)
    got = ss.cumsum(arr, mode="inc", threads=1, type_id=type_id)
    acc = Fraction(0)
    scale = Fraction(0)
    worst = Fraction(0)
    for i, x in enumerate(xs):
        fx = Fraction(x)
        acc += fx
        scale += abs(fx)
        if math.isinf(got[i]) or math.isnan(got[i]):
            # Overflow/special positions are covered by dedicated tests.
            continue
        err = abs(Fraction(got[i]) - acc)
        if err > worst:
            worst = err
        check(err <= tol * scale,
              f"[{label}] {ss.version()} type={type_id} i={i} err={float(err)} "
              f"bound={float(tol * scale)} x={x!r} got={got[i]!r} exact={float(acc)}")
    print(f"  exact-bound {label:28s} type={code} n={len(xs):6d} "
          f"worst_err/S_end={float(worst / max(scale, 1)):.3e}")


def test_exact_bounds():
    rng = random.Random(20261211)
    # f32 random moderate
    exact_bound_case(ss.SS_F32,
                     [rng.uniform(-1000, 1000) for _ in range(4000)],
                     "f32 random +-1e3", F32_TOL)
    exact_bound_case(ss.SS_F32,
                     [rng.uniform(-1, 1) for _ in range(6000)],
                     "f32 random +-1", F32_TOL)
    # f64 random
    exact_bound_case(ss.SS_F64,
                     [rng.uniform(-1e6, 1e6) for _ in range(4000)],
                     "f64 random +-1e6", F64_TOL)
    exact_bound_case(ss.SS_F64,
                     [rng.uniform(-1e12, 1e12) for _ in range(2000)],
                     "f64 random +-1e12", F64_TOL)
    # same-sign counts (the case that breaks naive fixed-width chains)
    exact_bound_case(ss.SS_F32, [1.0] * 20000, "f32 all ones 20k", F32_TOL)
    exact_bound_case(ss.SS_F64, [1.0] * 20000, "f64 all ones 20k", F64_TOL)
    # f32 large same-sign increments near rounding boundaries
    big = value_from_bits(0x4b800000, ss.SS_F32)  # 2^24 = 16777216 exact
    exact_bound_case(ss.SS_F32, [big] * 2000, "f32 2^24 repeated", F32_TOL)
    # cancellation pairs at large magnitude
    M32 = value_from_bits(0x7149f2ca, ss.SS_F32)  # ~1e30-ish finite
    exact_bound_case(ss.SS_F32, [M32, -M32] * 1500, "f32 cancellation pairs", F32_TOL)
    M64 = 1e100
    exact_bound_case(ss.SS_F64, [M64, -M64] * 1000, "f64 cancellation pairs", F64_TOL)
    # mixed exponents and subnormals
    sub = value_from_bits(1, ss.SS_F32)  # smallest subnormal
    exact_bound_case(ss.SS_F32, [1e30, 1.0, 1e-30, sub] * 800,
                     "f32 mixed exponents/subnormal", F32_TOL)
    sub64 = value_from_bits(1, ss.SS_F64)
    exact_bound_case(ss.SS_F64, [1e300, 1.0, 1e-300, sub64] * 400,
                     "f64 mixed exponents/subnormal", F64_TOL)
    # adversarial rounding-trap sequence: alternating values around ulp edges
    traps32 = []
    for k in range(3000):
        u = 0x40000000 + (k % 0x1000)  # floats around 2.0..~2.0005
        traps32.append(value_from_bits(u, ss.SS_F32))
        traps32.append(-value_from_bits(u + 1, ss.SS_F32))
    exact_bound_case(ss.SS_F32, traps32, "f32 ulp-edge traps", F32_TOL)


# ---------------------------------------------------------------------------
# 2. Bit-exact thread-count invariance
# ---------------------------------------------------------------------------

def test_thread_invariance():
    ss.set_threads(16)
    rng = random.Random(99)
    n = 400000
    cases = [
        (ss.SS_F32, "f", [rng.uniform(-5000, 5000) for _ in range(n)]),
        (ss.SS_F64, "d", [rng.uniform(-1e9, 1e9) for _ in range(n)]),
        (ss.SS_I64, "q", [rng.randint(-(1 << 60), 1 << 60) for _ in range(n)]),
    ]
    for type_id, code, vals in cases:
        src = array.array(code, vals)
        ref = ss.cumsum(src, "inc", threads=1, type_id=type_id)
        ref_exc = ss.cumsum(src, "exc", threads=1, type_id=type_id)
        for tc in (0, 2, 4, 12, 16):
            got = ss.cumsum(src, "inc", threads=tc, type_id=type_id)
            check(got.tobytes() == ref.tobytes(),
                  f"thread invariance inc type={code} tc={tc}")
            gote = ss.cumsum(src, "exc", threads=tc, type_id=type_id)
            check(gote.tobytes() == ref_exc.tobytes(),
                  f"thread invariance exc type={code} tc={tc}")
    # segmented with mixed flag patterns
    flags = bytearray(n)
    for i in range(0, n, 100):
        flags[i] = 1
    for _ in range(2000):
        flags[rng.randrange(n)] = 1
    src = array.array("f", [rng.uniform(-100, 100) for _ in range(n)])
    ref = ss.cumsum(src, "inc", threads=1, flags=flags)
    for tc in (1, 4, 16):
        got = ss.cumsum(src, "inc", threads=tc, flags=bytes(flags))
        check(got.tobytes() == ref.tobytes(),
              f"segmented thread invariance tc={tc}")
    print("  thread invariance: all type/mode/segment combinations bit-identical")


# ---------------------------------------------------------------------------
# 3. IEEE special-value prefix semantics
# ---------------------------------------------------------------------------

NAN32 = 0x7fc00000
PINF32 = 0x7f800000
NINF32 = 0xff800000
NAN64 = 0x7ff8000000000000
PINF64 = 0x7ff0000000000000
NINF64 = 0xfff0000000000000


def classify(u: int, type_id: int) -> int:
    if type_id == ss.SS_F32:
        exp = (u >> 23) & 0xFF
        frac = u & 0x7FFFFF
        if exp == 0xFF:
            return 3 if frac else (1 if not (u & 0x80000000) else 2)
        return 0
    exp = (u >> 52) & 0x7FF
    frac = u & ((1 << 52) - 1)
    if exp == 0x7FF:
        return 3 if frac else (1 if not (u & (1 << 63)) else 2)
    return 0


def combine(a: int, b: int) -> int:
    if a == 3 or b == 3:
        return 3
    if {a, b} == {1, 2}:
        return 3
    if a == 1 or b == 1:
        return 1
    if a == 2 or b == 2:
        return 2
    return 0


def test_special_semantics():
    for type_id, (cnan, cp, cn) in {
        ss.SS_F32: (NAN32, PINF32, NINF32),
        ss.SS_F64: (NAN64, PINF64, NINF64),
    }.items():
        code = ss._TYPE_CODE[type_id][0]
        # Build a token stream with exact special bit patterns.
        raw_u = [
            0x00000001 if type_id == ss.SS_F32 else 1,  # subnormal-ish finite
            cp,                                         # +inf
            bits_of(1.0, type_id),                      # finite 1
            cn,                                         # -inf -> NaN
            cnan | (0x123 if type_id == ss.SS_F32 else 0x1234),  # NaN payload
            bits_of(-5.0, type_id),
        ]
        if type_id == ss.SS_F32:
            vals = [value_from_bits(u & 0xFFFFFFFF, type_id) for u in raw_u]
        else:
            vals = [value_from_bits(u & 0xFFFFFFFFFFFFFFFF, type_id) for u in raw_u]
        arr = array.array(code, vals)
        got = ss.cumsum(arr, "inc", threads=1, type_id=type_id)
        got_bits = [bits_of(got[i], type_id) for i in range(len(vals))]
        st = 0
        expected = []
        for u in raw_u:
            st = combine(st, classify(u, type_id))
            if st == 3:
                expected.append(cnan)
            elif st == 1:
                expected.append(cp)
            elif st == 2:
                expected.append(cn)
            else:
                expected.append(None)  # numeric positions checked loosely
        for i, e in enumerate(expected):
            if e is not None:
                check(got_bits[i] == e,
                      f"special {code} pos={i} got={got_bits[i]:x} expected={e:x}")
        # exclusive shifts the classification by one
        goe = ss.cumsum(arr, "exc", threads=1, type_id=type_id)
        eb = [bits_of(goe[i], type_id) for i in range(len(vals))]
        check(eb[0] == 0, f"special {code} exclusive[0] is +0")
        for i in range(1, len(vals)):
            check(eb[i] == got_bits[i - 1],
                  f"special {code} exclusive shift at {i}")
    # A block with only +inf once seen stays +inf across many following values
    arr = array.array("f", [1.0, 2.0, math.inf, 3.0, 4.0] + [1.0] * 100)
    got = ss.cumsum(arr, "inc", threads=1)
    gb = [bits_of(v, ss.SS_F32) for v in got]
    check(all(b == PINF32 for b in gb[2:]), "single +inf sign persists")


# ---------------------------------------------------------------------------
# 4. Overflow then recovery with finite inputs
# ---------------------------------------------------------------------------

def test_overflow_recovery_py():
    m32 = value_from_bits(0x7F7FFFFF, ss.SS_F32)  # FLT_MAX
    arr = array.array("f", [m32, m32, -m32, 1.0])
    got = ss.cumsum(arr, "inc", threads=1)
    gb = [bits_of(v, ss.SS_F32) for v in got]
    check(gb[0] == 0x7F7FFFFF, f"f32 ovf y0 {gb[0]:x}")
    check(gb[1] == PINF32, f"f32 ovf y1 {gb[1]:x}")
    check(gb[2] == 0x7F7FFFFF, f"f32 recovery y2 {gb[2]:x}")
    check(math.isfinite(got[3]), "f32 post-recovery finite")

    a64 = 1e308
    arr = array.array("d", [a64, a64, -a64, 7.0])
    got = ss.cumsum(arr, "inc", threads=1)
    gb = [bits_of(v, ss.SS_F64) for v in got]
    check(gb[1] == PINF64, f"f64 ovf y1 {gb[1]:016x}")
    check(gb[2] == bits_of(a64, ss.SS_F64), f"f64 recovery y2 {gb[2]:016x}")
    check(math.isfinite(got[3]), "f64 post-recovery finite")
    # thread invariance of the extreme pattern
    got16 = ss.cumsum(arr, "inc", threads=16)
    check(got16.tobytes() == got.tobytes(), "overflow pattern thread-invariant")


# ---------------------------------------------------------------------------
# 5. Segmented reference + extremes + in-place
# ---------------------------------------------------------------------------

def segment_head(flags, i):
    h = i
    while h > 0 and flags[h] == 0:
        h -= 1
    return h


def s64_from_u(u):
    u &= 0xFFFFFFFFFFFFFFFF
    return u - (1 << 64) if u & (1 << 63) else u


def py_segmented_ref(xs, flags, mode, type_id):
    out = []
    n = len(xs)
    for i in range(n):
        h = segment_head(flags, i)
        if type_id == ss.SS_I64:
            if mode == "exc" and i == h:
                out.append(0)
                continue
            end = i + 1 if mode == "inc" else i
            s = 0
            for k in range(h, end):
                s = (s + xs[k]) & 0xFFFFFFFFFFFFFFFF
            out.append(s64_from_u(s))
        else:
            end = i + 1 if mode == "inc" else i
            s = Fraction(0)
            for k in range(h, end):
                s += Fraction(xs[k])
            out.append(round_to_type(s, type_id))
    return out


def test_segmented_py():
    rng = random.Random(7)
    n = 30000
    for type_id, code in ((ss.SS_F32, "f"), (ss.SS_F64, "d"), (ss.SS_I64, "q")):
        if type_id == ss.SS_I64:
            vals = [rng.randint(-10**9, 10**9) for _ in range(n)]
        elif type_id == ss.SS_F32:
            vals = [rng.uniform(-1000, 1000) for _ in range(n)]
        else:
            vals = [rng.uniform(-1e6, 1e6) for _ in range(n)]
        flags = bytearray(n)
        p = 0
        while p < n:
            flags[p] = 1
            p += rng.randint(1, 300)
        flags[0] = 1
        src = array.array(code, vals)
        for mode in ("inc", "exc"):
            got = ss.cumsum(src, mode, threads=1, flags=bytes(flags), type_id=type_id)
            ref = py_segmented_ref(list(src), flags, mode, type_id)
            if type_id == ss.SS_I64:
                check(list(got) == ref, f"segmented i64 {mode} exact")
            else:
                tol = F32_TOL if type_id == ss.SS_F32 else F64_TOL
                xs = list(src)
                for i in range(n):
                    h = segment_head(flags, i)
                    end = i + 1 if mode == "inc" else i
                    scale = sum((abs(Fraction(xs[k])) for k in range(h, end)),
                                Fraction(0))
                    exact = sum((Fraction(xs[k]) for k in range(h, end)), Fraction(0))
                    check(abs(Fraction(got[i]) - exact) <= tol * scale + Fraction(1, 10**12),
                          f"segmented {code} {mode} i={i}")
            g16 = ss.cumsum(src, mode, threads=16, flags=bytes(flags), type_id=type_id)
            check(g16.tobytes() == got.tobytes(),
                  f"segmented {code} {mode} thread-invariant")
    # extremes via the wrapper
    n = 5000
    src = array.array("f", [rng.uniform(-10, 10) for _ in range(n)])
    allf = bytes([1]) * n
    g_all = ss.cumsum(src, "inc", threads=16, flags=allf)
    check(g_all.tobytes() == src.tobytes(), "all-heads inclusive copies input")
    g_all_e = ss.cumsum(src, "exc", threads=1, flags=allf)
    check(all(bits_of(v, ss.SS_F32) == 0 for v in g_all_e),
          "all-heads exclusive all +0")
    one = bytearray(n); one[0] = 1
    g_one = ss.cumsum(src, "inc", threads=16, flags=bytes(one))
    g_ord = ss.cumsum(src, "inc", threads=16)
    check(g_one.tobytes() == g_ord.tobytes(), "only-first equals ordinary")
    # in-place aliasing (same array as input and output)
    a = array.array("f", [1.0, 2.0, 3.0, 4.0, 5.0] * 1000)
    ref = ss.cumsum(a[:], "inc", threads=1)
    got = ss.cumsum(a, "inc", threads=1, out=a)
    check(got is a and a.tobytes() == ref.tobytes(), "in-place f32 alias correct")
    af = bytearray(len(a))
    fl = bytes([1 if i % 7 == 0 else 0 for i in range(len(a))])
    b = array.array("f", [rng.uniform(-5, 5) for _ in range(len(a))])
    refseg = ss.cumsum(b[:], "inc", threads=1, flags=fl)
    gotseg = ss.cumsum(b, "inc", threads=1, flags=fl, out=b)
    check(b.tobytes() == refseg.tobytes(), "in-place segmented alias correct")


# ---------------------------------------------------------------------------
# 6. Concurrency correctness + latency report
# ---------------------------------------------------------------------------

def test_concurrency_py():
    ss.set_threads(16)
    n = 152000
    rng = random.Random(123)
    base = array.array("f", [rng.uniform(-100, 100) for _ in range(n)])
    ref = ss.cumsum(base, "inc", threads=1)
    errors = []
    lat = []
    lock = threading.Lock()

    def worker():
        for _ in range(5):
            out = array.array("f", [0.0]) * n
            t0 = time.perf_counter()
            ss.cumsum(base, "inc", threads=0, out=out)
            dt = (time.perf_counter() - t0) * 1e6
            with lock:
                lat.append(dt)
            if out.tobytes() != ref.tobytes():
                errors.append("mismatch")

    ts = [threading.Thread(target=worker) for _ in range(100)]
    t0 = time.perf_counter()
    for t in ts: t.start()
    for t in ts: t.join()
    wall = (time.perf_counter() - t0) * 1000
    check(not errors, f"100 concurrent calls correct ({len(errors)} errors)")
    lat.sort()
    p99 = lat[int(0.99 * (len(lat) - 1))]
    solo = []
    for _ in range(20):
        out = array.array("f", [0.0]) * n
        t0 = time.perf_counter()
        ss.cumsum(base, "inc", threads=0, out=out)
        solo.append((time.perf_counter() - t0) * 1e6)
    solo.sort()
    solo_p99 = solo[int(0.99 * (len(solo) - 1))]
    print(f"  concurrency: 100 threads x5 calls, wall={wall:.0f}ms "
          f"solo p99={solo_p99:.0f}us conc p99={p99:.0f}us ratio={p99/max(solo_p99,1):.2f}")


def main():
    print(f"stable_scan Python oracle suite (binding version {ss.version()}, "
          f"block={ss.block_size()})")
    test_exact_bounds()
    test_thread_invariance()
    test_special_semantics()
    test_overflow_recovery_py()
    test_segmented_py()
    test_concurrency_py()
    ss.shutdown()
    print(f"\n==== {PASSES} checks passed, {len(FAILS)} failed ====")
    if FAILS:
        for m in FAILS[:20]:
            print("  FAIL:", m)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
