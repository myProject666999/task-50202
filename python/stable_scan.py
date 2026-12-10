"""
stable_scan - Python binding for the deterministic stable cumulative-sum
component (libstable_scan.so) via ctypes.

No third-party dependencies: inputs/outputs are ``array.array`` objects with
type codes ``'f'`` (float32), ``'d'`` (float64) or ``'q'`` (int64).

Example
-------
>>> from stable_scan import cumsum
>>> import array
>>> out = cumsum(array.array('f', [1.0, 2.0, 3.0]), mode='inc', threads=1)
>>> list(out)
[1.0, 3.0, 6.0]

The result bits are identical for every thread count on the same machine;
see README.md for the semantic and error-bound contract.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Optional, Sequence, Union

__all__ = [
    "cumsum",
    "cumsum_rows",
    "set_threads",
    "shutdown",
    "version",
    "block_size",
    "SS_F32",
    "SS_F64",
    "SS_I64",
    "SS_INCLUSIVE",
    "SS_EXCLUSIVE",
    "ScanError",
]

SS_F32 = 0
SS_F64 = 1
SS_I64 = 2

SS_INCLUSIVE = 0
SS_EXCLUSIVE = 1

_TYPE_CODE = {
    SS_F32: ("f", ctypes.c_float, 4),
    SS_F64: ("d", ctypes.c_double, 8),
    SS_I64: ("q", ctypes.c_int64, 8),
}

_MODE = {"inc": SS_INCLUSIVE, "inclusive": SS_INCLUSIVE,
         "exc": SS_EXCLUSIVE, "exclusive": SS_EXCLUSIVE}


class ScanError(RuntimeError):
    pass


class _Options(ctypes.Structure):
    _fields_ = [
        ("threads", ctypes.c_int32),
        ("segmented", ctypes.c_int32),
        ("flags", ctypes.POINTER(ctypes.c_uint8)),
        ("reserved", ctypes.c_int32 * 4),
    ]


def _find_library() -> str:
    env = os.environ.get("STABLE_SCAN_LIB")
    if env and os.path.exists(env):
        return env
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / "libstable_scan.so",
        here.parent / "build" / "libstable_scan.so",
        here / "libstable_scan.so",
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    # Fall back to the linker search path.
    return "libstable_scan.so"


_lib = ctypes.CDLL(_find_library())
_lib.ss_scan.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_size_t, ctypes.POINTER(_Options),
]
_lib.ss_scan.restype = ctypes.c_int
_lib.ss_scan_rows.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
    ctypes.POINTER(_Options),
]
_lib.ss_scan_rows.restype = ctypes.c_int
_lib.ss_set_global_threads.argtypes = [ctypes.c_int]
_lib.ss_set_global_threads.restype = ctypes.c_int
_lib.ss_global_threads.argtypes = []
_lib.ss_global_threads.restype = ctypes.c_int
_lib.ss_shutdown.argtypes = []
_lib.ss_shutdown.restype = None
_lib.ss_version.argtypes = []
_lib.ss_version.restype = ctypes.c_char_p
_lib.ss_block_size.argtypes = [ctypes.c_int]
_lib.ss_block_size.restype = ctypes.c_size_t


def version() -> str:
    return _lib.ss_version().decode()


def block_size(type_id: int = SS_F32) -> int:
    return int(_lib.ss_block_size(type_id))


def set_threads(n: int) -> None:
    """Size the process-global worker pool (0 = hardware concurrency)."""
    rc = _lib.ss_set_global_threads(int(n))
    if rc != 0:
        raise ScanError(f"ss_set_global_threads failed: {rc}")


def shutdown() -> None:
    """Destroy the global pool and release all worker resources."""
    _lib.ss_shutdown()


def _as_array(x: Union["array.array", Sequence[float], bytes], type_id: int):
    """Coerce input to an ``array.array`` of the requested type code."""
    import array as _array

    code = _TYPE_CODE[type_id][0]
    if isinstance(x, _array.array):
        if x.typecode != code:
            raise ScanError(f"array typecode {x.typecode!r} != required {code!r}")
        return x
    if isinstance(x, (bytes, bytearray, memoryview)):
        a = _array.array(code)
        a.frombytes(bytes(x))
        return a
    a = _array.array(code)
    a.extend(x)
    return a


def _make_options(threads: int, flags: Optional[bytes]):
    """Return (options, keepalive); keepalive must stay alive during the call."""
    opt = _Options()
    opt.threads = int(threads)
    keepalive = []
    if flags is not None:
        opt.segmented = 1
        arr = (ctypes.c_uint8 * len(flags)).from_buffer_copy(flags)
        keepalive.append(arr)
        opt.flags = ctypes.cast(arr, ctypes.POINTER(ctypes.c_uint8))
    return opt, keepalive


def cumsum(
    x: Union["array.array", Sequence[float]],
    mode: Union[str, int] = "inc",
    threads: int = 0,
    flags: Optional[Sequence[int]] = None,
    out: Optional["array.array"] = None,
    type_id: Optional[int] = None,
) -> "array.array":
    """
    Stable prefix sum of ``x``.

    ``x`` may be an ``array.array('f'|'d'|'q')`` (type inferred) or any
    numeric sequence with explicit ``type_id``.  ``mode`` is ``'inc'``
    (inclusive, default) or ``'exc'`` (exclusive; first value is +0).
    ``threads``: 1 = caller thread only; 0 = shared pool; >1 = pool hint.
    ``flags``: optional byte sequence marking segment heads (segmented scan).
    ``out``: optional preallocated ``array.array`` of the same type and length
    (may alias ``x`` for in-place operation only when it is the same object).
    Returns the output array.
    """
    import array as _array

    if type_id is None:
        if isinstance(x, _array.array):
            type_id = {"f": SS_F32, "d": SS_F64, "q": SS_I64}[x.typecode]
        else:
            type_id = SS_F64
    code, ctype, esz = _TYPE_CODE[type_id]
    src = _as_array(x, type_id)
    n = len(src)
    if out is None:
        dst = _array.array(code, [0]) * n
    else:
        if out.typecode != code or len(out) != n:
            raise ScanError("out must be an array of matching type and length")
        dst = out

    m = _MODE[mode] if isinstance(mode, str) else int(mode)
    flags_bytes = bytes(flags) if flags is not None else None
    opt, keepalive = _make_options(threads, flags_bytes)
    in_ptr = ctypes.addressof(ctype.from_buffer(src)) if n else None
    out_ptr = ctypes.addressof(ctype.from_buffer(dst)) if n else None
    rc = _lib.ss_scan(type_id, m, in_ptr, out_ptr, n, ctypes.byref(opt))
    del keepalive, opt
    if rc != 0:
        raise ScanError(f"ss_scan failed with code {rc}")
    return dst


def cumsum_rows(
    x: "array.array",
    rows: int,
    row_len: int,
    stride: Optional[int] = None,
    mode: Union[str, int] = "inc",
    threads: int = 0,
    out: Optional["array.array"] = None,
    type_id: Optional[int] = None,
) -> "array.array":
    """
    Scan ``rows`` independent rows of ``row_len`` elements in a flat array with
    element stride ``stride`` (default = row_len, tightly packed).
    """
    import array as _array

    if type_id is None:
        type_id = {"f": SS_F32, "d": SS_F64, "q": SS_I64}[x.typecode]
    code, ctype, esz = _TYPE_CODE[type_id]
    if stride is None:
        stride = row_len
    if stride < row_len:
        raise ScanError("stride must be >= row_len")
    if len(x) < rows * stride:
        raise ScanError("input too small for rows*stride")
    if out is None:
        dst = _array.array(code, [0]) * (rows * stride)
    else:
        dst = out
    m = _MODE[mode] if isinstance(mode, str) else int(mode)
    opt = _Options()
    opt.threads = int(threads)
    rc = _lib.ss_scan_rows(
        type_id, m,
        ctypes.addressof(ctype.from_buffer(x)),
        ctypes.addressof(ctype.from_buffer(dst)),
        rows, row_len, stride, ctypes.byref(opt),
    )
    if rc != 0:
        raise ScanError(f"ss_scan_rows failed with code {rc}")
    return dst
