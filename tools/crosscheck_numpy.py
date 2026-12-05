#!/usr/bin/env python3
"""tools/crosscheck_numpy.py — differential test of landlord against real NumPy.

The in-language `selftest` and `tests/test_landlord.mt` check landlord against
values that were themselves written by hand. That catches regressions but not
a *shared* misconception: if a hand-written expectation was wrong, the check
freezes the bug in place. (The FFT twiddle sign bug in 0.5.0 is exactly that
class of defect -- every hand-written check passed while `fft` returned the
conjugate of the true transform for every even length >= 4.)

This tool closes that hole. It computes expectations with a real NumPy
installation, emits one Spid3r program that exercises the same inputs, runs it,
and compares numerically with a per-case tolerance. Nothing is hard-coded on
the landlord side, so a wrong answer cannot be self-consistent.

Usage:
    python tools/crosscheck_numpy.py              # run everything
    python tools/crosscheck_numpy.py -v           # per-case detail
    python tools/crosscheck_numpy.py -k fft       # only labels containing "fft"
    python tools/crosscheck_numpy.py --keep       # keep the generated .mt file

Exit code is 0 only when every case passes.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import warnings

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN_DIR = os.path.join(ROOT, "build", "tmp")
GEN_FILE = os.path.join(GEN_DIR, "crosscheck.mt")

# Default tolerances. float64 arithmetic differs from NumPy's SIMD/SIMD-ordered
# kernels, so exact equality is not a meaningful target; 1e-9 relative is far
# tighter than any real disagreement (the bugs this tool exists to find are
# order-1 or sign errors, not last-bit noise).
RTOL = 1e-9
ATOL = 1e-12


# ---------------------------------------------------------------------------
# Spid3r literal emission
# ---------------------------------------------------------------------------

def num_lit(v) -> str:
    """Render a Python scalar as a Spid3r literal."""
    if isinstance(v, (bool, np.bool_)):
        return "true" if bool(v) else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    f = float(v)
    if np.isnan(f):
        return "nan()"
    if np.isinf(f):
        return "inf()" if f > 0 else "-inf()"
    return repr(f)


def arr_lit(a) -> str:
    """Render a NumPy array as a nested `list(...)` expression."""
    a = np.asarray(a)
    if a.ndim == 0:
        return num_lit(a.item())
    return "list(" + ", ".join(arr_lit(x) for x in a) + ")"


def arr_expr(a, dtype: str | None = None) -> str:
    """A Spid3r expression that builds the given array."""
    base = f"ll.array({arr_lit(a)}, null)"
    if dtype is None:
        return base
    return f'll.astype({base}, "{dtype}")'


def flat(a) -> np.ndarray:
    return np.asarray(a, dtype=float).ravel()


def text_file(name: str, text: str) -> str:
    """Write a text fixture under build/tmp and return its root-relative path.

    File-based IO cases cannot be expressed as an inline Spid3r expression, so
    the fixture is created here from the same NumPy-side data and referenced
    by path in the generated program.
    """
    os.makedirs(GEN_DIR, exist_ok=True)
    path = os.path.join(GEN_DIR, name)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return os.path.relpath(path, ROOT).replace("\\", "/")


def binary_file(name: str, a) -> str:
    """Write a raw little-endian fixture with numpy.ndarray.tofile()."""
    os.makedirs(GEN_DIR, exist_ok=True)
    path = os.path.join(GEN_DIR, name)
    np.asarray(a).tofile(path)
    return os.path.relpath(path, ROOT).replace("\\", "/")


def cplx(z) -> np.ndarray:
    """Interleave a complex array as (re, im, re, im, ...), landlord's layout."""
    z = np.asarray(z)
    return np.stack([z.real, z.imag], axis=-1).ravel()


def cplx_arr(z) -> np.ndarray:
    """Shape a complex array as `z.shape + (2,)` for feeding back into landlord."""
    z = np.asarray(z)
    return np.stack([z.real, z.imag], axis=-1)


def companion(coeffs) -> np.ndarray:
    """numpy.polycompanion, reimplemented (numpy 2.x dropped the poly1d helpers).

    The last column is the reversed, negated tail of the coefficient list:
    for p(x) = a_n x^n + ... + a_0 it is -[a_0, a_1, ..., a_{n-1}] / a_n.
    """
    c = np.asarray(coeffs, dtype=float)
    nz = np.nonzero(c)[0]
    c = c[nz[0]:] if nz.size else c
    n = len(c) - 1
    out = np.zeros((n, n))
    out[:, -1] = -c[:0:-1] / c[0]
    if n > 1:
        out[np.arange(1, n), np.arange(n - 1)] = 1.0
    return out


# ---------------------------------------------------------------------------
# Case registry
# ---------------------------------------------------------------------------

class Registry:
    def __init__(self) -> None:
        self.cases: list[dict] = []
        self.blocks: list[tuple[str, str, list[tuple[str, np.ndarray, float, float]]]] = []

    def add(self, label: str, expr: str, want, kind: str = "array",
            rtol: float = RTOL, atol: float = ATOL, unordered: bool = False) -> None:
        self.cases.append({
            "label": label, "expr": expr, "want": flat(want),
            "kind": kind, "rtol": rtol, "atol": atol, "unordered": unordered,
        })

    def block(self, name: str, code: str,
              expect: list[tuple[str, np.ndarray, float, float]]) -> None:
        """A hand-written Spid3r block that prints several @@label lines."""
        self.blocks.append((name, code, expect))


def build_registry() -> Registry:
    reg = Registry()
    rng = np.random.default_rng(20261205)

    # --- shared inputs -----------------------------------------------------
    A = rng.uniform(-3.0, 3.0, 7)          # general 1-D
    B = rng.uniform(-3.0, 3.0, 7)          # general 1-D, second operand
    P = rng.uniform(0.5, 3.0, 7)           # strictly positive
    M = rng.uniform(-3.0, 3.0, (3, 4))     # 2-D
    N = rng.uniform(-3.0, 3.0, (3, 4))     # 2-D, second operand
    S = rng.uniform(-3.0, 3.0, (4, 3))     # 2-D, matmul rhs

    VN = np.array([np.nan, np.nan, 1.0, np.nan])
    NAN_ARR = arr_expr(VN)   # shared by the NaN-ordering cases below
    BN = np.array([np.nan, 1.0])
    NAN_B = arr_expr(BN)

    a, b, p = arr_expr(A), arr_expr(B), arr_expr(P)
    m, n, s = arr_expr(M), arr_expr(N), arr_expr(S)

    # --- elementwise binary ------------------------------------------------
    binary = [
        ("add", "ll.add", np.add),
        ("subtract", "ll.subtract", np.subtract),
        ("multiply", "ll.multiply", np.multiply),
        ("divide", "ll.divide", np.divide),
        ("modulo", "ll.modulo", np.mod),
        ("maximum", "ll.maximum", np.maximum),
        ("minimum", "ll.minimum", np.minimum),
        ("fmax", "ll.fmax", np.fmax),
        ("fmin", "ll.fmin", np.fmin),
        ("hypot", "ll.hypot", np.hypot),
        ("arctan2", "ll.arctan2", np.arctan2),
    ]
    for label, fn, npfn in binary:
        reg.add(f"elem.{label}", f"{fn}({a}, {b})", npfn(A, B))

    reg.add("elem.power", f"ll.power({p}, {arr_expr(np.full(7, 1.5))})", np.power(P, 1.5))

    # --- elementwise unary -------------------------------------------------
    unary = [
        ("sqrt", "ll.sqrt", np.sqrt, P),
        ("exp", "ll.exp", np.exp, A / 3.0),
        ("log", "ll.log", np.log, P),
        ("sin", "ll.sin", np.sin, A),
        ("cos", "ll.cos", np.cos, A),
        ("tan", "ll.tan", np.tan, A / 4.0),
        ("arctan", "ll.arctan", np.arctan, A),
        ("sinh", "ll.sinh", np.sinh, A),
        ("cosh", "ll.cosh", np.cosh, A),
        ("tanh", "ll.tanh", np.tanh, A),
        ("abs", "ll.abs", np.abs, A),
        ("sign", "ll.sign", np.sign, A),
        ("floor", "ll.floor", np.floor, A),
        ("ceil", "ll.ceil", np.ceil, A),
        ("square", "ll.square", np.square, A),
        ("reciprocal", "ll.reciprocal", np.reciprocal, P),
        ("degrees", "ll.degrees", np.degrees, A),
        ("radians", "ll.radians", np.radians, A),
        ("expm1", "ll.expm1", np.expm1, A / 5.0),
        ("log1p", "ll.log1p", np.log1p, P / 5.0),
        ("cbrt", "ll.cbrt", np.cbrt, A),
    ]
    for label, fn, npfn, src in unary:
        reg.add(f"elem.{label}", f"{fn}({arr_expr(src)})", npfn(src))

    reg.add("elem.round", f"ll.round({a}, 2)", np.round(A, 2))
    # Banker's rounding: half-to-even for both signs, odd/even decimal counts,
    # and binary-representation edge cases (2.675, 1.005, ...).
    TIE0 = np.array([-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5])
    reg.add("elem.round_ties0", f"ll.round({arr_expr(TIE0)}, 0)",
            np.round(TIE0, 0), rtol=0, atol=0)
    TIE1 = np.array([0.05, 0.15, 0.25, 0.35, -0.05, -0.15, 1.25, -2.35])
    reg.add("elem.round_ties1", f"ll.round({arr_expr(TIE1)}, 1)",
            np.round(TIE1, 1), rtol=1e-15, atol=0)
    TIE2 = np.array([0.125, 0.375, -0.125, 2.675, 1.005, 4.285])
    reg.add("elem.round_ties2", f"ll.round({arr_expr(TIE2)}, 2)",
            np.round(TIE2, 2), rtol=1e-15, atol=0)
    TIE3 = np.array([0.0625, 0.1875, -0.0625, -0.3125])
    reg.add("elem.round_ties3", f"ll.round({arr_expr(TIE3)}, 3)",
            np.round(TIE3, 3), rtol=1e-15, atol=0)
    TIEN = np.array([15.0, 25.0, 35.0, -15.0, -25.0, -35.0])
    reg.add("elem.round_ties_negdec", f"ll.round({arr_expr(TIEN)}, -1)",
            np.round(TIEN, -1), rtol=0, atol=0)
    reg.add("elem.clip", f"ll.clip({a}, -1.0, 1.0)", np.clip(A, -1.0, 1.0))

    # --- reductions --------------------------------------------------------
    reg.add("red.sum", f"ll.sum({a})", np.sum(A), kind="scalar")
    reg.add("red.prod", f"ll.prod({arr_expr(A / 4.0)})", np.prod(A / 4.0), kind="scalar")
    reg.add("red.mean", f"ll.mean({a})", np.mean(A), kind="scalar")
    reg.add("red.std", f"ll.std({a}, 0, null, false)", np.std(A, ddof=0), kind="scalar")
    reg.add("red.std_ddof1", f"ll.std({a}, 1, null, false)", np.std(A, ddof=1), kind="scalar")
    reg.add("red.var", f"ll.var({a}, 0, null, false)", np.var(A, ddof=0), kind="scalar")
    reg.add("red.min", f"ll.min({a})", np.min(A), kind="scalar")
    reg.add("red.max", f"ll.max({a})", np.max(A), kind="scalar")
    reg.add("red.argmin", f"ll.argmin({a})", np.argmin(A), kind="scalar")
    reg.add("red.argmax", f"ll.argmax({a})", np.argmax(A), kind="scalar")
    reg.add("red.median", f"ll.median({a})", np.median(A), kind="scalar")
    reg.add("red.percentile", f"ll.percentile({a}, 37.5)", np.percentile(A, 37.5), kind="scalar")
    # L1.2: q list, interpolation methods, axis reduction, legacy spelling.
    QL = [0.0, 25.0, 50.0, 75.0, 100.0]
    ql = "list(" + ", ".join(num_lit(q) for q in QL) + ")"
    reg.add("red.pct_list", f"ll.percentile({a}, {ql})", np.percentile(A, QL))
    for meth in ["lower", "higher", "midpoint", "nearest"]:
        reg.add(f"red.pct_{meth}", f"ll.percentile({a}, {ql}, null, \"{meth}\")",
                np.percentile(A, QL, method=meth))
    reg.add("red.pct_interp_legacy", f"ll.percentile({a}, {ql}, null, \"linear\", \"lower\")",
            np.percentile(A, QL, method="lower"))
    reg.add("red.pct_axis0", f"ll.percentile({m}, 50.0, 0)", np.percentile(M, 50.0, axis=0))
    reg.add("red.pct_axis1", f"ll.percentile({m}, 25.0, 1)", np.percentile(M, 25.0, axis=1))
    reg.add("red.pct_axis_qlist", f"ll.percentile({m}, {ql}, 0)",
            np.percentile(M, QL, axis=0))
    reg.add("red.pct_axis_qlist1", f"ll.percentile({m}, {ql}, 1)",
            np.percentile(M, QL, axis=1))
    reg.add("red.quantile", f"ll.quantile({a}, 0.375)", np.quantile(A, 0.375), kind="scalar")
    reg.add("red.ptp", f"ll.ptp({a})", np.ptp(A), kind="scalar")
    reg.add("red.cumsum", f"ll.cumsum({a})", np.cumsum(A))
    reg.add("red.cumprod", f"ll.cumprod({arr_expr(A / 4.0)})", np.cumprod(A / 4.0))

    reg.add("red.sum_axis0", f"ll.sum({m}, 0, false)", np.sum(M, axis=0))
    reg.add("red.sum_axis1", f"ll.sum({m}, 1, false)", np.sum(M, axis=1))
    reg.add("red.mean_axis0", f"ll.mean({m}, 0, false)", np.mean(M, axis=0))
    reg.add("red.max_axis1", f"ll.max({m}, 1, false)", np.max(M, axis=1))
    reg.add("red.cumsum_axis1", f"ll.cumsum({m}, 1)", np.cumsum(M, axis=1))

    # --- arange / linspace edge semantics (roadmap L1.10) -------------------
    # The float-step arange length rule (ceil((stop-start)/step) + element
    # i = start + i*step) and linspace's pinned endpoint are compared
    # bit-exactly against NumPy; accumulation-based step walks diverge here.
    reg.add("crt.arange_int", "ll.arange(0, 6, 2)", np.arange(0, 6, 2), rtol=0, atol=0)
    reg.add("crt.arange_int_neg", "ll.arange(5, 0, -2)", np.arange(5, 0, -2), rtol=0, atol=0)
    reg.add("crt.arange_float_step", "ll.arange(0.3, 0.9, 0.1)",
            np.arange(0.3, 0.9, 0.1), rtol=0, atol=0)
    # regression: pre-fix accumulation returned 11 samples here, numpy 10
    reg.add("crt.arange_float_drift", "ll.arange(2.88, 3.38, 0.05)",
            np.arange(2.88, 3.38, 0.05), rtol=0, atol=0)
    reg.add("crt.arange_float_tiny", "ll.arange(0, 1, 0.1)",
            np.arange(0, 1, 0.1), rtol=0, atol=0)
    reg.add("crt.arange_float_neg", "ll.arange(1.0, 0.0, -0.3)",
            np.arange(1.0, 0.0, -0.3), rtol=0, atol=0)
    reg.add("crt.arange_mixed", "ll.arange(0, 5, 0.5)",
            np.arange(0, 5, 0.5), rtol=0, atol=0)
    reg.add("crt.arange_empty_back", "ll.arange(1.0, 5.0, -0.5)",
            np.arange(1.0, 5.0, -0.5), rtol=0, atol=0)
    reg.add("crt.arange_empty_eq", "ll.arange(2.0, 2.0, 0.25)",
            np.arange(2.0, 2.0, 0.25), rtol=0, atol=0)
    reg.add("crt.linspace_endpoint", "ll.linspace(0.1, 0.9, 3, true)",
            np.linspace(0.1, 0.9, 3), rtol=0, atol=0)
    reg.add("crt.linspace_last_exact", "ll.linspace(0.1, 0.7, 10, true)",
            np.linspace(0.1, 0.7, 10), rtol=0, atol=0)
    reg.add("crt.linspace_noend", "ll.linspace(0.0, 10.0, 5, false)",
            np.linspace(0.0, 10.0, 5, endpoint=False), rtol=0, atol=0)
    reg.add("crt.linspace_num1", "ll.linspace(3.0, 9.0, 1, true)",
            np.linspace(3.0, 9.0, 1), rtol=0, atol=0)
    reg.add("crt.linspace_num1_noend", "ll.linspace(3.0, 9.0, 1, false)",
            np.linspace(3.0, 9.0, 1, endpoint=False), rtol=0, atol=0)
    reg.add("crt.linspace_num0", "ll.linspace(0.0, 1.0, 0, true)",
            np.linspace(0.0, 1.0, 0), rtol=0, atol=0)

    # --- linalg ------------------------------------------------------------
    # dot() now follows numpy's ndim dispatch; the old flattened scalar form
    # lives on as vdot(). All four dot shapes are pinned against np.dot.
    reg.add("la.dot", f"ll.dot({a}, {b})", np.dot(A, B), kind="scalar")
    reg.add("la.dot_22", f"ll.dot({m}, {s})", np.dot(M, S))
    V4 = rng.uniform(-3.0, 3.0, 4)
    V3 = rng.uniform(-3.0, 3.0, 3)
    v4, v3 = arr_expr(V4), arr_expr(V3)
    reg.add("la.dot_21", f"ll.dot({m}, {v4})", np.dot(M, V4))
    reg.add("la.dot_12", f"ll.dot({v3}, {m})", np.dot(V3, M))
    reg.add("la.matmul", f"ll.matmul({m}, {s})", M @ S)
    reg.add("la.inner", f"ll.inner({a}, {b})", np.inner(A, B), kind="scalar")
    reg.add("la.vdot", f"ll.vdot({a}, {b})", np.vdot(A, B), kind="scalar")
    reg.add("la.vdot_2d", f"ll.vdot({m}, {s})", np.vdot(M, S), kind="scalar")
    reg.add("la.outer", f"ll.outer({a}, {b})", np.outer(A, B))
    reg.add("la.tensordot", f"ll.tensordot({m}, {s}, 1)", np.tensordot(M, S, axes=1))
    # L1.4: explicit axis pairs, possibly of different rank than the inputs.
    T3 = rng.uniform(-2.0, 2.0, (2, 3, 4))
    T4 = rng.uniform(-2.0, 2.0, (4, 2, 5))
    t3, t4 = arr_expr(T3), arr_expr(T4)
    reg.add("la.tensordot_axes_pair", f"ll.tensordot({t3}, {t4}, list(list(0, 2), list(1, 0)))",
            np.tensordot(T3, T4, axes=([0, 2], [1, 0])))
    reg.add("la.tensordot_axes_single", f"ll.tensordot({t3}, {t4}, list(list(2), list(0)))",
            np.tensordot(T3, T4, axes=([2], [0])))
    reg.add("la.tensordot_axes_negative", f"ll.tensordot({t3}, {t4}, list(list(-1), list(0)))",
            np.tensordot(T3, T4, axes=([-1], [0])))
    reg.add("la.tensordot_axes_diff_rank", f"ll.tensordot({t3}, {n}, list(list(1, 2), list(0, 1)))",
            np.tensordot(T3, N, axes=([1, 2], [0, 1])))
    reg.add("la.tensordot_int_nd", f"ll.tensordot({t3}, {t4}, 1)",
            np.tensordot(T3, T4, axes=1))
    reg.add("la.einsum", f'll.einsum("ij,jk->ik", list({m}, {s}))', np.einsum("ij,jk->ik", M, S))
    reg.add("la.einsum_diag", f'll.einsum("ii->i", list({arr_expr(M @ M.T)}))',
            np.einsum("ii->i", M @ M.T))
    # L1.5: n operands, ellipsis broadcasting and the accepted optimize= flag.
    E3 = rng.uniform(-2.0, 2.0, (2, 3, 4))
    E2 = rng.uniform(-2.0, 2.0, (4, 5))
    E3B = rng.uniform(-2.0, 2.0, (1, 3, 4))
    E3C = rng.uniform(-2.0, 2.0, (2, 1, 4))
    e3, e2, e3b, e3c = (arr_expr(x) for x in (E3, E2, E3B, E3C))
    reg.add("la.einsum_ellipsis", f'll.einsum("...ij,jk->...ik", list({e3}, {e2}))',
            np.einsum("...ij,jk->...ik", E3, E2))
    reg.add("la.einsum_ellipsis_mid", f'll.einsum("i...j,jk->i...k", list({e3}, {e2}))',
            np.einsum("i...j,jk->i...k", E3, E2))
    reg.add("la.einsum_ellipsis_nops", f'll.einsum("i...,j...,k...->ijk...", list({e3}, {e3b}, {e3c}))',
            np.einsum("i...,j...,k...->ijk...", E3, E3B, E3C))
    reg.add("la.einsum_ellipsis_contract", f'll.einsum("...i,i->...", list({e3}, {v4}))',
            np.einsum("...i,i->...", E3, V4))
    reg.add("la.einsum_ellipsis_implicit", f'll.einsum("ij...", list({e3}))',
            np.einsum("ij...", E3))
    reg.add("la.einsum_3ops", f'll.einsum("ij,jk,kl->il", list({m}, {s}, {arr_expr(np.eye(3))}))',
            np.einsum("ij,jk,kl->il", M, S, np.eye(3)))
    reg.add("la.einsum_optimize", f'll.einsum("ij,jk->ik", list({m}, {s}), true)',
            np.einsum("ij,jk->ik", M, S, optimize=True))

    sq = M @ M.T + np.eye(3) * 3.0
    reg.add("la.det", f"ll.det({arr_expr(sq)})", np.linalg.det(sq), kind="scalar", rtol=1e-9)
    reg.add("la.inv", f"ll.inv({arr_expr(sq)})", np.linalg.inv(sq), rtol=1e-8)
    reg.add("la.solve", f"ll.solve({arr_expr(sq)}, {arr_expr(sq[:, 0])})",
            np.linalg.solve(sq, sq[:, 0]), rtol=1e-8)
    reg.add("la.norm", f"ll.norm({arr_expr(sq)}, null)", np.linalg.norm(sq), kind="scalar")
    # L1.6: ord range and axis reduction (SVD-derived orders get a looser tol).
    sqe = arr_expr(sq)
    reg.add("la.norm_v0", f"ll.norm({a}, 0)", np.linalg.norm(A, ord=0), kind="scalar", rtol=0, atol=0)
    reg.add("la.norm_v_neg1", f"ll.norm({a}, -1)", np.linalg.norm(A, ord=-1), kind="scalar")
    reg.add("la.norm_v_neg2", f"ll.norm({a}, -2)", np.linalg.norm(A, ord=-2), kind="scalar")
    reg.add("la.norm_v_inf", f"ll.norm({a}, inf())", np.linalg.norm(A, ord=np.inf), kind="scalar")
    reg.add("la.norm_v_neginf", f"ll.norm({a}, -inf())", np.linalg.norm(A, ord=-np.inf), kind="scalar")
    for label, ord_expr, npord in [("1", "1", 1), ("n1", "-1", -1),
                                   ("inf", '"inf"', np.inf),
                                   ("ninf", '"-inf"', -np.inf)]:
        reg.add(f"la.norm_m_{label}", f"ll.norm({sqe}, {ord_expr})",
                np.linalg.norm(sq, ord=npord), kind="scalar")
    reg.add("la.norm_m_fro", f"ll.norm({sqe}, \"fro\")",
            np.linalg.norm(sq, ord="fro"), kind="scalar")
    reg.add("la.norm_m_nuc", f"ll.norm({sqe}, \"nuc\")",
            np.linalg.norm(sq, ord="nuc"), kind="scalar", rtol=1e-8)
    reg.add("la.norm_m_2", f"ll.norm({sqe}, 2)",
            np.linalg.norm(sq, ord=2), kind="scalar", rtol=1e-8)
    reg.add("la.norm_m_n2", f"ll.norm({sqe}, -2)",
            np.linalg.norm(sq, ord=-2), kind="scalar", rtol=1e-8)
    reg.add("la.norm_axis0", f"ll.norm({m}, 2, 0)", np.linalg.norm(M, ord=2, axis=0))
    reg.add("la.norm_axis1", f"ll.norm({m}, 2, 1)", np.linalg.norm(M, ord=2, axis=1))
    reg.add("la.norm_axis0_inf", f"ll.norm({m}, \"inf\", 0)",
            np.linalg.norm(M, ord=np.inf, axis=0))
    reg.add("la.norm_axis1_n1", f"ll.norm({m}, -1, 1)",
            np.linalg.norm(M, ord=-1, axis=1))
    reg.add("la.norm_axis0_zero", f"ll.norm({m}, 0, 0)",
            np.linalg.norm(M, ord=0, axis=0), rtol=0, atol=0)
    reg.add("la.norm_axis0_default", f"ll.norm({m}, null, 0)",
            np.linalg.norm(M, axis=0))
    reg.add("la.trace", f"ll.trace({arr_expr(sq)})", np.trace(sq), kind="scalar")
    reg.add("la.matrix_rank", f"ll.matrix_rank({arr_expr(sq)})",
            np.linalg.matrix_rank(sq), kind="scalar")

    # --- fft (the group that found the twiddle bug) ------------------------
    x4 = rng.uniform(-2.0, 2.0, 4)
    x8 = rng.uniform(-2.0, 2.0, 8)
    x5 = rng.uniform(-2.0, 2.0, 5)
    g2 = rng.uniform(-2.0, 2.0, (2, 2))
    c3 = rng.uniform(-2.0, 2.0, (2, 3))

    reg.add("fft.fft4", f"ll.fft({arr_expr(x4)})", cplx(np.fft.fft(x4)))
    reg.add("fft.fft8", f"ll.fft({arr_expr(x8)})", cplx(np.fft.fft(x8)))
    reg.add("fft.ifft4", f"ll.ifft({arr_expr(cplx_arr(np.fft.fft(x4)))})",
            cplx(np.fft.ifft(np.fft.fft(x4))))
    reg.add("fft.rfft4", f"ll.rfft({arr_expr(x4)})", cplx(np.fft.rfft(x4)))
    reg.add("fft.rfft5", f"ll.rfft({arr_expr(x5)})", cplx(np.fft.rfft(x5)))
    reg.add("fft.irfft4", f"ll.irfft({arr_expr(cplx_arr(np.fft.rfft(x4)))})",
            np.fft.irfft(np.fft.rfft(x4)))
    reg.add("fft.irfft5", f"ll.irfft({arr_expr(cplx_arr(np.fft.rfft(x5)))})",
            np.fft.irfft(np.fft.rfft(x5)))
    reg.add("fft.fft2", f"ll.fft2({arr_expr(g2)})", cplx(np.fft.fft2(g2)))
    reg.add("fft.ifft2", f"ll.ifft2({arr_expr(cplx_arr(np.fft.fft2(g2)))})",
            cplx(np.fft.ifft2(np.fft.fft2(g2))))
    reg.add("fft.rfft2", f"ll.rfft2({arr_expr(g2)})", cplx(np.fft.rfft2(g2)))
    reg.add("fft.irfft2", f"ll.irfft2({arr_expr(cplx_arr(np.fft.rfft2(g2)))})",
            np.fft.irfft2(np.fft.rfft2(g2)))
    reg.add("fft.fftn", f"ll.fftn({arr_expr(c3)})", cplx(np.fft.fftn(c3)))
    reg.add("fft.ifftn", f"ll.ifftn({arr_expr(cplx_arr(np.fft.fftn(c3)))})",
            cplx(np.fft.ifftn(np.fft.fftn(c3))))
    reg.add("fft.rfftn", f"ll.rfftn({arr_expr(c3)})", cplx(np.fft.rfftn(c3)))
    reg.add("fft.irfftn", f"ll.irfftn({arr_expr(cplx_arr(np.fft.rfftn(c3)))})",
            np.fft.irfftn(np.fft.rfftn(c3)))
    reg.add("fft.hfft", f"ll.hfft({arr_expr(x5)})", np.fft.hfft(x5))
    reg.add("fft.ihfft", f"ll.ihfft({arr_expr(x5)})", cplx(np.fft.ihfft(x5)))
    reg.add("fft.fftfreq", "ll.fftfreq(5, 1.0)", np.fft.fftfreq(5, 1.0))
    reg.add("fft.rfftfreq", "ll.rfftfreq(8, 0.5)", np.fft.rfftfreq(8, 0.5))
    reg.add("fft.fftshift", f"ll.fftshift({arr_expr(np.fft.fftfreq(6))}, 0)",
            np.fft.fftshift(np.fft.fftfreq(6)))
    reg.add("fft.ifftshift", f"ll.ifftshift({arr_expr(np.fft.fftshift(np.fft.fftfreq(6)))}, 0)",
            np.fft.ifftshift(np.fft.fftshift(np.fft.fftfreq(6))))

    # --- polynomials -------------------------------------------------------
    pc = np.array([1.0, 0.0, -1.0])       # x^2 - 1
    qc = np.array([1.0, 1.0])             # x + 1
    xs = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    ys = np.polyval(pc, xs)

    reg.add("poly.polyval", f"ll.polyval({arr_expr(pc)}, {arr_expr(xs)})", np.polyval(pc, xs))
    reg.add("poly.polyadd", f"ll.polyadd({arr_expr(pc)}, {arr_expr(qc)})", np.polyadd(pc, qc))
    reg.add("poly.polysub", f"ll.polysub({arr_expr(pc)}, {arr_expr(qc)})", np.polysub(pc, qc))
    reg.add("poly.polymul", f"ll.polymul({arr_expr(pc)}, {arr_expr(qc)})", np.polymul(pc, qc))
    reg.add("poly.polyder", f"ll.polyder({arr_expr(pc)})", np.polyder(pc))
    reg.add("poly.polyint", f"ll.polyint({arr_expr(pc)}, 0.0)", np.polyint(pc))
    reg.add("poly.polyfit", f"ll.polyfit({arr_expr(xs)}, {arr_expr(ys)}, 2)",
            np.polyfit(xs, ys, 2), rtol=1e-8)
    reg.add("poly.polyroots", f"ll.polyroots({arr_expr(np.array([1.0, -3.0, 2.0]))})",
            np.roots([1.0, -3.0, 2.0]).real, unordered=True)
    reg.add("poly.polycompanion", f"ll.polycompanion({arr_expr(pc)})", companion(pc))

    # polydiv returns a map, so it needs a block.
    qd, rd = np.polydiv(pc, qc)
    reg.block(
        "polydiv",
        f"""    let pdv = ll.polydiv({arr_expr(pc)}, {arr_expr(qc)});
    println("@@poly.div_q " + string(ll.flatten(pdv["quotient"]).to_list()));
    println("@@poly.div_r " + string(ll.flatten(pdv["remainder"]).to_list()));""",
        [("poly.div_q", qd, RTOL, ATOL), ("poly.div_r", rd, RTOL, ATOL)],
    )

    # --- statistics --------------------------------------------------------
    # L1.3: cov/corrcoef now return matrices. The original off-diagonal
    # checks are kept, with matrix / rowvar / bias / ddof / weight cases
    # added below.
    reg.add("stat.cov", f"ll.cov({a}, {b}).at(list(0, 1))", np.cov(A, B)[0, 1],
            kind="scalar", rtol=1e-9)
    reg.add("stat.corrcoef", f"ll.corrcoef({a}, {b}).at(list(0, 1))",
            np.corrcoef(A, B)[0, 1], kind="scalar", rtol=1e-9)
    reg.add("stat.cov_mat", f"ll.cov({a}, {b})", np.cov(A, B))
    reg.add("stat.corrcoef_mat", f"ll.corrcoef({a}, {b})", np.corrcoef(A, B))
    reg.add("stat.cov_rows", f"ll.cov({m})", np.cov(M))
    reg.add("stat.cov_rowvar_false", f"ll.cov({m}, null, false)", np.cov(M, rowvar=False))
    reg.add("stat.cov_bias", f"ll.cov({m}, null, true, true)", np.cov(M, bias=True))
    reg.add("stat.cov_ddof0", f"ll.cov({m}, null, true, false, 0)", np.cov(M, ddof=0))
    reg.add("stat.cov_ddof2", f"ll.cov({m}, null, true, false, 2)", np.cov(M, ddof=2))
    reg.add("stat.corrcoef_rows", f"ll.corrcoef({m})", np.corrcoef(M))
    reg.add("stat.corrcoef_rowvar_false", f"ll.corrcoef({m}, null, false)",
            np.corrcoef(M, rowvar=False))
    FW = np.array([1, 3, 2, 4, 1, 2, 3], dtype=float)
    AW = np.array([0.5, 1.5, 2.0, 0.5, 1.0, 3.0, 1.5])
    fw, aw = arr_expr(FW), arr_expr(AW)
    reg.add("stat.cov_fw", f"ll.cov({a}, {b}, true, false, null, {fw})",
            np.cov(A, B, fweights=FW.astype(int)))
    reg.add("stat.cov_aw", f"ll.cov({a}, {b}, true, false, null, null, {aw})",
            np.cov(A, B, aweights=AW))
    reg.add("stat.cov_fw_aw", f"ll.cov({a}, {b}, true, false, null, {fw}, {aw})",
            np.cov(A, B, fweights=FW.astype(int), aweights=AW))
    reg.add("stat.cov_fw_aw_ddof0", f"ll.cov({a}, {b}, true, false, 0, {fw}, {aw})",
            np.cov(A, B, ddof=0, fweights=FW.astype(int), aweights=AW))
    reg.add("stat.average", f"ll.average({a}, null, null, false)", np.average(A),
            kind="scalar")
    w = rng.uniform(0.5, 2.0, 7)
    reg.add("stat.average_w", f"ll.average({a}, {arr_expr(w)}, null, false)",
            np.average(A, weights=w), kind="scalar")
    reg.add("stat.trapezoid", f"ll.trapezoid({a})", np.trapezoid(A), kind="scalar")
    reg.add("stat.ediff1d", f"ll.ediff1d({a})", np.ediff1d(A))

    ints = np.array([0, 3, 3, 1, 7, 2, 2, 0], dtype=int)
    reg.add("stat.bincount", f"ll.bincount({arr_expr(ints, 'int64')}, 0)",
            np.bincount(ints), rtol=0, atol=0)
    edges = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
    reg.add("stat.digitize", f"ll.digitize({a}, {arr_expr(edges)})",
            np.digitize(A, edges), rtol=0, atol=0)
    srt = np.sort(A)
    reg.add("stat.searchsorted", f"ll.searchsorted({arr_expr(srt)}, {arr_expr(B)})",
            np.searchsorted(srt, B), rtol=0, atol=0)

    hc, he = np.histogram(A, bins=5)
    reg.block(
        "histogram",
        f"""    let hst = ll.histogram({a}, 5, null, false, null);
    println("@@stat.hist " + string(ll.flatten(hst["hist"]).to_list()));
    println("@@stat.hist_edges " + string(ll.flatten(hst["edges"]).to_list()));""",
        [("stat.hist", hc, 0.0, 1e-9), ("stat.hist_edges", he, 1e-9, 1e-9)],
    )

    # --- histogram bin strategies (roadmap L1.7) ----------------------------
    # Every string strategy accepted by histogram / histogram_bin_edges is
    # checked against numpy's own estimator, including the range-truncation
    # rule (numpy restricts the data to `range` before estimating the width).
    HS = rng.uniform(-2.0, 4.0, 23)
    hs = arr_expr(HS)
    for strat in ["auto", "fd", "sturges", "scott", "sqrt", "doane", "rice"]:
        reg.add(f"hist.edges_{strat}", f'll.histogram_bin_edges({hs}, "{strat}", null, null)',
                np.histogram_bin_edges(HS, bins=strat))
    reg.add("hist.edges_int_range", f"ll.histogram_bin_edges({hs}, 4, list(-2.0, 3.5), null)",
            np.histogram_bin_edges(HS, bins=4, range=(-2.0, 3.5)))
    reg.add("hist.edges_fd_range", f'll.histogram_bin_edges({hs}, "fd", list(0.0, 3.0), null)',
            np.histogram_bin_edges(HS, bins="fd", range=(0.0, 3.0)))
    sc, se = np.histogram(HS, bins="scott")
    reg.block(
        "hist_str_bins",
        f"""    let hsb = ll.histogram({hs}, "scott", null, false, null);
    println("@@hist.str_counts " + string(ll.flatten(hsb["hist"]).to_list()));
    println("@@hist.str_edges " + string(ll.flatten(hsb["edges"]).to_list()));""",
        [("hist.str_counts", sc, 0.0, 1e-9), ("hist.str_edges", se, 1e-9, 1e-9)],
    )

    # --- set operations (roadmap L1.9) ---------------------------------------
    # Duplicate-free expectations and duplicate-carrying assume_unique=True
    # variants are both pinned. in1d returns booleans, so the masks are cast
    # to int for the string round-trip.
    SA = np.array([3.0, 1.0, 2.0, 2.0, 5.0])
    SB = np.array([2.0, 4.0, 3.0, 8.0])
    sa, sb = arr_expr(SA), arr_expr(SB)
    m2 = arr_expr(np.array([[1.0, 2.0], [3.0, 4.0]]))
    empty = arr_expr(np.array([]))
    reg.add("set.intersect", f"ll.intersect1d({sa}, {sb}, false)",
            np.intersect1d(SA, SB), rtol=0, atol=0)
    reg.add("set.intersect_au", f"ll.intersect1d({sa}, {sb}, true)",
            np.intersect1d(SA, SB, assume_unique=True), rtol=0, atol=0)
    reg.add("set.intersect_empty", f"ll.intersect1d({sa}, {empty}, false)",
            np.intersect1d(SA, []), rtol=0, atol=0)
    reg.add("set.union", f"ll.union1d({sa}, {sb})", np.union1d(SA, SB), rtol=0, atol=0)
    reg.add("set.union_empty", f"ll.union1d({empty}, {empty})", np.union1d([], []),
            rtol=0, atol=0)
    reg.add("set.diff", f"ll.setdiff1d({sa}, {sb}, false)",
            np.setdiff1d(SA, SB), rtol=0, atol=0)
    reg.add("set.diff_au", f"ll.setdiff1d({sa}, {sb}, true)",
            np.setdiff1d(SA, SB, assume_unique=True), rtol=0, atol=0)
    reg.add("set.diff_empty_b", f"ll.setdiff1d({sa}, {empty}, false)",
            np.setdiff1d(SA, []), rtol=0, atol=0)
    reg.add("set.xor", f"ll.setxor1d({sa}, {sb}, false)",
            np.setxor1d(SA, SB), rtol=0, atol=0)
    reg.add("set.xor_au", f"ll.setxor1d({sa}, {sb}, true)",
            np.setxor1d(SA, SB, assume_unique=True), rtol=0, atol=0)
    M2 = np.array([[1.0, 2.0], [3.0, 4.0]])
    reg.block(
        "in1d",
        f"""    let mask = ll.in1d({sa}, {sb}, false);
    println("@@set.in1d " + string(ll.astype(mask, "int").to_list()));
    println("@@set.in1d_invert " + string(ll.astype(ll.in1d({sa}, {sb}, true), "int").to_list()));
    println("@@set.in1d_2d " + string(ll.astype(ll.in1d({m2}, {sb}, false), "int").to_list()));
    println("@@set.in1d_empty " + string(ll.astype(ll.in1d({sa}, {empty}, false), "int").to_list()));""",
        [
            ("set.in1d", np.isin(SA, SB).astype(int), 0.0, 0.0),
            ("set.in1d_invert", np.isin(SA, SB, invert=True).astype(int), 0.0, 0.0),
            ("set.in1d_2d", np.isin(M2, SB).astype(int), 0.0, 0.0),
            ("set.in1d_empty", np.isin(SA, []).astype(int), 0.0, 0.0),
        ],
    )

    # --- NaN-aware reductions (missing data) -------------------------------
    # Every nan* entry point was previously fed only clean data, so the
    # NaN-skipping paths were never exercised. Splice two holes into a copy of
    # a base array (six valid values left) and compare against NumPy. NaN
    # input needs no special machinery: num_lit renders it as `nan()`.
    nb = rng.uniform(-3.0, 3.0, 8)
    nx = nb.copy()
    nx[2] = np.nan
    nx[5] = np.nan
    nq = nx / 4.0                       # small magnitudes for the product
    nx_lit, nq_lit = arr_expr(nx), arr_expr(nq)

    reg.add("nan.sum", f"ll.nansum({nx_lit})", np.nansum(nx), kind="scalar")
    reg.add("nan.mean", f"ll.nanmean({nx_lit})", np.nanmean(nx), kind="scalar")
    reg.add("nan.std", f"ll.nanstd({nx_lit}, 0, null, false)",
            np.nanstd(nx, ddof=0), kind="scalar")
    reg.add("nan.std_ddof1", f"ll.nanstd({nx_lit}, 1, null, false)",
            np.nanstd(nx, ddof=1), kind="scalar")
    reg.add("nan.var", f"ll.nanvar({nx_lit}, 0, null, false)",
            np.nanvar(nx, ddof=0), kind="scalar")
    reg.add("nan.var_ddof1", f"ll.nanvar({nx_lit}, 1, null, false)",
            np.nanvar(nx, ddof=1), kind="scalar")
    reg.add("nan.min", f"ll.nanmin({nx_lit})", np.nanmin(nx), kind="scalar")
    reg.add("nan.max", f"ll.nanmax({nx_lit})", np.nanmax(nx), kind="scalar")
    reg.add("nan.median", f"ll.nanmedian({nx_lit})", np.nanmedian(nx), kind="scalar")
    reg.add("nan.percentile", f"ll.nanpercentile({nx_lit}, 37.5)",
            np.nanpercentile(nx, 37.5), kind="scalar")
    reg.add("nan.quantile", f"ll.nanquantile({nx_lit}, 0.375)",
            np.nanquantile(nx, 0.375), kind="scalar")
    reg.add("nan.cumsum", f"ll.nancumsum({nx_lit})", np.nancumsum(nx))
    reg.add("nan.cumprod", f"ll.nancumprod({nq_lit})", np.nancumprod(nq))
    reg.add("nan.argmin", f"ll.nanargmin({nx_lit})", np.nanargmin(nx),
            kind="scalar", rtol=0, atol=0)
    reg.add("nan.argmax", f"ll.nanargmax({nx_lit})", np.nanargmax(nx),
            kind="scalar", rtol=0, atol=0)

    # All-NaN input: NumPy warns (sum -> 0.0, mean -> nan). Silence it so the
    # tool's own stderr stays clean; the values are still checked.
    nz = np.full(8, np.nan)
    nz_lit = arr_expr(nz)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        reg.add("nan.sum_all", f"ll.nansum({nz_lit})", np.nansum(nz), kind="scalar")
        reg.add("nan.mean_all", f"ll.nanmean({nz_lit})", np.nanmean(nz), kind="scalar")

    # --- NaN ordering (the sort comparator once threw on NaN) ---------------
    reg.add("nan.unique", "ll.unique(" + NAN_ARR + ").unwrap()", np.unique(VN))
    reg.add("nan.sort", "ll.sort(" + NAN_ARR + ")", np.sort(VN))
    reg.add("nan.argsort", "ll.argsort(" + NAN_ARR + ")", np.argsort(VN), rtol=0, atol=0)
    reg.add("nan.in1d", "ll.astype(ll.in1d(" + NAN_ARR + ", " + NAN_ARR + "), \"int\")", np.isin(VN, VN), rtol=0, atol=0)
    reg.add("nan.intersect", "ll.intersect1d(" + NAN_ARR + ", " + NAN_B + ")", np.intersect1d(VN, BN))
    reg.add("nan.union", "ll.union1d(" + NAN_ARR + ", " + NAN_B + ")", np.union1d(VN, BN))
    reg.add("nan.setdiff", "ll.setdiff1d(" + NAN_ARR + ", " + NAN_B + ")", np.setdiff1d(VN, BN))

    # --- dtype casts -------------------------------------------------------
    raw = np.array([0, 1, 127, 128, 200, 255], dtype=int)
    reg.add("dtype.uint8_wrap", f'll.astype({arr_expr(raw, "int64")}, "uint8")',
            (raw % 256).astype(float), rtol=0, atol=0)
    reg.add("dtype.int8_wrap", f'll.astype({arr_expr(raw, "int64")}, "int8")',
            (((raw + 128) % 256) - 128).astype(float), rtol=0, atol=0)
    reg.add("dtype.float32", f'll.astype({a}, "float32")', A.astype(np.float32).astype(float),
            rtol=1e-7)
    reg.add("dtype.float16", f'll.astype({a}, "float16")', A.astype(np.float16).astype(float),
            rtol=1e-2)

    # --- RNG: MT19937 must be bit-identical to numpy's RandomState ---------
    reg.block(
        "mt19937",
        """    let mt = gen.MT19937(0);
    let seq = list();
    let i = 0;
    while i < 8 {
        seq.push(mt.random());
        i += 1;
    }
    println("@@rng.mt19937 " + string(seq));""",
        [("rng.mt19937", np.random.RandomState(0).random_sample(8), 0.0, 0.0)],
    )
    reg.block(
        "mt19937_seed42",
        """    let mt42 = gen.MT19937(42);
    let seq42 = list();
    let j = 0;
    while j < 8 {
        seq42.push(mt42.random());
        j += 1;
    }
    println("@@rng.mt19937_42 " + string(seq42));""",
        [("rng.mt19937_42", np.random.RandomState(42).random_sample(8), 0.0, 0.0)],
    )

    # --- file IO: fixtures written by numpy, read by Spid3r ----------------
    # Inline expressions cannot create files, so each case writes a fixture
    # from numpy (np.savetxt / ndarray.tofile) and passes its path to the
    # generated Spid3r program. Expectations come from the matching numpy
    # load call on the same bytes.
    tab = rng.uniform(-2.0, 2.0, (4, 3))
    load_path = os.path.join(GEN_DIR, "xc_loadtxt.csv")
    np.savetxt(load_path, tab, delimiter=",", fmt="%.12g")
    with open(load_path, encoding="utf-8") as fh:
        load_body = fh.read()

    p_load = text_file("xc_loadtxt.csv", "# head\n" + load_body)
    reg.add("io.loadtxt_maxrows", f'll.loadtxt("{p_load}", ",", 0, "float64", 2)',
            np.loadtxt(load_path, delimiter=",", comments="#", max_rows=2), rtol=0, atol=0)
    p_custom = text_file("xc_loadtxt_custom.csv", "// note\n" + load_body)
    reg.add("io.loadtxt_comments",
            f'll.loadtxt("{p_custom}", ",", 0, "float64", -1, "//")',
            np.loadtxt(os.path.join(GEN_DIR, "xc_loadtxt_custom.csv"),
                       delimiter=",", comments="//"), rtol=0, atol=0)

    ws_body = "\n".join(" ".join(f"{v:.12g}" for v in row) for row in tab) + "\n"
    p_ws = text_file("xc_gft_ws.txt", ws_body)
    reg.add("io.gft_whitespace", f'll.genfromtxt("{p_ws}")',
            np.genfromtxt(os.path.join(GEN_DIR, "xc_gft_ws.txt")))
    p_head = text_file("xc_gft_header.csv", "alpha,beta,gamma\n" + load_body)
    reg.add("io.gft_skip_header", f'll.genfromtxt("{p_head}", ",", 1)',
            np.genfromtxt(os.path.join(GEN_DIR, "xc_gft_header.csv"),
                          delimiter=",", skip_header=1))
    p_foot = text_file("xc_gft_footer.csv", load_body + "9,9,9\n")
    reg.add("io.gft_skip_footer", f'll.genfromtxt("{p_foot}", ",", 0, 1)',
            np.genfromtxt(os.path.join(GEN_DIR, "xc_gft_footer.csv"),
                          delimiter=",", skip_footer=1))
    p_max = text_file("xc_gft_maxrows.csv", "alpha,beta,gamma\n" + load_body)
    reg.add("io.gft_maxrows", f'll.genfromtxt("{p_max}", ",", 1, 0, "#", null, null, true, 2)',
            np.genfromtxt(os.path.join(GEN_DIR, "xc_gft_maxrows.csv"),
                          delimiter=",", skip_header=1, max_rows=2))

    miss_text = "a,b,c\n1,2,3\nNA,5,6\n7,N/A,8\n,10,11\n4,nan,5\n"
    tokens = ("NA", "N/A", "", "nan")
    p_miss = text_file("xc_gft_missing.csv", miss_text)
    reg.add("io.gft_missing",
            f'll.genfromtxt("{p_miss}", ",", 1, 0, "#", '
            f'list("NA", "N/A", "", "nan"), null, true)',
            np.genfromtxt(os.path.join(GEN_DIR, "xc_gft_missing.csv"),
                          delimiter=",", skip_header=1, missing_values=tokens))
    reg.add("io.gft_filling",
            f'll.genfromtxt("{p_miss}", ",", 1, 0, "#", '
            f'list("NA", "N/A", "", "nan"), -1.0, true)',
            np.genfromtxt(os.path.join(GEN_DIR, "xc_gft_missing.csv"),
                          delimiter=",", skip_header=1,
                          missing_values=tokens, filling_values=-1.0))

    p_rag = text_file("xc_gft_ragged.txt", "1 2 3\n4 5\n6 7 8\n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        rag_want = np.genfromtxt(os.path.join(GEN_DIR, "xc_gft_ragged.txt"),
                                 invalid_raise=False)
    reg.add("io.gft_invalid_skip",
            f'll.genfromtxt("{p_rag}", null, 0, 0, "#", null, null, false)',
            rag_want)

    ints = np.arange(12, dtype=np.int32).reshape(4, 3)
    p_int = text_file("xc_gft_dtype.txt",
                      "\n".join(" ".join(str(int(v)) for v in row) for row in ints) + "\n")
    reg.add("io.gft_dtype",
            f'll.genfromtxt("{p_int}", null, 0, 0, "#", null, null, true, -1, "int32")',
            np.genfromtxt(os.path.join(GEN_DIR, "xc_gft_dtype.txt"), dtype=np.int32))

    f64 = rng.uniform(-5.0, 5.0, 9)
    p_f64 = binary_file("xc_fromfile_f64.bin", f64)
    reg.add("io.fromfile_f64", f'll.fromfile("{p_f64}")',
            np.fromfile(os.path.join(GEN_DIR, "xc_fromfile_f64.bin"), dtype=np.float64))
    f32 = f64[:7].astype(np.float32)
    p_f32 = binary_file("xc_fromfile_f32.bin", f32)
    reg.add("io.fromfile_f32_count", f'll.fromfile("{p_f32}", "float32", 4)',
            np.fromfile(os.path.join(GEN_DIR, "xc_fromfile_f32.bin"),
                        dtype=np.float32, count=4))
    i64 = np.array([-2**40, 0, 2**40], dtype=np.int64)
    p_i64 = binary_file("xc_fromfile_i64.bin", i64)
    reg.add("io.fromfile_i64", f'll.fromfile("{p_i64}", "int64")',
            np.fromfile(os.path.join(GEN_DIR, "xc_fromfile_i64.bin"), dtype=np.int64))
    i32 = np.array([-2000000000, 7, 2000000000], dtype=np.int32)
    p_i32 = binary_file("xc_fromfile_i32.bin", i32)
    reg.add("io.fromfile_i32", f'll.fromfile("{p_i32}", "int32")',
            np.fromfile(os.path.join(GEN_DIR, "xc_fromfile_i32.bin"), dtype=np.int32))
    u8 = np.arange(256, dtype=np.uint8)
    p_u8 = binary_file("xc_fromfile_u8.bin", u8)
    reg.add("io.fromfile_u8", f'll.fromfile("{p_u8}", "uint8")',
            np.fromfile(os.path.join(GEN_DIR, "xc_fromfile_u8.bin"), dtype=np.uint8))
    b8 = np.array([True, False, True, True, False], dtype=np.bool_)
    p_bool = binary_file("xc_fromfile_bool.bin", b8)
    reg.add("io.fromfile_bool", f'll.astype(ll.fromfile("{p_bool}", "bool"), "int")',
            np.fromfile(os.path.join(GEN_DIR, "xc_fromfile_bool.bin"),
                        dtype=np.bool_).astype(int))
    p_txt = text_file("xc_fromfile_text.txt", "1,2,3,4,5,6\n")
    reg.add("io.fromfile_text", f'll.fromfile("{p_txt}", "float64", -1, ",")',
            np.fromfile(os.path.join(GEN_DIR, "xc_fromfile_text.txt"), sep=","))
    reg.add("io.fromfile_text_count", f'll.fromfile("{p_txt}", "float64", 4, ",")',
            np.fromfile(os.path.join(GEN_DIR, "xc_fromfile_text.txt"), sep=",", count=4))

    p_names = text_file("xc_gft_names.csv", "x,y\n1,2\n3,4\n5,6\n")
    names_want = np.genfromtxt(os.path.join(GEN_DIR, "xc_gft_names.csv"),
                               delimiter=",", names=True, dtype=float)
    reg.block(
        "gft_names",
        '    let fr = ll.genfromtxt("' + p_names + '", ",", 0, 0, "#", '
        'null, null, true, -1, "float64", true);\n'
        '    println("@@io.gft_names_x " + string(fr.col("x").to_list()));\n'
        '    println("@@io.gft_names_y " + string(fr.col("y").to_list()));',
        [("io.gft_names_x", names_want["x"], 0, 0),
         ("io.gft_names_y", names_want["y"], 0, 0)],
    )

    return reg


# ---------------------------------------------------------------------------
# Emit, run, compare
# ---------------------------------------------------------------------------

HEADER = """// AUTO-GENERATED by tools/crosscheck_numpy.py -- do not edit by hand.
// Expectations come from a real NumPy installation; see the tool's docstring.
import "src/lib" as ll;
import "src/random" as gen;

fn main() {
"""


def build_source(reg: Registry) -> str:
    out = [HEADER]
    for c in reg.cases:
        if c["kind"] == "scalar":
            body = c["expr"]
        else:
            body = f"ll.flatten({c['expr']}).to_list()"
        out.append(f'    println("@@{c["label"]} " + string({body}));\n')
    for _name, code, _expect in reg.blocks:
        out.append(code + "\n")
    out.append("}\n")
    return "".join(out)


# Numbers plus the special float tokens the Spid3r formatter emits ("nan",
# "inf", "-inf"), so an all-NaN result survives the string round-trip.
NUM_RE = re.compile(r"[-+]?(?:nan|inf|(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)",
                    re.IGNORECASE)


def parse_payload(text: str) -> np.ndarray:
    """Pull every number out of a printed list/scalar (NaN/inf included)."""
    vals = [float(x) for x in NUM_RE.findall(text)]
    return np.asarray(vals, dtype=float)


def compare(got: np.ndarray, want: np.ndarray, rtol: float, atol: float,
            unordered: bool = False):
    want = np.asarray(want, dtype=float).ravel()
    if got.size != want.size:
        return False, f"size {got.size} != {want.size}"
    if unordered:
        # e.g. polynomial roots: the set is specified, the order is not
        got, want = np.sort(got), np.sort(want)
    nan_want = np.isnan(want)
    if nan_want.any():
        if not np.isnan(got[nan_want]).all():
            return False, "expected NaN"
        keep = ~nan_want
        got, want = got[keep], want[keep]
        if got.size == 0:
            return True, "all NaN"
    diff = np.abs(got - want)
    tol = atol + rtol * np.abs(want)
    bad = diff > tol
    if bad.any():
        i = int(np.argmax(diff - tol))
        return False, f"[{i}] got {got[i]:.12g} want {want[i]:.12g} |d|={diff[i]:.3g}"
    worst = float(np.max(diff / np.maximum(np.abs(want), 1e-300))) if got.size else 0.0
    return True, f"max rel {worst:.2e}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Cross-check landlord against NumPy.")
    ap.add_argument("-v", "--verbose", action="store_true", help="print every case")
    ap.add_argument("-k", "--filter", default=None, help="only labels containing this")
    ap.add_argument("--keep", action="store_true", help="keep the generated .mt file")
    args = ap.parse_args()

    reg = build_registry()

    if args.filter:
        needle = args.filter
        reg.cases = [c for c in reg.cases if needle in c["label"]]
        reg.blocks = [
            (name, code, [e for e in expect if needle in e[0]] or expect)
            for name, code, expect in reg.blocks
            if needle in name or any(needle in e[0] for e in expect)
        ]

    os.makedirs(GEN_DIR, exist_ok=True)
    src = build_source(reg)
    with open(GEN_FILE, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(src)

    proc = subprocess.run(
        ["spid3r", "run", os.path.relpath(GEN_FILE, ROOT)],
        cwd=ROOT, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        print("spid3r run failed:\n" + (proc.stderr or proc.stdout), file=sys.stderr)
        return 2

    seen: dict[str, np.ndarray] = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("@@"):
            continue
        label, _, payload = line[2:].partition(" ")
        seen[label] = parse_payload(payload)

    expected: list[tuple[str, np.ndarray, float, float, bool]] = [
        (c["label"], c["want"], c["rtol"], c["atol"], c["unordered"])
        for c in reg.cases
    ]
    for _name, _code, expect in reg.blocks:
        for label, want, rtol, atol in expect:
            expected.append((label, want, rtol, atol, False))

    passed = failed = 0
    failures: list[str] = []
    for label, want, rtol, atol, unordered in expected:
        if label not in seen:
            failed += 1
            failures.append(f"{label}: no output")
            continue
        ok, detail = compare(seen[label], want, rtol, atol, unordered)
        if ok:
            passed += 1
            if args.verbose:
                print(f"  ok   {label:<24} {detail}")
        else:
            failed += 1
            failures.append(f"{label}: {detail}")

    for f in failures:
        print(f"FAIL {f}")

    if not args.keep:
        try:
            os.remove(GEN_FILE)
        except OSError:
            pass

    total = passed + failed
    print(f"\ncrosscheck vs numpy {np.__version__}: {passed}/{total} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
