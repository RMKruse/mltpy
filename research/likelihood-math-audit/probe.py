# ruff: noqa: E501 -- evidence script; hand-aligned "fmt: skip" record literals.
"""#173 likelihood, derivative and constraint mathematics audit.

Run from the repository root::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
      PYTHONPATH=src .venv/bin/python research/likelihood-math-audit/probe.py \
      --out research/likelihood-math-audit/results.json

Sections (keys of the output JSON):

* ``calibration``  oracle Bernstein vs exact rationals; complex-step vs
  Richardson gradients of the oracle (two independent routes).
* ``kernels``      DistOps log pdf/cdf/sf, score and curvature vs the oracle.
* ``interval``     ``_log_diff_ndtr`` vs the tail-selecting oracle on a grid.
* ``cases``        same-parameter F, per-row, gradient, Hessian and score-matrix
  gates (#172 section 2) on a deterministic family x censoring x design matrix.
* ``constraints``  independent reconstruction of monotonicity, pins and
  exponential support rows (linear and the scaled nonlinear block).
* ``interaction``  tensor-basis order, likelihood, gradient and the
  finite-difference Hessian vs an independent tensor oracle.
* ``targeted``     clipping, zero weights, declared-censoring row loss,
  scaling x truncation, exponential support kink, Laplace kink, narrow
  intervals.
* ``r_inputs``     same-parameter cases handed to ``r_parity.R``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import warnings
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy import integrate

sys.path.insert(0, str(Path(__file__).parent))
import oracle as O  # noqa: E402

import mltpy  # noqa: E402
from mltpy import likelihood as L  # noqa: E402
from mltpy.basis import (  # noqa: E402
    BernsteinBasis,
    InteractionBasis,
    OneHotBasis,
)
from mltpy.constraints import (  # noqa: E402
    build_constraint_matrices,
    build_scaled_support_constraint,
)
from mltpy.variables import CensoredData, CensoringType  # noqa: E402

type Rec = dict[str, Any]
GATE = {
    "F": 1e-9,
    "row": 1e-9,
    "g_atol": 1e-7,
    "g_rtol": 1e-6,
    "H_atol": 1e-6,
    "H_rtol": 1e-5,
    "c_val": 1e-10,
    "c_atol": 1e-7,
    "c_rtol": 1e-6,
}
SUPPORT = (0.5, 3.5)


def close(a: Any, b: Any, atol: float, rtol: float) -> tuple[bool, float, float]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    err = np.abs(a - b)
    tol = atol + rtol * np.maximum(np.abs(a), np.abs(b))
    ok = bool(np.all(err <= tol)) and bool(np.all(np.isfinite(a)))
    return ok, float(np.max(err, initial=0.0)), float(np.max(err / tol, initial=0.0))


def jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if np.isfinite(v) else str(v)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


# ---------------------------------------------------------------------------
# Library adapters
# ---------------------------------------------------------------------------


def to_lib(d: O.Design) -> tuple[Any, CensoredData, CensoringType]:
    basis = BernsteinBasis(order=d.order, support=d.support)
    cd = CensoredData(
        exact=d.exact, lower=d.lower, upper=d.upper, trunc_lower=d.tl, trunc_upper=d.tu
    )
    ex = np.isfinite(d.exact)
    lo_f, hi_f = np.isfinite(d.lower), np.isfinite(d.upper)
    if ex.all():
        cens = CensoringType.NONE
    elif np.all(ex | (lo_f & ~hi_f)):
        cens = CensoringType.RIGHT
    elif np.all(ex | (~lo_f & hi_f)):
        cens = CensoringType.LEFT
    else:
        cens = CensoringType.INTERVAL
    return basis, cd, cens


def lib_call(fn: Any, d: O.Design, theta: np.ndarray, **kw: Any) -> Any:
    basis, cd, cens = to_lib(d)
    return fn(
        theta, basis, cd, d.X, cens, base_distribution=d.link,
        weights=d.weights, offset=d.offset, scaling=d.Xs, **kw,
    )  # fmt: skip


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def calibration() -> Rec:
    out: Rec = {}
    worst = 0.0
    for order in (1, 2, 4, 8, 12):
        for num in (0, 1, 7, 13, 17, 30):
            yq = Fraction(1, 2) + Fraction(3 * num, 30)
            vals, ders = O.bernstein_exact(yq, order, (Fraction(1, 2), Fraction(7, 2)))
            B, D = O.bernstein(np.array([float(yq)]), order, SUPPORT)
            Bl, Dl = BernsteinBasis(
                order=order, support=SUPPORT
            ).evaluate_with_derivative(np.array([float(yq)]))
            ex_v = np.array([float(v) for v in vals])
            ex_d = np.array([float(v) for v in ders])
            worst = max(worst, np.max(np.abs(B[0] - ex_v)), np.max(np.abs(D[0] - ex_d)))
            out.setdefault("library_vs_exact_max", 0.0)
            out["library_vs_exact_max"] = max(
                out["library_vs_exact_max"],
                float(np.max(np.abs(Bl[0] - ex_v))),
                float(np.max(np.abs(Dl[0] - ex_d))),
            )
    out["oracle_vs_exact_max"] = float(worst)
    return out


# ---------------------------------------------------------------------------
# Kernels and interval log-probabilities
# ---------------------------------------------------------------------------


def kernels() -> Rec:
    h = np.linspace(-29.5, 29.5, 1181)
    out: Rec = {}
    for link in O.LINKS:
        d = L._get_dist(link)
        if link == "exponential":
            hh = h[h > 1e-3]
        elif link == "laplace":
            hh = h[np.abs(h) > 1e-3]
        else:
            hh = h
        with np.errstate(all="ignore"):
            rec = {
                "logpdf": float(np.max(np.abs(d.logpdf(hh) - O.logpdf(hh, link)))),
                "logcdf": float(np.max(np.abs(d.logcdf(hh) - O.logcdf(hh, link)))),
                "logsf": float(np.max(np.abs(d.logsf(hh) - O.logsf(hh, link)))),
            }
            if link in O.ANALYTIC:
                st = 1e-30
                score = np.imag(O.logpdf(hh + 1j * st, link)) / st
                curv_fd = (
                    np.imag(O.logpdf(hh + 1e-4 + 1j * st, link))
                    - np.imag(O.logpdf(hh - 1e-4 + 1j * st, link))
                ) / (2e-4 * st)
                rec["neg_score_relerr"] = float(
                    np.max(np.abs(L._neg_score(hh, d) + score) / (1 + np.abs(score)))
                )
                rec["d2_relerr"] = float(
                    np.max(
                        np.abs(L._d2_logpdf(hh, d) - curv_fd) / (1 + np.abs(curv_fd))
                    )
                )
        out[link] = rec
    return out


def interval_grid() -> Rec:
    """Max |error| of _log_diff_ndtr by region (h-space, unclipped range)."""
    lows = np.linspace(-12, 12, 97)
    widths = np.array([1e-6, 1e-4, 1e-2, 0.1, 0.5, 1, 2, 5, 10])
    out: Rec = {}
    for link in ("normal", "logistic", "min_extreme_value", "max_extreme_value",
                 "laplace", "cauchy"):  # fmt: skip
        d = L._get_dist(link)
        worst: Rec = {}
        for a in lows:
            for w in widths:
                b = min(a + w, 29.9)
                if b <= a:
                    continue
                with np.errstate(all="ignore"):
                    lib = float(L._log_diff_ndtr(np.array([a]), np.array([b]), d)[0])
                # reference: quadrature for narrow, tail-selecting oracle else
                if w <= 1e-4 or (link == "laplace" and a < 0 < b):
                    ref = float(
                        np.log(
                            integrate.quad(
                                lambda t, link=link: float(
                                    np.exp(O.logpdf(np.array([t]), link)[0])
                                ),
                                a,
                                b,
                                epsabs=0,
                                epsrel=1e-13,
                            )[0]
                        )
                    )
                else:
                    ref = float(
                        np.real(O.log_interval(np.array([a]), np.array([b]), link)[0])
                    )
                err = abs(lib - ref) if np.isfinite(ref) else float("nan")
                key = "upper(a>=0)" if a >= 0 else "lower(a<0)"
                cur = worst.get(key, {"err": 0.0})
                if err > cur["err"]:
                    worst[key] = {"err": err, "a": float(a), "b": float(b),
                                  "lib": lib, "ref": ref}  # fmt: skip
                if err > 1e-9:
                    worst.setdefault("n_over_1e-9", 0)
                    worst["n_over_1e-9"] += 1
        out[link] = worst
    return out


# ---------------------------------------------------------------------------
# Case matrix
# ---------------------------------------------------------------------------

CENS = ("exact", "right", "left", "interval", "trunc_left", "trunc_right", "trunc_two")
DESIGNS = ("none", "shift", "scale", "shift_scale")
OFFSETS = ("zero", "pos", "neg", "varying")
WEIGHTS = ("unit", "nonuniform")


def make_design(
    link: str, cens: str, design: str, off: str, wts: str, seed: int = 0, n: int = 30
) -> O.Design:
    rng = np.random.default_rng(seed)
    y = rng.uniform(1.0, 3.0, n)
    exact = y.copy()
    lower = y.copy()
    upper = y.copy()
    tl = tu = None
    cmask = rng.uniform(size=n) < 0.4
    if cens == "right":
        exact[cmask] = np.nan
        upper[cmask] = np.inf
    elif cens == "left":
        exact[cmask] = np.nan
        lower[cmask] = -np.inf
    elif cens == "interval":
        k = rng.integers(0, 3, n)
        width = rng.uniform(0.1, 0.8, n)
        exact[cmask] = np.nan
        lo = np.clip(y - width / 2, 0.6, 3.4)
        hi = np.clip(y + width / 2, 0.6, 3.4)
        lower[cmask] = np.where(k[cmask] == 1, -np.inf, lo[cmask])
        upper[cmask] = np.where(k[cmask] == 2, np.inf, hi[cmask])
    elif cens.startswith("trunc"):
        if cens in ("trunc_left", "trunc_two"):
            tl = np.minimum(y - rng.uniform(0.05, 0.4, n), 0.95)
            tl = np.maximum(tl, 0.55)
        if cens in ("trunc_right", "trunc_two"):
            tu = np.maximum(y + rng.uniform(0.05, 0.4, n), 3.05)
            tu = np.minimum(tu, 3.45)
        exact[cmask] = np.nan  # truncated + right censored rows
        upper[cmask] = np.inf
        if tu is not None:
            # right censoring inside a right-truncated window: interval to tu
            upper[cmask] = tu[cmask]
    X = rng.normal(size=(n, 2)) * 0.5 if design in ("shift", "shift_scale") else None
    Xs = rng.normal(size=(n, 1)) * 0.5 if design in ("scale", "shift_scale") else None
    offset = {
        "zero": None,
        "pos": np.full(n, 0.3),
        "neg": np.full(n, -0.3),
        "varying": rng.normal(size=n) * 0.2,
    }[off]
    weights = None if wts == "unit" else rng.uniform(0.2, 3.0, n)
    return O.Design(
        link, 4, SUPPORT, exact, lower, upper, X, Xs, offset, weights, tl, tu
    )


def base_theta(d: O.Design, kind: str) -> np.ndarray:
    p = d.p
    if d.link == "exponential":
        tb = np.linspace(1.0, 4.0, p)
    else:
        tb = np.linspace(-1.5, 1.5, p)
    qd = 0 if d.X is None else d.X.shape[1]
    qs = 0 if d.Xs is None else d.Xs.shape[1]
    beta = np.array([0.3, -0.2])[:qd]
    gam = np.array([0.25])[:qs]
    theta = np.concatenate([tb, beta, gam])
    if kind == "perturbed":
        rng = np.random.default_rng(173)
        theta = theta + rng.normal(scale=0.1, size=theta.size)
        theta[:p] = np.sort(theta[:p])
    elif kind == "tail" and d.link != "exponential":
        theta[:p] = theta[:p] * 4.0  # h ranges to about +-7
    return theta


def has_kink(d: O.Design, theta: np.ndarray) -> bool:
    if d.link != "laplace":
        return False
    pts = []
    for arr in (d.exact, d.lower, d.upper, d.tl, d.tu):
        if arr is None:
            continue
        m = np.isfinite(arr)
        pts.append(np.abs(O._h_at(d, arr, m, theta)))
    return bool(np.min(np.concatenate(pts)) < 1e-2)


def check_case(d: O.Design, theta: np.ndarray, label: Rec) -> Rec:
    rec: Rec = dict(label)
    W = d.W
    analytic = d.link in O.ANALYTIC
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nll_lib, g_lib = lib_call(
                L.negative_log_likelihood, d, theta, gradient=True
            )
    except Exception as e:  # noqa: BLE001
        rec["lib_error"] = f"{type(e).__name__}: {str(e)[:160]}"
        return rec
    with np.errstate(all="ignore"):
        F_or = float(np.real(O.mean_nll(d, theta)))
    rec["F_err"] = abs(nll_lib / W - F_or)
    rec["F_ok"] = rec["F_err"] <= GATE["F"]
    # per-row: slice the design one row at a time
    row_err = []
    rl = np.real(O.row_loglik(d, theta))
    for i in range(d.n):
        sub = O.Design(
            d.link, d.order, d.support, d.exact[i : i + 1], d.lower[i : i + 1],
            d.upper[i : i + 1],
            None if d.X is None else d.X[i : i + 1],
            None if d.Xs is None else d.Xs[i : i + 1],
            None if d.offset is None else d.offset[i : i + 1], None,
            None if d.tl is None else d.tl[i : i + 1],
            None if d.tu is None else d.tu[i : i + 1],
        )  # fmt: skip
        try:
            v = lib_call(L.negative_log_likelihood, sub, theta)
            row_err.append(abs(-v - rl[i]))
        except Exception:  # noqa: BLE001
            row_err.append(float("inf"))
    w = np.ones(d.n) if d.weights is None else d.weights
    row_err_a = np.array(row_err)
    rec["row_wmean_err"] = float(np.sum(w * row_err_a) / W)
    rec["row_max_err"] = float(np.max(row_err_a))
    rec["row_ok"] = rec["row_wmean_err"] <= GATE["row"]

    def fo(t: np.ndarray) -> Any:
        with np.errstate(all="ignore"):
            return O.mean_nll(d, t)

    if analytic:
        g_or = O.grad_complex_step(fo, theta)
        g_rich = O.grad_richardson(fo, theta)
        rec["oracle_route_gap"] = float(np.max(np.abs(g_or - g_rich)))
        rec["grad_oracle"] = "complex-step (Richardson cross-check)"
    else:
        g_or = O.grad_richardson(fo, theta)
        rec["grad_oracle"] = "Richardson h=1e-3 (non-analytic link)"
    ok, aerr, ratio = close(g_lib / W, g_or, GATE["g_atol"], GATE["g_rtol"])
    rec.update(grad_ok=ok, grad_err=aerr, grad_ratio=ratio)
    # Hessian
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            H_lib = lib_call(L.hessian, d, theta) / W
        if analytic:
            H_or = O.hess_cs_richardson(fo, theta)
        else:
            H_or = O.hess_richardson_of_grad(
                lambda t: O.grad_richardson(fo, t, 1e-3), theta, 1e-2
            )
        ok, aerr, ratio = close(H_lib, H_or, GATE["H_atol"], GATE["H_rtol"])
        rec.update(hess_ok=ok, hess_err=aerr, hess_ratio=ratio,
                   hess_oracle="cs+Richardson" if analytic else "Richardson^2 (coarse)")  # fmt: skip
    except Exception as e:  # noqa: BLE001
        rec["hess_error"] = f"{type(e).__name__}: {str(e)[:160]}"
    try:
        S = lib_call(L.score_matrix, d, theta)
        rec["score_sum_err"] = float(np.max(np.abs(S.sum(axis=0) + g_lib)) / W)
    except Exception as e:  # noqa: BLE001
        rec["score_error"] = f"{type(e).__name__}: {str(e)[:160]}"
    rec["kink_near"] = has_kink(d, theta)
    return rec


def case_matrix() -> list[Rec]:
    """Every link x censoring x point, with design/offset/weight levels rotated
    so that every (design, offset), (design, weights), (offset, weights) and
    (censoring, design) pair has a witness."""
    rows: list[Rec] = []
    combos = [(dz, o, w) for dz in DESIGNS for o in OFFSETS for w in WEIGHTS]
    k = 0
    for link in ("normal", "logistic", "min_extreme_value", "max_extreme_value",
                 "exponential", "laplace", "cauchy"):  # fmt: skip
        for cens in CENS:
            for rep in range(4):
                dz, o, w = combos[(k * 5 + rep * 3) % len(combos)]
                if cens.startswith("trunc") and dz in ("scale", "shift_scale"):
                    dz = "shift" if dz == "shift_scale" else "none"  # see targeted T5
                if link == "exponential" and cens in ("left",):
                    pass
                d = make_design(link, cens, dz, o, w, seed=rep)
                for kind in ("start", "perturbed", "tail"):
                    if link == "exponential" and kind == "tail":
                        continue
                    theta = base_theta(d, kind)
                    label = {"link": link, "cens": cens, "design": dz, "offset": o,
                             "weights": w, "seed": rep, "point": kind}  # fmt: skip
                    rows.append(check_case(d, theta, label))
            k += 1
    return rows


# ---------------------------------------------------------------------------
# Constraints
# ---------------------------------------------------------------------------


def constraints() -> Rec:
    out: Rec = {}
    rng = np.random.default_rng(2)
    p, n = 5, 12
    D_ind = np.zeros((p - 1, p))
    for i in range(p - 1):
        D_ind[i, i], D_ind[i, i + 1] = -1.0, 1.0
    X = rng.normal(size=(n, 2))
    off = rng.normal(size=n) * 0.3
    # unscaled, covariates, offset, pins
    cm = build_constraint_matrices(
        p, lower=-1.0, upper=2.0, total_params=p + 2, nonneg_lower=True, X=X, offset=off
    )
    A_ind = np.vstack([np.hstack([D_ind, np.zeros((p - 1, 2))]),
                       np.hstack([np.eye(p)[[0] * n] , X])])  # fmt: skip
    b_ind = np.concatenate([np.zeros(p - 1), -off])
    C_ind = np.zeros((2, p + 2))
    C_ind[0, 0] = C_ind[1, p - 1] = 1.0
    out["shift_linear"] = {
        "A_match": bool(np.array_equal(np.asarray(cm.A_ineq), A_ind)),
        "b_match": bool(np.allclose(cm.b_ineq, b_ind, atol=0, rtol=0)),
        "C_match": bool(np.array_equal(np.asarray(cm.C_eq), C_ind)),
        "d_match": bool(np.array_equal(np.asarray(cm.d_eq), [-1.0, 2.0])),
    }
    # no covariates, offsets -> single row theta0 >= max(-off)
    cm0 = build_constraint_matrices(p, nonneg_lower=True, offset=off)
    out["no_cov_offset_rhs"] = {
        "rows": int(cm0.A_ineq.shape[0]),
        "rhs": float(cm0.b_ineq[-1]),
        "expected": float(np.max(-off)),
    }
    # scaled nonlinear block: values, Jacobian (complex step), Hessian action
    Xs = rng.normal(size=(n, 1))
    g = build_scaled_support_constraint(p, X, Xs, off)
    th = np.concatenate([np.linspace(0.2, 2, p), [0.3, -0.1], [0.4]])

    def gi(t: Any) -> Any:
        f = np.exp(0.5 * (Xs @ t[p + 2 :]))
        return t[0] * f + X @ t[p : p + 2] + off

    v_lib, J_lib = g(th)
    J_cs = np.column_stack(
        [np.imag(gi(th + 1j * 1e-30 * e)) / 1e-30 for e in np.eye(len(th))]
    )
    lam = rng.uniform(size=n)
    Hc = np.column_stack(
        [
            (lam @ (J_at(gi, th + 1e-4 * e) - J_at(gi, th - 1e-4 * e))) / 2e-4
            for e in np.eye(len(th))
        ]
    )
    out["scaled_nonlinear"] = {
        "value_err": float(np.max(np.abs(v_lib - gi(th)))),
        "jac": close(J_lib, J_cs, GATE["c_atol"], GATE["c_rtol"]),
        "hess": close(g.hessian(th, lam), 0.5 * (Hc + Hc.T), 1e-6, 1e-5),
    }
    return out


def J_at(fun: Any, t: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [np.imag(fun(t + 1j * 1e-30 * e)) / 1e-30 for e in np.eye(len(t))]
    )


# ---------------------------------------------------------------------------
# Interaction
# ---------------------------------------------------------------------------


def interaction() -> Rec:
    out: Rec = {}
    rng = np.random.default_rng(5)
    n = 60
    y = rng.uniform(1.0, 3.0, n)
    x = rng.uniform(0.0, 1.0, n)
    yb = BernsteinBasis(order=3, support=SUPPORT)
    xb = BernsteinBasis(order=2, support=(0.0, 1.0))
    ib = InteractionBasis(yb, xb)
    a, _ = O.bernstein(y, 3, SUPPORT)
    ad = O.bernstein(y, 3, SUPPORT)[1]
    b, _ = O.bernstein(x, 2, (0.0, 1.0))
    T_lib = ib.evaluate(y, x)
    kron_row = np.einsum("ij,ik->ijk", a, b).reshape(n, -1)  # index j*q + k
    out["tensor_rowmajor_match"] = float(np.max(np.abs(T_lib - kron_row)))
    # one-hot x partition of unity
    oh = OneHotBasis(K=3).evaluate(np.array([0.0, 1.0, 2.0, 1.0]))
    out["onehot_partition"] = bool(np.allclose(oh.sum(1), 1) and oh.min() >= 0)
    Theta = np.sort(rng.normal(size=(4, 3)), axis=0) + np.array([0, 0.5, 1.0])
    theta = Theta.ravel()
    off = rng.normal(size=n) * 0.2
    for link in ("normal", "logistic", "min_extreme_value"):
        for mult in (1.0, 1e4):
            w = np.full(n, mult)

            def F(t: Any, link: str = link, w: np.ndarray = w) -> Any:
                Th = t.reshape(4, 3)
                h = np.einsum("ij,jk,ik->i", a, Th, b) + off
                hp = np.einsum("ij,jk,ik->i", ad, Th, b)
                return -np.sum(w * (O.logpdf(h, link) + np.log(hp))) / np.sum(w)

            Wt = float(np.sum(w))
            v, g = L.negative_log_likelihood(
                theta, ib, y, x, CensoringType.NONE, gradient=True,
                base_distribution=link, weights=w, offset=off,
            )  # fmt: skip
            H = L.hessian(
                theta, ib, y, x, base_distribution=link, weights=w, offset=off
            )
            H_or = O.hess_cs_richardson(F, theta)
            if link == "normal":
                # closed form: F = sum w (h^2/2 - log h') / W
                Tm = kron_row
                Dm = np.einsum("ij,ik->ijk", ad, b).reshape(n, -1)
                hp = Dm @ theta
                H_cf = (
                    Tm.T @ (w[:, None] * Tm) + Dm.T @ ((w / hp**2)[:, None] * Dm)
                ) / Wt
                out["normal_oracle_calibration_maxabs"] = float(
                    np.max(np.abs(H_cf - H_or))
                )
            out[f"{link}_w{mult:g}"] = {
                "F_err": abs(v / Wt - float(np.real(F(theta)))),
                "grad": close(g / Wt, O.grad_complex_step(F, theta), 1e-7, 1e-6),
                "hess_fd": close(H / Wt, H_or, 1e-6, 1e-5),
                "NLL": float(v),
            }
    return out


# ---------------------------------------------------------------------------
# Targeted adversaries
# ---------------------------------------------------------------------------


def nll1(link: str, theta: np.ndarray, cd: Any, cens: CensoringType, **kw: Any) -> Any:
    basis = BernsteinBasis(order=1, support=(0.0, 1.0))
    try:
        return L.negative_log_likelihood(
            theta, basis, cd, None, cens, base_distribution=link, **kw
        )
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {str(e)[:120]}"


def targeted() -> Rec:
    T: Rec = {}
    warnings.simplefilter("ignore")
    one = CensoredData.from_exact(np.array([0.5]))
    # T1 upper-tail interval at likelihood level: h = 5 + 5 y on [0,1]
    cd = CensoredData.interval_censored(np.array([0.0]), np.array([1.0]))
    th = np.array([5.0, 10.0])
    T["T1_upper_tail_interval"] = {
        "lib_nll": nll1("normal", th, cd, CensoringType.INTERVAL),
        "oracle_nll": float(
            -O.log_interval(np.array([5.0]), np.array([10.0]), "normal")[0]
        ),
        "lib_nll_mirror": nll1("normal", -th[::-1], cd, CensoringType.INTERVAL),
    }
    # T2 clipping: value/gradient, censored floors, both-clipped interval
    v, g = L.negative_log_likelihood(
        np.array([40.0, 41.0]), BernsteinBasis(order=1, support=(0.0, 1.0)),
        one.exact, None, CensoringType.NONE, gradient=True,
    )  # fmt: skip
    T["T2a_exact_h40.5"] = {
        "lib_nll": v, "oracle_nll": 0.5 * 40.5**2 + 0.5 * np.log(2 * np.pi),
        "lib_grad": g, "oracle_grad": [40.5 * 0.5, 40.5 * 0.5 - 1.0],
        "fd_of_lib_value": [1.0, -1.0],
    }  # fmt: skip
    rc = CensoredData.right_censored(np.array([0.5]), np.array([True]))
    T["T2b_right_h40.5"] = {
        "lib_nll": nll1("normal", np.array([40.0, 41.0]), rc, CensoringType.RIGHT),
        "oracle_nll": float(-O.logsf(np.array([40.5]), "normal")[0]),
    }
    T["T2c_interval_both_clipped"] = {
        "lib_nll": nll1("normal", np.array([35.0, 40.0]), cd, CensoringType.INTERVAL),
        "oracle_nll": float(
            -O.log_interval(np.array([35.0]), np.array([40.0]), "normal")[0]
        ),
    }
    rng = np.random.default_rng(0)
    yy = rng.uniform(0.05, 0.95, 50)
    b3 = BernsteinBasis(order=3, support=(0.0, 1.0))
    t0 = np.array([-2.0, -0.5, 0.5, 2.0])
    ray = []
    for c in (1.0, 10.0, 100.0, 1e4, 1e8, 1e12):
        lib = L.negative_log_likelihood(
            c * t0, b3, yy, None, CensoringType.NONE, base_distribution="logistic"
        )
        Bo, Do = O.bernstein(yy, 3, (0.0, 1.0))
        orc = -np.sum(O.logpdf(Bo @ (c * t0), "logistic") + np.log(Do @ (c * t0)))
        ray.append({"c": c, "lib_nll": lib, "oracle_nll": float(orc)})
    T["T2d_logistic_monotone_ray"] = ray
    # T3 zero weights
    zi = CensoredData.interval_censored(np.array([0.2, 0.4]), np.array([0.3, 0.4]))
    T["T3_zero_weight"] = {
        "interval_zero_prob_row": nll1(
            "normal", np.array([-1.0, 1.0]), zi, CensoringType.INTERVAL,
            weights=np.array([1.0, 0.0]),
        ),
        "oracle_F_excluding_row": float(
            -O.log_interval(np.array([-0.6]), np.array([-0.4]), "normal")[0]
        ),
        "exact_hprime0_row": nll1(
            "normal", np.array([0.0, 0.0]), CensoredData.from_exact(np.array([0.5, 0.7])),
            CensoringType.NONE, weights=np.array([0.0, 1.0]),
        ),
    }  # fmt: skip
    # T4 declared censoring drops rows
    d = make_design("normal", "interval", "none", "zero", "unit", seed=1)
    basis, cdd, _ = to_lib(d)
    th = base_theta(d, "start")
    full = L.negative_log_likelihood(th, basis, cdd, None, CensoringType.INTERVAL)
    res = {"INTERVAL": full}
    for c in (CensoringType.RIGHT, CensoringType.LEFT):
        try:
            res[c.name] = L.negative_log_likelihood(th, basis, cdd, None, c)
        except Exception as e:  # noqa: BLE001
            res[c.name] = f"{type(e).__name__}"
    ex = np.isfinite(d.exact)
    lo_f, hi_f = np.isfinite(d.lower), np.isfinite(d.upper)
    rl = np.real(O.row_loglik(d, th))
    res["oracle_exact_plus_right_only"] = float(-np.sum(rl[ex | (~ex & lo_f & ~hi_f)]))
    res["oracle_exact_plus_left_only"] = float(-np.sum(rl[ex | (~ex & ~lo_f & hi_f)]))
    res["rows"] = {"exact": int(ex.sum()), "right": int((~ex & lo_f & ~hi_f).sum()),
                   "left": int((~ex & ~lo_f & hi_f).sum()),
                   "interval": int((~ex & lo_f & hi_f).sum())}  # fmt: skip
    from mltpy import ConditionalTransformationModel as CTM

    try:
        m = CTM(basis=basis, censoring=CensoringType.RIGHT).fit(cdd)
        res["fit_RIGHT_on_mixed"] = "fitted without error"
        res["fit_RIGHT_theta"] = m.theta_
    except Exception as e:  # noqa: BLE001
        res["fit_RIGHT_on_mixed"] = f"{type(e).__name__}"
    T["T4_declared_censoring"] = res
    # T5 scaling x truncation
    d5 = make_design("normal", "trunc_left", "scale", "zero", "unit", seed=0)
    b5, cd5, c5 = to_lib(d5)
    th5 = base_theta(d5, "start")
    r5: Rec = {"oracle_nll": float(np.real(O.mean_nll(d5, th5))) * d5.W}
    r5["lib_value"] = L.negative_log_likelihood(th5, b5, cd5, None, c5, scaling=d5.Xs)
    d5u = O.Design(**{**d5.__dict__, "Xs": None})
    # hypothesis: correction log P(trunc) evaluated with h0 (no exp(.5 x_s g))
    d5_nt = O.Design(**{**d5.__dict__, "tl": None})
    d5u_nt = O.Design(**{**d5u.__dict__, "tl": None})
    r5["oracle_if_truncation_ignored_gamma"] = float(
        -np.sum(np.real(O.row_loglik(d5_nt, th5)))
        + np.sum(np.real(O.row_loglik(d5u_nt, th5[:-1])))
        - np.sum(np.real(O.row_loglik(d5u, th5[:-1])))
    )
    try:
        L.negative_log_likelihood(th5, b5, cd5, None, c5, scaling=d5.Xs, gradient=True)
        r5["lib_grad"] = "ok"
    except Exception as e:  # noqa: BLE001
        r5["lib_grad"] = f"{type(e).__name__}: {str(e)[:100]}"
    try:
        CTM(basis=b5, scaling=d5.Xs).fit(cd5)
        r5["fit"] = "ok"
    except Exception as e:  # noqa: BLE001
        r5["fit"] = f"{type(e).__name__}: {str(e)[:100]}"
    T["T5_scaling_truncation"] = r5
    # T6 exponential support kink (interval lower end at h_l around 0)
    k6 = []
    for hl in (-1e-3, -2e-7, -5e-8, 0.0, 5e-8, 1e-3):
        th6 = np.array([hl, hl + 2.0])
        v6, g6 = L.negative_log_likelihood(
            th6, BernsteinBasis(order=1, support=(0.0, 1.0)), cd, None,
            CensoringType.INTERVAL, gradient=True, base_distribution="exponential",
        )  # fmt: skip
        e = 1e-9
        fd_minus = (
            nll1("exponential", th6, cd, CensoringType.INTERVAL)
            - nll1("exponential", th6 - np.array([e, 0]), cd, CensoringType.INTERVAL)
        ) / e
        k6.append({"h_l": hl, "nll": v6, "oracle_nll": float(
            -O.log_interval(np.array([hl]), np.array([hl + 2.0]), "exponential")[0]),
            "grad_theta0": g6[0], "left_fd_theta0": fd_minus})  # fmt: skip
    T["T6_exponential_kink"] = k6
    lc = CensoredData.left_censored(np.array([0.5]), np.array([True]))
    T["T6b_exp_left_censored_h_negative"] = nll1(
        "exponential", np.array([-1.0, 0.5]), lc, CensoringType.LEFT
    )
    # T7 Laplace kink: exact row with h = 0
    v7, g7 = L.negative_log_likelihood(
        np.array([-1.0, 1.0]), BernsteinBasis(order=1, support=(0.0, 1.0)),
        one.exact, None, CensoringType.NONE, gradient=True, base_distribution="laplace",
    )  # fmt: skip
    T["T7_laplace_h0"] = {"grad": g7, "one_sided": "d/dθ0 = 0.5*sign ±0.5, + log h' term",
                          "nll": v7}  # fmt: skip
    # T8 narrow-interval branch accuracy near the switch (normal, centre a)
    k8 = []
    for a in (-3.0, 0.0, 2.0, 4.5):
        for w in (1e-8, 1e-6, 1e-4):
            lib = float(
                L._log_diff_ndtr(
                    np.array([a]), np.array([a + w]), L._get_dist("normal")
                )[0]
            )
            ref = float(np.log(integrate.quad(lambda t: np.exp(-0.5 * t * t) / np.sqrt(2 * np.pi),
                                              a, a + w, epsabs=0, epsrel=2e-14)[0]))  # fmt: skip
            k8.append({"a": a, "w": w, "abs_err": abs(lib - ref)})
    T["T8_narrow_interval"] = k8
    # T9 weight validation at likelihood level
    r9 = {}
    for name, wv in (("negative", np.array([-1.0])), ("nan", np.array([np.nan])),
                     ("all_zero", np.array([0.0]))):  # fmt: skip
        r9[name] = nll1(
            "normal", np.array([-1.0, 1.0]), one, CensoringType.NONE, weights=wv
        )
    T["T9_weight_validation"] = r9
    # T10 interaction + truncation on exact data: guard checks n_censored only
    n10 = 40
    rng10 = np.random.default_rng(10)
    y10 = rng10.uniform(1.0, 3.0, n10)
    x10 = rng10.uniform(0.0, 1.0, n10)
    ib = InteractionBasis(
        BernsteinBasis(order=2, support=SUPPORT),
        BernsteinBasis(order=1, support=(0.0, 1.0)),
    )
    cd_plain = CensoredData.from_exact(y10)
    cd_tr = CensoredData(exact=y10, lower=y10, upper=y10,
                         trunc_lower=np.full(n10, 0.9), trunc_upper=None)  # fmt: skip
    Th = np.array([[-1.0, -0.5], [0.0, 0.2], [1.0, 1.5]]).ravel()
    r10: Rec = {}
    for name, yy10 in (("plain", cd_plain), ("left_truncated_0.9", cd_tr)):
        r10[f"nll_{name}"] = float(
            L.negative_log_likelihood(Th, ib, yy10, x10, CensoringType.NONE)
        )
        try:
            m10 = CTM(basis=ib).fit(yy10, X=x10)
            r10[f"fit_{name}"] = m10.theta_
        except Exception as e:  # noqa: BLE001
            r10[f"fit_{name}"] = f"{type(e).__name__}: {str(e)[:100]}"
    T["T10_interaction_truncation"] = r10
    return T


# ---------------------------------------------------------------------------
# R same-parameter inputs
# ---------------------------------------------------------------------------


def r_inputs() -> list[Rec]:
    cases = []
    for link, rname in (("normal", "Normal"), ("logistic", "Logistic"),
                        ("min_extreme_value", "MinExtrVal"),
                        ("max_extreme_value", "MaxExtrVal"),
                        ("laplace", "Laplace"), ("exponential", "Exponential")):  # fmt: skip
        for cens in ("exact", "right", "left", "interval", "trunc_left"):
            for dz in ("shift", "shift_scale"):
                if cens.startswith("trunc") and dz == "shift_scale":
                    continue
                d = make_design(link, cens, dz, "varying", "nonuniform", seed=0)
                th = base_theta(d, "perturbed")
                basis, cd, c = to_lib(d)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        v, g = L.negative_log_likelihood(
                            th, basis, cd, d.X, c, gradient=True, base_distribution=link,
                            weights=d.weights, offset=d.offset, scaling=d.Xs,
                        )  # fmt: skip
                    except Exception as e:  # noqa: BLE001
                        v, g = f"{type(e).__name__}", None
                cases.append({
                    "id": f"{link}-{cens}-{dz}", "rdist": rname, "order": d.order,
                    "support": d.support, "exact": d.exact, "lower": d.lower,
                    "upper": d.upper, "tl": d.tl, "X": d.X, "Xs": d.Xs,
                    "offset": d.offset, "weights": d.weights, "theta": th,
                    "py_nll": v, "py_grad": g,
                    "oracle_nll": float(np.real(O.mean_nll(d, th))) * d.W,
                })  # fmt: skip
    return cases


def provenance() -> Rec:
    src = Path(mltpy.__file__).parent
    h = hashlib.sha256()
    for f in sorted(src.glob("*.py")):
        h.update(f.read_bytes())

    def git(*a: str) -> str:
        return subprocess.run(
            ["git", *a], capture_output=True, text=True
        ).stdout.strip()

    return {
        "library_source_sha256": h.hexdigest(),
        "checkout": git("rev-parse", "HEAD"),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--section", action="append")
    a = ap.parse_args()
    secs = {
        "calibration": calibration,
        "kernels": kernels,
        "interval": interval_grid,
        "constraints": constraints,
        "interaction": interaction,
        "targeted": targeted,
        "cases": case_matrix,
        "r_inputs": r_inputs,
    }
    res: Rec = {}
    if a.section and Path(a.out).exists():  # partial rerun merges into the file
        res = json.loads(Path(a.out).read_text())
    res.update({"provenance": provenance(), "gates": GATE})
    for name, fn in secs.items():
        if a.section and name not in a.section:
            continue
        res[name] = fn()
        print(f"[{name}] done", file=sys.stderr)
    Path(a.out).write_text(json.dumps(jsonable(res), indent=1))


if __name__ == "__main__":
    main()
