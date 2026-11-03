# ruff: noqa: E501 -- evidence script; hand-aligned "fmt: skip" record literals.
"""#183 mandatory-corpus extension of the #173 mathematics audit.

Run from the repository root::

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
      PYTHONPATH=src .venv/bin/python research/likelihood-math-corpus/corpus.py \
      --out research/likelihood-math-corpus/results.json

Reuses the #173 oracle (``research/likelihood-math-audit/oracle.py``, never
imports mltpy) and the #173 case machinery (``probe.py``: gates, ``close``,
``make_design``, ``base_theta``, ``check_case``) unchanged.

Sections (keys of the output JSON):

* ``calibration``   closed-form normal Hessian of the *scaled* interaction
  model vs the cs+Richardson oracle (calibrates the gamma blocks), and an
  exact-rational check of the categorical x-bases.
* ``interaction``   interaction x {none, q_s=1, q_s=2} scale x {Bernstein,
  OneHot, Ordinal} x-basis x 7 links x offset x weights x weight multiplier
  {1, 1e4, 1e8} x point; value, per-row, gradient, Hessian (by block),
  score-matrix and standard-error effect of the FD Hessian.  Seeds 1/2 rerun
  the multiplier-1 slice.
* ``seeds``         the #173 shift-path case matrix (same configurations)
  at dataset seeds 0, 1 and 2 with unchanged gates.
* ``polr``          ordinal (OrdinalBasis, INTERVAL) same-parameter gates vs
  an independent cutpoint oracle: 3 Polr links x K x covariates x offset x
  weights x seeds x points incl. upper/lower tail and beyond-clip points.
* ``polr_practice`` Polr fits on existing fixtures, test designs and
  constructed stress designs under all three solvers, with
  ``_log_diff_ndtr`` instrumented: does any evaluation (trajectory or final
  point) reach the F1 regime, and what is the oracle-gradient at the fit?
* ``r_inputs``      same-parameter cases for ``r_corpus.R`` (interaction x
  scale incl. OneHot, and Polr).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "likelihood-math-audit"))
import oracle as O  # noqa: E402
import probe as P  # noqa: E402  (the #173 probe: gates, designs, check_case)

import mltpy  # noqa: E402, F401
from mltpy import likelihood as L  # noqa: E402
from mltpy.basis import (  # noqa: E402
    BernsteinBasis,
    InteractionBasis,
    OneHotBasis,
    OrdinalBasis,
)
from mltpy.optimizer import OptimizerConfig  # noqa: E402
from mltpy.tram import Polr  # noqa: E402
from mltpy.variables import CensoredData, CensoringType, OrderedVariable  # noqa: E402

type Rec = dict[str, Any]
GATE = P.GATE
close = P.close
SUPPORT = P.SUPPORT
# Lower-end h above which _log_diff_ndtr's ratio selector takes the narrow
# (midpoint) branch for any width: S(a) < ~1e-6 (#173 F1 table).
F1_THRESHOLD = {
    "min_extreme_value": 2.63,
    "normal": 4.75,
    "laplace": 13.1,
    "logistic": 13.8,
    "max_extreme_value": 13.8,
}
H_CLIP = 30.0


def blocks_close(Hl: np.ndarray, Ho: np.ndarray, pq: int) -> Rec:
    """Hessian gate per block: Theta-Theta, Theta-gamma, gamma-gamma."""
    out: Rec = {}
    m = Hl.shape[0]
    sl = {"TT": (slice(0, pq), slice(0, pq))}
    if m > pq:
        sl["Tg"] = (slice(0, pq), slice(pq, m))
        sl["gg"] = (slice(pq, m), slice(pq, m))
    for k, (r, c) in sl.items():
        ok, err, ratio = close(Hl[r, c], Ho[r, c], GATE["H_atol"], GATE["H_rtol"])
        out[k] = {"ok": ok, "err": err, "ratio": ratio}
    return out


def se_effect(Hl: np.ndarray, Ho: np.ndarray) -> Rec | None:
    """Relative error of sqrt(diag(H^-1)) induced by the library Hessian,
    reported only where both are positive definite (a vcov-style use)."""
    try:
        np.linalg.cholesky(Ho)
        np.linalg.cholesky(Hl)
    except np.linalg.LinAlgError:
        return None
    se_o = np.sqrt(np.diag(np.linalg.inv(Ho)))
    se_l = np.sqrt(np.diag(np.linalg.inv(Hl)))
    return {"max_rel_se_err": float(np.max(np.abs(se_l - se_o) / se_o)),
            "cond_H": float(np.linalg.cond(Ho))}  # fmt: skip


# ---------------------------------------------------------------------------
# Interaction x scale x categorical x-bases
# ---------------------------------------------------------------------------

INTER_LINKS = ("normal", "logistic", "min_extreme_value", "max_extreme_value",
               "cauchy", "exponential", "laplace")  # fmt: skip
XBASES = ("bernstein", "onehot", "ordinal")
NSCALE = (0, 1, 2)
P_Y, Q_X = 4, 3  # y-basis order 3; every x-basis has 3 columns


class InterDesign:
    """Interaction problem in plain arrays plus the library objects."""

    def __init__(self, link: str, xb: str, ns: int, off: str, wts: str,
                 mult: float, seed: int, n: int = 60) -> None:  # fmt: skip
        rng = np.random.default_rng(1830 + seed)
        self.link, self.xb_kind, self.ns, self.n = link, xb, ns, n
        self.y = rng.uniform(1.0, 3.0, n)
        if xb == "bernstein":
            self.x = rng.uniform(0.0, 1.0, n)
            self.xbasis: Any = BernsteinBasis(order=2, support=(0.0, 1.0))
            self.bx = O.bernstein(self.x, 2, (0.0, 1.0))[0]
        elif xb == "onehot":
            self.x = rng.integers(0, 3, n).astype(float)
            self.x[:3] = [0.0, 1.0, 2.0]  # every category observed
            self.xbasis = OneHotBasis(K=3)
            self.bx = np.eye(3)[self.x.astype(int)]
        else:  # ordinal x-basis: cut positions 1..K-1, K = 4 -> 3 columns
            self.x = rng.integers(1, 4, n).astype(float)
            self.x[:3] = [1.0, 2.0, 3.0]
            self.xbasis = OrdinalBasis(K=4)
            self.bx = np.eye(3)[self.x.astype(int) - 1]
        self.ib = InteractionBasis(BernsteinBasis(order=P_Y - 1, support=SUPPORT),
                                   self.xbasis)  # fmt: skip
        self.a, self.ad = O.bernstein(self.y, P_Y - 1, SUPPORT)
        self.Xs = rng.normal(size=(n, ns)) * 0.5 if ns else None
        self.offset = None if off == "zero" else rng.normal(size=n) * 0.2
        base_w = np.ones(n) if wts == "unit" else rng.uniform(0.2, 3.0, n)
        self.weights = None if (wts == "unit" and mult == 1.0) else base_w * mult
        self.W = float(n if self.weights is None else np.sum(self.weights))
        self.pq = P_Y * Q_X
        self.branch: np.ndarray | None = None

    def theta(self, kind: str) -> np.ndarray:
        if self.link == "exponential":
            Th = np.linspace(1.0, 4.0, P_Y)[:, None] + np.array([0.0, 0.3, 0.5])
        else:
            Th = np.linspace(-1.5, 1.5, P_Y)[:, None] + np.array([0.0, 0.3, -0.2])
        gam = np.array([0.25, -0.15])[: self.ns]
        t = np.concatenate([Th.ravel(), gam])
        if kind == "perturbed":
            rng = np.random.default_rng(183)
            t = t + rng.normal(scale=0.1, size=t.size)
            Th = np.sort(t[: self.pq].reshape(P_Y, Q_X), axis=0)
            t[: self.pq] = Th.ravel()
        elif kind == "tail":
            t[: self.pq] = t[: self.pq] * 4.0
        return t

    # independent oracle (complex-capable): F = -sum w l / W
    def rows(self, t: Any, idx: Any = slice(None)) -> Any:
        Th = t[: self.pq].reshape(P_Y, Q_X)
        g = np.einsum("ij,jk,ik->i", self.a[idx], Th, self.bx[idx])
        gp = np.einsum("ij,jk,ik->i", self.ad[idx], Th, self.bx[idx])
        if self.Xs is not None:
            f = np.exp(0.5 * (self.Xs[idx] @ t[self.pq :]))
            g, gp = g * f, gp * f
        h = g if self.offset is None else g + self.offset[idx]
        if self.link == "laplace" and self.branch is not None:
            # branch formula: |h| = sign_i * h with signs frozen at theta0
            return -self.branch[idx] * h - np.log(2.0) + np.log(gp)
        return O.logpdf(h, self.link) + np.log(gp)

    def F(self, t: Any) -> Any:
        ll = self.rows(t)
        if self.weights is None:
            return -np.sum(ll) / self.W
        return -np.sum(self.weights * ll) / self.W

    def h_rows(self, t: np.ndarray) -> np.ndarray:
        Th = t[: self.pq].reshape(P_Y, Q_X)
        g = np.einsum("ij,jk,ik->i", self.a, Th, self.bx)
        if self.Xs is not None:
            g = g * np.exp(0.5 * (self.Xs @ t[self.pq :]))
        return g if self.offset is None else g + self.offset

    def lib(self, fn: Any, t: np.ndarray, idx: Any = slice(None), **kw: Any) -> Any:
        def sub(a: Any) -> Any:
            return None if a is None else a[idx]

        return fn(t, self.ib, self.y[idx], self.x[idx], CensoringType.NONE,
                  base_distribution=self.link, weights=sub(self.weights),
                  offset=sub(self.offset), scaling=sub(self.Xs), **kw)  # fmt: skip


def check_inter(d: InterDesign, t: np.ndarray, label: Rec) -> Rec:
    rec: Rec = dict(label)
    # Exact interaction rows are analytic for every link except Laplace:
    # exponential uses the full-line log f = -h.  Laplace uses the branch
    # formula (signs of h frozen at theta0), which is analytic on that branch;
    # the oracle is then exact for the branch and the library's FD Hessian
    # (4-point, step 1e-5) stays on it unless min|h| is below its reach.
    d.branch = np.sign(d.h_rows(t)) if d.link == "laplace" else None
    rec["n_theta"] = int(t.size)
    hr = d.h_rows(t)
    rec["max_abs_h"] = float(np.max(np.abs(hr)))
    rec["min_abs_h"] = float(np.min(np.abs(hr)))
    # Reach of the cs+Richardson oracle (1e-3 per coordinate) and of the
    # library FD stencil (2e-5): basis rows sum to 1, f < 2 and |g| < 7, so
    # |dh| < 1e-2.  Closer to the kink the branch oracle is not definitive.
    rec["kink_near"] = bool(d.link == "laplace" and rec["min_abs_h"] < 1e-2)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v, g = d.lib(L.negative_log_likelihood, t, gradient=True)
    except Exception as e:  # noqa: BLE001
        rec["lib_error"] = f"{type(e).__name__}: {str(e)[:160]}"
        return rec
    with np.errstate(all="ignore"):
        F_or = float(np.real(d.F(t)))
    rec["F_err"] = abs(v / d.W - F_or)
    rec["F_ok"] = rec["F_err"] <= GATE["F"]
    rl = np.real(d.rows(t))
    rows = []
    for i in range(d.n):
        try:
            vi = d.lib(L.negative_log_likelihood, t, slice(i, i + 1))
            wi = 1.0 if d.weights is None else d.weights[i]
            rows.append(abs(-vi / wi - rl[i]))
        except Exception:  # noqa: BLE001
            rows.append(float("inf"))
    ra = np.array(rows)
    w = np.ones(d.n) if d.weights is None else d.weights
    rec["row_wmean_err"] = float(np.sum(w * ra) / d.W)
    rec["row_max_err"] = float(np.max(ra))
    rec["row_ok"] = rec["row_wmean_err"] <= GATE["row"]

    def fo(tt: Any) -> Any:
        with np.errstate(all="ignore"):
            return d.F(tt)

    g_or = O.grad_complex_step(fo, t)
    rec["oracle_route_gap"] = float(np.max(np.abs(g_or - O.grad_richardson(fo, t))))
    H_or = O.hess_cs_richardson(fo, t)
    rec["hess_oracle"] = "cs+Richardson" + (" (Laplace branch)" if d.branch is not None else "")
    ok, aerr, ratio = close(g / d.W, g_or, GATE["g_atol"], GATE["g_rtol"])
    rec.update(grad_ok=ok, grad_err=aerr, grad_ratio=ratio)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            H = d.lib(L.hessian, t) / d.W
        ok, aerr, ratio = close(H, H_or, GATE["H_atol"], GATE["H_rtol"])
        rec.update(hess_ok=ok, hess_err=aerr, hess_ratio=ratio,
                   hess_blocks=blocks_close(H, H_or, d.pq), se=se_effect(H, H_or))  # fmt: skip
    except Exception as e:  # noqa: BLE001
        rec["hess_error"] = f"{type(e).__name__}: {str(e)[:160]}"
    try:
        S = d.lib(L.score_matrix, t)
        rec["score_sum_err"] = float(np.max(np.abs(S.sum(axis=0) + g)) / d.W)
    except Exception as e:  # noqa: BLE001
        rec["score_error"] = f"{type(e).__name__}: {str(e)[:160]}"
    d.branch = None
    return rec


def interaction() -> list[Rec]:
    out: list[Rec] = []
    for seed in (0, 1, 2):
        mults = (1.0, 1e4, 1e8) if seed == 0 else (1.0,)
        for link in INTER_LINKS:
            for xb in XBASES:
                for ns in NSCALE:
                    for off in ("zero", "varying"):
                        for wts in ("unit", "nonuniform"):
                            for mult in mults:
                                d = InterDesign(link, xb, ns, off, wts, mult, seed)
                                for kind in ("start", "perturbed", "tail"):
                                    if kind == "tail" and link == "exponential":
                                        continue
                                    lab = {"link": link, "xbasis": xb, "n_scale": ns,
                                           "offset": off, "weights": wts, "mult": mult,
                                           "seed": seed, "point": kind}  # fmt: skip
                                    out.append(check_inter(d, d.theta(kind), lab))
        print(f"  interaction seed {seed}: {len(out)} records", file=sys.stderr)
    return out


class FixtureInter(InterDesign):
    """An interaction fixture at R's MLE, in the same oracle form."""

    def __init__(self, name: str, link: str, y: np.ndarray, bx: np.ndarray,
                 x: np.ndarray, xbasis: Any, y_order: int, support: tuple[float, float],
                 Xs: np.ndarray | None) -> None:  # fmt: skip
        self.link, self.xb_kind, self.n = link, name, len(y)
        self.ns = 0 if Xs is None else Xs.shape[1]
        self.y, self.x, self.bx, self.xbasis = y, x, bx, xbasis
        self.p, self.q = y_order + 1, bx.shape[1]
        self.ib = InteractionBasis(BernsteinBasis(order=y_order, support=support), xbasis)
        self.a, self.ad = O.bernstein(y, y_order, support)
        self.Xs, self.offset, self.weights = Xs, None, None
        self.W = float(self.n)
        self.pq = self.p * self.q
        self.branch = None

    def rows(self, t: Any, idx: Any = slice(None)) -> Any:
        Th = t[: self.pq].reshape(self.p, self.q)
        g = np.einsum("ij,jk,ik->i", self.a[idx], Th, self.bx[idx])
        gp = np.einsum("ij,jk,ik->i", self.ad[idx], Th, self.bx[idx])
        if self.Xs is not None:
            f = np.exp(0.5 * (self.Xs[idx] @ t[self.pq :]))
            g, gp = g * f, gp * f
        return O.logpdf(g, self.link) + np.log(gp)


def inter_fitted() -> list[Rec]:
    """F7 at the MLE: library FD Hessian vs the oracle at R's fitted theta on
    the existing interaction R fixtures, and its effect on standard errors."""
    ref = HERE.parent.parent / "reference"
    ld = lambda n: np.loadtxt(ref / n)  # noqa: E731
    out: list[Rec] = []
    cases = []
    sup = tuple(ld("interaction_bs_bs_y_support.txt"))
    y, x = ld("interaction_bs_bs_y_train.txt"), ld("interaction_bs_bs_x_train.txt")
    for link in ("normal", "logistic"):
        th_r = ld(f"interaction_bs_bs_{link}_theta.txt")
        th = th_r.reshape(3, 3, order="F").ravel()  # R y-fastest -> vec_C
        cases.append((f"interaction_bs_bs_{link}", link, y, O.bernstein(x, 2, (0.0, 1.0))[0], x,
                      BernsteinBasis(order=2, support=(0.0, 1.0)), 2, sup, None, th))  # fmt: skip
    y, x, xs = (ld(f"stram_bs_bs_normal_{k}.txt") for k in ("y_train", "x_train", "x_s_train"))
    th_r = ld("stram_bs_bs_normal_theta.txt")
    th = np.concatenate([th_r[:9].reshape(3, 3, order="F").ravel(), th_r[9:]])
    cases.append(("stram_bs_bs_normal", "normal", y, O.bernstein(x, 2, (0.0, 1.0))[0], x,
                  BernsteinBasis(order=2, support=(0.0, 1.0)), 2,
                  tuple(ld("stram_bs_bs_normal_y_support.txt")), xs[:, None], th))  # fmt: skip
    y, s_, xs = (ld(f"stram_onehot_lm_{k}.txt") for k in ("y_train", "s_train", "x_s_train"))
    th = np.concatenate([ld("stram_onehot_lm_theta_onehot.txt"),
                         np.atleast_1d(ld("stram_onehot_lm_gamma.txt"))])  # fmt: skip
    cases.append(("stram_onehot_lm", "normal", y, np.eye(3)[s_.astype(int)], s_, OneHotBasis(K=3), 1,
                  tuple(ld("stram_onehot_lm_y_support.txt")), xs[:, None], th))  # fmt: skip
    for name, link, y, bx, x, xb, yo, sp, Xs, th in cases:
        d = FixtureInter(name, link, y, bx, x, xb, yo, sp, Xs)
        rec: Rec = {"name": name, "link": link, "n": d.n, "n_theta": int(th.size)}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v, g = d.lib(L.negative_log_likelihood, th, gradient=True)
            H = d.lib(L.hessian, th) / d.W
        rec["F_err"] = abs(v / d.W - float(np.real(d.F(th))))
        g_or = O.grad_complex_step(d.F, th)
        rec["oracle_grad_inf"] = float(np.max(np.abs(g_or)))
        H_or = O.hess_cs_richardson(d.F, th)
        ok, err, ratio = close(H, H_or, GATE["H_atol"], GATE["H_rtol"])
        rec.update(hess_ok=ok, hess_err=err, hess_ratio=ratio,
                   hess_blocks=blocks_close(H, H_or, d.pq), se=se_effect(H, H_or))  # fmt: skip
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------


def calibration() -> Rec:
    out: Rec = {}
    worst = 0.0
    for xb in XBASES:
        for ns in (1, 2):
            for off in ("zero", "varying"):
                d = InterDesign("normal", xb, ns, off, "nonuniform", 1.0, 0)
                for kind in ("start", "perturbed", "tail"):
                    t = d.theta(kind)
                    Th = t[: d.pq].reshape(P_Y, Q_X)
                    T = np.einsum("ij,ik->ijk", d.a, d.bx).reshape(d.n, -1)
                    Dm = np.einsum("ij,ik->ijk", d.ad, d.bx).reshape(d.n, -1)
                    g0 = T @ t[: d.pq]
                    gp0 = Dm @ t[: d.pq]
                    f = np.exp(0.5 * (d.Xs @ t[d.pq :]))
                    h = g0 * f + (0 if d.offset is None else d.offset)
                    w = d.weights
                    # NLL_i = h^2/2 - log gp0 - 0.5 s.gamma ; derivation in README
                    Htt = T.T @ ((w * f**2)[:, None] * T) + Dm.T @ ((w / gp0**2)[:, None] * Dm)
                    Htg = T.T @ ((w * 0.5 * f * (g0 * f + h))[:, None] * d.Xs)
                    Hgg = d.Xs.T @ ((w * 0.25 * g0 * f * (g0 * f + h))[:, None] * d.Xs)
                    H_cf = np.block([[Htt, Htg], [Htg.T, Hgg]]) / d.W
                    H_or = O.hess_cs_richardson(lambda s, d=d: d.F(s), t)
                    worst = max(worst, float(np.max(np.abs(H_cf - H_or))))
                    del Th
    out["scaled_interaction_normal_closed_form_vs_oracle_maxabs"] = worst
    # categorical x-bases: library vs exact one-hot (integers are exact)
    oh = OneHotBasis(K=4).evaluate(np.array([0.0, 3.0, 1.0, 2.0]))
    od = OrdinalBasis(K=5).evaluate(np.array([1.0, 4.0, 2.0, 3.0]))
    out["onehot_exact"] = bool(np.array_equal(oh, np.eye(4)[[0, 3, 1, 2]]))
    out["ordinal_exact"] = bool(np.array_equal(od, np.eye(4)[[0, 3, 1, 2]]))
    # complex-step vs Richardson gap for the ordinal oracle (all three links)
    gaps = {}
    for link in ("logistic", "normal", "min_extreme_value"):
        pd = PolrDesign(link, 4, True, "varying", "nonuniform", 0)
        t = pd.theta("perturbed")
        gaps[link] = float(np.max(np.abs(O.grad_complex_step(pd.F, t) - O.grad_richardson(pd.F, t))))
    out["polr_oracle_cs_vs_richardson"] = gaps
    # interval reference used by the practice monitor, against exact truth:
    # cancellation-free closed forms in the realised width w = b - a for
    # logistic, log P = a + log expm1(w) - log1p(e^a) - log1p(e^b), and
    # min-EV, log P = -e^a + log1mexp(-e^a expm1(w)); normal uses scipy quad
    # (epsrel 1e-13) for w >= 1e-3 and the curvature-corrected midpoint rule,
    # exact to O(w^4), below.  Lower ends -8 .. 12 (min-EV to 3.5).
    from scipy import integrate

    worst = {}
    for link in POLR_LINKS:
        e = 0.0
        hi_a = 3.5 if link == "min_extreme_value" else 12.0
        for a0 in np.linspace(-8.0, hi_a, 25):
            for w0 in (1e-14, 1e-10, 1e-6, 1e-3, 1e-2, 0.1, 0.5, 2.0):
                b0 = a0 + w0
                w = b0 - a0  # realised width (a0 + w0 rounds at ulp scale)
                ref = interval_reference(np.array([a0]), np.array([b0]), link)[0]
                if link == "logistic":
                    truth = a0 + np.log(np.expm1(w)) - np.log1p(np.exp(a0)) - np.log1p(np.exp(b0))
                elif link == "min_extreme_value":
                    truth = -np.exp(a0) + float(np.real(O._log1mexp(np.array([-np.exp(a0) * np.expm1(w)]))[0]))
                elif w < 1e-3:
                    m0 = a0 + w / 2  # normal: log f'' = -1, (log f')^2 = m0^2
                    truth = -0.5 * m0 * m0 - 0.5 * np.log(2 * np.pi) + np.log(w) + np.log1p(w * w / 24 * (m0 * m0 - 1))
                else:
                    q = integrate.quad(lambda t: np.exp(-0.5 * t * t) / np.sqrt(2 * np.pi), a0, b0,
                                       epsabs=0, epsrel=1e-13)[0]  # fmt: skip
                    truth = np.log(q)
                e = max(e, abs(ref - truth))
        worst[link] = e
    out["interval_reference_vs_exact_maxabs"] = worst
    return out


# ---------------------------------------------------------------------------
# Seeds: the #173 case matrix at dataset seeds 0, 1, 2
# ---------------------------------------------------------------------------


def f1_exposure(d: O.Design, theta: np.ndarray) -> Rec:
    """Largest lower-end h over both-finite intervals / truncation windows."""
    thr = F1_THRESHOLD.get(d.link)
    out: Rec = {"max_lower_h": None, "f1_exposed": False}
    vals = []
    ce = ~np.isfinite(d.exact)
    both = ce & np.isfinite(d.lower) & np.isfinite(d.upper)
    if both.any():
        vals.append(np.real(O._h_at(d, d.lower, both, theta)))
    if d.tl is not None and d.tu is not None:
        m = np.isfinite(d.tl) & np.isfinite(d.tu)
        if m.any():
            vals.append(np.real(O._h_at(d, d.tl, m, theta)))
    if vals:
        mx = float(np.max(np.concatenate(vals)))
        out["max_lower_h"] = mx
        out["f1_exposed"] = bool(thr is not None and mx >= thr)
    return out


def min_abs_h(d: O.Design, theta: np.ndarray) -> float:
    """Smallest |h| over every evaluation point (exact, censoring, truncation)."""
    pts = []
    for a in (d.exact, d.lower, d.upper, d.tl, d.tu):
        if a is None:
            continue
        m = np.isfinite(a)
        if m.any():
            pts.append(np.abs(np.real(O._h_at(d, a, m, theta))))
    return float(np.min(np.concatenate(pts)))


def laplace_recheck() -> Rec:
    """The one seed-2 Laplace Hessian failure outside #173's 1e-2 kink flag:
    min|h| = 0.011 lies inside the reach of the coarse Richardson^2 oracle
    (outer step 1e-2).  Re-run that oracle with smaller steps."""
    d = P.make_design("laplace", "interval", "shift_scale", "varying", "unit", seed=2)
    th = P.base_theta(d, "perturbed")
    H_lib = P.lib_call(L.hessian, d, th) / d.W

    def fo(t: Any) -> Any:
        return O.mean_nll(d, t)

    out: Rec = {"min_abs_h": min_abs_h(d, th)}
    for h in (1e-2, 1e-3, 1e-4):
        H_or = O.hess_richardson_of_grad(lambda t, h=h: O.grad_richardson(fo, t, h / 10), th, h)
        ok, err, ratio = close(H_lib, H_or, GATE["H_atol"], GATE["H_rtol"])
        out[f"outer_step_{h:g}"] = {"ok": ok, "err": err, "ratio": ratio}
    return out


def seeds() -> list[Rec]:
    rows: list[Rec] = []
    combos = [(dz, o, w) for dz in P.DESIGNS for o in P.OFFSETS for w in P.WEIGHTS]
    k = 0
    for link in ("normal", "logistic", "min_extreme_value", "max_extreme_value",
                 "exponential", "laplace", "cauchy"):  # fmt: skip
        for cens in P.CENS:
            for rep in range(4):
                dz, o, w = combos[(k * 5 + rep * 3) % len(combos)]
                if cens.startswith("trunc") and dz in ("scale", "shift_scale"):
                    dz = "shift" if dz == "shift_scale" else "none"
                for seed in (0, 1, 2):
                    d = P.make_design(link, cens, dz, o, w, seed=seed)
                    for kind in ("start", "perturbed", "tail"):
                        if link == "exponential" and kind == "tail":
                            continue
                        theta = P.base_theta(d, kind)
                        label = {"link": link, "cens": cens, "design": dz, "offset": o,
                                 "weights": w, "config": rep, "seed": seed,
                                 "orig_seed": rep, "point": kind}  # fmt: skip
                        rec = P.check_case(d, theta, label)
                        rec.update(f1_exposure(d, theta))
                        rec["min_abs_h"] = min_abs_h(d, theta)
                        rows.append(rec)
            k += 1
        print(f"  seeds {link}: {len(rows)} records", file=sys.stderr)
    return rows


# ---------------------------------------------------------------------------
# Polr / ordinal likelihood
# ---------------------------------------------------------------------------

POLR_LINKS = ("logistic", "normal", "min_extreme_value")
R_POLR = {"logistic": "logistic", "normal": "probit", "min_extreme_value": "cloglog"}


def latent_draw(rng: np.random.Generator, link: str, n: int) -> np.ndarray:
    u = rng.uniform(size=n)
    if link == "normal":
        return rng.normal(size=n)
    if link == "logistic":
        return np.log(u) - np.log1p(-u)
    if link == "min_extreme_value":  # F(z) = 1 - exp(-exp z)
        return np.log(-np.log1p(-u))
    if link == "cauchy":
        return np.tan(np.pi * (u - 0.5))
    raise ValueError(link)


class PolrDesign:
    """Ordinal design; the oracle reads level codes, never CensoredData."""

    def __init__(self, link: str, K: int, cov: bool, off: str, wts: str,
                 seed: int, n: int = 200) -> None:  # fmt: skip
        rng = np.random.default_rng(1831 + 7 * seed + K)
        self.link, self.K, self.n = link, K, n
        self.X = rng.normal(size=(n, 2)) * 0.7 if cov else None
        self.beta = np.array([0.8, -0.5])[: (2 if cov else 0)]
        if link == "min_extreme_value":
            self.cut = np.linspace(-1.5, 0.8, K - 1)
        else:
            self.cut = np.linspace(-1.0, 1.0, K - 1)
        self.offset = None if off == "zero" else rng.normal(size=n) * 0.2
        eta = self._eta(self.beta)
        z = latent_draw(rng, link, n)
        # mltpy: P(Y <= k | x) = F(theta_k + eta)  <=>  Y = 1 + #{k : theta_k + eta < Z}
        self.level = 1 + np.sum(self.cut[None, :] + eta[:, None] < z[:, None], axis=1)
        self.level[: K] = np.arange(1, K + 1)  # every level observed
        self.weights = None if wts == "unit" else rng.uniform(0.2, 3.0, n)
        self.W = float(n if self.weights is None else np.sum(self.weights))
        self.ov, self.cd = OrderedVariable.from_labels(self.level, tuple(range(1, K + 1)))
        self.basis = OrdinalBasis(K=K)

    def _eta(self, beta: Any) -> Any:
        eta = np.zeros(self.n) + 0 * (beta[0] if len(beta) else 0.0)
        if self.X is not None:
            eta = eta + self.X @ beta
        if self.offset is not None:
            eta = eta + self.offset
        return eta

    def theta(self, kind: str) -> np.ndarray:
        t = np.concatenate([self.cut, self.beta])
        m = self.K - 1
        if kind == "perturbed":
            rng = np.random.default_rng(183)
            t = t + rng.normal(scale=0.1, size=t.size)
            t[:m] = np.sort(t[:m])
        elif kind in ("upper_tail", "beyond_clip", "lower_tail"):
            lo, hi = self.ends(t)
            mid = np.isfinite(lo) & np.isfinite(hi)
            if kind == "lower_tail":  # mirror control: min upper end at -(thr+1.5)
                target = -(F1_THRESHOLD[self.link] + 1.5)
                t[:m] = t[:m] + (target - np.min(hi[mid]))
            else:
                target = F1_THRESHOLD[self.link] + 1.5 if kind == "upper_tail" else H_CLIP + 1.0
                t[:m] = t[:m] + (target - np.max(lo[mid]))
        return t

    def ends(self, t: Any) -> tuple[Any, Any]:
        m = self.K - 1
        eta = self._eta(t[m:])
        cutp = np.concatenate([[-np.inf], t[:m], [np.inf]])
        lo = cutp[self.level - 1] + eta
        hi = cutp[self.level] + eta
        return lo, hi

    def rows(self, t: Any) -> Any:
        lo, hi = self.ends(t)
        flo, fhi = np.isfinite(np.real(lo)), np.isfinite(np.real(hi))
        ll = np.zeros(self.n, dtype=np.result_type(t, np.float64))
        b = flo & fhi
        if b.any():
            ll[b] = O.log_interval(lo[b], hi[b], self.link)
        if (fhi & ~flo).any():
            ll[fhi & ~flo] = O.logcdf(hi[fhi & ~flo], self.link)
        if (flo & ~fhi).any():
            ll[flo & ~fhi] = O.logsf(lo[flo & ~fhi], self.link)
        return ll

    def F(self, t: Any) -> Any:
        with np.errstate(all="ignore"):
            ll = self.rows(t)
        if self.weights is None:
            return -np.sum(ll) / self.W
        return -np.sum(self.weights * ll) / self.W

    def lib(self, fn: Any, t: np.ndarray, **kw: Any) -> Any:
        return fn(t, self.basis, self.cd, self.X, CensoringType.INTERVAL,
                  base_distribution=self.link, weights=self.weights,
                  offset=self.offset, **kw)  # fmt: skip

    def lib_row(self, t: np.ndarray, i: int) -> float:
        cd = CensoredData(exact=self.cd.exact[i : i + 1], lower=self.cd.lower[i : i + 1],
                          upper=self.cd.upper[i : i + 1])  # fmt: skip
        return float(L.negative_log_likelihood(
            t, self.basis, cd, None if self.X is None else self.X[i : i + 1],
            CensoringType.INTERVAL, base_distribution=self.link,
            offset=None if self.offset is None else self.offset[i : i + 1]))  # fmt: skip


def check_polr(d: PolrDesign, t: np.ndarray, label: Rec) -> Rec:
    rec: Rec = dict(label)
    # encoding check: CensoredData endpoints == (level-1, level] cut positions
    lo_c = np.where(d.level == 1, -np.inf, d.level - 1.0)
    hi_c = np.where(d.level == d.K, np.inf, d.level.astype(float))
    rec["encoding_ok"] = bool(
        np.array_equal(d.cd.lower, lo_c) and np.array_equal(d.cd.upper, hi_c)
        and np.all(np.isnan(d.cd.exact))
    )
    lo, hi = d.ends(t)
    mid = np.isfinite(lo) & np.isfinite(hi)
    rec["max_lower_h"] = float(np.max(lo[mid])) if mid.any() else None
    rec["f1_exposed"] = bool(mid.any() and np.max(lo[mid]) >= F1_THRESHOLD[d.link])
    rec["n_f1_rows"] = int(np.sum(lo[mid] >= F1_THRESHOLD[d.link])) if mid.any() else 0
    fin = np.concatenate([lo[np.isfinite(lo)], hi[np.isfinite(hi)]])
    rec["max_abs_h"] = float(np.max(np.abs(fin)))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v, g = d.lib(L.negative_log_likelihood, t, gradient=True)
    except Exception as e:  # noqa: BLE001
        rec["lib_error"] = f"{type(e).__name__}: {str(e)[:160]}"
        rec["oracle_F"] = float(np.real(d.F(t)))
        return rec
    F_or = float(np.real(d.F(t)))
    rec["oracle_F"] = F_or
    rec["lib_F"] = v / d.W
    rec["F_err"] = abs(v / d.W - F_or)
    rec["F_ok"] = rec["F_err"] <= GATE["F"]
    rl = np.real(d.rows(t))
    ra = []
    for i in range(d.n):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ra.append(abs(-d.lib_row(t, i) - rl[i]))
        except Exception:  # noqa: BLE001
            ra.append(float("inf"))
    ra_a = np.array(ra)
    w = np.ones(d.n) if d.weights is None else d.weights
    rec["row_wmean_err"] = float(np.sum(w * ra_a) / d.W)
    rec["row_max_err"] = float(np.max(ra_a))
    rec["row_ok"] = rec["row_wmean_err"] <= GATE["row"]
    g_or = O.grad_complex_step(d.F, t)
    rec["oracle_route_gap"] = float(np.max(np.abs(g_or - O.grad_richardson(d.F, t))))
    ok, aerr, ratio = close(g / d.W, g_or, GATE["g_atol"], GATE["g_rtol"])
    rec.update(grad_ok=ok, grad_err=aerr, grad_ratio=ratio)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            H = d.lib(L.hessian, t) / d.W
        H_or = O.hess_cs_richardson(d.F, t)
        ok, aerr, ratio = close(H, H_or, GATE["H_atol"], GATE["H_rtol"])
        rec.update(hess_ok=ok, hess_err=aerr, hess_ratio=ratio)
    except Exception as e:  # noqa: BLE001
        rec["hess_error"] = f"{type(e).__name__}: {str(e)[:160]}"
    try:
        S = d.lib(L.score_matrix, t)
        rec["score_sum_err"] = float(np.max(np.abs(S.sum(axis=0) + g)) / d.W)
    except Exception as e:  # noqa: BLE001
        rec["score_error"] = f"{type(e).__name__}: {str(e)[:160]}"
    return rec


POLR_POINTS = ("true", "perturbed", "upper_tail", "lower_tail", "beyond_clip")


def polr() -> list[Rec]:
    out: list[Rec] = []
    for seed in (0, 1, 2):
        for link in POLR_LINKS:
            for K in (2, 3, 5):
                for cov in (False, True):
                    for off in ("zero", "varying"):
                        for wts in ("unit", "nonuniform"):
                            d = PolrDesign(link, K, cov, off, wts, seed)
                            for kind in POLR_POINTS:
                                if K == 2 and kind in ("upper_tail", "lower_tail", "beyond_clip"):
                                    continue  # K = 2 has no two-sided interval row
                                lab = {"link": link, "K": K, "cov": cov, "offset": off,
                                       "weights": wts, "seed": seed, "point": kind}  # fmt: skip
                                out.append(check_polr(d, d.theta(kind), lab))
    return out


# ---------------------------------------------------------------------------
# Polr in practice: fits with instrumented _log_diff_ndtr
# ---------------------------------------------------------------------------


_GL_X, _GL_W = np.polynomial.legendre.leggauss(5)


def interval_reference(a: np.ndarray, b: np.ndarray, link: str) -> np.ndarray:
    """Calibrated log P(a < Z <= b) for arbitrary (incl. near-zero) widths.

    The tail-selecting oracle loses about eps / (w * rate) relative accuracy
    to cancellation, so it is unusable for widths of a few ulps (collapsed
    cutpoints at a tight monotonicity row).  There, 5-point Gauss-Legendre
    quadrature of the density in log space is used instead; with
    w * (1 + |psi(mid)|) < 1e-2 its error is far below 1e-12.
    """
    mid, half = 0.5 * (a + b), 0.5 * (b - a)
    with np.errstate(all="ignore"):
        tail = np.real(O.log_interval(a, b, link))
        st = 1e-30
        psi = np.abs(np.imag(O.logpdf(mid + 1j * st, link)) / st)
        nodes = mid[:, None] + half[:, None] * _GL_X[None, :]
        lp = np.real(O.logpdf(nodes, link)) + np.log(_GL_W)[None, :]
        m = np.max(lp, axis=1)
        gl = m + np.log(np.sum(np.exp(lp - m[:, None]), axis=1)) + np.log(half)
    use_gl = (b - a) * (1.0 + psi) < 1e-2
    return np.where(use_gl, gl, tail)


class F1Monitor:
    """Wraps L._log_diff_ndtr; records each call's worst error vs the oracle."""

    def __init__(self, link: str) -> None:
        self.link = link
        self.orig = L._log_diff_ndtr
        self.calls = 0
        self.max_lower = -np.inf
        self.max_err = 0.0
        self.calls_over_gate = 0

    def __call__(self, a: Any, b: Any, dist: Any = None) -> Any:
        res = self.orig(a, b, dist) if dist is not None else self.orig(a, b)
        aa, bb = np.asarray(a, float), np.asarray(b, float)
        self.calls += 1
        if aa.size:
            self.max_lower = max(self.max_lower, float(np.max(aa)))
            ref = interval_reference(aa, bb, self.link)
            with np.errstate(all="ignore"):
                err = np.where(np.isfinite(ref), np.abs(res - ref), 0.0)
            e = float(np.max(err))
            self.max_err = max(self.max_err, e)
            self.calls_over_gate += int(e > GATE["row"])
        return res

    def __enter__(self) -> F1Monitor:
        L._log_diff_ndtr = self  # type: ignore[assignment]
        return self

    def __exit__(self, *exc: Any) -> None:
        L._log_diff_ndtr = self.orig


def practice_designs() -> list[Rec]:
    ref = HERE.parent.parent / "reference"
    designs: list[Rec] = []
    y_r = np.array((ref / "polr_y.txt").read_text().split())
    X_r = np.loadtxt(ref / "polr_X.txt").reshape(len(y_r), -1)
    for link in POLR_LINKS:
        th_r = np.loadtxt(ref / f"polr_{R_POLR[link]}_theta.txt")
        designs.append({"name": f"fixture_polr_{R_POLR[link]}", "source": "reference/polr_*",
                        "link": link, "y": y_r, "X": X_r, "levels": ("low", "mid", "high"),
                        "r_theta": th_r})  # fmt: skip
    # tests/test_polr.py synthetic designs (same generators)
    rng = np.random.default_rng(0)
    yt = rng.choice(np.array(("a", "b", "c", "d")), size=300, p=(0.2, 0.3, 0.3, 0.2))
    Xt = rng.standard_normal((300, 2))
    designs.append({"name": "test_polr_synthetic_K4", "source": "tests/test_polr.py::_make_synthetic_polr shape",
                    "link": "logistic", "y": yt, "X": Xt, "levels": ("a", "b", "c", "d")})  # fmt: skip
    rng = np.random.default_rng(11)
    designs.append({"name": "test_polr_K2", "source": "tests/test_polr.py::test_K2_binary_case",
                    "link": "logistic", "y": rng.choice(("no", "yes"), size=150, p=[0.4, 0.6]),
                    "X": rng.standard_normal((150, 2)), "levels": ("no", "yes")})  # fmt: skip
    # constructed stress designs: strong covariate effect, many levels,
    # correctly specified and misspecified (heavy upper tail) for cloglog
    for gen, n, K, scale in (("min_extreme_value", 1000, 6, 2.0),
                             ("logistic", 1000, 6, 2.0),
                             ("cauchy", 1000, 6, 1.5),
                             ("normal", 1000, 6, 2.5)):  # fmt: skip
        rng = np.random.default_rng(183 + K)
        X = rng.normal(size=(n, 2))
        beta = np.array([1.0, -0.6]) * scale
        cut = np.linspace(-2.0, 2.0, K - 1)
        z = latent_draw(rng, gen, n)
        lev = 1 + np.sum(cut[None, :] + (X @ beta)[:, None] < z[:, None], axis=1)
        for fit_link in POLR_LINKS:
            designs.append({"name": f"stress_{gen}_gen_K{K}", "source": "constructed (#183)",
                            "generator": gen, "link": fit_link, "y": lev, "X": X,
                            "levels": tuple(range(1, K + 1))})  # fmt: skip
    return designs


def polr_practice() -> list[Rec]:
    out: list[Rec] = []
    for ds in practice_designs():
        link = ds["link"]
        ov, cd = OrderedVariable.from_labels(ds["y"], ds["levels"])
        K = ov.K
        for solver in ("auglag", "slsqp", "trust-constr"):
            rec: Rec = {k: ds[k] for k in ("name", "source", "link") if k in ds}
            rec.update(solver=solver, K=K, n=len(ds["y"]),
                       level_counts=np.bincount(np.where(np.isfinite(cd.upper), cd.upper, K).astype(int),
                                                minlength=K + 1)[1:].tolist())  # fmt: skip
            t0 = time.perf_counter()
            with F1Monitor(link) as mon, warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    m = Polr(levels=ds["levels"], distribution=link,
                             optimizer_config=OptimizerConfig(solver=solver, random_state=0)
                             ).fit(ds["y"], ds["X"])  # fmt: skip
                    theta = np.asarray(m.theta_, float)
                    rec["raw_success"] = bool(getattr(m.result_, "success", False))
                except Exception as e:  # noqa: BLE001
                    rec["fit_error"] = f"{type(e).__name__}: {str(e)[:160]}"
                    theta = None
            rec["seconds"] = time.perf_counter() - t0
            rec.update(traj_calls=mon.calls, traj_max_lower_h=mon.max_lower,
                       traj_max_interval_err=mon.max_err, traj_calls_over_gate=mon.calls_over_gate,
                       f1_threshold=F1_THRESHOLD[link])  # fmt: skip
            if theta is not None:
                pdd = _wrap_practice(ds, cd, K)
                lo, hi = pdd.ends(theta)
                mid = np.isfinite(lo) & np.isfinite(hi)
                rec["theta"] = theta
                rec["final_max_lower_h"] = float(np.max(lo[mid])) if mid.any() else None
                rec["final_f1_rows"] = int(np.sum(lo[mid] >= F1_THRESHOLD[link])) if mid.any() else 0
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    v, g = pdd.lib(L.negative_log_likelihood, theta, gradient=True)
                rec["final_F_err"] = abs(v / pdd.W - float(np.real(pdd.F(theta))))
                g_or = O.grad_complex_step(pdd.F, theta)
                rec["final_grad_err"] = float(np.max(np.abs(g / pdd.W - g_or)))
                rec["final_oracle_grad_inf"] = float(np.max(np.abs(g_or)))
                if "r_theta" in ds:
                    m1 = K - 1
                    th_map = np.concatenate([ds["r_theta"][:m1], -ds["r_theta"][m1:]])
                    rec["r_theta_mapped"] = th_map
                    rec["F_py_minus_F_r_oracle"] = float(np.real(pdd.F(theta)) - np.real(pdd.F(th_map)))
                    rec["max_abs_theta_diff_vs_r"] = float(np.max(np.abs(theta - th_map)))
            out.append(rec)
        print(f"  practice {ds['name']} [{link}] done", file=sys.stderr)
    return out


class _PracticeDesign(PolrDesign):
    def __init__(self, ds: Rec, cd: CensoredData, K: int) -> None:  # noqa: D107
        self.link, self.K, self.n = ds["link"], K, len(ds["y"])
        self.X = np.asarray(ds["X"], float)
        self.offset = None
        self.weights = None
        self.W = float(self.n)
        self.cd = cd
        up = cd.upper
        self.level = np.where(np.isfinite(up), up, K).astype(int)
        self.basis = OrdinalBasis(K=K)


def _wrap_practice(ds: Rec, cd: CensoredData, K: int) -> PolrDesign:
    return _PracticeDesign(ds, cd, K)


# ---------------------------------------------------------------------------
# R same-parameter inputs
# ---------------------------------------------------------------------------


def r_inputs() -> Rec:
    inter = []
    for link, rname in (("normal", "Normal"), ("logistic", "Logistic"),
                        ("min_extreme_value", "MinExtrVal"),
                        ("max_extreme_value", "MaxExtrVal")):  # fmt: skip
        for xb in ("bernstein", "onehot"):
            for ns in (0, 1):
                d = InterDesign(link, xb, ns, "varying", "nonuniform", 1.0, 0)
                t = d.theta("perturbed")
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    v, g = d.lib(L.negative_log_likelihood, t, gradient=True)
                    H = d.lib(L.hessian, t)
                H_or = O.hess_cs_richardson(lambda s, d=d: d.F(s), t) * d.W
                inter.append({
                    "id": f"inter-{link}-{xb}-s{ns}", "rdist": rname, "xbasis": xb,
                    "y_order": P_Y - 1, "y_support": SUPPORT, "x_order": 2,
                    "y": d.y, "x": d.x, "Xs": d.Xs, "offset": d.offset,
                    "weights": d.weights, "theta": t, "p": P_Y, "q": Q_X,
                    "py_nll": v, "py_grad": g, "py_hess": H, "oracle_hess": H_or,
                    "oracle_nll": float(np.real(d.F(t))) * d.W,
                    "oracle_grad": O.grad_complex_step(lambda s, d=d: d.F(s), t) * d.W,
                    "h_exact_no_offset": d.h_rows(t) - (0 if d.offset is None else d.offset),
                })  # fmt: skip
    polr_cases = []
    for link in POLR_LINKS:
        for K in (3, 5):
            for kind in ("true", "perturbed", "upper_tail"):
                d = PolrDesign(link, K, True, "varying", "nonuniform", 0)
                t = d.theta(kind)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    try:
                        v, g = d.lib(L.negative_log_likelihood, t, gradient=True)
                        H = d.lib(L.hessian, t)
                    except Exception as e:  # noqa: BLE001
                        v, g, H = f"{type(e).__name__}", None, None
                polr_cases.append({
                    "id": f"polr-{link}-K{K}-{kind}", "method": R_POLR[link], "K": K,
                    "level": d.level, "X": d.X, "offset": d.offset, "weights": d.weights,
                    "theta": t, "py_nll": v, "py_grad": g, "py_hess": H,
                    "oracle_nll": float(np.real(d.F(t))) * d.W,
                    "oracle_grad": O.grad_complex_step(d.F, t) * d.W,
                    "oracle_hess": O.hess_cs_richardson(d.F, t) * d.W,
                    "max_lower_h": float(np.max(d.ends(t)[0][(d.level > 1) & (d.level < K)])),
                })  # fmt: skip
    return {"interaction": inter, "polr": polr_cases}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--section", action="append")
    a = ap.parse_args()
    secs = {
        "calibration": calibration,
        "polr": polr,
        "r_inputs": r_inputs,
        "interaction": interaction,
        "polr_practice": polr_practice,
        "seeds": seeds,
        "laplace_recheck": laplace_recheck,
        "inter_fitted": inter_fitted,
    }
    res: Rec = {}
    if a.section and Path(a.out).exists():
        res = json.loads(Path(a.out).read_text())
    prov = P.provenance()
    prov["evidence_scripts_sha256"] = {
        str(f.relative_to(HERE.parent)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in (HERE / "corpus.py", HERE / "r_corpus.R",
                  HERE.parent / "likelihood-math-audit" / "oracle.py",
                  HERE.parent / "likelihood-math-audit" / "probe.py")
    }  # fmt: skip
    res.update({"provenance": prov, "gates": GATE, "f1_threshold": F1_THRESHOLD})
    for name, fn in secs.items():
        if a.section and name not in a.section:
            continue
        t0 = time.perf_counter()
        res[name] = fn()
        print(f"[{name}] done in {time.perf_counter() - t0:.0f}s", file=sys.stderr)
        Path(a.out).write_text(json.dumps(P.jsonable(res), indent=1))
    Path(a.out).write_text(json.dumps(P.jsonable(res), indent=1))


if __name__ == "__main__":
    main()
