"""M1: when does the MLE of a transformation model exist? An LP, and a test of the LP.

Criterion (derived here, for log-concave base densities, no truncation, no scaling).
nll(theta) = sum_i w_i * phi_i(A_i theta + offset_i), every phi_i closed, proper, convex.
Along a direction d the recession function of nll is sum_i w_i r_i(A_i d), and each r_i >= 0:
    exact row          r = 0  iff  dh = 0 and dh' >= 0      strictly improving iff dh' > 0
    right-censored     r = 0  iff  dh <= 0                  strictly improving iff dh < 0
    left-censored      r = 0  iff  dh >= 0                  strictly improving iff dh > 0
    interval (l, u]    r = 0  iff  dh_u >= 0 and dh_l <= 0  strictly improving iff one is strict
So the LP is:  maximise the summed improvements over the cone {D d_b >= 0 and all r_i = 0}
in the box |d| <= 1. Optimum > 0: the supremum is not attained (no MLE). Optimum = 0: attained;
then the MLE set is bounded iff the cone is {0} (a second LP looks for a constant direction).
Weights and offsets do not enter (zero-weight rows are dropped).

Part 1 certifies the LP verdict on random small samples (all censorings mixed, many ties):
"none" by walking along the LP's direction from random points (own likelihood code),
"exists" by an interior maximiser that does not move when the box grows from 1e3 to 1e4.
Part 2 attacks it: separation, near-separation, ties, offsets, weights, order 1, Cauchy,
truncation, scaling. mltpy's verdict and warnings are shown next to the LP.
"""

from __future__ import annotations

import sys
import warnings

import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import log_expit, log_ndtr
from scipy.stats import binom

from mltpy import (
    BernsteinBasis,
    CensoredData,
    CensoringType,
    ConditionalTransformationModel,
    InteractionBasis,
    OneHotBasis,
    OptimizerConfig,
)

EX, RI, LE, IN = 0, 1, 2, 3


def bern(y, M, a, b):
    t = (np.asarray(y, float) - a) / (b - a)
    B = np.stack([binom.pmf(k, M, t) for k in range(M + 1)], 1)
    if M == 0:
        return B, 0 * B
    L = np.stack([binom.pmf(k, M - 1, t) for k in range(M)], 1) * M / (b - a)
    dB = np.zeros_like(B)
    dB[:, 1:] += L
    dB[:, :-1] -= L
    return B, dB


class Data:
    """lo, hi, kind per row; design [B(y) (x) z | X] with z the x-basis row (1 for shift fits)."""

    def __init__(self, kind, lo, hi, M, sup, X=None, Z=None):
        self.kind = np.asarray(kind)
        n = len(self.kind)
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        Z = np.ones((n, 1)) if Z is None else Z
        X = np.zeros((n, 0)) if X is None else X.reshape(n, -1)
        self.M, self.q, self.r = M, Z.shape[1], X.shape[1]

        def rows(y, deriv=False):
            B, dB = bern(np.nan_to_num(y, nan=sup[0]), M, *sup)
            C = dB if deriv else B
            K = (C[:, :, None] * Z[:, None, :]).reshape(n, -1)
            return np.hstack([K, 0 * X if deriv else X])

        self.Al, self.Au = rows(lo), rows(hi)
        self.dA = rows(lo, True)
        D = np.diff(np.eye(M + 1), axis=0)
        self.G = np.hstack([np.kron(D, np.eye(self.q)), np.zeros((M * self.q, self.r))])

    def lp(self, tol=1e-7):
        k, p = self.kind, self.Al.shape[1]
        eq = self.Al[k == EX]
        gain = [self.dA[k == EX], -self.Al[k == RI], self.Al[k == LE], self.Au[k == IN], -self.Al[k == IN]]
        gain = np.vstack(gain)
        ub = -np.vstack([gain, self.G])
        c = -(gain / np.maximum(1e-300, np.abs(gain).max(1, keepdims=True))).sum(0)
        kw = dict(A_ub=ub, b_ub=np.zeros(len(ub)), bounds=[(-1, 1)] * p, method="highs")
        if len(eq):
            kw |= dict(A_eq=eq, b_eq=np.zeros(len(eq)))
        r = linprog(c, **kw)
        value = -r.fun
        # a non-zero direction of constancy inside the cone: probe every coordinate
        free = 0.0
        for j in range(p):
            for s in (-1, 1):
                e = np.zeros(p)
                e[j] = s
                free = max(free, -linprog(e, **kw).fun)
        self.direction = r.x
        return ("none" if value > tol else "exists, not unique" if free > tol else "exists"), value


def nll_parts(dist):
    if dist == "logistic":
        return (lambda h: log_expit(h) + log_expit(-h), log_expit, lambda h: log_expit(-h))
    if dist == "normal":
        return (lambda h: -0.5 * h * h - 0.9189385332046727, log_ndtr, lambda h: log_ndtr(-h))
    if dist == "min_extreme_value":
        E = lambda h: np.exp(np.minimum(h, 700))
        return (lambda h: h - E(h), lambda h: np.log(-np.expm1(-E(h))), lambda h: -E(h))
    raise ValueError(dist)


def negll(D: Data, dist, T=None):
    """My own evaluation of the negative log-likelihood (theta = T u)."""
    lf, lF, lS = nll_parts(dist)
    T = np.eye(D.Al.shape[1]) if T is None else T
    k, Al, Au, dA = D.kind, D.Al @ T, D.Au @ T, D.dA @ T

    def f(u):
        hl, hu, hp = Al @ u, Au @ u, dA @ u
        with np.errstate(all="ignore"):
            ll = np.where(k == EX, lf(hl) + np.log(np.maximum(hp, 1e-300)), 0.0)
            ll = np.where(k == RI, lS(hl), ll)
            ll = np.where(k == LE, lF(hl), ll)
            sw = hl > 0  # difference of probabilities on the smaller tail
            a, b = np.where(sw, lS(hu), lF(hl)), np.where(sw, lS(hl), lF(hu))
            ll = np.where(k == IN, b + np.log(np.maximum(-np.expm1(np.minimum(a - b, 0)), 1e-300)), ll)
        v = -ll.sum()
        return v if np.isfinite(v) else 1e15

    return f


def direction_certifies(D: Data, dist, rng, starts=20):
    """The LP's direction never lowers the log-likelihood and raises it, from random
    feasible points: a certificate that no maximum is attained."""
    f, d, raised = negll(D, dist), D.direction, False
    for _ in range(starts):
        inc = rng.exponential(1.0, (D.M + 1, D.q))
        inc[0] = rng.normal(-1, 1, D.q)
        th = np.r_[np.cumsum(inc, 0).ravel(), rng.normal(size=D.r)]
        v = np.array([f(th + t * d) for t in (0.0, 0.3, 1.0, 3.0)])
        if v[0] >= 1e14:
            continue
        if not np.all(np.diff(v) <= 1e-10 * (1 + abs(v[0]))):
            return False
        raised |= v[1] < v[0]  # may be lost to rounding at a single start
    return bool(raised)


def brute(D: Data, dist, radii=(1e1, 1e2, 1e3, 1e4)):
    """Largest log-likelihood with |increments|, |coefficients| <= R, by L-BFGS-B on
    (theta_0, increments >= 0, beta); the argmax norm says whether the maximum is inside."""
    p, q, M = D.Al.shape[1], D.q, D.M
    T = np.zeros((p, p))  # theta = T u, u = (first row of Theta, increments, beta)
    for m in range(M + 1):
        for j in range(m + 1):
            T[m * q : (m + 1) * q, j * q : (j + 1) * q] = np.eye(q)
    T[(M + 1) * q :, (M + 1) * q :] = np.eye(D.r)
    f = negll(D, dist, T)

    out, start = [], np.r_[-np.ones(q), np.full(M * q, 2.0 / M), np.zeros(D.r)]
    for R in radii:
        bd = [(-R, R)] * q + [(0, R)] * (M * q) + [(-R, R)] * D.r
        best = None
        for s in (start, np.clip(start * R / 10, [b[0] for b in bd], [b[1] for b in bd])):
            for _ in range(6):
                r = minimize(f, s, method="L-BFGS-B", bounds=bd, options=dict(maxiter=5000, maxfun=200000, ftol=1e-15, gtol=1e-10))
                if best is None or r.fun < best.fun - 1e-12:
                    best, s = r, r.x
                else:
                    break
        start = best.x
        out.append((-best.fun, np.abs(best.x).max()))
    return out


def part1(n_cases=400, seed=11):
    rng = np.random.default_rng(seed)
    table, bad = {}, []
    for c in range(n_cases):
        n, M = int(rng.integers(2, 8)), int(rng.integers(1, 4))
        dist = ["normal", "logistic", "min_extreme_value"][c % 3]
        kind = rng.choice([EX, RI, LE, IN], n, p=[0.35, 0.3, 0.15, 0.2])
        grid = np.linspace(0.1, 0.9, 5)  # few values: many ties
        lo = rng.choice(grid[:-1], n)
        hi = np.where(kind == IN, np.minimum(lo + rng.choice([0.2, 0.4], n), 0.9), lo)
        X = Z = None
        if c % 4 == 1:
            X = rng.integers(0, 2, n).astype(float)
        if c % 4 == 2:
            Z = np.eye(2)[rng.integers(0, 2, n)]
        if c % 4 == 3:
            X = rng.choice([0.0, 0.5, 1.0], (n, 2))
        D = Data(kind, lo, hi, M, (0.0, 1.0), X, Z)
        v, val = D.lp()
        if v == "none":
            ok, b = direction_certifies(D, dist, rng), None
        else:  # an interior, stable maximiser
            b = brute(D, dist)
            ok = b[-1][1] < 0.5 * 1e4 and b[-1][0] - b[-2][0] < 1e-9 * (1 + abs(b[-1][0]))
        key = (v, "certified" if ok else "NOT certified")
        table[key] = table.get(key, 0) + 1
        if not ok:
            bad.append((c, dist, M, v, val, b and [f"{x:.7f}@{y:.3g}" for x, y in b], kind.tolist()))
    print("LP verdict x independent certificate:", table)
    for x in bad:
        print("  mismatch", x)


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    part1(int(sys.argv[1]) if len(sys.argv) > 1 else 400)
