"""Probe 08-09: does the MLE exist? A linear program answers it from the data alone.

For a log-concave base and no truncation, theta -> loglik is concave for fixed gamma. The maximum is
attained only if no direction d in the monotone cone keeps every row's term from falling and raises one:
  exact:    a(y)'d = 0            (log f falls to -inf on both sides), gain a'(y)'d >= 0 (log h')
  right:    a(c)'d <= 0           gain -a(c)'d
  left:     a(c)'d >= 0           gain  a(c)'d
  interval: a(l)'d <= 0 <= a(u)'d gain a(u)'d - a(l)'d
Without offset and beta the factor exp(0.5 x_s gamma) > 0 changes no sign, so the answer holds for every gamma.
A rank-deficient stack of those rows means coefficients that the data do not identify.
"""

from __future__ import annotations

import importlib.util
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

sys.dont_write_bytecode = True
here = Path(__file__).parent


def load(name, file, argv):
    sys.argv = [file, *argv]
    sp = importlib.util.spec_from_file_location(name, here / file)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


def existence(p, B, a=None, ad=None, right=None, left=None, lo=None, hi=None, edge=None):
    """Each of a, ad, right, ...: (design over y, row indices into B)."""
    q = B.shape[1]
    kr = lambda M, i: np.einsum("ij,ik->ijk", M, B[i]).reshape(len(M), -1)  # noqa: E731
    D = np.kron(np.diff(np.eye(p), axis=0), np.eye(q))
    G, gain, eq, stack = [-D], np.zeros(p * q), None, []
    if a is not None:
        eq = kr(*a)
        E = kr(*ad)
        gain += E.sum(0)
        stack += [eq, E]
    for M, sgn in ((right, 1.0), (lo, 1.0), (left, -1.0), (hi, -1.0)):
        if M is not None:
            K = kr(*M)
            G.append(sgn * K)
            gain -= sgn * K.sum(0)
            stack.append(K)
    if edge is not None:  # exponential: h(a|x) >= 0 keeps h bounded below
        G.append(-kr(*edge))
    r = linprog(-gain, A_ub=np.vstack(G), b_ub=np.zeros(sum(map(len, G))), A_eq=eq,
                b_eq=None if eq is None else np.zeros(len(eq)), bounds=(-1, 1), method="highs")
    S = np.vstack(stack)
    rank = np.linalg.matrix_rank(S)
    if r.status != 0:
        return f"LP status {r.status}", rank
    if -r.fun > 1e-7:
        return f"NO MLE (gain {-r.fun:.2g})", rank
    return ("exists, unique" if rank == p * q else f"exists, {p * q - rank} coefficients unidentified"), rank


part = sys.argv[1]
if part == "exact":
    A7 = load("a7", "08-07-interaction-reliability.py", [])
    print("designs of 08-07 (exact data); verdicts of the library from 08-07's output")
    for d in A7.DESIGNS:
        y, x, oy, sup, xb, bx, sc = A7.data(d)
        a, ad = A7.O.bernstein(y, oy, sup)
        i = np.arange(len(y))
        t0 = time.perf_counter()
        v, rank = existence(oy + 1, bx, (a, i), (ad, i))
        dt = time.perf_counter() - t0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = A7.audit((d, "normal", "auglag"))
        print(f"  {d:20s} {v:36s} rank {rank:2d}/{(oy + 1) * bx.shape[1]:2d}  {1e3 * dt:5.1f} ms   library: {r['verdict']}, max|theta| {np.abs(r['theta']).max():.3g}")
    print("one stratum, ties")
    for yy in ([0.3], [0.3, 0.3, 0.3], [0.3, 0.3, 0.5], [0.3, 0.30001]):
        yy = np.array(yy)
        a, ad = A7.O.bernstein(yy, 4, (-3.5, 3.5))
        i = np.arange(len(yy))
        print(f"  y = {yy}: {existence(5, np.ones((len(yy), 1)), (a, i), (ad, i))[0]}")
else:
    G = load("gen", "08-04-general-interaction-design.py", ["/Users/entropy/.claude/jobs/b7392ee5/tmp/feasibility/ref"])
    from mltpy import BernsteinBasis, CensoredData, CensoringType, Coxph, InteractionBasis, OneHotBasis, OptimizerConfig

    rng = np.random.default_rng(1)
    n = 200
    t = rng.exponential(size=n)
    c = rng.uniform(0.2, 2.5, n)
    s = rng.integers(0, 3, n)
    sup = (0.0, 2.6)
    yb = BernsteinBasis(4, sup)
    print("right-censored strata (prototype design of 08-04); the shift-path row is HEAD")
    for lab, rule in (("all strata have events", None), ("stratum 2 has no event", 0), ("stratum 2: one event, censoring before it", 1), ("stratum 2: one event, censoring after it", 2)):
        tt, ev = np.minimum(t, c), t <= c
        k = np.flatnonzero(s == 2)
        if rule is not None:
            ev[k] = False
        if rule == 1:
            ev[k[np.argmax(tt[k])]] = True
        if rule == 2:
            ev[k[np.argmin(tt[k])]] = True
        cd = CensoredData.right_censored(tt, ~ev)
        r, d = G.fit(InteractionBasis(yb, OneHotBasis(3)), cd, s.astype(float), CensoringType.RIGHT)
        a, ad = yb.evaluate_with_derivative(tt[ev])
        v, rank = existence(5, np.eye(3)[s], (a, np.flatnonzero(ev)), (ad, np.flatnonzero(ev)), right=(yb.evaluate(tt[~ev]), np.flatnonzero(~ev)))
        print(f"  {lab:42s} {v:36s} library gate: {r.verification['verdict']}, max|theta| {np.abs(r.theta).max():.3g}")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = Coxph(support=sup, order=4, optimizer_config=OptimizerConfig(random_state=0))
        m.fit(CensoredData.right_censored(np.minimum(t, c), np.ones(n, dtype=bool)))
    print(f"  shift Coxph, no event at all (HEAD): {m.result_.verification['verdict']}, theta {m.theta_}, warnings {[str(x.message)[:70] for x in w]}")
    trt = rng.integers(0, 2, n).astype(float)
    tt, ev = np.minimum(t, c), (t <= c) & (trt == 0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = Coxph(support=sup, order=4, optimizer_config=OptimizerConfig(random_state=0))
        m.fit(CensoredData.right_censored(tt, ~ev), X=trt)
    print(f"  shift Coxph, no event in the treated arm (HEAD): {m.result_.verification['verdict']}, beta {m.theta_[-1]:.3g}, warnings {[str(x.message)[:70] for x in w]}")
