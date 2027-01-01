"""Probe 08-07: reliability audit of the interaction path at HEAD.

Every fit is judged twice: by the library's gate (`verification`) and by the test suite's
independent checker (`tests/_solver_checker.accept` on `tests/_likelihood_oracle`), which
imports no library code. 3 processes. Prints one line per design x link x solver, then a summary.
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True
sys.path.insert(0, "/Users/entropy/Git/mltpy/tests")
import _likelihood_oracle as O  # noqa: E402
import _solver_checker as S  # noqa: E402
import numpy as np  # noqa: E402
from mltpy import BernsteinBasis, InteractionBasis, OneHotBasis, OptimizerConfig  # noqa: E402
from mltpy import ConditionalTransformationModel as CTM  # noqa: E402
from mltpy import negative_log_likelihood  # noqa: E402

LINKS = ("normal", "logistic", "min_extreme_value", "max_extreme_value", "exponential", "laplace", "cauchy")
SOLVERS = ("auglag", "trust-constr", "slsqp")


def data(name):
    """y > 0, x, the bases, the scaling column and the oracle's x-design."""
    rng = np.random.default_rng(0)
    n = 300
    x = rng.uniform(size=n)
    sc = rng.normal(size=n) if name.endswith("+scale") else None
    k = name.removesuffix("+scale")
    oy, xb = 4, None
    if k.startswith("bs"):
        oy, ox = {"bs4xbs2": (4, 2), "bs6xbs4": (6, 4), "bs4xbs5 gap": (4, 5), "bs3xbs1 n=25": (3, 1)}[k]
        if "gap" in k:  # no data for x in (0.3, 0.8)
            x = np.where(x < 0.6, x / 2, 0.8 + (x - 0.6) / 2)
        if "n=25" in k:
            x = x[:25]
        xb, bx = BernsteinBasis(ox, (0.0, 1.0)), O.bernstein(x, ox, (0.0, 1.0))[0]
        mu = np.sin(3 * x)
    else:
        sizes = {"onehot3": (120, 100, 80), "strata 285/10/5": (285, 10, 5), "stratum of 2": (200, 98, 2),
                 "stratum of 1": (200, 99, 1), "empty stratum": (200, 100, 0)}[k]
        x = np.repeat([0.0, 1.0, 2.0], sizes)
        xb, bx = OneHotBasis(3), np.eye(3)[x.astype(int)]
        mu = 0.5 * x
    n = len(x)
    y = np.exp(0.4 * mu + (0.35 + 0.15 * x / x.max()) * rng.normal(size=n))
    sup = (0.5 * y.min(), 1.05 * y.max())
    return y, x, oy, sup, xb, bx, sc


def audit(job):
    name, link, solver = job
    y, x, oy, sup, xb, bx, sc = data(name)
    p, q, n = oy + 1, bx.shape[1], len(y)
    a, ad = O.bernstein(y, oy, sup)
    Xs = None if sc is None else sc[:, None]
    orc = O.InteractionDesign(link, a, ad, bx, Xs=Xs)
    qs = 0 if sc is None else 1
    A = np.kron(np.diff(np.eye(p), axis=0), np.eye(q))
    if link == "exponential":
        A = np.vstack([A, np.c_[np.unique(bx, axis=0), np.zeros((len(np.unique(bx, axis=0)), (p - 1) * q))]])
    A = np.c_[A, np.zeros((len(A), qs))]
    basis = InteractionBasis(BernsteinBasis(oy, sup), xb)
    t0 = time.time()
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        try:
            m = CTM(basis, base_distribution=link, scaling=sc, optimizer_config=OptimizerConfig(solver=solver, random_state=0))
            m.fit(y, X=x)
        except Exception as exc:  # noqa: BLE001
            return dict(job=job, err=f"{type(exc).__name__}: {str(exc)[:110]}")
    sec = time.time() - t0
    r = m.result_

    def lib(t):
        return negative_log_likelihood(t, basis, y, X=x[:, None], base_distribution=link, scaling=Xs, gradient=True)

    def ind(t):
        if link == "laplace":
            g = O.grad_richardson(lambda v: float(np.real(orc.F(v))), t)
        else:
            g = O.grad_complex_step(orc.F, t)
        return float(np.real(orc.F(t))) * n, g * n

    lin = (np.quantile(y, np.linspace(0.05, 0.95, p)) - sup[0]) / (sup[1] - sup[0])
    anchor = np.r_[np.repeat(0.2 + 2 * np.linspace(0, 1, p) if link == "exponential" else 4 * np.linspace(0, 1, p) - 2 + 0 * lin, q), np.zeros(qs)]
    try:
        prob = S.Problem(n, lib, ind, A, np.zeros(len(A)), np.zeros((0, A.shape[1])), np.zeros(0), anchor,
                         nonsmooth=link == "laplace", definition=orc)
        acc = S.accept(prob, r.theta)
        by = [k for k in ("strict", "convex", "mfcq", "kink") if acc[k]["verdict"] in ("accepted", "certified")]
        orv = "/".join(by) if acc["accepted"] else "NOT ACCEPTED"
    except Exception as exc:  # noqa: BLE001
        orv = f"checker {type(exc).__name__}: {str(exc)[:60]}"
    with warnings.catch_warnings(record=True) as wv:
        warnings.simplefilter("always")
        try:
            V = m.vcov()
            cov = f"ok maxSE {np.sqrt(np.diag(V).max()):.3g}"
        except Exception as exc:  # noqa: BLE001
            cov = f"{type(exc).__name__}"
    cov += "".join(" +ridge" if "ridge" in str(w.message) or "1e-06" in str(w.message) else " +warn" for w in wv)
    return dict(job=job, ok=r.converged, verdict=r.verification["verdict"], reason=r.verification["reason"], cq=r.verification.get("constraint_qualification"),
                restarts=r.n_restarts, ll=r.log_likelihood, oracle_ll=-ind(r.theta)[0], orv=orv, cov=cov, sec=sec,
                warn=[w.category.__name__ for w in ws if "experimental" not in str(w.message)], theta=r.theta)


DESIGNS = ("bs4xbs2", "bs4xbs2+scale", "bs6xbs4", "bs6xbs4+scale", "bs3xbs1 n=25", "bs4xbs5 gap", "onehot3", "onehot3+scale",
           "strata 285/10/5", "stratum of 2", "stratum of 1", "empty stratum", "empty stratum+scale")

if __name__ == "__main__":
    jobs = [(d, k, s) for d in DESIGNS for k in LINKS for s in SOLVERS if not (k == "exponential" and d.endswith("+scale"))]
    with Pool(3) as pool:
        out = pool.map(audit, jobs, chunksize=2)
    by = {}
    for r in out:
        by.setdefault(r["job"][:2], []).append(r)
    ncert = ndis = nspread = 0
    for (d, k), rs in by.items():
        lls = [r["ll"] for r in rs if "ll" in r]
        spread = max(lls) - min(lls) if lls else np.nan
        for r in rs:
            if "err" in r:
                print(f"{d:20s} {k[:11]:11s} {r['job'][2]:12s} {r['err']}")
                continue
            ncert += r["ok"]
            ndis += (r["verdict"] == "verified") != (r["orv"] != "NOT ACCEPTED")
            print(f"{d:20s} {k[:11]:11s} {r['job'][2]:12s} {r['verdict']:12s} {str(r['cq']):5s} oracle:{r['orv']:22s} "
                  f"ll {r['ll']:12.5f} (best{r['ll'] - max(lls):+.1e}) rst {r['restarts']} {r['sec']:5.2f}s vcov {r['cov']}"
                  + (f"  WARN {sorted(set(r['warn']))}" if r["warn"] else "")
                  + ("" if r["verdict"] == "verified" else f"\n      reason: {r['reason'][:150]}"))
        nspread += spread > 1e-4 * 300
    good = [r for r in out if "ll" in r]
    print(f"\n{len(out)} fits: verified {sum(r['verdict'] == 'verified' for r in good)}, inconclusive "
          f"{sum(r['verdict'] == 'inconclusive' for r in good)}, rejected {sum(r['verdict'] == 'rejected' for r in good)}, "
          f"errors {len(out) - len(good)}; library/oracle verdict disagreements {ndis}; design x link groups with ll spread "
          f"> 1e-4 per unit weight: {nspread}; max |library ll - oracle ll| {max(abs(r['ll'] - r['oracle_ll']) for r in good):.1e}")
    for s in SOLVERS:
        g = [r for r in good if r["job"][2] == s]
        print(f"  {s:13s} verified {sum(r['verdict'] == 'verified' for r in g)}/{len(g)}  oracle-accepted "
              f"{sum(r['orv'] != 'NOT ACCEPTED' for r in g)}  median {np.median([r['sec'] for r in g]):.2f}s max {max(r['sec'] for r in g):.2f}s")
