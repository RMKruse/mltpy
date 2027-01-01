"""Evaluate the prototype at R's θ and compare with R (value, score, Hessian).

Run (from anywhere): PYTHONPATH=<this dir>:<repo>/tests:<repo>/src \
    .venv/bin/python 02-prototype-parity.py <outdir of 02-r-interaction-likelihoods.R>

Columns: |Δll|/|ll| at R's θ̂ and at a second interior θ; max relative error of
the score against R's summed estfun (R's estfun is the NEGATIVE score); of the Hessian against R's Hessian()
(unscaled only: R's Hessian ignores `parm` when scaled); and against an
independent complex-step gradient written from tests/_likelihood_oracle.py's
primitives.
"""

import csv
import json
import sys
from pathlib import Path

import _likelihood_oracle as O
import numpy as np
from importlib import import_module

P = import_module("02-interaction-prototype")
from mltpy.basis import BernsteinBasis, InteractionBasis, OneHotBasis
from mltpy.likelihood import _get_dist
from mltpy.variables import CensoredData, CensoringType

LINK = dict(Normal="normal", Logistic="logistic", MinExtrVal="min_extreme_value",
            MaxExtrVal="max_extreme_value", Exponential="exponential",
            Laplace="laplace", Cauchy="cauchy")
CENS = dict(exact="NONE", right="RIGHT", left="LEFT", interval="INTERVAL",
            exactT="NONE", rightLT="RIGHT", intervalT="INTERVAL")


def load(path: Path):
    j = json.loads(path.read_text())
    rows = list(csv.DictReader(path.with_suffix(".csv").open()))
    col = lambda k: np.array([float(r[k]) if r[k] != "NA" else np.nan for r in rows])  # noqa: E731
    ex, lo, hi, tl, tu = (col(k) for k in ("exact", "lower", "upper", "tl", "tr"))
    e = np.isfinite(ex)
    lo, hi = np.where(e, ex, lo), np.where(e, ex, hi)
    trunc = {}
    if np.isfinite(tl).any():
        trunc["trunc_lower"] = np.where(np.isnan(tl), -np.inf, tl)
    if np.isfinite(tu).any():
        trunc["trunc_upper"] = np.where(np.isnan(tu), np.inf, tu)
    y = CensoredData(exact=ex, lower=lo, upper=hi, **trunc)
    yb = BernsteinBasis(order=j["order"], support=tuple(j["support"]))
    if j["inter"] == "s":
        ib, x = InteractionBasis(yb, OneHotBasis(K=3)), col("s")
    else:
        ib, x = InteractionBasis(yb, BernsteinBasis(order=2, support=(0.0, 1.0))), col("u")
    Xd = col("x")[:, None] if j["shift"] else None
    Xs = col("z")[:, None] if j["scale"] else None
    return j, y, ib, x, Xd, Xs, CensoringType[CENS[j["kind"]]]


def oracle(y, ib, x, Xd, Xs, link):
    """−ℓ(θ) from the audit oracle's primitives; accepts complex θ."""
    p, q = ib.n_y_params, ib.n_x_params
    bx = ib.x_basis.evaluate(x)
    m, sup = ib.y_basis.order, ib.support
    qd = 0 if Xd is None else Xd.shape[1]
    e = np.isfinite(y.exact)

    def f(t):
        Th = t[: p * q].reshape(p, q)
        fac = np.exp(0.5 * (Xs @ t[p * q + qd :])) if Xs is not None else 1.0 + 0 * bx[:, 0]
        sh = Xd @ t[p * q : p * q + qd] if qd else 0.0 * bx[:, 0]

        def h(v, r):
            B, _ = O.bernstein(np.where(np.isfinite(v), v, sup[0]), m, sup)
            return (np.einsum("ij,jk,ik->i", B, Th, bx) * fac + sh)[r]

        def window(lo, hi, r):
            out = np.zeros(len(r), dtype=t.dtype)
            fl, fh = np.isfinite(lo) & r, np.isfinite(hi) & r
            two = fl & fh
            out[two] = O.log_interval(h(lo, two), h(hi, two), link)
            out[fl & ~fh] = O.logsf(h(lo, fl & ~fh), link)
            out[fh & ~fl] = O.logcdf(h(hi, fh & ~fl), link)
            return out

        ll = window(y.lower, y.upper, ~e)
        _, D = O.bernstein(np.where(e, y.exact, sup[0]), m, sup)
        hp = np.einsum("ij,jk,ik->i", D, Th, bx) * fac
        ll[e] = O.logpdf(h(y.exact, e), link) + np.log(hp[e])
        if y.trunc_lower is not None or y.trunc_upper is not None:
            inf = np.full(y.n, np.inf)
            tl = -inf if y.trunc_lower is None else y.trunc_lower
            tu = inf if y.trunc_upper is None else y.trunc_upper
            ll = ll - window(tl, tu, np.ones(y.n, bool))
        return -np.sum(ll)

    return f


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(1.0, np.max(np.abs(b))))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    print(f"{'case':30s} {'θ':8s} {'R logLik':>15s} {'rel ll':>9s} {'score/R':>9s}"
          f" {'Hess/R':>9s} {'grad/orc':>9s} {'rows=grad':>9s}")
    for path in sorted(out.glob("*.json")):
        j, y, ib, x, Xd, Xs, cens = load(path)
        link = LINK[j["dist"]]
        dist = _get_dist(link)
        d = P.RowDesign.build(ib, y, x, X_shift=Xd, scaling=Xs, censoring=cens)
        p, q = ib.n_y_params, ib.n_x_params
        f = oracle(y, ib, x, Xd, Xs, link)
        for at in ("mle", "interior"):
            r = j[at]
            if not isinstance(r["ll"], (int, float)):
                print(f"{j['case']:30s} {at:8s} R logLik = {r['ll']}")
                continue
            th = P.r_to_layout(np.array(r["theta"]), p, q)
            perm = P.r_perm(len(th), p, q)
            nll, g = d.nll_and_grad(th, dist)
            H = d.hessian(th, dist)
            hr = "-"
            if r["hessian"] is not None and not j["scale"]:
                hr = f"{rel(H, np.array(r['hessian'])[np.ix_(perm, perm)]):9.1e}"
            go = O.grad_complex_step(f, th)
            print(f"{j['case']:30s} {at:8s} {r['ll']:15.8f} {abs(-nll - r['ll']) / abs(r['ll']):9.1e}"
                  f" {rel(g, np.array(r['score'])[perm]):9.1e} {hr:>9s} {rel(g, go):9.1e}"
                  f" {rel(-d.score_rows(th, dist).sum(0), g):9.1e}")
