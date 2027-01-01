"""M1, part 3: report 08's own LP (function `existence` of 08-09) on my cases; the joint limit in
gamma for scaled fits; a truncated sample without an MLE; the units of y."""
import ast
import importlib.util
import pathlib
import warnings

import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm

from mltpy import (BernsteinBasis, CensoredData, ConditionalTransformationModel, InteractionBasis, OneHotBasis,
                   OptimizerConfig, log_likelihood)

here = pathlib.Path(__file__).parent
_s = importlib.util.spec_from_file_location("ex", here / "10-m1-existence.py")
ex = importlib.util.module_from_spec(_s); _s.loader.exec_module(ex)
src = (here / "08-09-mle-existence.py").read_text()
fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "existence")
ns = {"np": np, "linprog": linprog}
exec(ast.get_source_segment(src, fn), ns)
theirs = ns["existence"]
EX, RI, LE, IN = 0, 1, 2, 3


def both(kind, lo, hi, M, sup, Z):
    D = ex.Data(kind, lo, hi, M, sup, None, Z)
    B = lambda y: ex.bern(y, M, *sup)
    ix = lambda k: np.flatnonzero(kind == k)
    kw = {}
    if (kind == EX).any():
        b, db = B(lo[ix(EX)]); kw |= dict(a=(b, ix(EX)), ad=(db, ix(EX)))
    if (kind == RI).any(): kw["right"] = (B(lo[ix(RI)])[0], ix(RI))
    if (kind == LE).any(): kw["left"] = (B(lo[ix(LE)])[0], ix(LE))
    if (kind == IN).any(): kw |= dict(lo=(B(lo[ix(IN)])[0], ix(IN)), hi=(B(hi[ix(IN)])[0], ix(IN)))
    return D.lp()[0], theirs(M + 1, Z, **kw)[0]


rng = np.random.default_rng(5); tab = {}
for c in range(800):
    n, M = int(rng.integers(2, 9)), int(rng.integers(1, 5))
    kind = rng.choice([EX, RI, LE, IN], n, p=[0.4, 0.3, 0.1, 0.2]); g = np.linspace(0.1, 0.9, 5)
    lo = rng.choice(g[:-1], n); hi = np.where(kind == IN, np.minimum(lo + rng.choice([.2, .4], n), .9), lo)
    a, b = both(kind, lo, hi, M, (0.0, 1.0), np.eye(2)[rng.integers(0, 2, n)])
    k = (a, b.split(" (")[0].split(",")[0]); tab[k] = tab.get(k, 0) + 1
print("mine x report 08's, 800 random one-hot samples:", tab)

print("\nunits of y: one stratum, single value 0.3 (no MLE)")
for u in (1, 1e3, 1e6, 1e8):
    z = np.ones((1, 1)); print(f"  y in units of 1/{u:g}: mine, theirs =", both(np.array([EX]), np.array([.3 * u]), np.array([.3 * u]), 4, (-3.5 * u, 3.5 * u), z))

print("\nscaled fits, no offset, no beta: the LP holds for every FIXED gamma, not jointly")
y0 = np.random.default_rng(3).normal(size=40); sup = (-3.5, 3.5)
def verdicts(b, y, X, sc, dist="normal", trunc=None):
    out = []
    for s in ("auglag", "trust-constr", "slsqp"):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                m = ConditionalTransformationModel(b, base_distribution=dist, scaling=sc, optimizer_config=OptimizerConfig(solver=s, random_state=0)).fit(y, X=X)
                r = m.result_; out.append(f"{s} {r.verification['verdict']} ll {r.log_likelihood:.4f} max|theta| {np.abs(r.theta).max():.3g} {sorted({type(i.message).__name__ for i in w})}")
            except Exception as e: out.append(f"{s} {type(e).__name__} {str(e)[:80]}")
    return "\n     ".join(out)
y = np.r_[y0, .3]; g = np.r_[np.zeros(40), 1.0]
a = both(np.zeros(41, int), y, y, 4, sup, np.ones((41, 1)))
b = BernsteinBasis(4, sup); q = (np.linspace(*sup, 5) - .3) / 1.0
print("  one row with scale dummy 1; LP mine/theirs:", a)
print("  ll along gamma with h0(0.3) = 0:", [(gm, round(float(log_likelihood(np.r_[q, gm], b, y, scaling=g[:, None])), 2)) for gm in (0, 10, 50, 100, 500)])
print("    ", verdicts(b, y, None, g[:, None]))
s = np.r_[np.arange(40) % 2, 0].astype(float); ib = InteractionBasis(b, OneHotBasis(2))
print("  the same on one-hot strata; LP mine/theirs:", both(np.zeros(41, int), y, y, 4, sup, np.eye(2)[s.astype(int)]))
print("    ", verdicts(ib, y, s, g[:, None]))
xc = np.r_[rng.uniform(size=40), 60.0]
print("  one-hot strata, continuous scale covariate with one outlier (60, others in [0, 1])")
print("    ", verdicts(ib, y, s, xc[:, None]))

print("\nleft truncation at 0, normal, order 1")
yy = np.random.default_rng(1).exponential(size=60) ** 1.6
print(f"  s^2 = {yy.var():.3f} > mean^2 = {yy.mean()**2:.3f}: no MLE for the truncated normal")
sp = (0.0, yy.max() + .1); bb = BernsteinBasis(1, sp); cd = CensoredData(exact=yy, lower=yy, upper=yy, trunc_lower=np.zeros(60))
print("  LP mine/theirs, truncation ignored:", both(np.zeros(60, int), yy, yy, 1, sp, np.ones((60, 1))))
from scipy.optimize import minimize_scalar
def prof(mu):  # h = (y - mu)/sig, profile over sig
    f = lambda ls: -(norm.logpdf((yy - mu) / np.exp(ls)).sum() - 60 * ls - 60 * norm.logsf(-mu / np.exp(ls)))
    return -minimize_scalar(f, bounds=(-5, 15), method="bounded", options=dict(xatol=1e-10)).fun
print("  my profile ll at mu =", [(m, round(prof(m), 5)) for m in (0, -10, -1e2, -1e3, -1e4)], " exponential limit:", round(-60 * np.log(yy.mean()) - 60, 5))
print("    ", verdicts(bb, cd, None, None))
