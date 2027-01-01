"""Probe 08-08: minimal reproductions and further checks for the interaction path at HEAD."""

from __future__ import annotations

import time
import warnings

import numpy as np
from mltpy import BernsteinBasis, InteractionBasis, OneHotBasis, OptimizerConfig
from mltpy import ConditionalTransformationModel as CTM

np.set_printoptions(precision=4, linewidth=150, suppress=True)
CFG = OptimizerConfig(random_state=0)


def fit(basis, y, x, **kw):
    cfg = kw.pop("cfg", CFG)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        m = CTM(basis, optimizer_config=cfg, **kw).fit(y, X=x)
    msgs = [f"{w.category.__name__}: {str(w.message)[:90]}" for w in ws if "experimental" not in str(w.message)]
    return m, msgs


def tryit(lab, f):
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        try:
            v = f()
            print(f"  {lab}: {v}" + "".join(f"\n      warns {w.category.__name__}: {str(w.message)[:150]}" for w in ws))
        except Exception as e:  # noqa: BLE001
            print(f"  {lab}: {type(e).__name__}: {str(e)[:220]}")


rng = np.random.default_rng(0)
print("A. A stratum with one exact observation: the likelihood is unbounded, the fit is `verified`")
y = np.r_[rng.normal(size=50), 0.3]
s = np.r_[np.zeros(50), 1.0]
yb = BernsteinBasis(4, (-3.5, 3.5))
oh = InteractionBasis(yb, OneHotBasis(2))
for solver in ("auglag", "trust-constr"):
    m, w = fit(oh, y, s, cfg=OptimizerConfig(random_state=0, solver=solver))
    print(f"  {solver}: converged {m.result_.converged} verdict {m.result_.verification['verdict']} ll {m.result_.log_likelihood:.2f} column {m.Theta_[:, 1]} fit warnings {w}")
m1, w = fit(yb, np.array([0.3]), None)
print(f"  same on the shift path, n = 1: verdict {m1.result_.verification['verdict']} theta {m1.theta_} warnings {w}")
for n1 in (2, 3, 4, 5):
    y2 = np.r_[y[:50], np.linspace(-0.4, 0.9, n1)]
    m2, w = fit(oh, y2, np.r_[np.zeros(50), np.ones(n1)])
    print(f"  stratum of {n1}: {m2.result_.verification['verdict']} max|theta| {np.abs(m2.Theta_[:, 1]).max():.3g} warnings {w}")
y3 = np.r_[y[:50], 0.3, 0.3, 0.3]
m3, w = fit(oh, y3, np.r_[np.zeros(50), np.ones(3)])
print(f"  stratum of 3 tied values: {m3.result_.verification['verdict']} max|theta| {np.abs(m3.Theta_[:, 1]).max():.3g} ll {m3.result_.log_likelihood:.2f} warnings {w}")

print("B. A level that never occurs in the training data")
oh3 = InteractionBasis(yb, OneHotBasis(3))
m, w = fit(oh3, y[:50], np.repeat([0.0, 1.0], 25))
print(f"  verdict {m.result_.verification['verdict']}; fit warnings {w}; column of level 2: {m.Theta_[:, 2]}")
tryit("predict(cdf) at the unseen level", lambda: m.predict(np.array([-1.0, 0.0, 1.0]), what="distribution", X_new=np.full(3, 2.0)))
tryit("vcov SEs of that column", lambda: np.sqrt(np.diag(m.vcov()))[2::3])
tryit("n_free_params_", lambda: m.n_free_params_)
tryit("level 5 of 3", lambda: m.predict(np.zeros(1), what="distribution", X_new=np.array([5.0])))

print("C. x outside its support, NaN, two columns, wrong length")
bb = InteractionBasis(BernsteinBasis(4, (-3.5, 3.5)), BernsteinBasis(2, (0.0, 1.0)))
x = rng.uniform(size=50)
m, _ = fit(bb, y[:50], x)
tryit("fit with x outside the x support", lambda: fit(bb, y[:50], x + 0.5)[0].result_.verification["verdict"])
tryit("predict with x = 1.4", lambda: m.predict(np.zeros(1), what="distribution", X_new=np.array([1.4])))
tryit("predict(density), y = 3, x = 3", lambda: m.predict(np.array([3.0]), what="density", X_new=np.array([3.0])))
tryit("fit with NaN in x", lambda: fit(bb, y[:50], np.r_[np.nan, x[1:]]))
tryit("shift path: fit with NaN in X", lambda: fit(bb.y_basis, y[:50], np.r_[np.nan, x[1:]][:, None]))
tryit("fit with two columns", lambda: fit(bb, y[:50], np.c_[x, x]))
tryit("fit without X", lambda: fit(bb, y[:50], None))
tryit("quantile p = 0.5, x = 0.2", lambda: m.predict(np.array([0.5]), what="quantile", X_new=np.array([0.2])))

print("D. Equivariance: units of y, row order, reflection of x (normal, min EV; unscaled and scaled)")
n = 200
x = rng.uniform(size=n)
z = rng.normal(size=n)
yy = np.sin(3 * x) + np.exp(0.3 * z) * (0.5 + 0.4 * x) * rng.normal(size=n)
lo, hi = yy.min() - 0.3, yy.max() + 0.3
for link in ("normal", "min_extreme_value"):
    for sc in (None, z):
        def go(c=1.0, perm=slice(None), refl=False, seed=0, K=1, solver="auglag"):
            b = InteractionBasis(BernsteinBasis(5, (c * lo, c * hi)), BernsteinBasis(3, (0.0, 1.0)))
            xx = 1 - x if refl else x
            mm, _ = fit(b, c * yy[perm], xx[perm], base_distribution=link, scaling=None if sc is None else sc[perm],
                        cfg=OptimizerConfig(random_state=seed, search_budget=K, solver=solver))
            return mm
        m0 = go()
        th0 = m0.Theta_
        d1 = [abs(go(c=c).result_.log_likelihood + n * np.log(c) - m0.result_.log_likelihood) for c in (1e-3, 1e3)]
        p_ = go(perm=rng.permutation(n)).Theta_
        r_ = go(refl=True).Theta_[:, ::-1]
        lls = [go(seed=k, K=10).result_ for k in range(4)]
        obj = np.array([r.log_likelihood for r in lls])
        print(f"  {link[:7]} {'scaled' if sc is not None else 'unscaled':9s} ll error y*1e-3, y*1e3: {d1[0]:.1e}, {d1[1]:.1e}; permuted rows |dTheta| {np.abs(p_ - th0).max():.1e}; "
              f"x -> 1-x {np.abs(r_ - th0).max():.1e}; 4 seeds x 10 starts: ll - default {obj.min() - m0.result_.log_likelihood:+.1e}..{obj.max() - m0.result_.log_likelihood:+.1e}, verdicts {set(r.verification['verdict'] for r in lls)}")

print("E. One-hot strata against separate shift fits: theta, vcov, sandwich, Wald CI")
s = rng.integers(0, 2, 300).astype(float)
yy = np.where(s == 1, rng.normal(0.5, 1.5, 300), rng.logistic(0, 0.6, 300))
yb = BernsteinBasis(4, (yy.min() - 0.3, yy.max() + 0.3))
m, _ = fit(InteractionBasis(yb, OneHotBasis(2)), yy, s)
for k in (0, 1):
    mk, _ = fit(yb, yy[s == k], None)
    ix = np.arange(5) * 2 + k
    print(f"  level {k}: theta {np.abs(m.theta_[ix] - mk.theta_).max():.1e} vcov {np.abs(m.vcov()[np.ix_(ix, ix)] - mk.vcov()).max():.1e} sandwich SE {np.abs(m.sandwich_se()[ix] - mk.sandwich_se()).max():.1e} "
          f"Wald {np.abs(m.confint()[ix] - mk.confint()).max():.1e}  cross-block vcov {np.abs(m.vcov()[np.ix_(ix, np.arange(5) * 2 + 1 - k)]).max():.1e}")

print("F. SciPy warnings that reach the user")
yp = np.exp(0.4 * rng.normal(size=300))
xp = rng.uniform(size=300)
b = InteractionBasis(BernsteinBasis(4, (0.5 * yp.min(), 1.05 * yp.max())), BernsteinBasis(2, (0.0, 1.0)))
for link in ("exponential", "laplace"):
    _, w = fit(b, yp, xp, base_distribution=link, cfg=OptimizerConfig(random_state=0, solver="trust-constr"))
    _, ws = fit(b.y_basis, yp, None, base_distribution=link, cfg=OptimizerConfig(random_state=0, solver="trust-constr"))
    print(f"  {link}: interaction {len(w)}, shift path {len(ws)} warnings; first: {(w or ws or ['none'])[0]}")

print("G. Parametric recovery: Wald 95% coverage of h(y|x), normal bs(3) x bs(1), n = 200, 200 replicates")
tb = InteractionBasis(BernsteinBasis(3, (-3.0, 4.0)), BernsteinBasis(1, (0.0, 1.0)))
Th = np.array([[-3.0, -4.0], [-1.0, -1.5], [1.0, 0.0], [3.0, 2.5]])
g = np.linspace(-1.5, 2.5, 5)
A = np.einsum("ij,ik->ijk", tb.y_basis.evaluate(g), tb.x_basis.evaluate(np.full(5, 0.5))).reshape(5, -1)
xs = rng.uniform(size=200)
from scipy.stats import norm  # noqa: E402

grid = np.linspace(-3, 4, 4001)
H = tb.y_basis.evaluate(grid) @ Th @ tb.x_basis.evaluate(xs).T
cover, bad, t0 = np.zeros(5), 0, time.time()
for r in range(200):
    u = rng.normal(size=200).clip(-2.99, 2.4)
    ys = np.array([np.interp(u[i], H[:, i], grid) for i in range(200)])
    mm, _ = fit(tb, ys, xs)
    bad += mm.result_.verification["verdict"] != "verified"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        se = np.sqrt(np.einsum("ij,jk,ik->i", A, mm.vcov(), A))
    cover += np.abs(A @ (mm.theta_ - Th.ravel())) <= norm.ppf(0.975) * se
print(f"  coverage at y = {g}: {cover / 200} (MC SE 0.015), not verified {bad}/200, {time.time() - t0:.0f} s")
