"""Probe 08-10: (k) a score test of a shift effect against a full interaction, without any pin;
(l) PIT and quantile residuals through predict() at HEAD. No library change."""

from __future__ import annotations

import sys
import warnings

import numpy as np
from mltpy import BernsteinBasis, InteractionBasis, OptimizerConfig
from mltpy import ConditionalTransformationModel as CTM
from mltpy.likelihood import _get_dist, _InteractionDesign
from scipy.stats import chi2, kstest, norm

sys.dont_write_bytecode = True
warnings.simplefilter("ignore")
CFG = OptimizerConfig(random_state=0)
rng = np.random.default_rng(0)


def shift_vs_interaction(y, x, link, lr=True):
    yb = BernsteinBasis(3, (y.min() - 0.1, y.max() + 0.1))
    ib = InteractionBasis(yb, BernsteinBasis(1, (0.0, 1.0)))
    m = CTM(yb, base_distribution=link, optimizer_config=CFG).fit(y, X=x[:, None])
    p = 4
    th = np.empty((p, 2))
    th[:, 0], th[:, 1] = m.theta_[:p], m.theta_[:p] + m.theta_[p]  # h0(y) + beta x inside bs x bs(1)
    d = _InteractionDesign.build(ib, y, x[:, None], None, None, None)
    dist = _get_dist(link)
    U = -d.nll_and_grad(th.ravel(), dist)[1]
    T = U @ np.linalg.solve(d.hessian(th.ravel(), dist), U)
    active = np.min(np.diff(m.theta_[:p])) < 1e-6
    if not lr:
        return T, None, active, abs(-d.nll(th.ravel(), dist) - m.result_.log_likelihood)
    mi = CTM(ib, base_distribution=link, optimizer_config=CFG).fit(y, X=x)
    return T, 2 * (mi.result_.log_likelihood - m.result_.log_likelihood), active, abs(-d.nll(th.ravel(), dist) - m.result_.log_likelihood)


print("(k) H0: shift effect, H1: bs(3) x bs(1); chi2 with 3 df, critical value", round(chi2.ppf(0.95, 3), 3))
for link in ("normal", "logistic"):
    F = norm.ppf if link == "normal" else (lambda u: np.log(u / (1 - u)))
    for lab, het in (("H0 true", 0.0), ("H1: scale grows with x", 0.3)):
        out = []
        for _ in range(400):
            x = rng.uniform(size=400)
            e = F(rng.uniform(size=400))
            y = 0.5 * x + (1 + het * x) * e
            out.append(shift_vs_interaction(y, x, link))
        T, LR, act, emb = (np.array([o[i] for o in out]) for i in range(4))
        ok = ~act.astype(bool)
        print(f"  {link:9s}{lab:24s} reject at 5%: score {np.mean(T[ok] > chi2.ppf(0.95, 3)):.3f}, LR {np.mean(LR[ok] > chi2.ppf(0.95, 3)):.3f} (MC SE 0.011); "
              f"median |T - LR| {np.median(np.abs(T - LR)[ok]):.2f}; active-constraint fits left out {act.sum()}/400; embedding ll error {emb.max():.0e}")

print("(c) simultaneous 95% band for h(y | x = 0.5), K = 20, on bs(3) x bs(1): coverage in 500 replicates")
tb = InteractionBasis(BernsteinBasis(3, (-3.0, 4.0)), BernsteinBasis(1, (0.0, 1.0)))
Th = np.array([[-3.0, -4.0], [-1.0, -1.5], [1.0, 0.0], [3.0, 2.5]])
g = np.linspace(-1.5, 2.5, 20)
A = np.einsum("ij,ik->ijk", tb.y_basis.evaluate(g), tb.x_basis.evaluate(np.full(20, 0.5))).reshape(20, -1)
xs = rng.uniform(size=200)
grid = np.linspace(-3, 4, 4001)
H = tb.y_basis.evaluate(grid) @ Th @ tb.x_basis.evaluate(xs).T
hit = np.zeros(2)
cal = []
for _ in range(500):
    u0 = rng.normal(size=200).clip(-2.99, 2.4)
    ys = np.array([np.interp(u0[i], H[:, i], grid) for i in range(200)])
    mm = CTM(tb, optimizer_config=CFG).fit(ys, X=xs)
    C = A @ mm.vcov() @ A.T
    se = np.sqrt(np.diag(C))
    w, Q = np.linalg.eigh(C / np.outer(se, se))
    c = np.quantile(np.abs(rng.normal(size=(20000, 20)) * np.sqrt(np.maximum(w, 0)) @ Q.T).max(1), 0.95)
    cal.append(c)
    z_ = np.abs(A @ (mm.theta_ - Th.ravel())) / se
    hit += [z_.max() <= c, z_.max() <= norm.ppf(0.975)]
print(f"  simultaneous {hit[0] / 500:.3f}, pointwise band read as simultaneous {hit[1] / 500:.3f} (MC SE 0.010); critical value {np.mean(cal):.3f}")

print("(l) PIT u = F(h(y|x)), quantile residual qnorm(u), via predict() at HEAD")
n = 400
x, z = rng.uniform(size=n), rng.normal(size=n)
y = np.sin(3 * x) + np.exp(0.3 * z) * (0.5 + 0.4 * x) * rng.normal(size=n)
sup = (y.min() - 0.3, y.max() + 0.3)
for lab, b, sc, X in (("bs x bs", InteractionBasis(BernsteinBasis(5, sup), BernsteinBasis(3, (0.0, 1.0))), None, x),
                      ("bs x bs + scale", InteractionBasis(BernsteinBasis(5, sup), BernsteinBasis(3, (0.0, 1.0))), z, x),
                      ("shift only (misspecified)", BernsteinBasis(5, sup), None, x[:, None])):
    for link in ("normal", "min_extreme_value"):
        m = CTM(b, base_distribution=link, scaling=sc, optimizer_config=CFG).fit(y, X=X)
        kw = {"X_new": X} | ({"X_scale_new": sc[:, None]} if sc is not None else {})
        u = m.predict(y, what="distribution", **kw)
        r = norm.ppf(u)
        lo, hi = x < 0.3, x > 0.7
        print(f"  {lab:26s}{link[:7]:8s} KS p overall {kstest(u, 'uniform').pvalue:.2f}, x < 0.3 {kstest(u[lo], 'uniform').pvalue:.3f}, x > 0.7 {kstest(u[hi], 'uniform').pvalue:.3f}; "
              f"sd of quantile residuals {r[lo].std():.2f} / {r[hi].std():.2f}")
