"""Probe 08-03: how much of (a) residuals, (b) confband, (c) cumhazard and
simultaneous bands already works through mltpy's internals on InteractionBasis.

No library code changes: everything below calls what HEAD has. R references from
08-02-r-reference.R (first argument: its output directory).
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
from mltpy import BernsteinBasis, InteractionBasis, OptimizerConfig
from mltpy import ConditionalTransformationModel as CTM
from mltpy._covariance import delta_method_variance
from mltpy._transformation import fitted_transformation
from mltpy.likelihood import (
    _exact_neg_score, _get_dist, _log_tail_weight, _neg_score, _tail_weight,
)
from scipy.stats import multivariate_normal, norm

R = Path(sys.argv[1])
REF = Path("/Users/entropy/Git/mltpy/reference")
rd = lambda f: np.loadtxt(R / f)  # noqa: E731
y = np.loadtxt(REF / "interaction_bs_bs_y_train.txt")
x = np.loadtxt(REF / "interaction_bs_bs_x_train.txt")
a, b = np.loadtxt(REF / "interaction_bs_bs_y_support.txt")
ib = InteractionBasis(BernsteinBasis(2, (a, b)), BernsteinBasis(2, (0.0, 1.0)))
LINK = {"Normal": "normal", "Logistic": "logistic", "MinExtrVal": "min_extreme_value"}


def residuals(m, kind):
    """(a): the shift path's residuals(), with the interaction transformation."""
    dist = _get_dist(m.base_distribution)
    h = m._transformation().evaluate(m._y_train_, m._X_train_, m.scaling, m._offset_train_).h
    if kind == "score":
        r = _exact_neg_score(h, dist)
        return r if m._weights_train_ is None else m._weights_train_ * r
    r = -dist.logsf(h)
    if kind == "cox-snell":
        return r
    return np.sign(r - 1) * np.sqrt(2 * np.abs(r - np.log(np.clip(r, np.finfo(float).tiny, None)) - 1))


def eta_jac(m, theta, grid, X, Xs, what):
    dist = _get_dist(m.base_distribution)
    ev = fitted_transformation(m.basis, theta, m.scaling).evaluate(grid, X, Xs, None, jacobian=True)
    h, hp, dh, dhp = ev.h, ev.h_prime, ev.dh_dtheta, ev.dhprime_dtheta
    if what in ("trafo", "distribution", "survivor"):
        return h, dh
    lam = _tail_weight(h, dist, survival=True)
    if what == "cumhazard":  # eta = log Lambda(h) = log(-log S(h)); J = lam/Lambda dh
        L = -dist.logsf(h)
        return np.log(L), (lam / L)[:, None] * dh
    psi = -_neg_score(h, dist)
    if what == "density":
        return dist.logpdf(h) + np.log(hp), psi[:, None] * dh + dhp / hp[:, None]
    return _log_tail_weight(h, dist, survival=True) + np.log(hp), (psi + lam)[:, None] * dh + dhp / hp[:, None]


def cdf_calpha(Rho, level):
    """Two-sided equicoordinate quantile by bisection on SciPy's Genz MVN CDF."""
    k = Rho.shape[0]
    lo, hi = norm.ppf(0.5 + level / 2), norm.ppf(1 - (1 - level) / (2 * k))
    for _ in range(18):
        c = 0.5 * (lo + hi)
        p = multivariate_normal(np.zeros(k), Rho, allow_singular=True, maxpts=200_000, abseps=1e-5).cdf(
            np.full(k, c), lower_limit=np.full(k, -c), rng=np.random.default_rng(0))
        lo, hi = (c, hi) if p < level else (lo, c)
    return 0.5 * (lo + hi)


def mc_calpha(J, V, level, B=200_000):
    """max|t| quantile from draws of N(0, V)."""
    w, U = np.linalg.eigh(V)
    L = U * np.sqrt(np.clip(w, 0, None))
    se = np.sqrt(np.einsum("ij,jk,ik->i", J, V, J))
    A = (J @ L) / se[:, None]
    g = np.random.default_rng(0).standard_normal((B, V.shape[0]))
    return float(np.quantile(np.abs(g @ A.T).max(axis=1), level))


for d, link in LINK.items():
    m = CTM(ib, base_distribution=link, optimizer_config=OptimizerConfig(random_state=0))
    m.fit(y, X=x)
    th_R = rd(f"bsbs_{d}_theta.txt").reshape(3, 3).T.ravel()
    fitdiff = np.max(np.abs(m.theta_ - th_R))
    rR = rd(f"bsbs_{d}_res_shift.txt")
    rel = np.max(np.abs(residuals(m, "score") - rR))
    worst = np.max(np.abs(residuals(m, "score") / rR - 1))
    mine = residuals(m, "score").sum()
    m.theta_ = th_R  # same-parameter comparison
    same = np.max(np.abs(residuals(m, "score") - rd(f"bsbs_{d}_res_shift.txt")))
    dist = _get_dist(link)
    g = m._transformation().evaluate(y, x, None, None).h
    scal = 0.5 * (_exact_neg_score(g, dist) * g - 1)  # R what="scaling": -0.5 * dl/dtheta @ theta
    s2 = np.max(np.abs(scal - rd(f"bsbs_{d}_res_scale.txt")))
    print(f"\n{d}: max|theta-R| {fitdiff:.1e}; (a) score residual vs R: each at its own fit abs {rel:.1e} "
          f"rel {worst:.1e}, both at R's theta abs {same:.1e}; what='scaling' at R's theta {s2:.1e}; "
          f"sum at mltpy fit {mine:.1e}, at R fit {rR.sum():.1e}")
    m.fit(y, X=x)
    band = rd(f"bsbs_{d}_band_pw_trafo.txt")
    grid, X0 = band[:, 0], np.array([0.4])
    V = m._vcov("active")
    eta, J = eta_jac(m, m.theta_, grid, X0, None, "trafo")
    se = np.sqrt(delta_method_variance(J, V))
    zq = norm.ppf(0.975)
    print("  (b) pointwise trafo band vs R confband(calpha=univariate): max diff",
          f"{np.max(np.abs(np.column_stack([eta, eta - zq*se, eta + zq*se]) - band[:, 1:])):.1e}")
    ch = rd(f"bsbs_{d}_band_pw_cumhazard.txt")
    L = lambda e: -dist.logsf(e)  # noqa: E731
    print("  (c) cumhazard, h-scale back-transform (R's rule): max rel diff",
          f"{np.max(np.abs(np.column_stack([L(eta), L(eta - zq*se), L(eta + zq*se)]) / ch[:, 1:] - 1)):.1e}")
    sim = rd(f"bsbs_{d}_band_sim_trafo.txt")
    cR = np.median((sim[:, 3] - sim[:, 1]) / se)
    Sig = J @ V @ J.T
    Rho = Sig / np.outer(se, se)
    print(f"  (c) simultaneous calpha: R {cR:.4f}  SciPy MVN cdf {cdf_calpha(Rho, .95):.4f}  "
          f"max|t| draws {mc_calpha(J, V, .95):.4f}  (rank of corr {np.linalg.matrix_rank(Rho, 1e-8)}, K={len(grid)})")
    for what in ("trafo", "density", "hazard", "cumhazard"):
        e0, J0 = eta_jac(m, m.theta_, grid[1:-1], X0, None, what)
        fd = np.empty_like(J0)
        for k in range(m.theta_.size):
            st = 1e-6 * max(1, abs(m.theta_[k]))
            tp, tm = m.theta_.copy(), m.theta_.copy()
            tp[k] += st; tm[k] -= st  # noqa: E702
            fd[:, k] = (eta_jac(m, tp, grid[1:-1], X0, None, what)[0] - eta_jac(m, tm, grid[1:-1], X0, None, what)[0]) / (2 * st)
        print(f"  (b,c) J vs FD {what:9s}: {np.max(np.abs(J0 - fd) / np.maximum(1, np.abs(J0))):.1e}")

# scaled fit: residual sum and band vs predict
zc = np.loadtxt(REF / "stram_bs_bs_normal_x_s_train.txt")
ys, xs = np.loadtxt(REF / "stram_bs_bs_normal_y_train.txt"), np.loadtxt(REF / "stram_bs_bs_normal_x_train.txt")
sup = tuple(np.loadtxt(REF / "stram_bs_bs_normal_y_support.txt"))
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ms = CTM(InteractionBasis(BernsteinBasis(2, sup), BernsteinBasis(2, (0.0, 1.0))), scaling=zc,
             optimizer_config=OptimizerConfig(random_state=0))
    ms.fit(ys, X=xs)
print("scaled: verdict", ms.result_.verification["verdict"], "p", ms.theta_.size, "score residual sum", residuals(ms, "score").sum())
ef = ms.estfun()
Xs1 = np.atleast_2d(np.asarray(ms.scaling))
f = np.exp(0.5 * ms.scaling @ ms.gamma_)
print("  identity -r_i*f_i = sum_j estfun_i[Theta] (alpha inside the scale):",
      f"{np.max(np.abs(ef[:, :ms.basis.n_params].sum(axis=1) + residuals(ms, 'score') * f)):.1e}")
gr = np.linspace(sup[0] + .2, sup[1] - .2, 9)
for what in ("trafo", "density", "hazard", "cumhazard"):
    e, J = eta_jac(ms, ms.theta_, gr, np.array([.4]), np.array([[.5] * ms.gamma_.size]), what)
    se = np.sqrt(delta_method_variance(J, ms._vcov("active")))
    pr = ms.predict(gr, X_new=np.array([.4]), X_scale_new=np.array([[.5] * ms.gamma_.size]), what=what)
    est = e if what == "trafo" else np.exp(e)
    print(f"  scaled {what:9s}: max|est-predict| {np.max(np.abs(est - pr)):.1e}; se range {se.min():.3g}..{se.max():.3g}")
