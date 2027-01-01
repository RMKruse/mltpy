"""How often are monotonicity constraints active in stratified fits, and what do
pointwise 95 % Wald intervals for h(y|x) and log f(y|x) then cover?

Usage: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<repo>/src python 05-active-constraint-coverage.py <order> <n> <truth> [reps]
Model: bs(order) x onehot(2), Normal base, strata of n and 4n rows; results are for
the small stratum. Truths:
  linear  h = y, all coefficient increments equal (inside the model, interior)
  flat    increments zero in the middle third (inside the model, on the boundary)
  gamma   Gamma(3) response, h = qnorm(pgamma(y)) (outside the model: sieve bias)
Covariances: H = inverse Hessian (mltpy's and R's default while it is regular);
A = Z (Z'HZ)^-1 Z' on the active rows (Ma et al. 2022, Theorem 2). A <= H always.
"""

import sys
import time
import warnings

import numpy as np
from mltpy import BernsteinBasis, InteractionBasis, OneHotBasis, OptimizerConfig
from mltpy import ConditionalTransformationModel as CTM
from scipy.linalg import null_space
from scipy.stats import gamma, norm

order, n, truth = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
reps = int(sys.argv[4]) if len(sys.argv) > 4 else 300
probs = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
rng = np.random.default_rng(1)
if truth == "gamma":
    sup = (0.0, 12.0)
    yb = BernsteinBasis(order, sup)
    yq, h0 = gamma.ppf(probs, 3), norm.ppf(probs)
    lf0 = gamma.logpdf(yq, 3)

    def draw(m):
        return gamma.ppf(rng.uniform(1e-4, 1 - 6e-4, m), 3)
else:
    sup = (-3.5, 3.5)
    yb = BernsteinBasis(order, sup)
    inc = np.ones(order)
    if truth == "flat":
        inc[order // 3 : order - order // 3] = 0.0
    th = -3.5 + 7.0 * np.r_[0.0, np.cumsum(inc) / inc.sum()]
    grid = np.linspace(*sup, 8001)
    h = yb.evaluate(grid) @ th
    yq = np.interp(norm.ppf(probs), h, grid)
    h0 = yb.evaluate(yq) @ th
    lf0 = norm.logpdf(h0) + np.log(yb.derivative(yq) @ th)

    def draw(m):
        return np.interp(rng.normal(size=m).clip(-3.45, 3.45), h, grid)

B, dB = yb.evaluate(yq), yb.derivative(yq)
s = np.r_[np.zeros(n), np.ones(4 * n)]
basis = InteractionBasis(yb, OneHotBasis(2))
z, k = norm.ppf(0.975), np.arange(order + 1) * 2
D = np.diff(np.eye(order + 1), axis=0)
cov = {(q, c): np.zeros(5) for q in ("h", "log f") for c in "HA"}
wid = {key: [] for key in cov}
act, used, refused, unver, t0 = [], 0, 0, 0, time.time()
for _ in range(reps):
    m = CTM(basis, optimizer_config=OptimizerConfig(random_state=0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(draw(5 * n), X=s)
        unver += m.result_.verification["verdict"] != "verified"
        t = m.theta_[k]
        on = np.diff(t) < 1e-7
        act.append(on.sum())
        try:
            V = m.vcov()[np.ix_(k, k)]
        except RuntimeError:
            refused += 1
            continue
    Hs = m.hessian_[np.ix_(k, k)]
    Z = null_space(D[on]) if on.any() else np.eye(order + 1)
    VA = Z @ np.linalg.inv(Z.T @ Hs @ Z) @ Z.T
    ht, dt = B @ t, dB @ t
    est = {"h": (ht - h0, B)}
    est["log f"] = (norm.logpdf(ht) + np.log(dt) - lf0, -ht[:, None] * B + dB / dt[:, None])
    for q, (e, J) in est.items():
        for c, W in (("H", V), ("A", VA)):
            se = np.sqrt(np.einsum("ij,jk,ik->i", J, W, J))
            cov[q, c] += np.abs(e) <= z * se
            wid[q, c].append(2 * z * se)
    used += 1
act = np.array(act)
out = [
    f"order {order} n {n} {truth}: active>=1 in {(act > 0).mean():.2f}, mean active "
    f"{act.mean():.2f} of {order}; refused {refused}, not verified {unver}/{reps}, {time.time() - t0:.0f} s"
]
for q, c in cov:
    out.append(f"  {q:5s} {c} cover {np.round(cov[q, c] / used, 3)} width {np.round(np.median(wid[q, c], axis=0), 2)}")
print("\n".join(out))
