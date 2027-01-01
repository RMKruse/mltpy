"""M2 (report 08, D3): exponential one-hot interactions, standard errors at HEAD, against
(a) separate shift fits per level, (b) my own active-set covariance (null space of the distinct
binding rows, from numdiff-free H), (c) the library's covariance() on merged rows."""
import warnings

import numpy as np

from mltpy import BernsteinBasis, ConditionalTransformationModel, InteractionBasis, OneHotBasis, OptimizerConfig
from mltpy._covariance import covariance


def merged(A, mu):
    U, inv = np.unique(np.round(A, 13), axis=0, return_inverse=True)
    return U, np.bincount(inv.ravel(), weights=mu, minlength=len(U))


def null_cov(H, A):
    u, s, vt = np.linalg.svd(A); r = int((s > 1e-10 * s[0]).sum()); Z = vt[r:].T
    return Z @ np.linalg.solve(Z.T @ H @ Z, Z.T)


def fit(b, y, X, **k):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m = ConditionalTransformationModel(b, base_distribution="exponential", optimizer_config=OptimizerConfig(random_state=0, **k)).fit(y, X=X)
        V = m.vcov()
    return m, np.sqrt(np.diag(V)), sorted({str(i.message)[:58] for i in w})


for seed, n, q, M, shape in ((1, 120, 2, 3, 1.0), (2, 600, 2, 5, 1.0), (3, 300, 3, 4, 1.6), (4, 400, 2, 4, 0.7)):
    rng = np.random.default_rng(seed); s = rng.integers(0, q, n).astype(float)
    y = (1 + 0.5 * s) * rng.weibull(shape, n); sup = (0.0, 1.05 * y.max())
    m, se, w = fit(InteractionBasis(BernsteinBasis(M, sup), OneHotBasis(q)), y, s)
    A, mu = np.asarray(m._A_ineq_.todense() if hasattr(m._A_ineq_, "todense") else m._A_ineq_), m.result_.mu_ineq
    bind = mu / n > 1e-8; H = m.hessian_
    print(f"\nseed {seed} n {n} levels {q} order {M} weibull shape {shape}: {m.result_.verification['verdict']}, binding rows {bind.sum()} of rank {np.linalg.matrix_rank(A[bind])}")
    print("  warnings:", w); print(f"  HEAD SE: min {se.min():.3g} max {se.max():.3g}")
    A2, mu2 = merged(A, mu)
    c = covariance(H, A_ineq=A2, mu_ineq=mu2, fixed=None, total_weight=float(n), regularize="active")
    mine = np.sqrt(np.maximum(0, np.diag(null_cov(H, A[bind]))))
    per = np.zeros((M + 1, q)); th = np.zeros((M + 1, q))
    for k in range(q):
        mk, sk, wk = fit(BernsteinBasis(M, sup), y[s == k], None); per[:, k] = sk; th[:, k] = mk.theta_
    fmt = lambda v: np.array2string(np.asarray(v).reshape(M + 1, q).T.ravel(), precision=3, suppress_small=True, max_line_width=200)
    print("  theta max |interaction - per level|:", f"{np.abs(m.Theta_ - th).max():.1e}")
    print("  per level     ", fmt(per)); print("  my null space ", fmt(mine)); print(f"  merged ({c.form})", fmt(np.sqrt(np.diag(c.matrix))))

print("\nBernstein x-basis (binding rows differ by x): does merging identical rows help?")
rng = np.random.default_rng(1); x = rng.uniform(size=300); y = (1 + x) * rng.exponential(size=300)
m, se, w = fit(InteractionBasis(BernsteinBasis(3, (0.0, 1.05 * y.max())), BernsteinBasis(1, (0.0, 1.0))), y, x)
A, mu = np.asarray(m._A_ineq_.todense() if hasattr(m._A_ineq_, "todense") else m._A_ineq_), m.result_.mu_ineq; bind = mu / 300 > 1e-8
A2, mu2 = merged(A, mu); c = covariance(m.hessian_, A_ineq=A2, mu_ineq=mu2, fixed=None, total_weight=300.0, regularize="active")
print(f"  binding {bind.sum()}, rank {np.linalg.matrix_rank(A[bind])}; HEAD SE {se.min():.3g}..{se.max():.3g}; merged form {c.form}, SE {np.sqrt(np.diag(c.matrix)).min():.3g}..{np.sqrt(np.diag(c.matrix)).max():.3g}")
print("  my null space SE", np.round(np.sqrt(np.maximum(0, np.diag(null_cov(m.hessian_, A[bind])))), 3))

print("\nshift path with a covariate, no interaction")
m, se, w = fit(BernsteinBasis(3, (0.0, 1.05 * y.max())), y, x[:, None]); print("  HEAD SE", np.round(se, 3), w)
