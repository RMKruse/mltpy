"""#254: the implemented factored bordered form on the 160 fits of exp_rounding.py.

For each fit and mode ('active', 'auglag'), compares vcov() with the earlier
evaluation inv(K)[:n, :n] on the same active rows.  Run from the repository
root.
"""

import warnings

import numpy as np

from mltpy import MLT, OptimizerConfig
from mltpy._covariance import ACTIVE_MULTIPLIER_TOL

warnings.simplefilter("ignore")


def bordered_inverse(H, A):
    n, k = H.shape[0], A.shape[0]
    K = np.zeros((n + k, n + k))
    K[:n, :n] = H
    K[:n, n:] = A.T
    K[n:, :n] = A
    return np.linalg.inv(K)[:n, :n]


neg_old = {"active": 0, "auglag": 0}
neg_new = {"active": 0, "auglag": 0}
rel = {"active": 0.0, "auglag": 0.0}
theta0 = []
fits = 0
for seed in range(40):
    rng = np.random.default_rng(seed)
    for n in (50, 200):
        for order in (3, 6):
            y = rng.exponential(1.0, n)
            m = MLT(
                order=order,
                base_distribution="exponential",
                support=(0.0, float(y.max())),
                optimizer_config=OptimizerConfig(random_state=0),
            )
            m.fit(y)
            fits += 1
            W = float(m.n_obs_)
            A = m._A_ineq_[m.result_.mu_ineq / W > ACTIVE_MULTIPLIER_TOL]
            A = A[np.any(A != 0.0, axis=1)]
            old = bordered_inverse(m.hessian_, A)
            for mode in ("active", "auglag"):
                V = m._vcov(mode)
                neg_old[mode] += int(np.diag(old).min() < 0)
                neg_new[mode] += int(np.diag(V).min() < 0)
                rel[mode] = max(rel[mode], np.abs(V - old).max() / np.abs(old).max())
            theta0.append(m._vcov("active")[0, 0])
print("fits", fits)
print("negative-diagonal fits, inv(K):", neg_old)
print("negative-diagonal fits, vcov():", neg_new)
print("max relative difference vcov() vs inv(K):", rel)
print("theta_0 variance: min", min(theta0), "max", max(theta0))
