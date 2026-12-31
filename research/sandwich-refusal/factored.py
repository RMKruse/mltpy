"""#252: the bordered active-set covariance evaluated in factored form.

When K = [[H, A_aᵀ], [A_a, 0]] passes R's solve() test, its top-left inverse
block equals Z (ZᵀHZ)⁻¹ Zᵀ (Z an orthonormal null-space basis of A_a).  With
ZᵀHZ = C Cᵀ positive definite, V = F Fᵀ, F = Z C⁻ᵀ, has a diagonal of sums of
squares.  Run on the 160 fits of exp_rounding.py from the repository root.
"""

import warnings

import numpy as np
import scipy.linalg as sl

from mltpy import MLT, OptimizerConfig
from mltpy._covariance import ACTIVE_MULTIPLIER_TOL
from mltpy._covariance import MACHINE_EPS as _MACHINE_EPS
from mltpy._covariance import solve_rcond as _solve_rcond

warnings.simplefilter("ignore")


def active_rows(m):
    W = float(m.n_obs_)
    A = m._A_ineq_[m.result_.mu_ineq / W > ACTIVE_MULTIPLIER_TOL]
    return A[np.any(A != 0.0, axis=1)]


def factored(H, A):
    k = A.shape[0]
    Q, _ = sl.qr(A.T, mode="full")
    Z = Q[:, k:]
    try:
        C = np.linalg.cholesky(Z.T @ H @ Z)
    except np.linalg.LinAlgError:
        return None
    F = sl.solve_triangular(C, Z.T, lower=True).T
    return F @ F.T


counts = {"fits": 0, "bordered": 0, "neg_inv_K": 0, "neg_factored": 0, "not_pd": 0}
rel = []
zero_var = []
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
            counts["fits"] += 1
            H = m.hessian_
            A = active_rows(m)
            if A.shape[0] == 0:
                continue
            nn, k = H.shape[0], A.shape[0]
            K = np.zeros((nn + k, nn + k))
            K[:nn, :nn] = H / np.linalg.norm(H, 1)
            K[:nn, nn:] = A.T
            K[nn:, :nn] = A
            if _solve_rcond(K) < _MACHINE_EPS:
                continue
            counts["bordered"] += 1
            V = m._vcov("auglag")
            counts["neg_inv_K"] += int(np.diag(V).min() < 0)
            Vf = factored(H, A)
            if Vf is None:
                counts["not_pd"] += 1
                continue
            counts["neg_factored"] += int(np.diag(Vf).min() < 0)
            rel.append(np.abs(Vf - V).max() / np.abs(V).max())
            zero_var.append(np.diag(Vf)[0])
print(counts)
print("max relative difference factored vs inv(K):", max(rel))
print("theta_0 variance under factored form: min", min(zero_var), "max", max(zero_var))
