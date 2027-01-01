"""Radial-spherical critical value at higher rank: joint bands over q strata (rank 4 q).

Usage: python -I 01-py-calpha-rank.py ; independent strata, so P = prod P_k is a check:
the joint cdf at c must equal (one-stratum cdf at c)^q.
"""
import time
import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2, norm, qmc

g = np.random.default_rng(0)
t = np.linspace(0, 1, 20)
B = np.c_[(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t**2 * (1 - t), t**3]
L = np.linalg.cholesky(np.cov(g.standard_normal((4, 50))))
T1 = B @ L
T1 /= np.linalg.norm(T1, axis=1, keepdims=True)


def c_of(T, seed, m, level):
    p = T.shape[1]
    v = norm.ppf(np.clip(qmc.Sobol(p, seed=seed).random_base2(m), 1e-15, 1 - 1e-15))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    m2 = np.abs(v @ T.T).max(1) ** 2
    return brentq(lambda c: chi2.cdf(c * c / m2, p).mean() - level, 1, 9)


for q in (1, 3, 5, 10):
    T = np.kron(np.eye(q), T1)
    exact = np.mean([c_of(T1, s, 18, 0.95 ** (1 / q)) for s in range(4)])
    for m in (13, 16):
        t0 = time.time()
        v = [c_of(T, s, m, 0.95) for s in range(6)]
        print(f"rank {4*q:2d} points 20x{q:2d} 2^{m}: mean-exact {np.mean(v)-exact:+.5f} sd {np.std(v, ddof=1):.5f} {(time.time()-t0)/6:.2f}s  (c = {exact:.4f})")
