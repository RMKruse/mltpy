"""M6: simultaneous critical value, numpy/scipy only. P(max|Z| <= c) = E_v chi2_r.cdf(c^2 / max_i (t_i'v)^2),
v uniform on the sphere (my own code). rank2 has an exact answer by one-dimensional quadrature.
Usage: 10-m6-calpha.py <dir> write|solve"""
import math
import sys
import time

import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2, multivariate_normal, norm, qmc

W, job = sys.argv[1:3]


def corr(order, grid, jitter, seed):
    """Correlation of B(grid) theta, theta ~ N(0, V), V a random covariance."""
    r = np.random.default_rng(seed); B = np.stack([math.comb(order, k) * grid**k * (1 - grid) ** (order - k) for k in range(order + 1)], 1)
    L = r.normal(size=(order + 1, order + 1)); A = B @ L; S = A @ A.T + jitter * np.eye(len(grid)); s = np.sqrt(np.diag(S)); return S / np.outer(s, s)


CASES = {"rank4": corr(3, np.linspace(0, 1, 20), 0.0, 1), "near": corr(6, np.linspace(.3, .5, 20), 1e-9, 2), "rank2": corr(1, np.linspace(0, 1, 20), 0.0, 3)}
if job == "write":
    for k, C in CASES.items(): np.savetxt(f"{W}/m6_{k}.csv", C, delimiter=",", fmt="%.17g")
    sys.exit()


def factor(C, tol):
    w, Q = np.linalg.eigh(C); k = w > tol * w[-1]; return Q[:, k] * np.sqrt(w[k])


def radial(T, m, seed, level=.95):
    r = T.shape[1]; v = norm.ppf(qmc.Sobol(r, seed=seed).random_base2(m)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    M2 = np.max((v @ T.T) ** 2, axis=1); return brentq(lambda c: chi2.cdf(c * c / M2, r).mean() - level, 1.5, 6, xtol=1e-10)


for k, C in CASES.items():
    w = np.linalg.eigvalsh(C)[::-1]; print(f"{k}: K {len(C)}, smallest correlation of neighbours {np.diag(C, 1).min():.6f}, eigenvalues {np.array2string(w[:8], precision=2)}, rank(1e-10) {factor(C, 1e-10).shape[1]}")
    for tol in (1e-12, 1e-6):
        T = factor(C, tol); t0 = time.perf_counter(); v = [radial(T, 16, s) for s in range(6)]; dt = (time.perf_counter() - t0) / 6
        print(f"   radial, 2^16 Sobol points, eigenvalue cut {tol:g} (rank {T.shape[1]}): {np.mean(v):.5f} sd {np.std(v, ddof=1):.1e}, {dt:.2f} s each")
    T = factor(C, 1e-12); print(f"   radial, 2^21 points: {radial(T, 21, 7):.5f}")
    rng = np.random.default_rng(0); mx = np.concatenate([np.abs(rng.normal(size=(500000, T.shape[1])) @ T.T).max(1) for _ in range(20)]); q = np.quantile(mx, .95); dens = np.mean(np.abs(mx - q) < .01) / .02
    print(f"   plain Monte Carlo, 1e7 draws: {q:.5f} +- {np.sqrt(.95 * .05 / 1e7) / dens:.1e}")
    try:
        f = lambda c, s: multivariate_normal(mean=np.zeros(len(C)), cov=C, allow_singular=True, seed=s, maxpts=200000, abseps=1e-5).cdf(np.full(len(C), c), lower_limit=np.full(len(C), -c)) - .95
        t0 = time.perf_counter(); v = [brentq(lambda c: f(c, s), 1.9, 3.5, xtol=1e-5) for s in range(3)]; print(f"   scipy multivariate_normal.cdf + root: {np.mean(v):.5f} sd {np.std(v, ddof=1):.1e}, {(time.perf_counter() - t0) / 3:.2f} s each")
    except Exception as e: print("   scipy cdf:", type(e).__name__, str(e)[:80])
    if k == "rank2":
        a = (np.arange(2_000_000) + .5) / 2_000_000 * np.pi; M2 = np.max(np.stack([(T[i, 0] * np.cos(a) + T[i, 1] * np.sin(a)) ** 2 for i in range(len(T))]), 0)
        print(f"   exact (angle quadrature): {brentq(lambda c: chi2.cdf(c * c / M2, 2).mean() - .95, 1.5, 6, xtol=1e-12):.7f}")
