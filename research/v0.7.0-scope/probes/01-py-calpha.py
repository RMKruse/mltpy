"""Critical value of confband.mlt with numpy/scipy only, against R's qmvt.

Usage: python -I 01-py-calpha.py <calpha.json from 01-r-calpha-export.R>
Methods: (a) scipy multivariate_normal.cdf + brentq, (b) Monte Carlo max|Z|,
(c) radial-spherical: Z = r v, r^2 ~ chi2_p, P(max|t_i'u| <= c)
    = E_v F_chi2p(c^2 / max_i (t_i'v)^2), Sobol points on the sphere + brentq,
(d) tube formula on the continuous curve: k0/pi exp(-c^2/2) + 2(1-Phi(c)) = a.
"""

import json
import sys
import time

import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2, multivariate_normal, norm, qmc

ALPHA = 0.05


def unit_rows(X, V):
    w, U = np.linalg.eigh(0.5 * (V + V.T))
    T = X @ (U * np.sqrt(np.clip(w, 0, None)))
    T = T / np.linalg.norm(T, axis=1, keepdims=True)
    u, s, _ = np.linalg.svd(T, full_matrices=False)
    r = int((s > 1e-9 * s[0]).sum())
    return u[:, :r] * s[:r]  # K x rank, same correlation


def scipy_cdf(T, seed):
    R = T @ T.T
    K = len(T)
    mvn = multivariate_normal(np.zeros(K), R, allow_singular=True, seed=seed,
                              maxpts=200_000, abseps=1e-5, releps=1e-5)

    def f(c):
        return mvn.cdf(np.full(K, c), lower_limit=np.full(K, -c)) - (1 - ALPHA)

    return brentq(f, 1.9, 4.5, xtol=1e-4)


def monte_carlo(T, seed, n=1_000_000):
    g = np.random.default_rng(seed)
    out = [np.abs(g.standard_normal((50_000, T.shape[1])) @ T.T).max(1)
           for _ in range(n // 50_000)]
    return np.quantile(np.concatenate(out), 1 - ALPHA)


def sphere(T, seed, m=14):
    p = T.shape[1]
    u = qmc.Sobol(p, scramble=True, seed=seed).random_base2(m)
    v = norm.ppf(np.clip(u, 1e-15, 1 - 1e-15))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    m2 = (np.abs(v @ T.T).max(1)) ** 2
    return brentq(lambda c: chi2.cdf(c * c / m2, p).mean() - (1 - ALPHA), 1.9, 6, xtol=1e-12)


def tube(X_fine, V):
    T = unit_rows(X_fine, V)
    k0 = np.arccos(np.clip((T[1:] * T[:-1]).sum(1), -1, 1)).sum()
    c = brentq(lambda c: k0 / np.pi * np.exp(-c * c / 2) + 2 * norm.sf(c) - ALPHA, 1.9, 6)
    return c, k0


def timed(f, seeds):
    t = time.perf_counter()
    v = np.array([f(s) for s in seeds])
    return v.mean(), v.std(ddof=1), (time.perf_counter() - t) / len(seeds)


data = json.load(open(sys.argv[1]))
print("case       rank  R ref      R default(sd)   | method: mean-ref, sd over seeds, s/call")
for name, e in data.items():
    T = unit_rows(np.array(e["X"]), np.array(e["V"]))
    print(f"{name:9s} {T.shape[1]:3d}  {e['ref']:.6f}  {e['def_mean']-e['ref']:+.5f}({e['def_sd']:.5f})")
    for lab, f, seeds in [
        ("scipy mvn.cdf", lambda s: scipy_cdf(T, s), range(5)),
        ("MC 1e6", lambda s: monte_carlo(T, s), range(5)),
        ("sphere 2^12", lambda s: sphere(T, s, 12), range(10)),
        ("sphere 2^16", lambda s: sphere(T, s, 16), range(10)),
    ]:
        try:
            m, sd, sec = timed(f, seeds)
            print(f"      {lab:14s} {m-e['ref']:+.6f}  sd {sd:.6f}  {sec:.3f}s")
        except Exception as ex:  # noqa: BLE001
            print(f"      {lab:14s} {type(ex).__name__}: {ex}")
for nm in ("bsbs", "ohbs", "bs6"):
    e = data[f"{nm}_K50"]
    # refine the curve: X(y) is polynomial of degree order in y -> interpolate exactly
    q = np.array(e["q"]); X = np.array(e["X"]); V = np.array(e["V"])
    s = 2 * (q - q[0]) / (q[-1] - q[0]) - 1
    deg = 6 if nm == "bs6" else 3
    coef = np.linalg.lstsq(np.polynomial.chebyshev.chebvander(s, deg), X, rcond=None)[0]
    fine = lambda k: np.polynomial.chebyshev.chebvander(np.linspace(-1, 1, k), deg) @ coef
    c, k0 = tube(fine(20001), V)
    sup = np.mean([sphere(unit_rows(fine(2001), V), s_, 14) for s_ in range(5)])
    print(f"{nm}: tube c={c:.6f} (kappa0={k0:.4f});  sphere on 2001-point grid {sup:.6f};  "
          f"diff {c-sup:+.6f};  K=20 ref {data[nm+'_K20']['ref']:.6f}, K=50 ref {e['ref']:.6f}")
