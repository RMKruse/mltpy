"""Coverage of pointwise and simultaneous Wald bands on interaction fits.

Usage: PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<repo>/src python 01-py-coverage.py {unscaled|scaled} [reps] [n]
Truth: onehot(3) x Bernstein(3), Normal base, inside the model; optional exp(0.5 g z).
Band: h(y | s = 0 [, z = 1]) on K = 20 points; "inner" keeps F in [.01, .99].
Critical values: z_.975, radial-spherical simultaneous c, tube formula, joint c over the 3 strata.
"""

import sys
import time
import warnings

import numpy as np
from mltpy import BernsteinBasis, InteractionBasis, OneHotBasis, OptimizerConfig
from mltpy import ConditionalTransformationModel as CTM
from mltpy._transformation import fitted_transformation
from scipy.optimize import brentq
from scipy.stats import chi2, norm, qmc

scaled = sys.argv[1] == "scaled"
reps = int(sys.argv[2]) if len(sys.argv) > 2 else 400
K, A = 20, 0.05
n = int(sys.argv[3]) if len(sys.argv) > 3 else 400
sup = (0.0, 1.0)
basis = InteractionBasis(BernsteinBasis(3, sup), OneHotBasis(3))
Theta = np.array([[-4.5, -5.0, -4.0], [-1.0, -0.5, -2.0], [0.8, 1.5, 0.5], [4.5, 4.0, 5.0]])
gam = np.array([0.4]) if scaled else np.zeros(0)
theta0 = np.r_[Theta.ravel(), gam]


def unit(J, V):
    w, U = np.linalg.eigh((V + V.T) / 2)
    T = J @ (U * np.sqrt(np.clip(w, 0, None)))
    se = np.linalg.norm(T, axis=1)
    u, s, _ = np.linalg.svd(T / se[:, None], full_matrices=False)
    r = int((s > 1e-9 * s[0]).sum())
    return u[:, :r] * s[:r], se


NORMALS = {}


def crit(T, m=13):
    p = T.shape[1]
    if p not in NORMALS:
        v = norm.ppf(np.clip(qmc.Sobol(p, seed=0).random_base2(m), 1e-15, 1 - 1e-15))
        NORMALS[p] = v / np.linalg.norm(v, axis=1, keepdims=True)
    m2 = np.abs(NORMALS[p] @ T.T).max(1) ** 2
    return brentq(lambda c: chi2.cdf(c * c / m2, p).mean() - (1 - A), 1.9, 7)


def tube(T):
    k0 = np.arccos(np.clip((T[1:] * T[:-1]).sum(1), -1, 1)).sum()
    return brentq(lambda c: k0 / np.pi * np.exp(-c * c / 2) + 2 * norm.sf(c) - A, 1.9, 7)


rng = np.random.default_rng(0)
yg = np.linspace(*sup, K)
fine = np.linspace(*sup, 400)
tr0 = fitted_transformation(basis, theta0, np.zeros((1, 1)) if scaled else None)
one = np.ones((1, 1)) if scaled else None
h_true = [tr0.evaluate(yg, np.array([float(k)]), one, None).h for k in range(3)]
inner = (norm.cdf(h_true[0]) > 0.01) & (norm.cdf(h_true[0]) < 0.99)
hits = {k: 0 for k in ("pointwise", "simultaneous", "tube", "pointwise inner", "simultaneous inner", "joint 3 strata")}
cs, ranks, bad = [], set(), 0
t0 = time.time()
grid = np.linspace(*sup, 4001)
base = [fitted_transformation(basis, np.r_[Theta.ravel(), gam * 0], np.zeros((1, 1)) if scaled else None).evaluate(grid, np.array([float(k)]), np.zeros((1, 1)) if scaled else None, None).h for k in range(3)]
for _ in range(reps):
    s = rng.integers(0, 3, n).astype(float)
    z = rng.standard_normal(n)
    u = rng.standard_normal(n) / (np.exp(0.5 * 0.4 * z) if scaled else 1.0)
    y = np.array([np.interp(ui, base[int(k)], grid) for ui, k in zip(u, s)])
    zz = z[:, None] if scaled else None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = CTM(basis, optimizer_config=OptimizerConfig(random_state=0), scaling=zz).fit(y, X=s)
        V = m.vcov()
    bad += not m.result_.converged
    tr = m._transformation()
    ev = [tr.evaluate(yg, np.array([float(k)]), one, None, jacobian=True) for k in range(3)]
    T, se = unit(ev[0].dh_dtheta, V)
    c = crit(T)
    Tf, _ = unit(tr.evaluate(fine, np.array([0.0]), one, None, jacobian=True).dh_dtheta, V)
    ct = tube(Tf)
    TJ, seJ = unit(np.vstack([e.dh_dtheta for e in ev]), V)
    cj = crit(TJ)
    cs.append((c, ct, cj)); ranks.add((T.shape[1], TJ.shape[1]))
    r = np.abs(ev[0].h - h_true[0]) / se
    rj = np.abs(np.concatenate([e.h for e in ev]) - np.concatenate(h_true)) / seJ
    hits["pointwise"] += r.max() <= norm.ppf(1 - A / 2)
    hits["simultaneous"] += r.max() <= c
    hits["tube"] += r.max() <= ct
    hits["pointwise inner"] += r[inner].max() <= norm.ppf(1 - A / 2)
    hits["simultaneous inner"] += r[inner].max() <= c
    hits["joint 3 strata"] += rj.max() <= cj
cs = np.array(cs)
print(f"{sys.argv[1]}: n={n}, reps={reps}, unverified fits {bad}, ranks (one curve, joint) {sorted(ranks)}, {time.time()-t0:.0f}s")
print(f"  mean c: simultaneous {cs[:,0].mean():.4f}, tube {cs[:,1].mean():.4f}, joint {cs[:,2].mean():.4f}")
for k, v in hits.items():
    print(f"  whole-curve coverage {k:20s} {v/reps:.3f}  (MC se {np.sqrt(max(v/reps*(1-v/reps),1e-9)/reps):.3f})")
