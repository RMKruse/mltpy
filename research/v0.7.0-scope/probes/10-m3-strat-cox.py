"""M3: my own evaluation (numpy only, no mltpy) of R's right-censored stratified Cox likelihoods at
R's coefficients, with and without a shift block; then my own constrained maximiser from R's point."""
import csv
import math
import sys

import numpy as np
from scipy.optimize import minimize

W = sys.argv[1]
D = np.array([[float(v) for v in r] for r in list(csv.reader(open(W + "/m3_data.csv")))[1:]])
t, ev, cell, karno, trt = D.T
M, (a, b) = 5, (1.0, 90.0)
u = (t - a) / (b - a)
# R extrapolates linearly beyond the support (times above 90)
bern = lambda v, m: np.stack([math.comb(m, k) * v**k * (1 - v) ** (m - k) for k in range(m + 1)], 1)
uc = np.clip(u, 0, 1); L = bern(uc, M - 1) * M / (b - a); dB = np.zeros((len(t), M + 1)); dB[:, 1:] += L; dB[:, :-1] -= L
B = bern(uc, M) + dB * ((u - uc) * (b - a))[:, None]
Z0 = np.eye(4)[cell.astype(int)]; Zc = Z0.copy(); Zc[:, 0] = 1.0
X = np.c_[karno, trt]
rows = {}
for r in list(csv.DictReader(open(W + "/m3_coef.csv"))):
    rows.setdefault(r["model"], []).append((r["name"], float(r["theta"]), float(r["theta2"]), float(r["ll"]), float(r["ll2"])))
print("rows", len(t), "events", int(ev.sum()), "beyond support", int((t > b).sum()))
for name, r in rows.items():
    Z, x = (Zc if name == "contrast" else Z0), (np.zeros((len(t), 0)) if name == "strata" else X)
    K = lambda C: np.einsum("ij,ik->ikj", C, Z).reshape(len(t), -1)  # R's order: Bs within level
    A, dA = np.c_[K(B), x], np.c_[K(dB), 0 * x]
    def ll(p):
        h, hp = A @ p, dA @ p
        return np.sum(np.where(ev == 1, h - np.exp(h) + np.log(np.where(ev == 1, hp, 1.0)), -np.exp(h)))
    p, p2 = np.array([q[1] for q in r]), np.array([q[2] for q in r])
    print(f"{name:12s} logLik at R's MLE: mine {ll(p):.12f} R {r[0][3]:.12f} rel {abs(ll(p) / r[0][3] - 1):.1e} | second point rel {abs(ll(p2) / r[0][4] - 1):.1e}")
    if name != "contrast":
        T = np.eye(len(p)); 
        for k in range(4): T[k * 6 : k * 6 + 6, k * 6 : k * 6 + 6] = np.tril(np.ones((6, 6)))
        f = lambda v: -ll(T @ v)
        def g(v):
            q = T @ v; h, hp = A @ q, dA @ q
            return -T.T @ (A.T @ np.where(ev == 1, 1 - np.exp(h), -np.exp(h)) + dA.T @ np.where(ev == 1, 1 / hp, 0.0))
        v0 = np.linalg.solve(T, p); bd = [(None, None) if (i >= 24 or i % 6 == 0) else (0, None) for i in range(len(p))]; v0 = np.array([max(v, 0) if bd[i][0] == 0 else v for i, v in enumerate(v0)])
        s = minimize(f, v0, jac=g, method="L-BFGS-B", bounds=bd, options=dict(maxiter=20000, maxfun=50000, ftol=1e-16, gtol=1e-10, maxcor=30))
        print(f"{'':12s} my maximum {-s.fun:.8f}, above R by {-s.fun - r[0][3]:.2e}; shift coefficients mine {np.round((T @ s.x)[24:], 5)} R {np.round(p[24:], 5)}")
