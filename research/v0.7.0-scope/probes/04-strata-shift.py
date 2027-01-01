"""Probe 04-strata-shift: mltpy has no layout [vec(Theta) | beta].

Usage: .venv/bin/python -I 04-strata-shift.py <outdir> <repo>/src
"""

import sys

sys.path.insert(0, sys.argv[2])
import numpy as np
from scipy.optimize import LinearConstraint, minimize

from mltpy import BernsteinBasis, BoxCox, OneHotBasis, OptimizerConfig

d = np.genfromtxt(f"{sys.argv[1]}/strata.csv", delimiter=",", names=True)
t, s = d["time"], d["s"]
Z = np.column_stack([d["age"], d["pnodes"]])
cfg = OptimizerConfig(random_state=0)
su = (float(t.min()), float(t.max()))
m = BoxCox(support=su, interacting=OneHotBasis(2), optimizer_config=cfg).fit(t, X=s)
print("y | s ~ 1            mltpy", f"{m.result_.log_likelihood:.9f}")
try:
    BoxCox(support=su, interacting=OneHotBasis(2), optimizer_config=cfg).fit(
        t, X=np.column_stack([s, Z]))
    print("y | s ~ age + pnodes: fitted")
except Exception as exc:
    print("y | s ~ age + pnodes ->", type(exc).__name__, str(exc)[:120])

# scratch fit of the missing model, exact data, normal base
A, dA = BernsteinBasis(6, su).evaluate_with_derivative(t)
O = np.eye(2)[s.astype(int)]
c = Z.mean(0), Z.std(0)
kr = lambda M: (M[:, :, None] * O[:, None, :]).reshape(t.size, -1)
H = np.hstack([kr(A), (Z - c[0]) / c[1]])
dH = np.hstack([kr(dA), np.zeros_like(Z)]) * (su[1] - su[0])
G = np.hstack([np.kron(np.diff(np.eye(7), axis=0), np.eye(2)), np.zeros((12, 2))])
n = t.size


def fg(th):
    h, dh = H @ th, dH @ th
    if dh.min() <= 0:
        return np.inf, np.zeros_like(th)
    return (h @ h / 2 - np.log(dh).sum()) / n, (H.T @ h - dH.T @ (1 / dh)) / n


r = minimize(fg, np.r_[np.repeat(np.linspace(-2, 2, 7), 2), 0, 0], jac=True,
             hess=lambda th: (H.T @ H + (dH / (dH @ th)[:, None] ** 2).T @ dH) / n,
             method="trust-constr", constraints=[LinearConstraint(G, 0, np.inf)],
             options=dict(gtol=1e-11, xtol=1e-13, maxiter=3000,
                          initial_barrier_parameter=1e-6))
ll = -r.fun * n - n * np.log(2 * np.pi) / 2 - n * np.log(su[1] - su[0])
print("y | s ~ age + pnodes scratch", f"{ll:.9f}", " beta (R sign)", -r.x[-2:] / c[1])
