"""Probe 04-mtram: the exact-data mtram likelihood in plain numpy/scipy.

l = sum_g log N(D z~; 0, I + g^2 11') + sum_i log{f(z/D) h'(y) / phi(z~)}, with
z = h(y|x), D = sqrt(1 + g^2) and z~ = qnorm(F(z/D)) (z~ = z, D = 1 for probit).
Usage: .venv/bin/python -I 04-mtram.py <outdir> <repo>/src
"""

import sys

sys.path.insert(0, sys.argv[2])
import numpy as np
from scipy.stats import logistic, norm

from mltpy import BernsteinBasis

d = np.genfromtxt(f"{sys.argv[1]}/ortho.csv", delimiter=",", names=True)
B, dB = BernsteinBasis(6, (d["y"].min(), d["y"].max())).evaluate_with_derivative(d["y"])
for row in open(f"{sys.argv[1]}/mtram.csv").read().splitlines()[1:]:
    f = row.replace('"', "").split(",")
    name, ll_r, th = f[0], float(f[1]), np.array(f[2:], float)
    g, sign = th[-1], -1.0 if name == "BoxCox" else 1.0
    z = B @ th[:7] + sign * d["age"] * th[7]
    lj = np.log(dB @ th[:7])
    if name == "BoxCox":
        v, extra = z, lj                      # density of z itself
        ll = 0.0
    else:
        D = np.sqrt(1 + g**2)
        zt = norm.ppf(logistic.cdf(z / D))
        v = D * zt
        # dv/dy = h'(y) f(z/D) / phi(zt), the chain rule for v = D qnorm(F(z/D))
        extra = lj + logistic.logpdf(z / D) - norm.logpdf(zt)
        ll = 0.0
    for k in np.unique(d["id"]):
        i = d["id"] == k
        m = int(i.sum())
        S = np.eye(m) + g**2
        ll += -0.5 * (m * np.log(2 * np.pi) + np.linalg.slogdet(S)[1]
                      + v[i] @ np.linalg.solve(S, v[i]))
    print(f"{name:<7s} numpy {ll + extra.sum():.9f}  R {ll_r:.9f}  "
          f"diff {ll + extra.sum() - ll_r:+.1e}")
