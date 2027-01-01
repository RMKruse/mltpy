"""Probe 04-refits: can mltpy reproduce trtf's per-observation refits, and how fast?

Usage: .venv/bin/python -I 04-refits.py <outdir> <repo>/src
"""

import sys
import time

sys.path.insert(0, sys.argv[2])
import numpy as np

from mltpy import BoxCox, OptimizerConfig

O = sys.argv[1]
y = np.genfromtxt(f"{O}/refit_y.csv", skip_header=1)
W = np.genfromtxt(f"{O}/refit_w.csv", delimiter=",", skip_header=1)
C = np.genfromtxt(f"{O}/refit_cf.csv", delimiter=",", skip_header=1)
su = (float(y.min()), float(y.max()))
for solver in ("auglag", "slsqp", "trust-constr"):
    t0, dl, ok = time.perf_counter(), [], 0
    for i in range(W.shape[1]):
        m = BoxCox(support=su, optimizer_config=OptimizerConfig(
            random_state=0, solver=solver)).fit(y, weights=W[:, i])
        dl.append(m.result_.log_likelihood - C[i, 0])
        ok += m.result_.converged
    s = (time.perf_counter() - t0) / W.shape[1]
    print(f"{solver:<13s} verified {ok}/20  weighted logLik mltpy - R: "
          f"min {min(dl):+.1e} max {max(dl):+.1e}   {1e3 * s:.0f} ms per refit")
t0 = time.perf_counter()
m = BoxCox(support=su, optimizer_config=OptimizerConfig(random_state=0)).fit(y)
S = m.estfun()
print("score matrix for tree splits:", S.shape, " max|colsum|", f"{abs(S.sum(0)).max():.1e}")
