"""Time and peak memory of the default truncated fit, before and after #239.

Usage (single-threaded BLAS, from the repo root):

    python research/truncated-data-driven-start/cost.py <base_src> <branch_src> <out.json>

ADR 0007's cost designs: the witness generator (two-sided truncation at
``[0.01, 0.99]``, offset 0.3, normal link, order 4) with an intercept only or
a shift on two covariates, at n = 100, 1,000 and 10,000, for every solver at
the default (K = 5, seed 0). Each (tree, design, n, solver) runs in a fresh
subprocess: one untimed warm-up fit on n = 50, then one fit whose wall-clock
time and tracemalloc peak (Python and NumPy allocations) are recorded. The
two trees alternate per cell so drift on the machine hits both alike.
"""

import json
import os
import subprocess
import sys

CHILD = r"""
import json, sys, time, tracemalloc, warnings
import numpy as np
from mltpy import MLT
from mltpy.variables import CensoredData

design, n, solver = sys.argv[1], int(sys.argv[2]), sys.argv[3]

def data(n):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(n, 2)) * 0.5
    latent = 1 / (1 + np.exp(-(X[:, 0] + rng.logistic(size=n)) / 2))
    y = 0.05 + 0.9 * latent
    cd = CensoredData(exact=y.copy(), lower=y.copy(), upper=y.copy(),
                      trunc_lower=np.full(n, 0.01), trunc_upper=np.full(n, 0.99))
    return cd, (X if design == "shift" else None), np.full(n, 0.3)

def fit(n):
    from mltpy import OptimizerConfig
    cd, X, off = data(n)
    m = MLT(order=4, support=(0.0, 1.0),
            optimizer_config=OptimizerConfig(solver=solver))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(cd, X=X, offset=off)
    return m

fit(50)
tracemalloc.start()
t0 = time.perf_counter()
try:
    m = fit(n)
    r = m.result_
    out = dict(converged=bool(r.converged), F=-r.log_likelihood / n,
               budget=r.search.budget, radii=list(r.search.radii),
               n_restarts=r.n_restarts)
except Exception as e:
    out = dict(error=repr(e)[:120])
out["seconds"] = time.perf_counter() - t0
out["peak_mib"] = tracemalloc.get_traced_memory()[1] / 2**20
print(json.dumps(out))
"""

trees = {"before": sys.argv[1], "after": sys.argv[2]}
env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
rows = []
for design in ("intercept", "shift"):
    for n in (100, 1000, 10000):
        for solver in ("auglag", "slsqp", "trust-constr"):
            for tree, src in trees.items():
                p = subprocess.run(
                    [sys.executable, "-c", CHILD, design, str(n), solver],
                    capture_output=True,
                    text=True,
                    timeout=3600,
                    env=dict(env, PYTHONPATH=src),
                )
                rec = dict(tree=tree, design=design, n=n, solver=solver)
                try:
                    rec.update(json.loads(p.stdout.strip().splitlines()[-1]))
                except (IndexError, json.JSONDecodeError):
                    rec["error"] = p.stderr[-300:]
                rows.append(rec)
                print(json.dumps(rec), flush=True)
with open(sys.argv[3], "w") as fh:
    json.dump(rows, fh, indent=1)
