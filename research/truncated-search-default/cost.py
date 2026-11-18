"""Time and peak memory of K = 1 vs K = 5 on truncated designs (#209).

Each (design, n, solver, K) runs in a fresh subprocess; peak memory is the
tracemalloc peak of the fit (Python + NumPy allocations), time is wall-clock
of one fit after an untimed warm-up fit on n = 50.
"""

import json
import subprocess
import sys

CHILD = r"""
import json, sys, time, tracemalloc, warnings
import numpy as np
from mltpy import MLT, OptimizerConfig
from mltpy.variables import CensoredData

design, n, solver, K = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])

def data(n):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(n, 2)) * 0.5
    latent = 1 / (1 + np.exp(-(X[:, 0] + rng.logistic(size=n)) / 2))
    y = 0.05 + 0.9 * latent
    cd = CensoredData(exact=y.copy(), lower=y.copy(), upper=y.copy(),
                      trunc_lower=np.full(n, 0.01), trunc_upper=np.full(n, 0.99))
    return cd, (X if design == "shift" else None), np.full(n, 0.3)

def fit(n):
    cd, X, off = data(n)
    m = MLT(order=4, support=(0.0, 1.0),
            optimizer_config=OptimizerConfig(solver=solver, search_budget=K))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit(cd, X=X, offset=off)
    return m

fit(50)
tracemalloc.start()
t0 = time.perf_counter()
try:
    m = fit(n)
    out = dict(converged=bool(m.result_.converged), F=-m.result_.log_likelihood / n)
except Exception as e:
    out = dict(error=repr(e)[:120])
out["seconds"] = time.perf_counter() - t0
out["peak_mib"] = tracemalloc.get_traced_memory()[1] / 2**20
print(json.dumps(out))
"""

rows = []
for design in ("intercept", "shift"):
    for n in (100, 1000, 10000):
        for solver in ("auglag", "slsqp", "trust-constr"):
            for K in (1, 5):
                p = subprocess.run(
                    [sys.executable, "-c", CHILD, design, str(n), solver, str(K)],
                    capture_output=True,
                    text=True,
                    timeout=3600,
                )
                rec = dict(design=design, n=n, solver=solver, K=K)
                try:
                    rec.update(json.loads(p.stdout.strip().splitlines()[-1]))
                except (IndexError, json.JSONDecodeError):
                    rec["error"] = p.stderr[-300:]
                rows.append(rec)
                print(json.dumps(rec), flush=True)
json.dump(rows, open(sys.argv[1], "w"), indent=1)
