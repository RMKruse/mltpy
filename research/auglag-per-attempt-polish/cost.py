"""Wall time of auglag fits before and after the per-attempt polish (#228).

Usage (from the repo root; ``src`` of the tree under test on ``PYTHONPATH``):

    python research/auglag-per-attempt-polish/cost.py <out.json>

Cases, each in a fresh single-threaded subprocess, default ``OptimizerConfig``
(auglag, polish on, ``search_budget="auto"``, ``random_state="auto"``):

- the six ADR 0007 truncated cost designs (``truncated-search-default/cost.py``:
  intercept and shift, n = 100, 1,000, 10,000), which run K = 5 with seed 0;
- the ADR 0007 witness ``features_27_s1`` of the solver-mandatory corpus
  (K = 5, seed 0), where the polish reaches its iteration cap;
- an exponential shift fit with n = 10,000 (the sparse-support design family:
  seed 0, two normal covariates, order 6, untruncated, so K = 1).

Each case runs one untimed warm-up fit, then three timed fits; the record holds
every time, the polish calls and their time, the attempts, the failure
retries, the verdict, F = NLL / W and θ.
"""

import json
import os
import subprocess
import sys

CHILD = r"""
import json, sys, time, warnings
import numpy as np
import mltpy.optimizer as opt
from mltpy import MLT, OptimizerConfig
from mltpy.variables import CensoredData

case = sys.argv[1]
counts = {"polishes": 0, "polish_seconds": 0.0, "attempts": 0}
orig_polish, orig_loop = opt._polish_auglag, opt._restart_loop

def polish(*a, **k):
    t0 = time.perf_counter()
    try:
        return orig_polish(*a, **k)
    finally:
        counts["polishes"] += 1
        counts["polish_seconds"] += time.perf_counter() - t0

def loop(theta_init, config, perturb_fn, run_fn, *a, **k):
    def run(t):
        counts["attempts"] += 1
        return run_fn(t)
    return orig_loop(theta_init, config, perturb_fn, run, *a, **k)

opt._polish_auglag, opt._restart_loop = polish, loop

def truncated(design, n):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(n, 2)) * 0.5
    latent = 1 / (1 + np.exp(-(X[:, 0] + rng.logistic(size=n)) / 2))
    y = 0.05 + 0.9 * latent
    cd = CensoredData(exact=y.copy(), lower=y.copy(), upper=y.copy(),
                      trunc_lower=np.full(n, 0.01), trunc_upper=np.full(n, 0.99))
    model = MLT(order=4, support=(0.0, 1.0), optimizer_config=OptimizerConfig())
    model.fit(cd, X=(X if design == "shift" else None), offset=np.full(n, 0.3))
    return model.result_, n

def exponential(n):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 2))
    y = rng.exponential(scale=np.exp(-0.3 * X[:, 0] + 0.2 * X[:, 1]))
    model = MLT(order=6, support=(0.0, float(y.max()) * 1.01),
                base_distribution="exponential", optimizer_config=OptimizerConfig())
    model.fit(y, X)
    return model.result_, n

def witness(_n):
    sys.path[:0] = [sys.argv[2] + "/research/solver-mandatory-corpus"]
    import run as A
    row = next(r for r in A.manifest()["cases"] if r["name"] == "features_27_s1")
    c = A.build(row)
    kw = {k: c[k] for k in ("X", "censoring", "base_distribution", "weights",
                            "offset", "scaling") if c.get(k) is not None}
    r = opt.optimize(c["basis"], c["y"], config=OptimizerConfig(), **kw)
    w = c.get("weights")
    return r, float(c["y"].n if w is None else np.sum(w))

def run(n):
    if case.startswith("truncated"):
        _, design, _ = case.split("_")
        return truncated(design, n)
    if case == "exponential_shift_10000":
        return exponential(n)
    return witness(n)

size = int(case.rsplit("_", 1)[-1]) if case != "witness" else 0
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    try:
        run(50 if size else 0)  # warm-up
    except Exception:
        pass
    out = {"case": case, "seconds": []}
    for rep in range(3):
        for key in counts:
            counts[key] = 0 if key != "polish_seconds" else 0.0
        t0 = time.perf_counter()
        try:
            r, W = run(size)
        except Exception as exc:
            out["seconds"].append(time.perf_counter() - t0)
            out["error"] = repr(exc)[:300]
            continue
        out["seconds"].append(time.perf_counter() - t0)
        out.update(counts, converged=bool(r.converged),
                   verdict=r.verification["verdict"], n_restarts=r.n_restarts,
                   F=-r.log_likelihood / W, theta=[float(v) for v in r.theta],
                   search=list(r.search.statuses), message=r.solver_message[:300])
print(json.dumps(out))
"""

CASES = [
    f"truncated_{design}_{n}"
    for design in ("intercept", "shift")
    for n in (100, 1000, 10000)
] + ["witness", "exponential_shift_10000"]

if __name__ == "__main__":
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    rows = []
    for case in CASES:
        p = subprocess.run(
            [sys.executable, "-c", CHILD, case, root],
            capture_output=True,
            text=True,
            timeout=3600,
            env=env,
        )
        try:
            rec = json.loads(p.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            rec = {"case": case, "error": p.stderr[-500:]}
        rows.append(rec)
        short = {k: v for k, v in rec.items() if k not in ("theta", "message")}
        print(json.dumps(short), flush=True)
    with open(sys.argv[1], "w") as fh:
        json.dump(rows, fh, indent=1)
