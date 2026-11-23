"""Why does auglag fail on the witness? Attempts, outer cap and start (#224).

Usage (from the repo root, single-threaded BLAS):

    PYTHONPATH=src python research/truncated-search-default/witness_starts.py

1. Logs every auglag attempt of the default K = 1 fit (``search_budget=1``,
   seed 0): raw message, outer iterations, primal violation, gate verdict.
2. Refits with R mlt's outer cap (``mltoptim()`` passes ``itmax = 1000``).
3. Fits each solver once (no restarts) from the package start and from R's
   data-driven start (``mlt_start.r_start``).
Writes ``results/witness_starts.json``, or the path given as the only argument
(#234: ``results/234/witness_starts.json``).
"""

import json
import sys
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "solver-mandatory-corpus"))
sys.path.insert(0, str(HERE))
import run as A  # noqa: E402
from mlt_start import r_start  # noqa: E402

import mltpy.optimizer as opt  # noqa: E402
from mltpy.optimizer import OptimizerConfig  # noqa: E402

KEYS = ("X", "censoring", "base_distribution", "weights", "offset", "scaling")
row = next(r for r in A.manifest()["cases"] if r["name"] == "features_27_s1")
case = A.build(row)
kw = {k: case[k] for k in KEYS if case.get(k) is not None}
prob = A.problem(case, A.anchor_for(case))
out: dict = {}


def fit(config, theta_start=None):
    rec: dict = {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = opt._optimize(
                case["basis"], case["y"], config=config, theta_start=theta_start, **kw
            )
        rec.update(
            F=-r.log_likelihood / prob.W,
            converged=bool(r.converged),
            oracle=A.checked(prob, r.theta)["verdict"],
            n_outer_iter=r.n_outer_iter,
            n_restarts=r.n_restarts,
            message=r.solver_message[:300],
        )
    except Exception as exc:  # recorded, not hidden
        rec["error"] = repr(exc)[:200]
    return rec


# 1. auglag attempts of the default single-start fit.
attempts = []
loop = opt._restart_loop


def logged(theta_init, config, perturb_fn, run_fn, success_fn, nll_fn, **kwargs):
    check = kwargs["verification_fn"]

    def verification_fn(res):
        ev = check(res)
        attempts.append(
            dict(
                message=str(res.message)[:120],
                n_outer_iter=res.n_outer_iter,
                rho_final=res.rho_final,
                kkt_residual=res.kkt_residual,
                verdict=ev.get("verdict"),
                reason=ev.get("reason"),
                primal_violation=ev.get("primal_violation"),
            )
        )
        return ev

    kwargs["verification_fn"] = verification_fn
    return loop(theta_init, config, perturb_fn, run_fn, success_fn, nll_fn, **kwargs)


opt._restart_loop = logged
out["auglag_default_k1"] = fit(OptimizerConfig(solver="auglag", search_budget=1, random_state=0))
opt._restart_loop = loop
out["auglag_default_k1"]["attempts"] = attempts

# 2. R mlt's outer cap.
opts = replace(opt._fit_auglag_options(OptimizerConfig()), max_outer_iter=1000)
out["auglag_itmax1000_k1"] = fit(
    OptimizerConfig(solver="auglag", search_budget=1, random_state=0, auglag_options=opts)
)

# 3. Package start vs R's start, one attempt each.
starts = {"package": None, "r_start": r_start(case)}
out["r_start_theta"] = starts["r_start"].tolist()
for label, start in starts.items():
    for solver in ("auglag", "trust-constr", "slsqp"):
        cfg = OptimizerConfig(solver=solver, search_budget=1, random_state=0, max_restarts=0)
        out[f"{label}_{solver}"] = fit(cfg, None if start is None else np.array(start))

print(json.dumps({k: v for k, v in out.items() if k != "r_start_theta"}, indent=1))
dest = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "witness_starts.json"
dest.write_text(json.dumps(out, indent=1))
