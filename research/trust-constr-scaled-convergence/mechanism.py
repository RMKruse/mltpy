"""One-factor mechanism probes for issue #189 (n = 1,000, dataset seeds 0–2).

Each variant changes exactly one factor of the production trust-constr call
(through ``mltpy.optimizer.optimize``, ``max_restarts=0``, ``random_state=0``)
and records SciPy's merit-function diagnostics via ``common.instrument_sqp``.
Every returned θ is checked by ``checker.check`` at the package-default anchor.

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    export PYTHONPATH=src
    .venv/bin/python research/trust-constr-scaled-convergence/mechanism.py
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import NonlinearConstraint

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "research/solver-correctness-audit"))

import checker as ck  # noqa: E402
import common as C  # noqa: E402
import run_audit as R  # noqa: E402

import mltpy.optimizer as opt  # noqa: E402

type Record = dict[str, Any]
BASE: Record = {
    "rows": "scaled",
    "offset": "zero",
    "jac": "sparse",
    "hess": "exact",
    "con_hess": "analytic",
    "barrier": "tol",
    "lift": 0.0,
    "spread": 1.0,
}
VARIANTS: list[Record] = [
    {},
    {"rows": "linear"},
    {"jac": "dense"},
    {"hess": "bfgs"},
    {"con_hess": "zero"},
    {"barrier": "default"},
    *({"lift": v} for v in (1e-4, 1e-2, 0.3, 1.0, 3.0)),
    {"rows": "linear", "lift": 1.0},
    *({"spread": v} for v in (3.0, 6.0, 12.0)),
    {"spread": 6.0, "lift": 3.0},
    {"spread": 6.0, "hess": "bfgs"},
    *({"offset": o} for o in ("pos", "neg", "varying")),
    *({"offset": o, "rows": "linear"} for o in ("pos", "neg", "varying")),
    *({"offset": o, "spread": 6.0} for o in ("neg", "varying")),
]


def run(v: Record, seed: int) -> Record:
    s = {**BASE, **v}
    case = C.design(s["rows"], s["offset"], 1000, seed)
    anchor = R._anchor(case)
    p = case["basis"].order + 1
    orig_init, orig_min = opt._initial_theta, opt.minimize

    def init(*a: Any, **k: Any) -> np.ndarray:
        t = np.array(orig_init(*a, **k))
        t[:p] = t[0] + s["spread"] * (t[:p] - t[0]) + s["lift"]
        return t

    def spy(fun: Any, x0: Any, **kw: Any) -> Any:
        kw = dict(kw)
        o = dict(kw["options"])
        if s["barrier"] == "default":
            o.pop("initial_barrier_parameter", None)
        if s["con_hess"] == "zero":
            kw["constraints"] = [
                NonlinearConstraint(
                    c.fun,
                    c.lb,
                    c.ub,
                    jac=c.jac,
                    hess=lambda x, _v: np.zeros((x.size, x.size)),
                )
                if isinstance(c, NonlinearConstraint)
                else c
                for c in kw["constraints"]
            ]
        kw["options"] = o
        return orig_min(fun, x0, **kw)

    cfg = R.config_for(case, "trust-constr", 0)
    kw = {k: case[k] for k in R.SHIFT_KEYS if case.get(k) is not None}
    opt._initial_theta, opt.minimize = init, spy
    try:
        with (
            warnings.catch_warnings(),
            C.instrument_sqp(),
            C.trust_constr_route(s["jac"], s["hess"]) as calls,
        ):
            warnings.simplefilter("ignore")
            t0 = time.perf_counter()
            res = opt.optimize(case["basis"], case["y"], config=cfg, **kw)
            el = time.perf_counter() - t0
    finally:
        opt._initial_theta, opt.minimize = orig_init, orig_min
    chk = ck.check(ck.shift_problem(case, anchor), res.theta)
    c = calls[0]
    return {
        **s,
        "seed": seed,
        "elapsed_s": el,
        "converged": bool(res.converged),
        "status": int(c["result"].status),
        "message": str(c["result"].message)[:80],
        "F_ind": chk.get("F_ind"),
        "verdict": chk["verdict"],
        "stationarity": chk.get("stationarity"),
        "primal_viol": chk.get("primal_viol"),
        **C.mechanism_summary(c["log"], anchor.size, p),
    }


def main() -> None:
    out = {"provenance": R.provenance(), "base": BASE, "records": []}
    for seed in (0, 1, 2):
        for v in VARIANTS:
            rec = run(v, seed)
            out["records"].append(R._clean(rec))
            print(
                json.dumps(
                    {
                        k: rec[k]
                        for k in (
                            "seed",
                            "rows",
                            "offset",
                            "jac",
                            "hess",
                            "con_hess",
                            "barrier",
                            "lift",
                            "spread",
                            "verdict",
                            "converged",
                            "F_ind",
                            "max_penalty",
                            "raw_rejected",
                            "sqp_iterations",
                        )
                    }
                ),
                flush=True,
            )
    (HERE / "mechanism.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
