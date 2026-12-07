"""#259: the separate lower basin on trunc_right seed 0.

    python basin_probe.py results/grid_*.jsonl > results/basin_probe.txt

F per unit weight along the segment from BFGS's verified θ to the Hessian
route's θ, then auglag, SLSQP and trust-constr restarted from the Hessian's θ
(K = 1, max_iter 20000).
"""

from __future__ import annotations

import json
import sys
from typing import Any

import measure as M
import numpy as np

from mltpy.likelihood import negative_log_likelihood
from mltpy.optimizer import OptimizerConfig, _optimize

NAME = "trunc_right_n1000_o4_s0_w0_t1_seed0"


def main() -> None:
    recs: dict[str, dict[str, Any]] = {}
    for p in sys.argv[1:]:
        for line in open(p):
            r = json.loads(line)
            if r.get("case") == NAME:
                recs[r["route"]] = r
    spec = next(s for s in M.grid() if s.name == NAME)
    case = M.make_design(spec)
    y = case["y"]

    def F(t: Any) -> float:
        v = negative_log_likelihood(
            t,
            case["basis"],
            y,
            case["X"],
            case["censoring"],
            base_distribution="laplace",
            gradient=False,
        )
        return float(v) / y.n

    th_h = np.array(recs["hess"]["theta"])
    th_b = np.array(recs["bfgs"]["theta"])
    print(NAME)
    for route in ("hess", "bfgs", "auglag", "slsqp"):
        print(f"  {route}: F {recs[route]['F']:.10f} {recs[route]['verdict']}")
    print("segment bfgs -> hess (t = 1 is hess):")
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        print(f"  t={t}: F={F(th_b + t * (th_h - th_b)):.6f}")
    print("restarts from the hess point:")
    for solver in ("auglag", "slsqp", "trust-constr"):
        try:
            r = _optimize(
                case["basis"],
                y,
                case["X"],
                case["censoring"],
                OptimizerConfig(
                    solver=solver, random_state=0, max_iter=20000, search_budget=1
                ),  # type: ignore[arg-type]
                "laplace",
                theta_start=th_h,
            )
            v = (r.verification or {}).get("verdict")
            print(f"  {solver}: F {-r.log_likelihood / y.n:.10f} {v}")
        except Exception as exc:  # recorded, not hidden
            print(f"  {solver}: raised {exc!r}"[:200])


if __name__ == "__main__":
    main()
