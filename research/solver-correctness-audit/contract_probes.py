"""Contract checks: unsupported or invalid inputs must be rejected, per solver.

PYTHONPATH=src .venv/bin/python research/solver-correctness-audit/contract_probes.py
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from mltpy.basis import BernsteinBasis, InteractionBasis
from mltpy.optimizer import OptimizerConfig, optimize
from mltpy.variables import CensoredData, CensoringType

rng = np.random.default_rng(0)
x = rng.uniform(0, 1, (50, 1))
y = rng.uniform(0.05, 0.95, 50)
IB = InteractionBasis(BernsteinBasis(3, (0, 1)), BernsteinBasis(2, (0, 1)))
B = BernsteinBasis(3, (0, 1))
cd = CensoredData.right_censored(y, y > 0.8)

PROBES: dict[str, Callable[[Any], Any]] = {
    "interaction + right censoring": lambda s: optimize(
        IB, cd, x, CensoringType.RIGHT, OptimizerConfig(solver=s)
    ),
    "interaction + exponential + scaling": lambda s: optimize(
        IB,
        y,
        x,
        config=OptimizerConfig(solver=s),
        base_distribution="exponential",
        scaling=x,
    ),  # fmt: skip
    "interaction + fixed_params": lambda s: optimize(
        IB, y, x, config=OptimizerConfig(solver=s, fixed_params={0: 0.0})
    ),
    "inconsistent pins lower > upper": lambda s: optimize(
        B, y, x, config=OptimizerConfig(solver=s, lower=2.0, upper=-2.0, random_state=0)
    ),
    "pin contradicts lower": lambda s: optimize(
        B,
        y,
        x,
        config=OptimizerConfig(
            solver=s, lower=0.0, fixed_params={0: 1.0}, random_state=0
        ),
    ),  # fmt: skip
    "all-zero weights": lambda s: optimize(
        B, y, x, config=OptimizerConfig(solver=s), weights=np.zeros(50)
    ),
    "negative weight": lambda s: optimize(
        B, y, x, config=OptimizerConfig(solver=s), weights=np.r_[-1.0, np.ones(49)]
    ),
}


def main() -> None:
    out = []
    warnings.simplefilter("ignore")
    for name, f in PROBES.items():
        for s in ("auglag", "slsqp", "trust-constr"):
            try:
                r = f(s)
                rec = {"probe": name, "solver": s, "outcome": "returned",
                       "converged": bool(r.converged), "theta": r.theta.tolist(),
                       "message": r.solver_message[:160]}  # fmt: skip
            except Exception as e:  # the expected outcome for a contract check
                rec = {"probe": name, "solver": s,
                       "outcome": f"{type(e).__name__}: {str(e)[:200]}"}  # fmt: skip
            out.append(rec)
            print(f"{name:36s} {s:12s} {rec['outcome'][:90]} "
                  f"{rec.get('converged', '')} {np.round(rec.get('theta', []), 4).tolist()}")  # fmt: skip
    Path(__file__).with_name("contract.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
