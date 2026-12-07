"""#264: #255's 192 interaction configurations on SLSQP, one tree.

Usage (single-threaded BLAS, from the repository root):

    PYTHONPATH=<tree>/src python research/slsqp-polish-gap/grid.py \\
        --routes library --out research/slsqp-polish-gap/results/grid_<label>.jsonl

A thin wrapper around ``research/interaction-trust-constr-hessian/measure.py``
(#255, #258): the same cells, data, checker and records, with two changes.
Every model is fitted with ``OptimizerConfig(solver="slsqp", random_state=0)``,
and each attempt's active-set polish is logged as an event next to the SLSQP
refinement. The record's ``polish_*`` fields are measure.py's diagnostic: ADR
0008's polish run from the returned θ after the fit, outside its timing.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any  # heterogeneous JSON records

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "grid_measure", ROOT / "research/interaction-trust-constr-hessian/measure.py"
)
assert spec is not None and spec.loader is not None
M = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = M
spec.loader.exec_module(M)

from mltpy import optimizer  # noqa: E402
from mltpy.basis import BernsteinBasis, InteractionBasis  # noqa: E402
from mltpy.model import ConditionalTransformationModel  # noqa: E402
from mltpy.optimizer import OptimizerConfig  # noqa: E402

SOLVER = "slsqp"


def make_model(d: dict[str, Any], dist: str, solver: str) -> ConditionalTransformationModel:
    # measure.py asks for auglag or trust-constr; every fit here is SLSQP.
    ib = InteractionBasis(
        y_basis=BernsteinBasis(order=d["oy"], support=M.Y_SUPPORT),
        x_basis=BernsteinBasis(order=d["ox"], support=M.X_SUPPORT),
    )
    return ConditionalTransformationModel(
        basis=ib,
        base_distribution=dist,  # type: ignore[arg-type]
        scaling=d["Xs"],
        optimizer_config=OptimizerConfig(solver=SOLVER, random_state=0),
    )


_orig_polish_attempt = optimizer._polish_scipy_attempt


def _polish_attempt(result: Any, *a: Any, **k: Any) -> Any:
    out = _orig_polish_attempt(result, *a, **k)
    rec: dict[str, Any] = {
        "event": "active_set_polish",
        "raw_success": bool(result.success),
        "raw_status": int(getattr(result, "status", -1)),
        "accepted": out is not result,
    }
    if out is not result:
        rec["dtheta"] = float(np.max(np.abs(np.asarray(out.x) - np.asarray(result.x))))
    M.EVENTS.append(rec)
    return out


# measure.py's own model (auglag or trust-constr), for witness.py's reference.
reference_model = M.make_model
M.make_model = make_model
optimizer._polish_scipy_attempt = _polish_attempt

if __name__ == "__main__":
    M.main()
