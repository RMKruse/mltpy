"""#279: how many profile intervals complete on kink fits (recorded, not gated).

The first two seeds of each shift stratum x censoring at n = 100 of the fresh
holdout (16 designs), with auglag and trust-constr, on whichever tree
``PYTHONPATH`` selects::

    PYTHONPATH=<tree>/src python profiles.py OUT.jsonl
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from typing import Any

import holdout
import numpy as np

from mltpy.model import ConditionalTransformationModel
from mltpy.optimizer import OptimizerConfig

K = holdout.P.K


def designs() -> list[Any]:
    for name, value in holdout.P.SEEDS["fresh"].items():
        setattr(K, name, value)
    picked: dict[tuple[str, str], list[Any]] = {}
    for spec in K.grid():
        if spec.n == 100 and K.stratum(spec) != "interaction":
            cell = picked.setdefault((K.stratum(spec), spec.censoring), [])
            if len(cell) < 2:
                cell.append(spec)
    return [spec for cell in picked.values() for spec in cell]


def main() -> None:
    with open(sys.argv[1], "w") as fh:
        for spec in designs():
            case = K.make_design(spec)
            for solver in ("auglag", "trust-constr"):
                model = ConditionalTransformationModel(
                    case["basis"],
                    censoring=case["censoring"],
                    base_distribution="laplace",
                    scaling=case.get("scaling"),
                    optimizer_config=OptimizerConfig(solver=solver, random_state=0),
                )
                rec: dict[str, Any] = {"case": spec.name, "solver": solver}
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(case["y"], X=case.get("X"), weights=case.get("weights"))
                    t0 = time.perf_counter()
                    try:
                        ci = model.confint(type="profile")
                        rec.update(
                            ci=ci.tolist(),
                            finite=int(np.isfinite(ci).sum()),
                            sides=int(ci.size),
                        )
                    except Exception as exc:  # recorded, not hidden
                        rec["raised"] = f"{type(exc).__name__}: {str(exc)[:160]}"
                    rec["time_s"] = time.perf_counter() - t0
                rec["verified"] = model.result_.converged
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print({k: v for k, v in rec.items() if k != "ci"}, flush=True)


if __name__ == "__main__":
    main()
