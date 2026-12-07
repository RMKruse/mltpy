"""#267: every candidate the restart ranking scores on Laplace kink fits.

Reuses #265's holdout designs (``research/laplace-kink-trust-constr-bfgs/``)
and #259's fit loop. Route ``hess`` is the library's trust-constr as it
stands; ``auglag`` and ``slsqp`` run at library defaults (``random_state=0``).
Every call of ``_candidate_rank`` is logged as (NLL per unit weight, class,
reason): class 0 is verified, 1 finite and feasible but unverified, 2
unusable. That covers the restart loop's attempts and every polish or SLSQP
refinement comparison, so the lowest class < 2 entry is the lowest usable
point the search held.

Usage (single-threaded BLAS, from the repository root)::

    python research/laplace-kink-ranking/candidates.py --out results/c.jsonl --shard i/k
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any  # heterogeneous JSON records

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "kink_measure", ROOT / "research/laplace-kink-trust-constr-bfgs/measure.py"
)
assert _spec is not None and _spec.loader is not None
H = importlib.util.module_from_spec(_spec)  # #265 designs; imports #259's harness
_spec.loader.exec_module(H)

import mltpy.optimizer as opt  # noqa: E402

ROUTES = ("hess", "auglag", "slsqp")
CALLS: list[tuple[Any, ...]] = []
_orig_rank = opt._candidate_rank


def _rank(nll: float, evidence: Any) -> tuple[int, float]:
    r = _orig_rank(nll, evidence)
    CALLS.append((float(nll), int(r[0]), str(evidence.get("reason"))[:120]))
    return r


opt._candidate_rank = _rank


def weight_sum(case: dict[str, Any]) -> float:
    y = case["y"]
    w = case.get("weights")
    n = y.n if hasattr(y, "n") else len(y)
    return float(n if w is None else np.sum(w))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()
    i, k = (int(v) for v in args.shard.split("/"))
    with open(args.out, "w") as fh:
        for j, case in enumerate(H.all_designs()):
            if j % k != i:
                continue
            for route in ROUTES:
                CALLS.clear()
                rec = H.M.fit(case, route)
                W = weight_sum(case)
                keys = (
                    "case", "group", "route", "n", "scaled", "truncated",
                    "censoring", "raised", "time_s", "F", "verdict",
                    "converged", "n_restarts", "budget", "statuses",
                )  # fmt: skip
                out = {key: rec.get(key) for key in keys}
                checker = rec.get("checker") or {}
                out["on_kink"] = checker.get("on_kink")
                out["accepted"] = checker.get("accepted")
                out["W"] = W
                out["calls"] = [(nll / W, c, why) for nll, c, why in CALLS]
                fh.write(json.dumps(out, default=str) + "\n")
                fh.flush()


if __name__ == "__main__":
    main()
