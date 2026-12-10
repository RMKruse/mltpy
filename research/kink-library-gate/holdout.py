"""#279: the library gate's kink certificate, development and judgement holdouts.

Pre-registered in ADR 0018. Designs, candidate capture and the checker's
judgement are #271's, through #274's ``research/kink-polish/holdout.py``
(imported, its seeds replaced):

- ``--seeds dev``: #274's development holdout (results examined freely);
- ``--seeds fresh``: the judgement holdout, seeds from 43 on: truncated
  {exact, right} x n {100, 1000} x seeds 43-57 (60); weighted truncated
  n = 1000 {exact, right} x seeds 43-47 (10); scaled and convex {exact, right,
  left} x n {100, 1000} x seeds 43-45 (18 + 18); interaction n {100, 1000} x
  seeds 43-48 (12). 118 designs x 3 solvers.

Each fit adds ``n_restarts`` (failure retries), ``distinct``
(``distinct_verified_objectives``), ``runner_up_gap`` and the returned point's
``certificate`` and ``cq``. For gate L2, ``held_lower`` is the checker's
judgement of every usable candidate more than 1e-6 per unit weight below a
``verified`` return. The same file runs on both trees.

Usage (single-threaded BLAS; the tree is chosen by ``PYTHONPATH``)::

    PYTHONPATH=<tree>/src python holdout.py --seeds fresh --smoke
    PYTHONPATH=<tree>/src python holdout.py --seeds fresh --out R.jsonl --shard i/4
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any  # heterogeneous JSON records

import mltpy._convergence as gate

if not hasattr(gate, "_laplace_exact_rows"):
    # #274's script imports this name for its sign-aligned diagnostic, which
    # #275 and #277 made redundant. The gate no longer has it.
    gate._laplace_exact_rows = None  # type: ignore[attr-defined]

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "kink_polish_holdout", ROOT / "research/kink-polish/holdout.py"
)
assert _spec is not None and _spec.loader is not None
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)

P.SEEDS["fresh"] = {
    "TRUNC_SEEDS": tuple(range(43, 58)),
    "TRUNC_W_SEEDS": tuple(range(43, 48)),
    "GRID_SEEDS": (43, 44, 45),
    "INTERACTION_SEEDS": tuple(range(43, 49)),
}

LAST: dict[str, Any] = {}
_optimize = P.K.optimize
_fit = P.fit


def optimize(*args: Any, **kwargs: Any) -> Any:
    LAST.clear()
    r = _optimize(*args, **kwargs)
    v = r.verification or {}
    LAST.update(
        n_restarts=int(r.n_restarts),
        distinct=None if r.search is None else r.search.distinct_verified_objectives,
        runner_up_gap=None if r.search is None else r.search.runner_up_gap,
        certificate=v.get("certificate"),
        cq=v.get("constraint_qualification"),
    )
    return r


def fit(case: dict[str, Any], solver: str, with_checker: bool) -> dict[str, Any]:
    LAST.clear()
    rec: dict[str, Any] = _fit(case, solver, with_checker)
    rec.update(LAST)
    if with_checker and rec.get("verdict") == "verified":
        rec["held_lower"] = _held_lower(case, rec["F"], rec["W"])
    return rec


def _held_lower(case: dict[str, Any], F: float, W: float) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for nll, cls, key in P.K.CALLS:
        if cls == 2 or nll / W >= F - 1e-6 or key not in P.K.POINTS:
            continue
        point = P.K.POINTS[key]
        sha = P.K._sha(point[1])
        if sha not in seen:
            out = P.K.judge(case, point)
            seen[sha] = {
                "F": nll / W,
                "library": point[0].get("verdict"),
                "accepted": out["accepted"],
                "kink": out["kink"],
            }
    return list(seen.values())


P.K.optimize = optimize
P.fit = fit

if __name__ == "__main__":
    P.main()
