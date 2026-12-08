"""#274: bit-identity of every non-kink fit on #180's and #255's corpora.

ADR 0008, amendment of 2026-12-08, gate P3: non-kink fits are bit-identical in
θ and the full candidate sequence. This script fits, on whichever tree
``PYTHONPATH`` selects,

- ``shift``: every case of #180's solver corpus (``research/solver-mandatory-
  corpus``, 302 cases), with auglag, SLSQP and trust-constr;
- ``interaction``: #255's 192 interaction configurations (8 cells × scaled ×
  weighted × 6 bases, ``research/interaction-trust-constr-hessian``), with the
  same three solvers,

each at library defaults with ``random_state=0``. Each record holds the
returned θ's SHA-1, F, the verdict, the raise if any, and the full candidate
sequence: every ``_candidate_rank`` call as (θ SHA-1, NLL bits, class), with
its point through ``_verify_point``. ``kink_fit`` marks a Laplace fit with a
positive-weight exact row, where the change is meant to act.

Usage (single-threaded BLAS; ``compare_identity.py`` diffs two runs)::

    PYTHONPATH=<tree>/src python identity.py shift OUT.jsonl --shard i/4
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any  # heterogeneous JSON records

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research/solver-mandatory-corpus"))
import run as A  # noqa: E402

import mltpy.optimizer as opt  # noqa: E402
from mltpy.basis import BernsteinBasis, InteractionBasis  # noqa: E402
from mltpy.optimizer import OptimizerConfig, optimize  # noqa: E402
from mltpy.variables import CensoredData, CensoringType  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "fit_baseline", ROOT / "research/fit-phase-baseline/harness.py"
)
assert _spec is not None and _spec.loader is not None
baseline = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = baseline
_spec.loader.exec_module(baseline)

SOLVERS = ("auglag", "slsqp", "trust-constr")
KEYS = ("X", "censoring", "base_distribution", "weights", "offset", "scaling")
DISTS = (
    "normal",
    "logistic",
    "min_extreme_value",
    "max_extreme_value",
    "cauchy",
    "laplace",
)
CELLS = (
    (3, 1, 250),
    (3, 1, 1000),
    (3, 1, 4000),
    (4, 2, 1000),
    (6, 3, 250),
    (6, 3, 1000),
    (6, 3, 2000),
    (6, 3, 10000),
)

# ---------------------------------------------------------------------------
# Candidate capture
# ---------------------------------------------------------------------------

POINTS: dict[int, tuple[Any, ...]] = {}
CALLS: list[tuple[float, int, int]] = []
_orig_verify_point = opt._verify_point
_orig_rank = opt._candidate_rank


def _verify_point(theta: Any, objective: Any, cm: Any, anchor: Any, W: Any, **k: Any):
    ev = _orig_verify_point(theta, objective, cm, anchor, W, **k)
    POINTS[id(ev)] = (ev, np.array(theta, dtype=np.float64))
    return ev


def _rank(nll: float, evidence: Any) -> tuple[int, float]:
    r = _orig_rank(nll, evidence)
    CALLS.append((float(nll), int(r[0]), id(evidence)))
    return r


opt._verify_point = _verify_point
opt._candidate_rank = _rank


def _sha(theta: Any) -> str:
    return hashlib.sha1(np.ascontiguousarray(theta, np.float64).tobytes()).hexdigest()[
        :16
    ]


# ---------------------------------------------------------------------------
# Corpora
# ---------------------------------------------------------------------------


def shift_cases() -> list[tuple[str, Any]]:
    return [(row["name"], row) for row in A.manifest()["cases"]]


def build_shift(row: Any) -> dict[str, Any]:
    case = A.build(row)
    kw = {k: case[k] for k in KEYS if case.get(k) is not None}
    return {"basis": case["basis"], "y": case["y"], **kw}


def interaction_cases() -> list[tuple[str, Any]]:
    out = []
    for oy, ox, n in CELLS:
        for scaled in (False, True):
            for weighted in (False, True):
                for dist in DISTS:
                    name = f"ia_{oy}x{ox}_n{n}_s{int(scaled)}_w{int(weighted)}_{dist}"
                    out.append((name, (oy, ox, n, scaled, weighted, dist)))
    return out


def build_interaction(key: Any) -> dict[str, Any]:
    oy, ox, n, scaled, weighted, dist = key
    y, X = baseline._ia_data(n)
    w = (
        np.random.default_rng(1000 + n).integers(0, 4, n).astype(np.float64)
        if weighted
        else None
    )
    return {
        "basis": InteractionBasis(
            y_basis=BernsteinBasis(order=oy, support=(-4.0, 4.0)),
            x_basis=BernsteinBasis(order=ox, support=(-1.0, 1.0)),
        ),
        "y": y,
        "X": X,
        "scaling": baseline._cov(n, 1, 41) if scaled else None,
        "weights": w,
        "censoring": CensoringType.NONE,
        "base_distribution": dist,
    }


def kink_fit(case: dict[str, Any]) -> bool:
    """A Laplace fit with a positive-weight exact row (GLOSSARY.md)."""
    if case.get("base_distribution") != "laplace":
        return False
    y = case["y"]
    exact = y.exact if isinstance(y, CensoredData) else np.asarray(y, float)
    keep = np.isfinite(exact)
    w = case.get("weights")
    if w is not None:
        keep &= np.asarray(w) > 0
    return bool(np.any(keep))


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


def fit(name: str, case: dict[str, Any], solver: str) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "case": name,
        "solver": solver,
        "link": case.get("base_distribution", "normal"),
        "kink_fit": kink_fit(case),
    }
    POINTS.clear()
    CALLS.clear()
    gc.collect()
    t0 = time.perf_counter()
    kw = {k: v for k, v in case.items() if k not in ("basis", "y")}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = optimize(
                case["basis"],
                case["y"],
                config=OptimizerConfig(solver=solver, random_state=0),  # type: ignore[arg-type]
                **kw,
            )
        rec["raised"] = None
    except Exception as exc:  # recorded, not hidden
        rec["raised"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        rec["traceback_tail"] = traceback.format_exc()[-400:]
    rec["time_s"] = time.perf_counter() - t0
    rec["candidates"] = [
        [
            _sha(POINTS[key][1]) if key in POINTS else None,
            float(nll).hex(),
            cls,
        ]
        for nll, cls, key in CALLS
    ]
    if rec["raised"] is None:
        theta = np.asarray(r.theta, dtype=np.float64)
        rec.update(
            sha=_sha(theta),
            ll=float(r.log_likelihood).hex(),
            verdict=(r.verification or {}).get("verdict"),
            solver_used=r.solver,
        )
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("corpus", choices=("shift", "interaction"))
    ap.add_argument("out")
    ap.add_argument("--shard", default="0/1")
    args = ap.parse_args()
    i, k = (int(v) for v in args.shard.split("/"))
    cases = shift_cases() if args.corpus == "shift" else interaction_cases()
    build = build_shift if args.corpus == "shift" else build_interaction
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        fh.write(json.dumps({"corpus": args.corpus, "shard": args.shard}) + "\n")
        for j, (name, spec) in enumerate(cases):
            if j % k != i:
                continue
            case = build(spec)
            for solver in SOLVERS:
                rec = fit(name, case, solver)
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(
                    f"{name:60s} {solver:12s} {rec.get('raised') or rec.get('verdict')}"
                    f" t={rec['time_s']:.2f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
