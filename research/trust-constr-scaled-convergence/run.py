"""Gated reproduction of trust-constr non-convergence on scaled exponential
support rows (issue #189), on the pinned #174 audit harness.

Every fit goes through ``run_audit.fit`` (all restart attempts captured, each
checked by ``checker.check`` under the agreed #172 gates, 90 s cap) and is
re-gated at the case's common package-default anchor so every fit of a case
shares constraint scales.  One subprocess per case.

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
    export PYTHONPATH=src
    .venv/bin/python research/trust-constr-scaled-convergence/run.py --self-check
    .venv/bin/python research/trust-constr-scaled-convergence/run.py --all --jobs 6
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "research/solver-correctness-audit"))

import checker as ck  # noqa: E402
import common as C  # noqa: E402
import run_audit as R  # noqa: E402

type Record = dict[str, Any]
SEEDS = (0, 1, 2)
SPREAD = 6.0
# (label, solver, jacobian route, objective Hessian, restarts, start)
FITS: tuple[tuple[str, str, str, str, int, str], ...] = (
    ("tc_sparse_R0", "trust-constr", "sparse", "exact", 0, "default"),
    ("tc_sparse_R3", "trust-constr", "sparse", "exact", 3, "default"),
    ("tc_dense_R0", "trust-constr", "dense", "exact", 0, "default"),
    ("tc_sparse_bfgs_R0", "trust-constr", "sparse", "bfgs", 0, "default"),
    ("tc_sparse_spread_R0", "trust-constr", "sparse", "exact", 0, "spread"),
    ("auglag_R0", "auglag", "dense", "exact", 0, "default"),
    ("slsqp_R0", "slsqp", "dense", "exact", 0, "default"),
)
DENSE_MAX_N = 2000  # dense trust-constr above this is the resource contract's case


def cases() -> list[tuple[str, str, int, int]]:
    out = [("scaled", "zero", n, s) for n in (1000, 2000, 10000) for s in SEEDS]
    out += [("scaled", o, 1000, s) for o in ("pos", "neg", "varying") for s in SEEDS]
    out += [("linear", "zero", 1000, s) for s in SEEDS]
    return out


def _spread(anchor: np.ndarray, p: int) -> np.ndarray:
    t = np.array(anchor, dtype=float)
    t[:p] = t[0] + SPREAD * (t[:p] - t[0])
    return t


def one_fit(case: Record, anchor: np.ndarray, spec: tuple[str, ...]) -> Record:
    label, solver, jac, hess, restarts, start = spec
    p = case["basis"].order + 1
    n_theta = anchor.size
    if solver == "trust-constr" and jac == "dense" and case["n"] > DENSE_MAX_N:
        return {
            "fit": label,
            "outcome": "not run: dense support rows above n=2000 "
            "are the resource contract's (#185) case",
        }
    st = _spread(anchor, p) if start == "spread" else None
    with C.instrument_sqp(), C.trust_constr_route(jac, hess) as calls:
        rec = R.fit(
            case,
            solver,
            int(restarts),
            start=st,
            start_label="spread x6 diagnostic" if st is not None else "package default",
        )
    rec["fit"] = label
    rec["route"] = {"jacobian": jac, "objective_hessian": hess, "start": start}
    rec["trust_constr_calls"] = [
        {
            "status": int(c["result"].status),
            "nit": int(c["result"].nit),
            "message": str(c["result"].message)[:120],
            "optimality": float(c["result"].optimality),
            "constr_violation": float(c["result"].constr_violation),
            **C.mechanism_summary(c["log"], n_theta, p),
        }
        for c in calls
    ]
    if "theta" in rec:
        prob = ck.shift_problem(case, anchor)
        rec["final_common_anchor"] = ck.check(prob, np.asarray(rec["theta"]))
    return rec


def run_case(name: str) -> Record:
    rows, off, n, seed = _parse(name)
    case = C.design(rows, off, n, seed)
    anchor = R._anchor(case)
    data_hash = hashlib.sha256(
        b"".join(
            np.ascontiguousarray(a).tobytes()
            for a in (
                case["y"],
                case["X"],
                case["scaling"] if case["scaling"] is not None else np.zeros(0),
                case["offset"] if case["offset"] is not None else np.zeros(0),
            )
        )
    ).hexdigest()
    out: Record = {
        "case": name,
        "rows": rows,
        "offset": off,
        "n": n,
        "seed": seed,
        "order": C.ORDER,
        "support": list(case["basis"].support),
        "data_sha256": data_hash,
        "anchor": anchor.tolist(),
        "anchor_min_support_row": _min_row(case, anchor),
        "provenance": R.provenance(),
        "harness_sha256": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in (
                HERE / "run.py",
                HERE / "common.py",
                ROOT / "research/solver-correctness-audit/run_audit.py",
                ROOT / "research/solver-correctness-audit/checker.py",
            )
        },
        "fits": [],
    }
    for spec in FITS:
        t0 = time.perf_counter()
        try:
            rec = one_fit(case, anchor, spec)
        except Exception as exc:  # classified and kept, never hidden
            rec = {"fit": spec[0], "outcome": f"harness exception: {exc!r}"}
        rec["wall_s"] = time.perf_counter() - t0
        out["fits"].append(R._clean(rec))
    out["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    return out


def _min_row(case: Record, theta: np.ndarray) -> float:
    p = case["basis"].order + 1
    q = case["X"].shape[1]
    f = (
        np.exp(0.5 * case["scaling"] @ theta[p + q :])
        if case["scaling"] is not None
        else 1.0
    )
    off = case["offset"] if case["offset"] is not None else 0.0
    return float(np.min(theta[0] * f + case["X"] @ theta[p : p + q] + off))


def _parse(name: str) -> tuple[str, str, int, int]:
    rows, off, n, s = name.split("_")
    return rows, off, int(n[1:]), int(s[1:])


def self_check() -> Record:
    """Instrumentation must not change arithmetic: identical θ bits."""
    case = C.design("scaled", "zero", 1000, 0)
    import mltpy.optimizer as opt

    cfg = R.config_for(case, "trust-constr", 0)
    kw = {k: case[k] for k in R.SHIFT_KEYS if case.get(k) is not None}
    with C.trust_constr_route("sparse", "exact"):
        plain = opt.optimize(case["basis"], case["y"], config=cfg, **kw).theta
    with C.instrument_sqp() as log, C.trust_constr_route("sparse", "exact"):
        inst = opt.optimize(case["basis"], case["y"], config=cfg, **kw).theta
    same = bool(np.array_equal(plain, inst))
    rec = {"identical_theta_bits": same, "sqp_records": len(log)}
    if not same:
        raise RuntimeError(f"instrumentation changed the result: {rec}")
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--self-check", action="store_true")
    a = ap.parse_args()
    res = HERE / "results"
    res.mkdir(exist_ok=True)
    if a.self_check:
        (HERE / "self_check.json").write_text(json.dumps(self_check(), indent=1))
        return
    if a.case:
        out = run_case(a.case)
        (res / f"{a.case}.json").write_text(json.dumps(out, indent=1))
        return
    names = [f"{r}_{o}_n{n}_s{s}" for r, o, n, s in cases()]
    todo = [nm for nm in names if not (res / f"{nm}.json").exists()]

    def spawn(nm: str) -> tuple[str, int]:
        log = (res / f"{nm}.log").open("w")
        rc = subprocess.run(
            [sys.executable, __file__, "--case", nm],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode
        return nm, rc

    with ThreadPoolExecutor(a.jobs) as ex:
        for nm, rc in ex.map(spawn, todo):
            print(nm, "rc", rc, flush=True)


if __name__ == "__main__":
    main()
