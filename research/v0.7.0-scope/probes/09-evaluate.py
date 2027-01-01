"""Fit the 09 corpus with mltpy and judge every point, mltpy's and R's, by one check.

    python 09-evaluate.py <data dir> <out.json> <R json> [<R json> ...]

The check is the library gate itself (``mltpy._convergence.verify``), called
through the fit's own problem, so R's and mltpy's points meet the same rows,
likelihood and thresholds. The problem is stashed by wrapping ``build``; the
library is not changed. Records per point: NLL, primal violation, the gate's
verdict, the residuals at each activity threshold.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
import warnings
from typing import Any  # heterogeneous JSON records

import numpy as np

import mltpy
from mltpy import (CensoredData, CensoringType, ConditionalTransformationModel, InteractionBasis,
                   OptimizerConfig)
from mltpy import optimizer as opt
from mltpy.basis import BernsteinBasis, OneHotBasis

STASH: list[Any] = []


def stash(cls: Any) -> None:
    raw = cls.build.__func__

    def build(c: Any, *a: Any, **k: Any) -> Any:
        p = raw(c, *a, **k)
        STASH.append(p)
        return p

    cls.build = classmethod(build)


stash(opt._ShiftProblem)
stash(opt._InteractionProblem)


def make(s: dict[str, Any], solver: str) -> tuple[ConditionalTransformationModel, tuple[Any, ...]]:
    y = np.array(s["y"], float)
    basis: Any = BernsteinBasis(order=s["order_y"], support=tuple(s["y_support"]))
    X = np.array(s["X"], float) if s.get("X") else None
    if s["xbasis"] is not None:
        xb: Any = (OneHotBasis(s["K"]) if s["xbasis"] == "onehot"
                   else BernsteinBasis(order=s["order_x"], support=tuple(s["x_support"])))
        basis, X = InteractionBasis(basis, xb), np.array(s["x"], float)
    cens, data = CensoringType.NONE, y
    if s["cens"] == "right":
        cens = CensoringType.RIGHT
        c = np.array(s["event"]) == 0
        data = (CensoredData.left_truncated(y, np.array(s["trunc_lower"]), c) if s.get("trunc_lower")
                else CensoredData.right_censored(y, c))
    elif s["cens"] == "interval":
        cens, data = CensoringType.INTERVAL, CensoredData.interval_censored(y, np.array(s["y_upper"]))
    m = ConditionalTransformationModel(
        basis=basis, censoring=cens, base_distribution=s["dist"],
        optimizer_config=OptimizerConfig(solver=solver, random_state=0),  # type: ignore[arg-type]
        scaling=np.array(s["Z"], float) if s.get("Z") else None)
    return m, (data, X)


def judge(problem: Any, theta: np.ndarray) -> dict[str, Any]:
    rec: dict[str, Any] = {}
    try:
        rec["nll"] = float(problem.true_nll(theta))
        rec["grad"] = problem.original(theta)[1].tolist()
    except Exception as e:  # noqa: BLE001 - the record states it
        rec["nll_error"] = f"{type(e).__name__}: {e}"
    v = problem.gate(theta)
    rec |= {"verdict": v["verdict"], "reason": v["reason"], "certificate": v.get("certificate"),
            "cq": v.get("constraint_qualification"), "primal": v.get("primal_violation"),
            "n_active": int((v["normalized_slack"] <= 1e-6).sum()) if "normalized_slack" in v else None,
            "n_rows": int(v["normalized_slack"].size) if "normalized_slack" in v else None}
    for tau, per in v.get("per_threshold", {}).items():
        rec[f"stat_{tau}"], rec[f"comp_{tau}"] = per.get("stationarity"), per.get("complementarity")
    return rec


def repair(problem: Any, theta: np.ndarray, snap: float = 1e-5) -> np.ndarray:
    """R's point moved exactly onto the rows it nearly touches: every basis
    increment below ``snap`` becomes 0 (its block takes its mean). This gives a
    point that stops just off a bound the most favourable reading."""
    th = theta.copy()
    q = getattr(problem, "q", 1)
    p = problem.p if hasattr(problem, "q") else problem.n_params
    T = th[: p * q].reshape(p, q)
    for j in range(q):
        block = np.r_[0, np.cumsum(np.diff(T[:, j]) >= snap)]
        T[:, j] = np.maximum.accumulate((np.bincount(block, T[:, j]) / np.bincount(block))[block])
    th[: p * q] = T.ravel()
    return th


def main() -> None:
    data_dir, out = pathlib.Path(sys.argv[1]), sys.argv[2]
    r_runs = [json.load(open(p)) for p in sys.argv[3:]]
    files = sorted({f["file"] for run in r_runs for f in run["fits"]})
    records: list[dict[str, Any]] = []
    for name in files:
        s = json.loads((data_dir / name).read_text())
        problem: Any = None
        for solver in ("auglag", "slsqp", "trust-constr"):
            m, args = make(s, solver)
            STASH.clear()
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                secs = []
                for _ in range(3):  # median of 3, as for R's default
                    t0 = time.perf_counter()
                    try:
                        m.fit(*args)
                        err = None
                    except Exception as e:  # noqa: BLE001 - a raised fit is a result
                        err = f"{type(e).__name__}: {e}"
                    secs.append(time.perf_counter() - t0)
                sec = float(np.median(secs))
            problem = problem or (STASH[0] if STASH else None)
            rec: dict[str, Any] = {"file": name, "who": f"mltpy_{solver}", "seconds": sec, "error": err,
                                   "warnings": sorted({x.category.__name__ for x in w})}
            if err is None:
                res = m.result_
                rec |= {"reported": bool(res.converged), "theta": res.theta.tolist(), "solver": res.solver}
                rec |= judge(problem, res.theta)
            records.append(rec)
        for run in r_runs:
            for f in run["fits"]:
                if f["file"] != name:
                    continue
                rec = {"file": name, "who": f"mlt{run['mlt']}_{f['cfg']}", "seconds": f["seconds"],
                       "error": f.get("error"), "warnings": f["warnings"], "totp": f.get("totp")}
                if f.get("theta"):
                    th = np.array([float(t) for t in f["theta"]])
                    rec |= {"reported": f["convergence"] == 0, "theta": th.tolist(), "r_loglik": f["loglik"]}
                    if np.isfinite(th).all():
                        rec |= judge(problem, th)
                        if f.get("score") and "grad" in rec:  # estfun() is the negative score in mlt
                            rec["score_gap"] = float(np.max(np.abs(
                                np.array(f["score"], float) - np.array(rec["grad"]))) / problem.weight_sum)
                        fixed = judge(problem, repair(problem, th))
                        rec |= {f"rep_{k}": fixed.get(k) for k in ("nll", "verdict", "stat_1e-06")}
                records.append(rec)
        for r in records:
            r.pop("grad", None)
        m0 = {"n": s["n"], "p": int(problem.total_params), "group": s["group"], "dist": s["dist"], "W": float(problem.weight_sum)}
        for r in records:
            if r["file"] == name:
                r |= m0
        print(name, file=sys.stderr)
    json.dump({"mltpy": mltpy.__version__, "R": [{k: run[k] for k in ("mlt", "basefun", "R")} for run in r_runs],
               "records": records}, open(out, "w"))


if __name__ == "__main__":
    main()
