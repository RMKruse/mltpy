"""#212: re-measure the four nonzero-offset exponential interval designs.

Reruns finding 2 of the solver audit (#174) on the current code. The designs
are ``coverage_interval_shift_{False,True}_offset_{-0.2,+0.2}`` from
``research/optimizer-regressions/probe.py`` (same data, no new draw).

For each design and each solver (auglag, SLSQP, trust-constr):

- five controlled starts, as in the audit: the package start ("common") and
  four perturbations of it (seed 172, radii 0.1, 0.1, 1, 1; the first draw
  in 100 that is strictly feasible on every row and has a finite independent
  likelihood), each fitted with ``max_restarts=0`` and ``search_budget=1``;
- the package-default fit (``max_restarts=3``, ``search_budget="auto"``).

Every fit uses ``random_state=0``. Each returned point is classified by the
ported checker (``tests/_solver_checker.py``) against the independent oracle
(``tests/_likelihood_oracle.py``). Solver status is recorded, never trusted.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
      PYTHONPATH=src .venv/bin/python research/exp-offset-remeasure/run.py

Writes ``results.json`` next to this file. No production code is changed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import signal
import subprocess
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tests"))

import _likelihood_oracle as O  # noqa: E402
import _solver_checker as S  # noqa: E402

import mltpy  # noqa: E402
import mltpy.optimizer as opt  # noqa: E402
from mltpy.likelihood import negative_log_likelihood  # noqa: E402
from mltpy.optimizer import OptimizerConfig  # noqa: E402
from mltpy.variables import CensoringType  # noqa: E402

# Heterogeneous evidence records (solver fields, checker output, provenance).
type Record = dict[str, Any]

SOLVERS = ("auglag", "slsqp", "trust-constr")
START_SEED = 172
RADII = (0.1, 0.1, 1.0, 1.0)
RANDOM_STATE = 0
FIT_SECONDS = 120
CHECK_KEYS = (
    "verdict",
    "reasons",
    "F_ind",
    "F_lib",
    "same_param_dF",
    "grad_err_max",
    "primal_viol",
    "stationarity",
    "complementarity",
)


def designs() -> list[Record]:
    """The four coverage designs, built by the audit's own probe."""
    spec = importlib.util.spec_from_file_location(
        "regprobe", ROOT / "research/optimizer-regressions/probe.py"
    )
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    out = [c for c in mod.cases() if c["name"].startswith("coverage_interval_")]
    if len(out) != 4:
        raise RuntimeError(f"expected 4 coverage designs, found {len(out)}")
    return out


def fit_kwargs(case: Record) -> Record:
    return dict(
        X=case["X"],
        censoring=CensoringType.INTERVAL,
        base_distribution="exponential",
        offset=case["offset"],
        scaling=case["scaling"],
    )


def package_start(case: Record) -> np.ndarray:
    """The default start that optimize() builds (and uses as its anchor)."""
    X = case["X"]
    return opt._initial_theta(
        case["basis"].order + 1,
        X,
        q_s=case["scaling"].shape[1],
        support_floor=opt._support_floor(True, case["offset"]),
    )


def problem(case: Record, anchor: np.ndarray) -> S.Problem:
    """Independent oracle, monotonicity rows and the nonlinear support rows.

    Support (ADR 0005): h(a|x_i) + offset_i >= 0 at the support's lower end a,
    i.e. theta_0 * exp(0.5 x_s,i gamma) + x_i beta + offset_i >= 0.
    """
    basis, y = case["basis"], case["y"]
    X, xs, off = case["X"], case["scaling"], case["offset"]
    p = basis.order + 1
    qd = 0 if X is None else X.shape[1]
    n_theta = p + qd + xs.shape[1]
    if anchor.shape != (n_theta,):
        raise ValueError(f"anchor has shape {anchor.shape}, expected ({n_theta},)")
    d = O.Design(
        "exponential",
        basis.order,
        tuple(basis.support),
        y.exact,
        y.lower,
        y.upper,
        X=X,
        Xs=xs,
        offset=off,
    )
    W = float(y.n)

    def F(t: np.ndarray) -> Any:
        return O.mean_nll(d, t)

    def independent(t: np.ndarray) -> tuple[float, np.ndarray]:
        return float(np.real(F(t))) * W, O.grad_complex_step(F, t) * W

    def library(t: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = negative_log_likelihood(t, basis, y, gradient=True, **fit_kwargs(case))
        return float(v), np.asarray(g, dtype=np.float64)

    def support(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fac = np.exp(0.5 * (xs @ t[p + qd :]))
        shift = X @ t[p : p + qd] if qd else np.zeros(y.n)
        J = np.zeros((y.n, n_theta))
        J[:, 0] = fac
        if qd:
            J[:, p : p + qd] = X
        J[:, p + qd :] = 0.5 * t[0] * fac[:, None] * xs
        return t[0] * fac + shift + off, J

    A = np.zeros((p - 1, n_theta))
    A[:, :p] = np.diff(np.eye(p), axis=0)
    return S.Problem(
        W,
        library,
        independent,
        A,
        np.zeros(p - 1),
        np.zeros((0, n_theta)),
        np.zeros(0),
        anchor,
        nl=support,
    )


def controlled_starts(
    prob: S.Problem, anchor: np.ndarray
) -> list[tuple[str, np.ndarray | None]]:
    """The audit's rule: common start, then the first feasible draw per radius."""
    rng = np.random.default_rng(START_SEED)
    out: list[tuple[str, np.ndarray | None]] = [("common", anchor.copy())]
    for k, rad in enumerate(RADII):
        label = f"perturbed_{k + 1}_r{rad:g}"
        for draw in range(100):
            cand = anchor + rad * rng.normal(size=anchor.size)
            _, g, _ = prob.ineq(cand)
            if g.min() > 0 and np.isfinite(prob.f_ind(cand)[0]):
                out.append((f"{label} (draw {draw})", cand))
                break
        else:
            out.append((f"{label}: no feasible draw in 100", None))
    return out


class _Timeout(Exception):
    pass


def _alarm(_s: int, _f: Any) -> None:
    raise _Timeout


def fit(
    case: Record,
    prob: S.Problem,
    solver: str,
    start: np.ndarray | None,
    label: str,
    restarts: int,
) -> Record:
    config = OptimizerConfig(
        solver=solver,  # type: ignore[arg-type]
        max_restarts=restarts,
        random_state=RANDOM_STATE,
        search_budget=1 if start is not None else "auto",
    )
    rec: Record = {
        "case": case["name"],
        "solver": solver,
        "start": label,
        "max_restarts": restarts,
        "search_budget": config.search_budget,
        "random_state": RANDOM_STATE,
    }
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(FIT_SECONDS)
    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = opt._optimize(
                case["basis"],
                case["y"],
                config=config,
                theta_start=start,
                **fit_kwargs(case),
            )
        rec["outcome"] = "returned"
    except _Timeout:
        rec["outcome"] = "timeout"
        res = None
    except Exception as exc:  # classified and recorded, not hidden
        rec["outcome"] = f"exception: {exc!r}"
        res = None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    rec["elapsed_s"] = time.perf_counter() - t0
    if res is None:
        return rec
    rec["warnings"] = dict(
        Counter(f"{w.category.__name__}: {str(w.message)[:120]}" for w in caught)
    )
    theta = np.asarray(res.theta, dtype=np.float64)
    chk = S.check(prob, theta)
    per = chk.get("per_threshold", {})
    lib = res.verification or {}
    search = res.search
    rec.update(
        converged=bool(res.converged),
        raw_success=res.raw_success,
        raw_status=res.raw_status,
        message=str(res.solver_message)[:300],
        n_restarts=int(res.n_restarts),
        n_iter=res.n_iter,
        random_seed=res.random_seed,
        library_verdict=lib.get("verdict"),
        library_reason=lib.get("reason"),
        reported_F=-res.log_likelihood / prob.W,
        theta=theta,
        check={k: chk.get(k) for k in CHECK_KEYS},
        per_threshold={
            tau: {
                k: v[k]
                for k in ("n_active", "active", "stationarity", "rank", "regular")
            }
            for tau, v in per.items()
        },
        min_normalized_slack=float(np.min(chk["normalized_slack"]))
        if "normalized_slack" in chk
        else None,
        search=None
        if search is None
        else {
            "statuses": list(search.statuses),
            "objectives": list(search.objectives),
            "starts_attempted": search.starts_attempted,
            "starts_not_run": search.starts_not_run,
            "verified_candidates": search.verified_candidates,
        },
    )
    return rec


def _clean(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return _clean(v.tolist())
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if np.isfinite(f) else str(f)
    if isinstance(v, (np.integer, np.bool_)):
        return v.item()
    return v


def provenance(cases: list[Record]) -> Record:
    src = Path(mltpy.__file__).parent
    h = hashlib.sha256()
    for f in sorted(src.glob("*.py")):
        h.update(f.read_bytes())

    def git(*a: str) -> str:
        return subprocess.run(
            ["git", *a], capture_output=True, text=True, cwd=ROOT
        ).stdout.strip()

    data = hashlib.sha256()
    for c in cases:
        for arr in (c["y"].lower, c["y"].upper, c["scaling"], c["offset"]):
            data.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
        if c["X"] is not None:
            data.update(np.ascontiguousarray(c["X"], dtype=np.float64).tobytes())
    blas = np.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {})
    return {
        "mltpy_path": str(src),
        "library_source_sha256": h.hexdigest(),
        "evidence_checkout": git("rev-parse", "HEAD"),
        "dirty": git("status", "--porcelain", "--", "src"),
        "design_data_sha256": data.hexdigest(),
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "blas": blas,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "threads": {
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
        "seeds": {
            "start_draws": START_SEED,
            "random_state": RANDOM_STATE,
            "radii": RADII,
        },
        "gates": S.GATES,
        "slack_thresholds": S.SLACK_THRESHOLDS,
    }


def main() -> None:
    cases = designs()
    records: list[Record] = []
    starts_out: dict[str, list[Record]] = {}
    for case in cases:
        anchor = package_start(case)
        prob = problem(case, anchor)
        starts = controlled_starts(prob, anchor)
        starts_out[case["name"]] = [
            {"label": lab, "theta": None if st is None else st} for lab, st in starts
        ]
        jobs: list[tuple[str, np.ndarray | None, int]] = [
            (lab, st, 0) for lab, st in starts
        ]
        jobs.append(("package default (max_restarts=3)", None, 3))
        for solver in SOLVERS:
            for lab, st, restarts in jobs:
                if st is None and restarts == 0 and lab != "common":
                    records.append(
                        {
                            "case": case["name"],
                            "solver": solver,
                            "start": lab,
                            "outcome": "not run",
                        }
                    )
                    continue
                r = fit(case, prob, solver, st, lab, restarts)
                records.append(r)
                c = {k: v for k, v in r.get("check", {}).items() if v is not None}
                print(
                    f"{case['name']:42s} {solver:12s} {lab[:34]:34s} "
                    f"{r['outcome'][:12]:12s} conv={r.get('converged')!s:5s} "
                    f"lib={r.get('library_verdict')!s:12s} "
                    f"chk={c.get('verdict')!s:12s} "
                    f"F={c.get('F_ind', float('nan')):.10f} "
                    f"stat={c.get('stationarity', float('nan')):.1e} "
                    f"viol={c.get('primal_viol', float('nan')):.1e} "
                    f"t={r['elapsed_s']:.1f}",
                    flush=True,
                )
    out = {
        "provenance": provenance(cases),
        "starts": starts_out,
        "records": records,
    }
    (HERE / "results.json").write_text(json.dumps(_clean(out), indent=1))


if __name__ == "__main__":
    main()
