"""Diagnose the 14 frozen sparse-support cells trust-constr does not certify.

Evidence for
[Sparse constraint Jacobians for trust-constr fits with exponential support rows](https://github.com/RMKruse/mltpy/issues/210).
The 36 frozen cells are refitted with trust-constr by the worker of
``research/sparse-support-acceptance/run.py`` (frozen data and starts), as in
``research/convex-kkt-certificate/replay.py``, whose problem definitions and
``accept`` call are reused. **Diagnostic only: nothing here changes production
code, the checker, a threshold or an acceptance classification.** Option
variants are injected by wrapping ``scipy.optimize.minimize`` inside
``mltpy.optimizer``; the polish variant calls ``mltpy._polish.active_set_polish``
(ADR 0008) on the point trust-constr returns, with the same objective, Hessian
and rows the auglag path gives it.

Experiments, one record per cell and variant:

- ``raw``: shift cells at initial barriers 1e-12 (today's ``config.tol``)
  to 1e-1 (SciPy's default); interaction cells as shipped (BFGS, SciPy's
  default barrier).
- ``polish``: the same, followed by the active-set polish. The polished point
  is scored only when the polish converged (ADR 0008, Decision 3).
- ``hessian``: interaction cells with an exact objective Hessian injected
  (central differences of the analytic gradient) and an initial barrier from
  1e-12 to 1e-1: the rule [P3](https://github.com/RMKruse/mltpy/issues/118)
  planned to apply.

Run from the repository root (about seven minutes):

    env PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
      PYTHONWARNINGS=ignore \
      .venv/bin/python research/trust-constr-support-polish/probe.py
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[2]
REPLAY = ROOT / "research/convex-kkt-certificate/replay.py"
SHIFT_BARRIERS = (1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e-1)
HESSIAN_BARRIERS = (1e-12, 1e-8, 1e-4, 1e-1)


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rp = load(REPLAY, "convex_kkt_replay")
run = rp.load_harness()
checker, opt = run.S, run.opt

from mltpy import BernsteinBasis, InteractionBasis  # noqa: E402
from mltpy._polish import PolishProblem, active_set_polish  # noqa: E402
from mltpy.constraints import (  # noqa: E402
    build_constraint_matrices,
    build_constraint_matrices_interaction,
)
from mltpy.likelihood import (  # noqa: E402
    _get_dist,
    _hessian_interaction_fd,
    _interaction_nll_and_grad,
    _InteractionDesign,
    hessian,
    negative_log_likelihood,
)
from mltpy.variables import CensoredData, CensoringType  # noqa: E402

REAL_MINIMIZE = opt.minimize
VARIANT: dict[str, Any] = {}


def fd_hessian(fun: Callable[[Any], tuple[float, Any]]) -> Callable[[Any], Any]:
    """Central differences of the analytic gradient (diagnostic only)."""

    def H(x: Any) -> Any:
        n = len(x)
        out = np.empty((n, n))
        for j in range(n):
            h = 1e-6 * max(1.0, abs(x[j]))
            e = np.zeros(n)
            e[j] = h
            out[:, j] = (fun(x + e)[1] - fun(x - e)[1]) / (2 * h)
        return 0.5 * (out + out.T)

    return H


def patched_minimize(fun: Any, x0: Any, **kw: Any) -> Any:
    if kw.get("method") == "trust-constr":
        options = dict(kw["options"])
        barrier = VARIANT.get("barrier")
        if VARIANT.get("hessian") and kw.get("hess") is None:
            kw["hess"] = fd_hessian(fun)
            options["initial_barrier_parameter"] = barrier
        elif barrier is not None and "initial_barrier_parameter" in options:
            options["initial_barrier_parameter"] = barrier
        kw["options"] = options
        result = REAL_MINIMIZE(fun, x0, **kw)
        VARIANT["raw"] = {
            "status": int(result.status),
            "message": str(result.message),
            "nit": int(result.nit),
            "constr_violation": float(result.constr_violation),
            "optimality": float(result.optimality),
            "final_barrier": float(result.barrier_parameter),
        }
        return result
    return REAL_MINIMIZE(fun, x0, **kw)


opt.minimize = patched_minimize


def polish_problem(name: str) -> PolishProblem:
    """F, ∇²F and rows of a frozen cell, as the auglag path builds them."""
    with np.load(run.CORPUS / "data" / f"{name}.npz") as z:
        X, offset = z["X"], z["offset"]
        exact, lower, upper = z["y_exact"], z["y_lower"], z["y_upper"]
        # Only the shift archives carry weights; interaction cells are unweighted.
        weights = None if "interaction" in name else z["weights"]
    n = len(X)
    if "interaction" in name:
        basis = InteractionBasis(
            BernsteinBasis(8, (0.0, 1.0)), BernsteinBasis(1, (0.0, 1.0))
        )
        x_arr = basis._coerce_x(X)
        w = np.full(n, 1.0 / n)
        dist = _get_dist("exponential")
        kron = _InteractionDesign.build(basis, exact, x_arr, w)
        cm = build_constraint_matrices_interaction(
            basis, nonneg_lower=True, X=x_arr, offset=offset
        )

        def fun(t: Any) -> tuple[float, Any]:
            v, g = _interaction_nll_and_grad(kron, t, dist, weights=w, offset=offset)
            return float(v), np.asarray(g)

        def hess(t: Any) -> Any:
            return _hessian_interaction_fd(kron, t, dist, weights=w, offset=offset)

    else:
        if weights is None:
            raise RuntimeError(f"{name}: shift archive without weights")
        y = CensoredData(exact=exact, lower=lower, upper=upper)
        sb = BernsteinBasis(2, (0.0, 1.0))
        kw = dict(
            X=X,
            offset=offset,
            weights=weights / weights.sum(),
            censoring=CensoringType.RIGHT,
            base_distribution="exponential",
        )
        cm = build_constraint_matrices(
            3, total_params=4, nonneg_lower=True, X=X, offset=offset
        )

        def fun(t: Any) -> tuple[float, Any]:
            v, g = negative_log_likelihood(t, sb, y, gradient=True, **kw)
            return float(v), np.asarray(g)

        def hess(t: Any) -> Any:
            return hessian(t, sb, y, **kw)

    return PolishProblem(
        fun=fun, hess=hess, A=cm.A_ineq, b=cm.b_ineq, C=cm.C_eq, d=cm.d_eq
    )


def score(prob: Any, theta: Any) -> dict[str, Any]:
    out = checker.accept(prob, theta)
    strict = out["strict"]
    return {
        "accepted": bool(out["accepted"]),
        "strict": strict["verdict"],
        "convex": out["convex"]["verdict"],
        "stationarity_1e-8": float(
            strict.get("per_threshold", {}).get("1e-08", {}).get("stationarity", np.nan)
        ),
    }


def cell(job: tuple[str, str, int], polish: bool) -> dict[str, Any]:
    captured: dict[str, Any] = {}
    original_check = checker.check

    def observed(prob: Any, theta: Any) -> Any:
        record = original_check(prob, theta)
        captured.update(prob=prob, theta=np.asarray(theta, dtype=float))
        return record

    checker.check = observed
    saved_loop = opt._restart_loop
    VARIANT.pop("raw", None)
    started = time.monotonic()
    try:
        run.worker(list(job))
        error = None
    except Exception as exc:  # recorded as evidence
        error = repr(exc)
    finally:
        opt._restart_loop = saved_loop
        checker.check = original_check
    entry: dict[str, Any] = {
        "job": list(job),
        "raw": VARIANT.get("raw"),
        "error": error,
        "wall_s": time.monotonic() - started,
    }
    if error is not None:
        entry["outcome"] = "raising"
        return entry
    prob = replace(captured["prob"], definition=rp.definition(run, job[0]))
    theta = captured["theta"]
    entry["returned"] = score(prob, theta)
    entry["outcome"] = "accepted" if entry["returned"]["accepted"] else "not accepted"
    if polish:
        try:
            pol = active_set_polish(polish_problem(job[0]), theta)
            entry["polish"] = {
                "converged": bool(pol.converged),
                "reason": pol.reason,
                "n_iter": int(pol.n_iter),
                "n_working": int(pol.working.size),
                "max_abs_step": float(np.max(np.abs(pol.theta - theta))),
                "dF": float(
                    np.real(prob.definition.F(pol.theta))
                    - np.real(prob.definition.F(theta))
                )
                if "interaction" in job[0]
                else float(
                    np.real(run.O.mean_nll(prob.definition, pol.theta))
                    - np.real(run.O.mean_nll(prob.definition, theta))
                ),
            }
            if pol.converged:
                entry["polished"] = score(prob, pol.theta)
                entry["outcome"] = (
                    "accepted" if entry["polished"]["accepted"] else "not accepted"
                )
        except Exception as exc:  # recorded as evidence
            entry["polish"] = {"error": repr(exc)}
    return entry


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("results.json")
    )
    args = parser.parse_args()
    jobs = rp.frozen_jobs(run)
    shift = [j for j in jobs if "shift" in j[0]]
    interaction = [j for j in jobs if "interaction" in j[0]]
    plan: list[tuple[str, dict[str, Any], list[tuple[str, str, int]], bool]] = []
    for barrier in SHIFT_BARRIERS:
        for polish in (False, True):
            plan.append(("shift", {"barrier": barrier}, shift, polish))
    for polish in (False, True):
        plan.append(("interaction", {}, interaction, polish))
    for barrier in HESSIAN_BARRIERS:
        plan.append(
            ("interaction", {"hessian": True, "barrier": barrier}, interaction, False)
        )
    experiments: list[dict[str, Any]] = []
    evidence = {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "source_sha256": {
            str(p.relative_to(ROOT)): sha256(p)
            for p in (
                ROOT / "src/mltpy/optimizer.py",
                ROOT / "src/mltpy/_polish.py",
                ROOT / "src/mltpy/likelihood.py",
                ROOT / "tests/_solver_checker.py",
                ROOT / "tests/_likelihood_oracle.py",
                REPLAY,
                Path(__file__),
            )
        },
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
        "experiments": experiments,
    }
    for kind, variant, cells, polish in plan:
        VARIANT.clear()
        VARIANT.update(variant)
        records = [cell(job, polish) for job in cells]
        counts = Counter(r["outcome"] for r in records)
        experiments.append(
            {
                "kind": kind,
                "variant": variant,
                "polish": polish,
                "counts": dict(counts),
                "records": records,
            }
        )
        args.output.write_text(json.dumps(evidence, indent=1) + "\n")
        print(kind, variant, "polish" if polish else "raw", dict(counts), flush=True)


if __name__ == "__main__":
    main()
