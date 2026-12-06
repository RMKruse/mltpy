"""#255: interaction trust-constr on BFGS versus the closed-form Hessian.

Route ``bfgs`` is the library as it stands. Route ``hess`` patches, in this
process only, every trust-constr ``minimize`` call that ``_interaction_scipy``
makes on a design without exponential support rows: it passes the fit's
closed-form Hessian (``polish_problem.hess``, the same ``_hessian_interaction``
on F's mean-weight scale that the eager ``hessian_`` and the polish use) and
``initial_barrier_parameter = _TRUST_CONSTR_BARRIER`` (1e-6, ADR 0012). As on
the shift path, an attempt whose start NLL is undefined keeps BFGS. Nothing
else changes: SLSQP refinement, restarts, verification and ranking are the
library's own. Route ``auglag`` is the default solver, as an F reference.
Route ``library`` (#256) is trust-constr with no patch: on the implementation,
the library's own routing, compared by ``compare_library.py`` with ``hess``
(smooth bases) and ``bfgs`` (Laplace) of the measurement run.

Run from the repository root (or a worktree with PYTHONPATH=<worktree>/src):

    VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python measure.py --out results/grid.jsonl
    VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 python measure.py --routes library --out results/library.jsonl
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any  # heterogeneous JSON records

import numpy as np
import scipy
from numpy.typing import NDArray

import mltpy
import mltpy.optimizer as optimizer
from mltpy import (
    BernsteinBasis,
    ConditionalTransformationModel,
    InteractionBasis,
    OptimizerConfig,
)
from mltpy._polish import active_set_polish
from mltpy.likelihood import InfeasibleParameterError, negative_log_likelihood

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import _likelihood_oracle as O  # noqa: E402
import _solver_checker as S  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "fit_baseline", ROOT / "research/fit-phase-baseline/harness.py"
)
assert spec is not None and spec.loader is not None
baseline = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = baseline
spec.loader.exec_module(baseline)

Arr = NDArray[np.float64]
DISTS = (
    "normal",
    "logistic",
    "min_extreme_value",
    "max_extreme_value",
    "cauchy",
    "laplace",
)
CELLS = (  # (order_y, order_x, n): the #139 interaction cells plus #148's m = 28
    (3, 1, 250),
    (3, 1, 1000),
    (3, 1, 4000),
    (4, 2, 1000),
    (6, 3, 250),
    (6, 3, 1000),
    (6, 3, 2000),
    (6, 3, 10000),
)
Y_SUPPORT, X_SUPPORT = (-4.0, 4.0), (-1.0, 1.0)

# ---------------------------------------------------------------------------
# Route patch and per-fit event log
# ---------------------------------------------------------------------------

ROUTE = {"name": "bfgs"}
CTX: dict[str, Any] = {"problem": None, "nonneg": False}
EVENTS: list[dict[str, Any]] = []
PROBLEMS: list[Any] = []

_orig_interaction_scipy = optimizer._interaction_scipy
_orig_minimize = optimizer.minimize
_orig_scipy_polish = optimizer._scipy_polish


def _interaction_scipy(**kw: Any) -> Any:
    CTX["problem"], CTX["nonneg"] = kw["polish_problem"], kw["nonneg_lower"]
    PROBLEMS.append(kw["polish_problem"])
    try:
        return _orig_interaction_scipy(**kw)
    finally:
        CTX["problem"] = None


def _minimize(fun: Any, x0: Any, *args: Any, **kw: Any) -> Any:
    method = kw.get("method")
    prob = CTX["problem"]
    if prob is None or method != "trust-constr":
        return _orig_minimize(fun, x0, *args, **kw)
    rec: dict[str, Any] = {"event": "trust-constr", "hess": kw.get("hess") is not None}
    if ROUTE["name"] == "hess" and not CTX["nonneg"]:
        try:
            prob.fun(np.asarray(x0, dtype=np.float64))
            defined = True
        except InfeasibleParameterError:
            defined = False
        rec["start_defined"] = defined
        if defined:
            kw["hess"] = prob.hess
            opts = dict(kw.get("options") or {})
            opts["initial_barrier_parameter"] = optimizer._TRUST_CONSTR_BARRIER
            kw["options"] = opts
            rec["hess"] = True
    try:
        res = _orig_minimize(fun, x0, *args, **kw)
    except Exception as exc:  # recorded, then re-raised to the library
        rec["raised"] = repr(exc)[:300]
        EVENTS.append(rec)
        raise
    rec.update(
        status=int(res.status),
        success=bool(res.success),
        nit=int(res.nit),
        constr_violation=float(getattr(res, "constr_violation", np.nan)),
        barrier=float(getattr(res, "barrier_parameter", np.nan)),
        message=str(res.message)[:120],
    )
    EVENTS.append(rec)
    return res


def _scipy_polish(result: Any, obj: Any, true_nll: Any, *args: Any) -> Any:
    out = _orig_scipy_polish(result, obj, true_nll, *args)
    rec: dict[str, Any] = {"event": "slsqp_refinement", "changed": out is not result}
    if out is not result:
        rec["dtheta"] = float(np.max(np.abs(out.x - result.x)))
        try:
            rec["dnll"] = float(true_nll(out.x) - true_nll(result.x))
        except Exception as exc:  # diagnostic only
            rec["dnll"] = repr(exc)[:120]
    EVENTS.append(rec)
    return out


optimizer._interaction_scipy = _interaction_scipy
optimizer.minimize = _minimize
optimizer._scipy_polish = _scipy_polish

# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


def case_data(oy: int, ox: int, n: int, scaled: bool, weighted: bool) -> dict[str, Any]:
    y, X = baseline._ia_data(n)  # same generator as #139 / #148
    Xs = baseline._cov(n, 1, 41) if scaled else None
    w = (
        np.random.default_rng(1000 + n).integers(0, 4, n).astype(np.float64)
        if weighted
        else None
    )
    return {"y": y, "X": X, "Xs": Xs, "w": w, "oy": oy, "ox": ox, "n": n}


def make_model(d: dict[str, Any], dist: str, solver: str) -> ConditionalTransformationModel:
    ib = InteractionBasis(
        y_basis=BernsteinBasis(order=d["oy"], support=Y_SUPPORT),
        x_basis=BernsteinBasis(order=d["ox"], support=X_SUPPORT),
    )
    return ConditionalTransformationModel(
        basis=ib,
        base_distribution=dist,  # type: ignore[arg-type]
        scaling=d["Xs"],
        optimizer_config=OptimizerConfig(solver=solver, random_state=0),  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# Independent judgement
# ---------------------------------------------------------------------------


def checker(
    d: dict[str, Any], dist: str, model: ConditionalTransformationModel, theta: Arr
) -> dict[str, Any]:
    a, ad = O.bernstein(d["y"], d["oy"], Y_SUPPORT)
    bx, _ = O.bernstein(d["X"][:, 0], d["ox"], X_SUPPORT)
    p, q = d["oy"] + 1, d["ox"] + 1
    qs = 0 if d["Xs"] is None else d["Xs"].shape[1]
    design = O.InteractionDesign(dist, a, ad, bx, Xs=d["Xs"], weights=d["w"])
    nonsmooth = False
    if dist == "laplace":
        h = _h(design, theta)
        pos = np.ones_like(h, dtype=bool) if d["w"] is None else d["w"] > 0
        nonsmooth = bool(np.any(np.abs(h[pos]) <= S.KINK_BAND))
        design = O.InteractionDesign(
            dist, a, ad, bx, Xs=d["Xs"], weights=d["w"], branch=np.sign(h)
        )

    def library(t: Arr) -> tuple[float, Arr]:
        v, g = negative_log_likelihood(  # type: ignore[misc]
            t,
            model.basis,
            d["y"],
            d["X"],
            gradient=True,
            base_distribution=dist,  # type: ignore[arg-type]
            weights=d["w"],
            scaling=d["Xs"],
        )
        return float(v), np.asarray(g)

    def independent(t: Arr) -> tuple[float, Arr]:
        return (
            float(np.real(design.F(t))) * design.W,
            O.grad_complex_step(design.F, t) * design.W,
        )

    A = np.pad(np.kron(np.diff(np.eye(p), axis=0), np.eye(q)), ((0, 0), (0, qs)))
    anchor = np.concatenate([np.outer(np.linspace(0, 1, p), np.ones(q)).ravel(), np.zeros(qs)])
    prob = S.Problem(
        design.W,
        library,
        independent,
        A,
        np.zeros(len(A)),
        np.zeros((0, p * q + qs)),
        np.zeros(0),
        anchor,
        nonsmooth=nonsmooth,
        definition=design,
    )
    out = S.accept(prob, theta)
    return {
        "accepted": bool(out["accepted"]),
        "strict": out["strict"]["verdict"],
        "convex": out["convex"]["verdict"],
        "mfcq": out["mfcq"]["verdict"],
        "strict_reasons": list(out["strict"].get("reasons", []))[:4],
        "min_slack": float(np.min(A @ theta)) if len(A) else None,
        "nonsmooth": nonsmooth,
    }


def _h(design: Any, theta: Arr) -> Arr:
    pq = design.pq
    Th = theta[:pq].reshape(design.a.shape[1], design.bx.shape[1])
    g = np.einsum("ij,jk,ik->i", design.a, Th, design.bx)
    if design.Xs is not None:
        g = g * np.exp(0.5 * (design.Xs @ theta[pq:]))
    return np.asarray(g if design.offset is None else g + design.offset)


def polish_gap(theta: Arr) -> dict[str, Any]:
    """Run ADR 0008's polish from the returned θ on the last trust-constr fit's
    problem: a converged polish that lowers F says the point was barrier- or
    stop-biased."""
    if not PROBLEMS:
        return {}
    prob = PROBLEMS[-1]
    try:
        pol = active_set_polish(prob, theta)
        f0, f1 = prob.fun(theta)[0], prob.fun(pol.theta)[0]
    except Exception as exc:  # diagnostic only
        return {"polish_error": repr(exc)[:120]}
    return {
        "polish_converged": bool(pol.converged),
        "polish_dF": float(f0 - f1),
        "polish_dtheta": float(np.max(np.abs(pol.theta - theta))),
    }


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


def fit_one(d: dict[str, Any], dist: str, route: str) -> dict[str, Any]:
    ROUTE["name"] = "hess" if route == "hess" else "bfgs"
    solver = "auglag" if route == "auglag" else "trust-constr"
    EVENTS.clear()
    PROBLEMS.clear()
    model = make_model(d, dist, solver)
    rec: dict[str, Any] = {"route": route}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gc.disable()
        t0 = time.perf_counter()
        try:
            model.fit(d["y"], d["X"], weights=d["w"])
            rec["raised"] = None
        except Exception as exc:
            rec["raised"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            rec["traceback_tail"] = traceback.format_exc()[-600:]
        rec["time_s"] = time.perf_counter() - t0
        gc.enable()
    rec["warnings"] = sorted({f"{w.category.__name__}: {str(w.message)[:90]}" for w in caught})
    rec["events"] = list(EVENTS)
    if rec["raised"] is not None:
        return rec
    r = model.result_
    assert r is not None
    theta = np.asarray(model.theta_, dtype=np.float64)
    W = float(d["n"] if d["w"] is None else np.sum(d["w"]))
    v = r.verification or {}
    rec.update(
        theta=theta.tolist(),
        loglik=float(r.log_likelihood),
        F=float(-r.log_likelihood / W),
        converged=bool(r.converged),
        verdict=v.get("verdict"),
        reason=str(v.get("reason"))[:200],
        cq=v.get("constraint_qualification"),
        n_restarts=int(r.n_restarts),
        n_iter=int(r.n_iter),
        raw_status=r.raw_status,
        message=str(r.solver_message)[:200],
        search=list(r.search.statuses) if r.search is not None else None,
    )
    rec["checker"] = checker(d, dist, model, theta)
    if solver == "trust-constr":
        rec.update(polish_gap(theta))
    return rec


def env_info() -> dict[str, Any]:
    def git(*a: str) -> str:
        return subprocess.run(["git", *a], capture_output=True, text=True, cwd=ROOT).stdout.strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty_src": bool(git("status", "--porcelain", "src")),
        "mltpy_file": mltpy.__file__,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "threads": {k: os.environ.get(k) for k in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")},
        "random_state": 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells", default="all", help="comma list of oy:ox:n or 'all'")
    ap.add_argument("--dists", default=",".join(DISTS))
    ap.add_argument("--routes", default="bfgs,hess,auglag", help="also: library (#256)")
    args = ap.parse_args()
    cells = (
        CELLS
        if args.cells == "all"
        else tuple(tuple(int(v) for v in c.split(":")) for c in args.cells.split(","))
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as fh:
        fh.write(json.dumps({"env": env_info()}) + "\n")
        # Process warm-up, not recorded.
        routes = args.routes.split(",")
        fit_one(case_data(3, 1, 250, False, False), "normal", routes[0])
        for oy, ox, n in cells:
            for scaled in (False, True):
                for weighted in (False, True):
                    d = case_data(oy, ox, n, scaled, weighted)
                    for dist in args.dists.split(","):
                        key = {
                            "oy": oy, "ox": ox, "n": n, "m": (oy + 1) * (ox + 1),
                            "scaled": scaled, "weighted": weighted, "dist": dist,
                        }
                        for route in routes:
                            rec = {**key, **fit_one(d, dist, route)}
                            fh.write(json.dumps(rec, default=str) + "\n")
                            fh.flush()
                            print(
                                f"{oy}x{ox} n={n} s={int(scaled)} w={int(weighted)} "
                                f"{dist:18s} {route:6s} {rec.get('raised') or rec.get('verdict')} "
                                f"acc={rec.get('checker', {}).get('accepted')} "
                                f"t={rec['time_s']:.2f}s",
                                flush=True,
                            )


if __name__ == "__main__":
    main()
