"""#264: SLSQP on the 302-design solver corpus, one tree.

Usage (single-threaded BLAS, from the repository root):

    PYTHONPATH=<tree>/src python research/slsqp-polish-gap/corpus.py \
        <label> <out.jsonl>

Fits every case of ``research/solver-mandatory-corpus`` (#180) with
``OptimizerConfig(solver="slsqp", random_state=0)``: the package start and
the default search (K = 5 on truncated fits). ``<tree>`` is the base
(``git archive bcd638b src``) or the base with ``rule.patch`` (or
``rule_narrow.patch``) applied; the tree is chosen by ``PYTHONPATH`` alone.

Adapted from ``research/trust-constr-polish-widening/corpus.py`` (#258). Each
fit records the library verdict and F per unit weight, and the test checker's
``accept`` (strict, convex KKT, MFCQ) at the returned θ, on the constraint rows
of the library gate's final call. Each attempt's active-set polish and SLSQP
refinement are logged as events. One change from #258: a shift-path Laplace
fit is declared nonsmooth only when a positive-weight exact row lies on the
kink, with the oracle's Richardson gradient (as in
``research/laplace-shift-trust-constr-hessian/measure.py``, #259); interaction
Laplace fits stay declared nonsmooth, as in #258.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import platform
import signal
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any  # heterogeneous JSON records

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORPUS = ROOT / "research/solver-mandatory-corpus"
sys.path.insert(0, str(CORPUS))
sys.path.insert(0, str(ROOT / "tests"))
import _likelihood_oracle as O  # noqa: E402
import _solver_checker as S  # noqa: E402
import run as A  # noqa: E402

import mltpy  # noqa: E402
import mltpy.optimizer as opt  # noqa: E402
from mltpy.basis import BernsteinBasis, InteractionBasis  # noqa: E402
from mltpy.optimizer import OptimizerConfig, optimize  # noqa: E402
from mltpy.variables import CensoredData  # noqa: E402

KEYS = ("X", "censoring", "base_distribution", "weights", "offset", "scaling")
TIMEOUT_S = 600
SOLVER = "slsqp"


class Deadline(BaseException):
    """Survives the library's broad ``except Exception`` handlers."""


def _alarm(*_: Any) -> None:
    raise Deadline


signal.signal(signal.SIGALRM, _alarm)

# ---------------------------------------------------------------------------
# Instrumentation: gate calls and per-attempt polish / refinement events
# ---------------------------------------------------------------------------

GATES: dict[bytes, tuple[float, Any, Any, Any]] = {}
EVENTS: list[dict[str, Any]] = []

_orig_verify = opt.verify
_orig_polish_attempt = opt._polish_scipy_attempt
_orig_scipy_polish = opt._scipy_polish


def _key(theta: Any) -> bytes:
    return np.ascontiguousarray(np.asarray(theta, dtype=np.float64)).tobytes()


def _verify(theta: Any, value: Any, gradient: Any, cm: Any, anchor: Any, *a: Any, **k: Any) -> Any:
    GATES[_key(theta)] = (float(value), np.array(gradient, dtype=np.float64), cm, np.array(anchor))
    return _orig_verify(theta, value, gradient, cm, anchor, *a, **k)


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
    EVENTS.append(rec)
    return out


def _scipy_polish(result: Any, *a: Any, **k: Any) -> Any:
    out = _orig_scipy_polish(result, *a, **k)
    rec: dict[str, Any] = {
        "event": "slsqp_refinement",
        "raw_success": bool(result.success),
        "changed": out is not result,
    }
    if out is not result:
        rec["dtheta"] = float(np.max(np.abs(np.asarray(out.x) - np.asarray(result.x))))
    EVENTS.append(rec)
    return out


opt.verify = _verify
opt._polish_scipy_attempt = _polish_attempt
opt._scipy_polish = _scipy_polish

# ---------------------------------------------------------------------------
# Independent judgement (checker ``accept``)
# ---------------------------------------------------------------------------


def _design(case: dict[str, Any]) -> tuple[Any, str | None]:
    basis, y, X = case["basis"], case["y"], case.get("X")
    link = case["base_distribution"]
    w, off, sc = case.get("weights"), case.get("offset"), case.get("scaling")
    Xs = None if sc is None else np.asarray(sc, float).reshape(len(sc), -1)
    if isinstance(basis, InteractionBasis):
        if isinstance(y, CensoredData):
            if not np.isfinite(y.exact).all():
                return None, "interaction with censored rows"
            y = y.exact
        yb, xb = basis.y_basis, basis.x_basis
        a, ad = O.bernstein(np.asarray(y, float), yb.order, yb.support)
        x = basis._coerce_x(X)
        if isinstance(xb, BernsteinBasis):
            bx, _ = O.bernstein(x, xb.order, xb.support)
        else:
            bx = xb.evaluate(x)  # a design matrix, not the likelihood
        return O.InteractionDesign(link, a, ad, bx, Xs=Xs, offset=off, weights=w), None
    if type(basis) is not BernsteinBasis:
        return None, f"basis {type(basis).__name__}"
    if isinstance(y, CensoredData):
        exact, lower, upper = y.exact, y.lower, y.upper
        tl, tu = y.trunc_lower, y.trunc_upper
    else:
        exact = lower = upper = np.asarray(y, float)
        tl = tu = None
    Xd = None if X is None else np.asarray(X, float).reshape(len(exact), -1)
    if Xd is not None and Xd.shape[1] == 0:
        Xd = None
    d = O.Design(
        link,
        basis.order,
        basis.support,
        np.asarray(exact, float),
        np.asarray(lower, float),
        np.asarray(upper, float),
        X=Xd,
        Xs=Xs,
        offset=off,
        weights=w,
        tl=tl,
        tu=tu,
    )
    return d, None


def checker(case: dict[str, Any], theta: Any) -> dict[str, Any]:
    gate = GATES.get(_key(theta))
    if gate is None:
        return {"skip": "no gate call at the returned theta"}
    d, why = _design(case)
    if d is None:
        return {"skip": why}
    value, gradient, cm, anchor = gate
    W = d.W
    F = d.F if isinstance(d, O.InteractionDesign) else (lambda t: O.mean_nll(d, t))
    th = np.asarray(theta, float).copy()

    def f_lib(t: Any) -> tuple[float, Any]:
        # The gate receives the total NLL and the mean-weight gradient.
        return value, gradient * W

    laplace = case["base_distribution"] == "laplace"
    shift_laplace = laplace and not isinstance(d, O.InteractionDesign)
    grad = O.grad_richardson if shift_laplace else O.grad_complex_step
    on_kink = (
        int(np.sum(~(np.abs(S._exact_h(d, th)) > S.KINK_BAND)))
        if shift_laplace
        else None
    )

    def f_ind(t: Any) -> tuple[float, Any]:
        return float(np.real(F(t))) * W, grad(F, t) * W

    prob = S.Problem(
        W,
        f_lib,
        f_ind,
        cm.A_ineq,
        cm.b_ineq,
        cm.C_eq,
        cm.d_eq,
        anchor,
        nl=cm.nonlinear_ineq,
        nonsmooth=(on_kink > 0) if shift_laplace else laplace,
        definition=d,
    )
    out = S.accept(prob, th)
    return {
        "accepted": bool(out["accepted"]),
        "strict": out["strict"]["verdict"],
        "convex": out["convex"]["verdict"],
        "mfcq": out["mfcq"]["verdict"],
        "strict_reasons": list(out["strict"].get("reasons", []))[:4],
        "on_kink": on_kink,
        "F_ind": float(np.real(F(th))),
    }


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


def support_rows(case: dict[str, Any]) -> bool:
    """Whether the fit has observation-wise exponential support rows."""
    if case["base_distribution"] != "exponential":
        return False
    if isinstance(case["basis"], InteractionBasis):
        return True
    X = case.get("X")
    has_x = X is not None and np.asarray(X).reshape(len(np.asarray(X)), -1).shape[1] > 0
    return bool(has_x or case.get("scaling") is not None)


def fit(row: dict[str, Any]) -> dict[str, Any]:
    case = A.build(row)
    kw = {k: case[k] for k in KEYS if case.get(k) is not None}
    y = case["y"]
    n = y.n if isinstance(y, CensoredData) else len(y)
    W = float(n if case.get("weights") is None else np.sum(case["weights"]))
    rec: dict[str, Any] = {
        "case": row["name"],
        "group": row.get("group"),
        "kind": case.get("kind", "shift"),
        "link": case["base_distribution"],
        "n": int(n),
        "support_rows": support_rows(case),
        "truncated": "trunc" in json.dumps(row),
        "scaled": case.get("scaling") is not None,
    }
    GATES.clear()
    EVENTS.clear()
    gc.collect()
    gc.disable()
    t0 = time.perf_counter()
    signal.alarm(TIMEOUT_S)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = optimize(
                case["basis"],
                y,
                config=OptimizerConfig(solver=SOLVER, random_state=0),
                **kw,
            )
        signal.alarm(0)
        rec["raised"] = None
    except Deadline:
        rec["raised"] = "timeout"
    except Exception as exc:  # recorded, not hidden
        signal.alarm(0)
        rec["raised"] = f"{type(exc).__name__}: {str(exc)[:240]}"
        rec["traceback_tail"] = traceback.format_exc()[-500:]
    rec["time_s"] = time.perf_counter() - t0
    gc.enable()
    rec["events"] = list(EVENTS)
    if rec["raised"] is not None:
        return rec
    theta = np.asarray(r.theta, dtype=np.float64)
    v = r.verification or {}
    rec.update(
        theta=theta.tolist(),
        theta_sha=hashlib.sha1(theta.tobytes()).hexdigest()[:16],
        F=float(-r.log_likelihood / W),
        converged=bool(r.converged),
        verdict=v.get("verdict"),
        cq=v.get("constraint_qualification"),
        reason=str(v.get("reason"))[:200],
        n_restarts=int(r.n_restarts),
        budget=r.search.budget if r.search is not None else None,
        statuses=list(r.search.statuses) if r.search is not None else None,
        message=str(r.solver_message)[:240],
    )
    try:
        rec["checker"] = checker(case, theta)
    except Exception as exc:  # recorded, not hidden
        rec["checker"] = {"error": repr(exc)[:240]}
    return rec


def env_info(label: str) -> dict[str, Any]:
    def git(*a: str) -> str:
        return subprocess.run(
            ["git", *a], capture_output=True, text=True, cwd=ROOT
        ).stdout.strip()

    return {
        "label": label,
        "commit": git("rev-parse", "HEAD"),
        "mltpy_file": mltpy.__file__,
        "optimizer_sha256": hashlib.sha256(Path(opt.__file__).read_bytes()).hexdigest(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "threads": {
            k: os.environ.get(k) for k in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS")
        },
        "random_state": 0,
    }


def main() -> None:
    label, out = sys.argv[1], Path(sys.argv[2])
    only = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        fh.write(json.dumps({"env": env_info(label)}) + "\n")
        for row in A.manifest()["cases"]:
            if only is not None and row["name"] not in only:
                continue
            rec = fit(row)
            fh.write(json.dumps(rec, default=str) + "\n")
            fh.flush()
            chk = rec.get("checker", {})
            print(
                f"{rec['case']:40s} {rec['link']:18s} sr={int(rec['support_rows'])} "
                f"{rec.get('raised') or rec.get('verdict')} acc={chk.get('accepted')} "
                f"t={rec['time_s']:.2f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
