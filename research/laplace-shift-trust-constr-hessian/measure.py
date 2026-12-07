"""#259: shift-path trust-constr on Laplace, exact Hessian versus BFGS.

Pre-registered on the ticket before any measurement
(https://github.com/RMKruse/mltpy/issues/259#issuecomment-7479536618).

Routes
------
``hess``
    The library as it stands: trust-constr with the exact objective Hessian and
    ``initial_barrier_parameter = 1e-6`` (ADR 0012).
``bfgs``
    The Laplace interaction rule (ADR 0012 Decision 5): every trust-constr
    ``minimize`` call gets ``hess=None`` and SciPy's default barrier, i.e. the
    options ``_scipy_options`` returns. Nothing else changes.
``auglag``, ``slsqp``
    The library's other solvers, as F references only.

Every fit runs the full library pipeline (SLSQP refinement, ADR 0012 Decision 6
polish, restarts, ranking) with ``random_state=0``; only the trust-constr
``minimize`` call is patched, in this process. Each trust-constr attempt's raw
objective value is logged. Each returned θ is judged by the library gate and by
the test checker's ``accept`` against the independent likelihood oracle, on the
constraint rows of the gate's final call (as in
``research/trust-constr-polish-widening/corpus.py``). Unlike that script, a
Laplace fit is declared nonsmooth to the checker only when a positive-weight
exact row lies on the kink (``|h| <= KINK_BAND``), as the library does, so
censored-only fits can be accepted. The oracle gradient is
``grad_richardson``: Laplace is outside ``_likelihood_oracle.ANALYTIC``, so a
complex step loses the |h| derivative (as copied from that script, it
rejected every off-kink fit on 'library gradient disagrees with oracle').

Usage (single-threaded BLAS, from the repository root or a worktree with
``PYTHONPATH=<worktree>/src``)::

    python measure.py --out results/grid.jsonl [--shard i/k] [--routes ...]
    python measure.py --list            # print the design list
    python measure.py --export-r DIR    # write the R reference cells' data
"""

from __future__ import annotations

import argparse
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any  # heterogeneous JSON records

import numpy as np
import scipy
from numpy.typing import NDArray

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORPUS = ROOT / "research/solver-mandatory-corpus"
sys.path.insert(0, str(CORPUS))
sys.path.insert(0, str(ROOT / "tests"))
import _likelihood_oracle as O  # noqa: E402
import _solver_checker as S  # noqa: E402
import run as A  # noqa: E402  (#180 corpus builder)

import mltpy  # noqa: E402
import mltpy.optimizer as opt  # noqa: E402
from mltpy.basis import BernsteinBasis  # noqa: E402
from mltpy.optimizer import OptimizerConfig, optimize  # noqa: E402
from mltpy.variables import CensoredData, CensoringType  # noqa: E402

Arr = NDArray[np.float64]
ROUTES = ("hess", "bfgs", "auglag", "slsqp")
CENSORING = ("exact", "right", "left", "interval", "current_status")
BETA = np.array([0.8, -0.5])
GAMMA = np.array([0.6])
TIMEOUT_S = 900


class Deadline(BaseException):
    """Survives the library's broad ``except Exception`` handlers."""


def _alarm(*_: Any) -> None:
    raise Deadline


signal.signal(signal.SIGALRM, _alarm)

# ---------------------------------------------------------------------------
# Route patch and instrumentation
# ---------------------------------------------------------------------------

ROUTE = {"name": "hess"}
GATES: dict[bytes, tuple[float, Arr, Any, Arr]] = {}
EVENTS: list[dict[str, Any]] = []

_orig_minimize = opt.minimize
_orig_verify = opt.verify
_orig_polish_attempt = opt._polish_scipy_attempt
_orig_scipy_polish = opt._scipy_polish


def _key(theta: Any) -> bytes:
    return np.ascontiguousarray(np.asarray(theta, dtype=np.float64)).tobytes()


def _minimize(fun: Any, x0: Any, *args: Any, **kw: Any) -> Any:
    if kw.get("method") != "trust-constr":
        return _orig_minimize(fun, x0, *args, **kw)
    rec: dict[str, Any] = {"event": "trust-constr", "route": ROUTE["name"]}
    if ROUTE["name"] == "bfgs":
        kw["hess"] = None
        opts = dict(kw.get("options") or {})
        opts.pop("initial_barrier_parameter", None)
        kw["options"] = opts
    rec["hess"] = kw.get("hess") is not None
    rec["initial_barrier"] = (kw.get("options") or {}).get("initial_barrier_parameter")
    t0 = time.perf_counter()
    try:
        res = _orig_minimize(fun, x0, *args, **kw)
    except Exception as exc:  # recorded, then re-raised to the library
        rec["raised"] = repr(exc)[:300]
        EVENTS.append(rec)
        raise
    rec.update(
        time_s=time.perf_counter() - t0,
        status=int(res.status),
        success=bool(res.success),
        nit=int(res.nit),
        raw_fun=float(res.fun),
        constr_violation=float(getattr(res, "constr_violation", np.nan)),
        barrier=float(getattr(res, "barrier_parameter", np.nan)),
        message=str(res.message)[:120],
    )
    EVENTS.append(rec)
    return res


def _verify(
    theta: Any, value: Any, gradient: Any, cm: Any, anchor: Any, *a: Any, **k: Any
) -> Any:
    GATES[_key(theta)] = (
        float(value),
        np.array(gradient, dtype=np.float64),
        cm,
        np.array(anchor),
    )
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


opt.minimize = _minimize
opt.verify = _verify

opt._polish_scipy_attempt = _polish_attempt
opt._scipy_polish = _scipy_polish

# ---------------------------------------------------------------------------
# Designs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Spec:
    group: str  # core, order, weights, trunc
    censoring: str
    n: int
    order: int
    scaled: bool
    weighted: bool
    truncated: bool
    seed: int

    @property
    def name(self) -> str:
        return (
            f"{self.group}_{self.censoring}_n{self.n}_o{self.order}"
            f"_s{int(self.scaled)}_w{int(self.weighted)}_t{int(self.truncated)}"
            f"_seed{self.seed}"
        )


def grid() -> list[Spec]:
    out: list[Spec] = []
    for c in CENSORING:
        for n in (100, 1000, 10_000):
            for sc in (False, True):
                for s in range(3):
                    out.append(Spec("core", c, n, 4, sc, False, False, s))
    for o in (2, 8):
        for c in CENSORING:
            for s in range(3):
                out.append(Spec("order", c, 1000, o, False, False, False, s))
    for c in CENSORING:
        for sc in (False, True):
            for s in range(3):
                out.append(Spec("weights", c, 1000, 4, sc, True, False, s))
    for c in ("exact", "right"):
        for s in range(3):
            out.append(Spec("trunc", c, 1000, 4, False, False, True, s))
    return out


def _rng(spec: Spec) -> np.random.Generator:
    ss = np.random.SeedSequence(
        [
            259,
            spec.seed,
            spec.n,
            spec.order,
            CENSORING.index(spec.censoring),
            int(spec.scaled),
            int(spec.weighted),
            int(spec.truncated),
        ]
    )
    return np.random.default_rng(ss)


def _latent(
    rng: np.random.Generator, m: int, scaled: bool
) -> tuple[Arr, Arr, Arr | None]:
    """Well-specified Laplace shift(-scale) model on h0(y) = 2 (log y - 0.7).

    mltpy's h = h0(y) exp(0.5 x_s γ) + x β = Z ~ Laplace(0, 1), so
    log Y = 0.7 + 0.5 (Z - x β) exp(-0.5 x_s γ).
    """
    X = rng.uniform(-1.0, 1.0, (m, 2))
    Xs = rng.uniform(-1.0, 1.0, (m, 1)) if scaled else None
    Z = rng.laplace(size=m)
    s = np.exp(-0.5 * (Xs @ GAMMA)) if Xs is not None else 1.0
    Y = np.exp(0.7 + 0.5 * (Z - X @ BETA) * s)
    return Y, X, Xs


def make_design(spec: Spec) -> dict[str, Any]:
    rng = _rng(spec)
    n = spec.n
    if spec.truncated:
        # Delayed entry: independent entry times, keep rows with Y >= entry.
        keep_y, keep_x, keep_t = [], [], []
        got = 0
        while got < n:
            Y, X, _ = _latent(rng, 3 * n, False)
            tl = np.exp(0.4 + 0.5 * rng.laplace(size=3 * n))
            ok = Y >= tl
            keep_y.append(Y[ok])
            keep_x.append(X[ok])
            keep_t.append(tl[ok])
            got += int(ok.sum())
        Y = np.concatenate(keep_y)[:n]
        X = np.concatenate(keep_x)[:n]
        tl = np.concatenate(keep_t)[:n]
        Xs = None
    else:
        Y, X, Xs = _latent(rng, n, spec.scaled)
        tl = None
    sel = rng.uniform(size=n) < 0.3
    c = spec.censoring
    if c == "exact":
        exact, lower, upper = Y.copy(), Y.copy(), Y.copy()
        cens = CensoringType.NONE
    elif c == "right":
        if tl is None:
            ct = Y * rng.uniform(0.33, 0.95, n)
        else:
            ct = tl + (Y - tl) * rng.uniform(0.3, 0.95, n)
        exact = np.where(sel, np.nan, Y)
        lower = np.where(sel, ct, Y)
        upper = np.where(sel, np.inf, Y)
        cens = CensoringType.RIGHT
    elif c == "left":
        ut = Y * rng.uniform(1.05, 3.0, n)
        exact = np.where(sel, np.nan, Y)
        lower = np.where(sel, -np.inf, Y)
        upper = np.where(sel, ut, Y)
        cens = CensoringType.LEFT
    elif c == "interval":
        exact = np.full(n, np.nan)
        lower = Y * rng.uniform(0.5, 0.95, n)
        upper = Y * rng.uniform(1.05, 2.0, n)
        cens = CensoringType.INTERVAL
    elif c == "current_status":
        inspect = np.exp(0.7 + 0.5 * rng.laplace(size=n))
        left = Y <= inspect
        exact = np.full(n, np.nan)
        lower = np.where(left, -np.inf, inspect)
        upper = np.where(left, inspect, np.inf)
        cens = CensoringType.INTERVAL
    else:
        raise ValueError(c)
    w = rng.integers(0, 4, n).astype(np.float64) if spec.weighted else None
    finite = np.concatenate(
        [v[np.isfinite(v)] for v in (exact, lower, upper)]
        + ([tl] if tl is not None else [])
    )
    support = (0.95 * float(finite.min()), 1.05 * float(finite.max()))
    if c == "exact" and tl is None:
        y: Arr | CensoredData = Y
    else:
        y = CensoredData(exact=exact, lower=lower, upper=upper, trunc_lower=tl)
    return {
        "name": spec.name,
        "group": spec.group,
        "basis": BernsteinBasis(spec.order, support),
        "y": y,
        "X": X,
        "scaling": Xs,
        "weights": w,
        "offset": None,
        "censoring": cens,
        "base_distribution": "laplace",
        "spec": spec,
        "oracle": (exact, lower, upper, tl),
    }


def corpus_designs() -> list[dict[str, Any]]:
    """The #180 corpus's Laplace shift designs (27)."""
    out = []
    for row in A.manifest()["cases"]:
        if row["group"] == "historical_interactions":
            continue
        if row.get("features", {}).get("link") != "laplace":
            continue
        case = A.build(row)
        if case.get("kind") == "interaction":
            continue
        y = case["y"]
        case["oracle"] = (y.exact, y.lower, y.upper, y.trunc_lower, y.trunc_upper)
        case["group"] = "corpus"
        out.append(case)
    return out


def all_designs() -> list[dict[str, Any]]:
    return [make_design(s) for s in grid()] + corpus_designs()


# ---------------------------------------------------------------------------
# Independent judgement
# ---------------------------------------------------------------------------


def _oracle_design(case: dict[str, Any]) -> Any:
    basis = case["basis"]
    o = case["oracle"]
    exact, lower, upper, tl = o[0], o[1], o[2], o[3]
    tu = o[4] if len(o) > 4 else None
    X = case.get("X")
    Xd = None if X is None else np.asarray(X, float).reshape(len(exact), -1)
    if Xd is not None and Xd.shape[1] == 0:
        Xd = None
    sc = case.get("scaling")
    Xs = None if sc is None else np.asarray(sc, float).reshape(len(exact), -1)
    return O.Design(
        "laplace",
        basis.order,
        basis.support,
        np.asarray(exact, float),
        np.asarray(lower, float),
        np.asarray(upper, float),
        X=Xd,
        Xs=Xs,
        offset=case.get("offset"),
        weights=case.get("weights"),
        tl=tl,
        tu=tu,
    )


def checker(case: dict[str, Any], theta: Arr) -> dict[str, Any]:
    gate = GATES.get(_key(theta))
    if gate is None:
        return {"skip": "no gate call at the returned theta"}
    d = _oracle_design(case)
    value, gradient, cm, anchor = gate
    W = d.W
    th = np.asarray(theta, float).copy()
    on_kink = int(np.sum(~(np.abs(S._exact_h(d, th)) > S.KINK_BAND)))

    def F(t: Any) -> Any:
        return O.mean_nll(d, t)

    def f_lib(t: Any) -> tuple[float, Arr]:
        # The gate receives the total NLL and the mean-weight gradient.
        return value, gradient * W

    def f_ind(t: Any) -> tuple[float, Arr]:
        # Laplace is not analytic (|h|): the oracle's Richardson route, as in
        # tests/test_weights_offset.py, never a complex step.
        return float(np.real(F(t))) * W, O.grad_richardson(F, t) * W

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
        nonsmooth=on_kink > 0,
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


def _has_exact(case: dict[str, Any]) -> bool:
    exact = np.asarray(case["oracle"][0], float)
    w = case.get("weights")
    keep = np.isfinite(exact)
    if w is not None:
        keep &= np.asarray(w) > 0
    return bool(np.any(keep))


def fit(case: dict[str, Any], route: str) -> dict[str, Any]:
    ROUTE["name"] = route if route in ("hess", "bfgs") else "library"
    solver = "trust-constr" if route in ("hess", "bfgs") else route
    y = case["y"]
    n = y.n if isinstance(y, CensoredData) else len(y)
    w = case.get("weights")
    W = float(n if w is None else np.sum(w))
    rec: dict[str, Any] = {
        "case": case["name"],
        "group": case["group"],
        "route": route,
        "n": int(n),
        "order": int(case["basis"].order),
        "scaled": case.get("scaling") is not None,
        "weighted": w is not None,
        "truncated": isinstance(y, CensoredData)
        and (y.trunc_lower is not None or y.trunc_upper is not None),
        "has_exact": _has_exact(case),
    }
    if "spec" in case:
        rec["censoring"] = case["spec"].censoring
        rec["seed"] = case["spec"].seed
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
                X=case.get("X"),
                censoring=case["censoring"],
                config=OptimizerConfig(solver=solver, random_state=0),  # type: ignore[arg-type]
                base_distribution="laplace",
                weights=w,
                offset=case.get("offset"),
                scaling=case.get("scaling"),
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


def env_info() -> dict[str, Any]:
    def git(*a: str) -> str:
        return subprocess.run(
            ["git", *a], capture_output=True, text=True, cwd=ROOT
        ).stdout.strip()

    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty_src": bool(git("status", "--porcelain", "src")),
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


def export_r(out_dir: Path) -> None:
    """Data of the R reference cells: exact, unscaled, untruncated, n <= 1000."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in grid():
        if spec.censoring != "exact" or spec.scaled or spec.truncated or spec.n > 1000:
            continue
        case = make_design(spec)
        y = np.asarray(case["y"], float)
        cols = [y, case["X"][:, 0], case["X"][:, 1]]
        hdr = "y x1 x2"
        if case["weights"] is not None:
            cols.append(case["weights"])
            hdr += " w"
        np.savetxt(
            out_dir / f"{spec.name}.txt",
            np.column_stack(cols),
            header=hdr,
            comments="",
            fmt="%.17g",
        )
        rows.append(
            {
                "case": spec.name,
                "order": spec.order,
                "support": list(case["basis"].support),
            }
        )
    (out_dir / "cells.json").write_text(json.dumps(rows, indent=1) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--routes", default=",".join(ROUTES))
    ap.add_argument("--only", default=None, help="comma list of case names")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--export-r", default=None)
    args = ap.parse_args()
    if args.export_r:
        export_r(Path(args.export_r))
        return
    designs = all_designs()
    if args.list:
        for d in designs:
            print(d["name"], d["group"])
        print(len(designs), "designs")
        return
    i, k = (int(v) for v in args.shard.split("/"))
    only = set(args.only.split(",")) if args.only else None
    routes = args.routes.split(",")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        fh.write(json.dumps({"env": env_info(), "shard": args.shard}) + "\n")
        fit(designs[0], routes[0])  # process warm-up, not recorded
        for j, case in enumerate(designs):
            if j % k != i or (only is not None and case["name"] not in only):
                continue
            for route in routes:
                rec = fit(case, route)
                fh.write(json.dumps(rec, default=str) + "\n")
                fh.flush()
                chk = rec.get("checker", {})
                print(
                    f"{rec['case']:48s} {route:6s} "
                    f"{rec.get('raised') or rec.get('verdict')} "
                    f"acc={chk.get('accepted')} F={rec.get('F')} "
                    f"t={rec['time_s']:.2f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
