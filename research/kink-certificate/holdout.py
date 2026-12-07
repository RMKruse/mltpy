"""#271: the kink certificate's pre-registered holdout (ADR 0017, Decision 8).

Pre-registered in the resolution of #268
(https://github.com/RMKruse/mltpy/issues/268#issuecomment-7494954391):

- truncated: {exact, right} x n {100, 1000}, unscaled, delayed entry, seeds
  13-27 (60 designs), plus integer weights 0-3 at n = 1000, {exact, right} x
  seeds 13-17 (10);
- untruncated, scaled: {exact, right, left} x n {100, 1000}, seeds 6-8 (18);
- untruncated, unscaled (convex): the same grid, seeds 6-8 (18), with mlt
  1.8.4 references on the exact cells (``--export-r``, then #259's
  ``r_reference.R``);
- interaction Laplace (exact): n {100, 1000} x seeds 6-11 (12).

Shift designs come from #265's generator (``make_design``, which runs #259's
for untruncated designs), with integer weights 0-3 drawn as #259 draws them
for the weighted truncated cells. Interaction designs use #259's latent model
on one covariate, ``h(y|x) = a(y)ᵀ Θ b(x)`` with Bernstein orders 4 in y and 1
in x on (-1, 1), from their own stream ``SeedSequence([271, 1, seed, n])``.

Each design is fitted with auglag, SLSQP and trust-constr at library defaults
with ``random_state=0``. Every candidate the restart ranking scores is captured
through ``_candidate_rank``, with its point through ``_verify_point``. The
returned point and the lowest usable candidate are judged with the test
checker's ``accept`` (all four verdicts) against the independent oracle on the
gate's constraint rows. Every candidate's library verdict is logged by θ hash,
so a run on the base tree gives the K3 label diff.

Usage (single-threaded BLAS, from the repository root or a worktree with
``PYTHONPATH=<tree>/src``)::

    python holdout.py --out results/holdout_0.jsonl --shard 0/4
    python holdout.py --list
    python holdout.py --export-r DIR
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import time
import traceback
import warnings
from pathlib import Path
from typing import Any  # heterogeneous JSON records

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location(
    "kink_measure", ROOT / "research/laplace-kink-trust-constr-bfgs/measure.py"
)
assert _spec is not None and _spec.loader is not None
H = importlib.util.module_from_spec(_spec)  # #265 designs; imports #259's harness
_spec.loader.exec_module(H)
M = H.M  # #259: generator, oracle design, env info
O, S = M.O, M.S  # noqa: E741

import mltpy.optimizer as opt  # noqa: E402
from mltpy.basis import BernsteinBasis, InteractionBasis  # noqa: E402
from mltpy.optimizer import OptimizerConfig, optimize  # noqa: E402
from mltpy.variables import CensoredData  # noqa: E402

Spec = M.Spec
SOLVERS = ("auglag", "slsqp", "trust-constr")
TRUNC_SEEDS = tuple(range(13, 28))
TRUNC_W_SEEDS = tuple(range(13, 18))
GRID_SEEDS = (6, 7, 8)
INTERACTION_SEEDS = tuple(range(6, 12))
X_SUPPORT = (-1.0, 1.0)

# ---------------------------------------------------------------------------
# Candidate capture
# ---------------------------------------------------------------------------

POINTS: dict[int, tuple[Any, ...]] = {}
CALLS: list[tuple[float, int, int]] = []
_orig_verify_point = opt._verify_point
_orig_rank = opt._candidate_rank


def _verify_point(theta: Any, objective: Any, cm: Any, anchor: Any, W: Any, **k: Any):
    ev = _orig_verify_point(theta, objective, cm, anchor, W, **k)
    # The evidence object is kept alive so its id stays unique within a fit.
    POINTS[id(ev)] = (ev, np.array(theta, dtype=np.float64), objective, cm,
                      np.array(anchor, dtype=np.float64), float(W))  # fmt: skip
    return ev


def _rank(nll: float, evidence: Any) -> tuple[int, float]:
    r = _orig_rank(nll, evidence)
    CALLS.append((float(nll), int(r[0]), id(evidence)))
    return r


opt._verify_point = _verify_point
opt._candidate_rank = _rank

# ---------------------------------------------------------------------------
# Designs
# ---------------------------------------------------------------------------


def grid() -> list[Spec]:
    out: list[Spec] = []
    for c in ("exact", "right"):
        for n in (100, 1000):
            for s in TRUNC_SEEDS:
                out.append(Spec("trunc", c, n, 4, False, False, True, s))
    for c in ("exact", "right"):
        for s in TRUNC_W_SEEDS:
            out.append(Spec("trunc", c, 1000, 4, False, True, True, s))
    for sc in (True, False):
        for c in ("exact", "right", "left"):
            for n in (100, 1000):
                for s in GRID_SEEDS:
                    out.append(Spec("core", c, n, 4, sc, False, False, s))
    for n in (100, 1000):
        for s in INTERACTION_SEEDS:
            out.append(Spec("interaction", "exact", n, 4, False, False, False, s))
    return out


def stratum(spec: Spec) -> str:
    if spec.group == "interaction":
        return "interaction"
    if spec.truncated:
        return "truncated_weighted" if spec.weighted else "truncated"
    return "scaled" if spec.scaled else "convex"


def make_interaction(spec: Spec) -> dict[str, Any]:
    rng = np.random.default_rng(np.random.SeedSequence([271, 1, spec.seed, spec.n]))
    Y, X, _ = M._latent(rng, spec.n, False)
    x = X[:, 0]  # one covariate: b(x) is Bernstein order 1 on (-1, 1)
    support = (0.95 * float(Y.min()), 1.05 * float(Y.max()))
    return {
        "name": spec.name,
        "group": spec.group,
        "basis": InteractionBasis(
            BernsteinBasis(spec.order, support), BernsteinBasis(1, X_SUPPORT)
        ),
        "y": Y,
        "X": x[:, None],
        "scaling": None,
        "weights": None,
        "offset": None,
        "censoring": M.CensoringType.NONE,
        "base_distribution": "laplace",
        "spec": spec,
        "support": support,
    }


def make_design(spec: Spec) -> dict[str, Any]:
    if spec.group == "interaction":
        return make_interaction(spec)
    if spec.truncated and spec.weighted:
        # #265's truncated branch has no weights; draw them after its other
        # draws, as #259's generator does for its weighted cells.
        return _truncated_weighted(spec, M._rng(spec))
    return H.make_design(spec)


def _truncated_weighted(spec: Spec, rng: np.random.Generator) -> dict[str, Any]:
    """#265's delayed-entry branch on ``rng``, then integer weights 0-3."""
    n = spec.n
    keep_y, keep_x, keep_t = [], [], []
    got = 0
    while got < n:
        Y, X, _ = M._latent(rng, 3 * n, False)
        tl = np.exp(0.4 + 0.5 * rng.laplace(size=3 * n))
        ok = Y >= tl
        keep_y.append(Y[ok])
        keep_x.append(X[ok])
        keep_t.append(tl[ok])
        got += int(ok.sum())
    Y = np.concatenate(keep_y)[:n]
    X = np.concatenate(keep_x)[:n]
    tl = np.concatenate(keep_t)[:n]
    sel = rng.uniform(size=n) < 0.3
    if spec.censoring == "exact":
        exact, lower, upper = Y.copy(), Y.copy(), Y.copy()
        cens = M.CensoringType.NONE
    else:
        ct = tl + (Y - tl) * rng.uniform(0.3, 0.95, n)
        exact = np.where(sel, np.nan, Y)
        lower = np.where(sel, ct, Y)
        upper = np.where(sel, np.inf, Y)
        cens = M.CensoringType.RIGHT
    w = rng.integers(0, 4, n).astype(np.float64)
    finite = np.concatenate([v[np.isfinite(v)] for v in (exact, lower, upper, tl)])
    support = (0.95 * float(finite.min()), 1.05 * float(finite.max()))
    return {
        "name": spec.name,
        "group": spec.group,
        "basis": BernsteinBasis(spec.order, support),
        "y": CensoredData(exact=exact, lower=lower, upper=upper, trunc_lower=tl),
        "X": X,
        "scaling": None,
        "weights": w,
        "offset": None,
        "censoring": cens,
        "base_distribution": "laplace",
        "spec": spec,
        "oracle": (exact, lower, upper, tl),
    }


def all_designs() -> list[dict[str, Any]]:
    return [make_design(s) for s in grid()]


# ---------------------------------------------------------------------------
# Independent judgement
# ---------------------------------------------------------------------------


def oracle_design(case: dict[str, Any]) -> Any:
    if case["group"] != "interaction":
        return M._oracle_design(case)
    spec = case["spec"]
    a, ad = O.bernstein(case["y"], spec.order, case["support"])
    bx, _ = O.bernstein(case["X"][:, 0], 1, X_SUPPORT)
    return O.InteractionDesign("laplace", a, ad, bx)


def judge(case: dict[str, Any], point: tuple[Any, ...]) -> dict[str, Any]:
    """All four checker verdicts at a captured candidate."""
    _, theta, objective, cm, anchor, W = point
    d = oracle_design(case)
    F = (lambda t: O.mean_nll(d, t)) if isinstance(d, O.Design) else d.F
    h = np.abs(S._exact_h(d, theta))
    on_kink = int(np.sum(~(h > S.KINK_BAND)))

    def f_ind(t: Any) -> tuple[float, Any]:
        # Laplace is not analytic in θ: Richardson, never a complex step.
        return float(np.real(F(t))) * d.W, O.grad_richardson(F, t) * d.W

    prob = S.Problem(
        W, objective, f_ind, cm.A_ineq, cm.b_ineq, cm.C_eq, cm.d_eq, anchor,
        nl=cm.nonlinear_ineq, nonsmooth=on_kink > 0, definition=d,
    )  # fmt: skip
    out = S.accept(prob, theta)
    kink = out["kink"]
    per = kink.get("per_threshold", {})
    return {
        "accepted": bool(out["accepted"]),
        "strict": out["strict"]["verdict"],
        "convex": out["convex"]["verdict"],
        "mfcq": out["mfcq"]["verdict"],
        "kink": kink["verdict"],
        "kink_reasons": list(kink["reasons"])[:4],
        "n_kink": [row.get("n_kink") for row in per.values()],
        "n_interior": [row.get("n_interior") for row in per.values()],
        "s_dim": [row.get("s_dim") for row in per.values()],
        "stationarity": [row.get("stationarity") for row in per.values()],
        "grad_err_max": [row.get("grad_err_max") for row in per.values()],
        "cq": [row.get("constraint_qualification") for row in per.values()],
        "on_kink_1e-8": on_kink,
        "min_abs_h": float(np.min(h)) if h.size else None,
        "F_ind": float(np.real(F(theta))),
    }


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


def _sha(theta: Any) -> str:
    return hashlib.sha1(np.ascontiguousarray(theta, np.float64).tobytes()).hexdigest()[
        :16
    ]


def fit(case: dict[str, Any], solver: str, with_checker: bool) -> dict[str, Any]:
    spec = case["spec"]
    y = case["y"]
    n = y.n if isinstance(y, CensoredData) else len(y)
    w = case.get("weights")
    W = float(n if w is None else np.sum(w))
    rec: dict[str, Any] = {
        "case": case["name"],
        "stratum": stratum(spec),
        "censoring": spec.censoring,
        "n": int(n),
        "seed": spec.seed,
        "solver": solver,
        "W": W,
    }
    POINTS.clear()
    CALLS.clear()
    M.GATES.clear()
    M.EVENTS.clear()
    gc.collect()
    t0 = time.perf_counter()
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
        rec["raised"] = None
    except Exception as exc:  # recorded, not hidden
        rec["raised"] = f"{type(exc).__name__}: {str(exc)[:240]}"
        rec["traceback_tail"] = traceback.format_exc()[-500:]
    rec["time_s"] = time.perf_counter() - t0
    # Every scored candidate's library verdict, by θ hash (the K3 diff).
    cands = []
    for nll, cls, key in CALLS:
        pt = POINTS.get(key)
        ev = pt[0] if pt is not None else None
        cands.append(
            {
                "sha": _sha(pt[1]) if pt is not None else None,
                "F": nll / W,
                "class": cls,
                "verdict": None if ev is None else ev.get("verdict"),
                "reason": None if ev is None else str(ev.get("reason"))[:80],
            }
        )
    rec["candidates"] = cands
    if rec["raised"] is not None:
        return rec
    theta = np.asarray(r.theta, dtype=np.float64)
    v = r.verification or {}
    rec.update(
        sha=_sha(theta),
        F=float(-r.log_likelihood / W),
        converged=bool(r.converged),
        verdict=v.get("verdict"),
        reason=str(v.get("reason"))[:120],
        returned_solver=r.solver,
    )
    usable = [(nll, key) for nll, cls, key in CALLS if cls < 2]
    low = min(usable, key=lambda c: c[0]) if usable else None
    rec["low_F"] = None if low is None else low[0] / W
    rec["low_known"] = low is not None and low[1] in POINTS
    if not with_checker:
        return rec
    ret_point = next((p for p in POINTS.values() if np.array_equal(p[1], theta)), None)
    try:
        rec["returned"] = None if ret_point is None else judge(case, ret_point)
        if low is not None and low[1] in POINTS:
            lp = POINTS[low[1]]
            rec["low_sha"] = _sha(lp[1])
            rec["low_library"] = lp[0].get("verdict")
            rec["low_reason"] = str(lp[0].get("reason"))[:120]
            rec["low"] = judge(case, lp)
    except Exception as exc:  # recorded, not hidden
        rec["checker_error"] = repr(exc)[:300]
        rec["checker_traceback"] = traceback.format_exc()[-800:]
    return rec


def export_r(out_dir: Path) -> None:
    """Data of the mlt 1.8.4 reference cells: the convex stratum's exact cells."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for spec in grid():
        if stratum(spec) != "convex" or spec.censoring != "exact":
            continue
        case = make_design(spec)
        y = np.asarray(case["y"], float)
        cols = [y, case["X"][:, 0], case["X"][:, 1]]
        np.savetxt(
            out_dir / f"{spec.name}.txt",
            np.column_stack(cols),
            header="y x1 x2",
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
    ap.add_argument("--no-checker", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--export-r", default=None)
    args = ap.parse_args()
    if args.export_r:
        export_r(Path(args.export_r))
        return
    specs = grid()
    if args.list:
        for s in specs:
            print(s.name, stratum(s))
        print(len(specs), "designs")
        return
    i, k = (int(v) for v in args.shard.split("/"))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        fh.write(json.dumps({"env": M.env_info(), "shard": args.shard}) + "\n")
        for j, spec in enumerate(specs):
            if j % k != i:
                continue
            case = make_design(spec)
            for solver in SOLVERS:
                rec = fit(case, solver, with_checker=not args.no_checker)
                fh.write(json.dumps(rec, default=str) + "\n")
                fh.flush()
                ret = rec.get("returned") or {}
                print(
                    f"{rec['case']:52s} {solver:12s} "
                    f"{rec.get('raised') or rec.get('verdict')} "
                    f"kink={ret.get('kink')} acc={ret.get('accepted')} "
                    f"t={rec['time_s']:.2f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
