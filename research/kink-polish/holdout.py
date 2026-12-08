"""#274: the kink-aware polish's development run and pre-registered holdout.

Pre-registered in ADR 0008's amendment of 2026-12-08 and the resolution of
#273 (https://github.com/RMKruse/mltpy/issues/273#issuecomment-7531455980):

- ``--seeds dev``: #271's holdout (development, results examined freely);
- ``--seeds fresh``: the judgement holdout, #271's generator and strata with
  seeds from 28 on: truncated {exact, right} x n {100, 1000} x seeds 28-42
  (60) plus weighted n = 1000 {exact, right} x seeds 28-32 (10); untruncated
  scaled and convex {exact, right, left} x n {100, 1000} x seeds 28-30 (18 +
  18); interaction n {100, 1000} x seeds 28-33 (12). 118 designs, as #271.

Designs, candidate capture and the checker judgement are #271's
(``research/kink-certificate/holdout.py``, imported, its seed constants
replaced). Each fit adds:

- ``polish``: every ``active_set_polish`` call, with whether it had a kink
  block, converged, its reason, iterations and kink rows held;
- ``sign_aligned``: for a judged point the checker does not kink-certify
  only because the smooth gradient disagrees, the certificate recomputed with
  the library's gradient re-signed on rows where the library's and the
  oracle's ``h`` lie within 1e-12 of 0 and round to different signs. This is
  a diagnostic of ADR 0017's sign rule at roundoff, labelled as such; the
  checker's own verdict is ``returned.kink`` / ``low.kink``.

Usage (single-threaded BLAS; ``--no-checker`` for the base tree)::

    PYTHONPATH=<tree>/src python holdout.py --seeds fresh --out R.jsonl --shard i/4
    python holdout.py --seeds fresh --smoke   # one design per stratum, no output
    python holdout.py --seeds fresh --export-r DIR
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any  # heterogeneous JSON records

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
_spec = importlib.util.spec_from_file_location(
    "kink_holdout", ROOT / "research/kink-certificate/holdout.py"
)
assert _spec is not None and _spec.loader is not None
K = importlib.util.module_from_spec(_spec)  # #271: designs, capture, judge
_spec.loader.exec_module(K)
M, O, S = K.M, K.O, K.S  # noqa: E741

import mltpy.optimizer as opt  # noqa: E402
from mltpy._convergence import _laplace_exact_rows  # noqa: E402

SEEDS = {
    "dev": {
        "TRUNC_SEEDS": tuple(range(13, 28)),
        "TRUNC_W_SEEDS": tuple(range(13, 18)),
        "GRID_SEEDS": (6, 7, 8),
        "INTERACTION_SEEDS": tuple(range(6, 12)),
    },
    "fresh": {
        "TRUNC_SEEDS": tuple(range(28, 43)),
        "TRUNC_W_SEEDS": tuple(range(28, 33)),
        "GRID_SEEDS": (28, 29, 30),
        "INTERACTION_SEEDS": tuple(range(28, 34)),
    },
}

# ---------------------------------------------------------------------------
# Polish events
# ---------------------------------------------------------------------------

POLISH: list[dict[str, Any]] = []
_orig_polish = opt.active_set_polish


KINK_MAX_ITER: int | None = None


def _polish(problem: Any, theta0: Any, **kw: Any) -> Any:
    kink = getattr(problem, "kink", None) is not None
    if kink and KINK_MAX_ITER is not None:  # development experiment only
        kw = {**kw, "max_iter": KINK_MAX_ITER}
    try:
        res = _orig_polish(problem, theta0, **kw)
    except Exception as exc:
        POLISH.append({"kink": kink, "error": type(exc).__name__})
        raise
    POLISH.append(
        {
            "kink": kink,
            "converged": bool(res.converged),
            "reason": res.reason,
            "n_iter": int(res.n_iter),
            "kink_rows": int(np.size(getattr(res, "kink_working", []))),
            "moved": float(np.max(np.abs(res.theta - theta0), initial=0.0)),
        }
    )
    return res


opt.active_set_polish = _polish

# ---------------------------------------------------------------------------
# Sign-aligned kink certificate (diagnostic)
# ---------------------------------------------------------------------------

_orig_judge = K.judge


def _library_exact_h(case: dict[str, Any], theta: Any) -> Any:
    """The gate's h at positive-weight exact rows (``_laplace_exact_rows``)."""
    h, _, _ = _laplace_exact_rows(
        np.asarray(theta, dtype=np.float64), case["basis"], case["y"], case.get("X"),
        case.get("weights"), case.get("offset"), case.get("scaling"), {},
    )  # fmt: skip
    return h


def _row_mask(d: Any) -> Any:
    """Full-length mask of the rows ``S._exact_h`` returns, in their order."""
    keep = S._weights(d) > 0
    if isinstance(d, O.Design):
        keep &= np.isfinite(d.exact)
    return keep


def _sign_aligned(case: dict[str, Any], point: tuple[Any, ...]) -> dict[str, Any]:
    _, theta, objective, cm, anchor, W = point
    d = K.oracle_design(case)
    h_or = np.real(S._exact_h(d, theta))
    h_lib = _library_exact_h(case, theta)
    if h_lib.shape != h_or.shape:
        return {"sign_error": f"row count {h_lib.shape} vs {h_or.shape}"}
    flip = (np.abs(h_or) <= 1e-12) & (np.abs(h_lib) <= 1e-12)
    flip &= np.sign(h_or) != np.sign(h_lib)
    out: dict[str, Any] = {"sign_flips": int(flip.sum())}
    if not flip.any():
        return out
    keep = _row_mask(d)
    Jh = O.kink_jacobian(d, theta, keep)
    w = S._weights(d)[keep]
    # The library's total-NLL gradient carries sign(h_lib) w ∇h on those rows;
    # re-sign it with the oracle's sign, which the certificate subtracts.
    corr = ((np.sign(h_or) - np.sign(h_lib)) * w)[flip] @ Jh[flip]

    def objective_aligned(t: Any) -> tuple[float, Any]:
        f, g = objective(t)
        if np.array_equal(t, theta):
            g = np.asarray(g, float) + corr
        return f, g

    F = (lambda t: O.mean_nll(d, t)) if isinstance(d, O.Design) else d.F

    def f_ind(t: Any) -> tuple[float, Any]:
        return float(np.real(F(t))) * d.W, O.grad_richardson(F, t) * d.W

    prob = S.Problem(
        W, objective_aligned, f_ind, cm.A_ineq, cm.b_ineq, cm.C_eq, cm.d_eq,
        anchor, nl=cm.nonlinear_ineq,
        nonsmooth=bool(np.any(np.abs(h_or) <= S.KINK_BAND)), definition=d,
    )  # fmt: skip
    kink = S.accept(prob, theta)["kink"]
    out["sign_aligned"] = kink["verdict"]
    out["sign_aligned_reasons"] = list(kink["reasons"])[:3]
    return out


def judge(case: dict[str, Any], point: tuple[Any, ...]) -> dict[str, Any]:
    out = _orig_judge(case, point)
    reasons = out.get("kink_reasons") or []
    if out.get("kink") != "not certified" or not (
        len(reasons) == 1 and reasons[0].startswith("smooth gradient disagrees")
    ):
        return out
    try:  # a diagnostic: it never costs the checker's own record
        out.update(_sign_aligned(case, point))
    except Exception as exc:
        out["sign_error"] = repr(exc)[:200]
    return out


K.judge = judge

# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


LAST: dict[str, Any] = {}
_orig_optimize = K.optimize


def _optimize(*args: Any, **kwargs: Any) -> Any:
    LAST.clear()
    r = _orig_optimize(*args, **kwargs)
    LAST["message"] = str(r.solver_message)
    return r


K.optimize = _optimize


def fit(case: dict[str, Any], solver: str, with_checker: bool) -> dict[str, Any]:
    POLISH.clear()
    rec = K.fit(case, solver, with_checker)
    rec["polish"] = list(POLISH)
    rec["message"] = LAST.get("message", "")[-400:]
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", choices=tuple(SEEDS), required=True)
    ap.add_argument("--out")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--no-checker", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--export-r", default=None)
    ap.add_argument("--solvers", default=",".join(K.SOLVERS))
    ap.add_argument(
        "--kink-max-iter",
        type=int,
        default=None,
        help="development only: the kink-aware polish's iteration limit",
    )
    args = ap.parse_args()
    global KINK_MAX_ITER
    KINK_MAX_ITER = args.kink_max_iter
    for name, value in SEEDS[args.seeds].items():
        setattr(K, name, value)
    if args.export_r:
        K.export_r(Path(args.export_r))
        return
    specs = K.grid()
    if args.list:
        for s in specs:
            print(s.name, K.stratum(s))
        print(len(specs), "designs")
        return
    if args.smoke:
        # One design per stratum, fitted to check the harness; nothing is
        # printed but whether each fit ran.
        seen: set[str] = set()
        for spec in specs:
            st = K.stratum(spec)
            if st in seen:
                continue
            seen.add(st)
            rec = fit(K.make_design(spec), "auglag", with_checker=True)
            ran = rec.get("raised") is None and "checker_error" not in rec
            print(f"{st:20s} ran={ran}", flush=True)
        return
    i, k = (int(v) for v in args.shard.split("/"))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        head = {
            "env": M.env_info(),
            "shard": args.shard,
            "seeds": args.seeds,
            "kink_max_iter": args.kink_max_iter,
        }
        fh.write(json.dumps(head) + "\n")
        for j, spec in enumerate(specs):
            if j % k != i:
                continue
            case = K.make_design(spec)
            for solver in args.solvers.split(","):
                rec = fit(case, solver, with_checker=not args.no_checker)
                fh.write(json.dumps(rec, default=str) + "\n")
                fh.flush()
                print(
                    f"{rec['case']:52s} {solver:12s} "
                    f"{rec.get('raised') or rec.get('verdict')} t={rec['time_s']:.2f}s",
                    flush=True,
                )


if __name__ == "__main__":
    main()
