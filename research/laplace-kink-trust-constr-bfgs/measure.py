"""#265: Laplace kink fits on shift-path trust-constr, exact Hessian vs BFGS.

Holdout for the pre-registered rule
(https://github.com/RMKruse/mltpy/issues/265#issuecomment-7490398327).
#259's run (``research/laplace-shift-trust-constr-hessian/``) is the
discovery set; this script reuses its harness unchanged (route patch, gate
capture, checker, fit loop) by importing it, and only defines new designs:

- untruncated kink grid: #259's kink cells (exact, right, left; core, order
  and weight slices) on seeds 3, 4, 5 (90 designs);
- truncated: {exact, right} x n {100, 1000}, unscaled, with left truncation
  (delayed entry), seeds 3-12 (40 designs; see ``TRUNC_SEEDS``);
- #180's Laplace shift designs that are kink fits (24), in their strata.

Censored-only designs are not measured: they keep the exact Hessian (ADR 0012
Decision 7).

Usage (single-threaded BLAS, from the repository root or a worktree with
``PYTHONPATH=<worktree>/src``)::

    python measure.py --out results/holdout.jsonl [--shard i/k]
    python measure.py --list
    python measure.py --export-r DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any  # heterogeneous JSON records

import numpy as np

HERE = Path(__file__).resolve().parent
DISCOVERY = HERE.parent / "laplace-shift-trust-constr-hessian"
sys.path.insert(0, str(DISCOVERY))
import measure as M  # noqa: E402  (#259 harness; importing applies its route patch)

from mltpy.basis import BernsteinBasis  # noqa: E402
from mltpy.variables import CensoredData  # noqa: E402

Spec = M.Spec
KINK_CENSORING = ("exact", "right", "left")
GRID_SEEDS = (3, 4, 5)
# Pre-registered: {unscaled, scaled} x seeds 3-7. The library refuses
# ``scaling=`` with truncation (NotImplementedError), so, before any result
# was examined, RMKruse replaced the 20 scaled designs with unscaled seeds 8-12.
TRUNC_SEEDS = (3, 4, 5, 6, 7, 8, 9, 10, 11, 12)


def grid() -> list[Spec]:
    out: list[Spec] = []
    for c in KINK_CENSORING:
        for n in (100, 1000, 10_000):
            for sc in (False, True):
                for s in GRID_SEEDS:
                    out.append(Spec("core", c, n, 4, sc, False, False, s))
    for o in (2, 8):
        for c in KINK_CENSORING:
            for s in GRID_SEEDS:
                out.append(Spec("order", c, 1000, o, False, False, False, s))
    for c in KINK_CENSORING:
        for sc in (False, True):
            for s in GRID_SEEDS:
                out.append(Spec("weights", c, 1000, 4, sc, True, False, s))
    for c in ("exact", "right"):
        for n in (100, 1000):
            for s in TRUNC_SEEDS:
                out.append(Spec("trunc", c, n, 4, False, False, True, s))
    return out


def make_design(spec: Spec) -> dict[str, Any]:
    """#259's generator; truncated designs may also be scaled here.

    Untruncated designs are #259's ``make_design`` verbatim. For truncated
    designs this repeats its delayed-entry branch, keeping the scale
    covariate of the accepted rows when ``spec.scaled``.
    """
    if not spec.truncated:
        return M.make_design(spec)
    rng = M._rng(spec)
    n = spec.n
    keep_y, keep_x, keep_s, keep_t = [], [], [], []
    got = 0
    while got < n:
        Y, X, Xs = M._latent(rng, 3 * n, spec.scaled)
        tl = np.exp(0.4 + 0.5 * rng.laplace(size=3 * n))
        ok = Y >= tl
        keep_y.append(Y[ok])
        keep_x.append(X[ok])
        keep_t.append(tl[ok])
        if Xs is not None:
            keep_s.append(Xs[ok])
        got += int(ok.sum())
    Y = np.concatenate(keep_y)[:n]
    X = np.concatenate(keep_x)[:n]
    tl = np.concatenate(keep_t)[:n]
    Xs = np.concatenate(keep_s)[:n] if spec.scaled else None
    sel = rng.uniform(size=n) < 0.3
    if spec.censoring == "exact":
        exact, lower, upper = Y.copy(), Y.copy(), Y.copy()
        cens = M.CensoringType.NONE
    elif spec.censoring == "right":
        ct = tl + (Y - tl) * rng.uniform(0.3, 0.95, n)
        exact = np.where(sel, np.nan, Y)
        lower = np.where(sel, ct, Y)
        upper = np.where(sel, np.inf, Y)
        cens = M.CensoringType.RIGHT
    else:
        raise ValueError(f"truncated censoring must be exact or right, got {spec}")
    finite = np.concatenate([v[np.isfinite(v)] for v in (exact, lower, upper, tl)])
    support = (0.95 * float(finite.min()), 1.05 * float(finite.max()))
    return {
        "name": spec.name,
        "group": spec.group,
        "basis": BernsteinBasis(spec.order, support),
        "y": CensoredData(exact=exact, lower=lower, upper=upper, trunc_lower=tl),
        "X": X,
        "scaling": Xs,
        "weights": None,
        "offset": None,
        "censoring": cens,
        "base_distribution": "laplace",
        "spec": spec,
        "oracle": (exact, lower, upper, tl),
    }


def all_designs() -> list[dict[str, Any]]:
    corpus = [c for c in M.corpus_designs() if M._has_exact(c)]
    return [make_design(s) for s in grid()] + corpus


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
    ap.add_argument("--routes", default=",".join(M.ROUTES))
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
            print(d["name"], d["group"], "truncated" if _truncated(d) else "")
        print(len(designs), "designs")
        return
    i, k = (int(v) for v in args.shard.split("/"))
    only = set(args.only.split(",")) if args.only else None
    routes = args.routes.split(",")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        fh.write(json.dumps({"env": M.env_info(), "shard": args.shard}) + "\n")
        M.fit(designs[0], routes[0])  # process warm-up, not recorded
        for j, case in enumerate(designs):
            if j % k != i or (only is not None and case["name"] not in only):
                continue
            for route in routes:
                rec = M.fit(case, route)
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


def _truncated(case: dict[str, Any]) -> bool:
    y = case["y"]
    return isinstance(y, CensoredData) and (
        y.trunc_lower is not None or y.trunc_upper is not None
    )


if __name__ == "__main__":
    main()
