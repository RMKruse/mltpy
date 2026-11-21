"""#225 R reference, step 1: export the four designs and mltpy's side.

Builds the four ``coverage_interval_shift_{False,True}_offset_{-0.2,+0.2}``
designs with ``research/optimizer-regressions/probe.py`` (same data, no new
draw), writes each one as a CSV that R reads, and records mltpy's side of the
comparison in ``data/mltpy_side.json``:

- the package start (``opt._initial_theta`` with the support floor);
- a fresh package-default fit on the current checkout (auglag, default
  ``OptimizerConfig``), with its verdict and auglag multipliers;
- mltpy's NLL, gradient and per-row score matrix at a set of check points
  (the fit, the package start, three strictly feasible random points and one
  point whose lowest-bin rows straddle the support, seed ``CHECK_SEED``).

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
      PYTHONPATH=src .venv/bin/python \
      research/degenerate-support-mle/r-reference/export_designs.py

No production code is changed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import platform
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = HERE / "data"

import mltpy  # noqa: E402
import mltpy.optimizer as opt  # noqa: E402
from mltpy.likelihood import negative_log_likelihood, score_matrix  # noqa: E402
from mltpy.variables import CensoringType  # noqa: E402

# Heterogeneous JSON records.
type Record = dict[str, Any]

CHECK_SEED = 225
REMEASURE_DATA_SHA = "0cde4b872d106326ff1f26b3ddb5a8835bf982c031e1241b3cefe12d36875343"


def designs() -> list[Record]:
    spec = importlib.util.spec_from_file_location(
        "regprobe", ROOT / "research/optimizer-regressions/probe.py"
    )
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    out = [c for c in mod.cases() if c["name"].startswith("coverage_interval_")]
    if len(out) != 4:
        raise RuntimeError(f"expected 4 coverage designs, found {len(out)}")
    return out


def kwargs(case: Record) -> Record:
    return dict(
        X=case["X"],
        censoring=CensoringType.INTERVAL,
        base_distribution="exponential",
        offset=case["offset"],
        scaling=case["scaling"],
    )


def remeasure_data_sha(cases: list[Record]) -> str:
    """The ``design_data_sha256`` of research/exp-offset-remeasure/run.py."""
    h = hashlib.sha256()
    for c in cases:
        for arr in (c["y"].lower, c["y"].upper, c["scaling"], c["offset"]):
            h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
        if c["X"] is not None:
            h.update(np.ascontiguousarray(c["X"], dtype=np.float64).tobytes())
    return h.hexdigest()


def support_rows(case: Record, t: np.ndarray) -> np.ndarray:
    p = case["basis"].order + 1
    X, xs, off = case["X"], case["scaling"], case["offset"]
    qd = 0 if X is None else X.shape[1]
    fac = np.exp(0.5 * (xs @ t[p + qd :]))
    shift = X @ t[p : p + qd] if qd else 0.0
    return np.asarray(t[0] * fac + shift + off)


def check_points(
    case: Record, fit: np.ndarray, start: np.ndarray
) -> list[tuple[str, np.ndarray]]:
    """Fit, start, three strictly feasible points, one straddling point."""
    rng = np.random.default_rng(CHECK_SEED)
    p = case["basis"].order + 1
    qd = 0 if case["X"] is None else case["X"].shape[1]
    pts = [("mltpy_fit", fit.copy()), ("package_start", start.copy())]
    for k in range(3):
        beta = rng.uniform(-1.0, 1.0, qd)
        gamma = rng.uniform(-0.6, 0.6, 1)
        inc = np.r_[0.0, np.cumsum(rng.exponential(0.6, p - 1))]
        t = np.r_[inc, beta, gamma]
        # Lift theta_0 so every support row has slack in (0.05, 0.5].
        g = support_rows(case, t)
        fac = np.exp(0.5 * (case["scaling"] @ t[p + qd :]))
        t[:p] += np.max(-g / fac) + rng.uniform(0.05, 0.5)
        if support_rows(case, t).min() <= 0:
            raise RuntimeError("feasible check point is not feasible")
        pts.append((f"feasible_{k + 1}", t))
    # Straddle: drop theta_0 so some lowest-bin rows have h_l < 0 < h_u
    # (both-finite rows use pexp in mlt and in mltpy, ADR 0005 #164).
    t = fit.copy()
    t[0] -= 0.05
    pts.append(("straddle_lowest_bin", t))
    return pts


def git(*a: str) -> str:
    return subprocess.run(
        ["git", *a], capture_output=True, text=True, cwd=ROOT, check=True
    ).stdout.strip()


def main() -> None:
    DATA.mkdir(exist_ok=True)
    cases = designs()
    data_sha = remeasure_data_sha(cases)
    if data_sha != REMEASURE_DATA_SHA:
        raise RuntimeError(f"design data hash {data_sha} != remeasure's")
    remeasure = json.loads(
        (ROOT / "research/exp-offset-remeasure/results.json").read_text()
    )
    out: Record = {"designs": []}
    for case in cases:
        name = case["name"]
        y, xs, X, off = case["y"], case["scaling"], case["X"], case["offset"]
        cols = {"lower": y.lower, "upper": y.upper}
        if X is not None:
            cols["xd"] = X[:, 0]
        cols["xs"] = xs[:, 0]
        cols["offset"] = off
        lines = [",".join(cols)]
        for i in range(y.n):
            lines.append(",".join(repr(float(cols[k][i])) for k in cols))
        csv = DATA / f"{name}.csv"
        csv.write_text("\n".join(lines) + "\n")
        # Exact copy for R (readBin): float64 little-endian, column-major.
        f64 = DATA / f"{name}.f64"
        f64.write_bytes(
            np.column_stack([np.asarray(v, dtype="<f8") for v in cols.values()])
            .astype("<f8")
            .tobytes(order="F")
        )
        p = case["basis"].order + 1
        start = opt._initial_theta(
            p,
            X,
            q_s=xs.shape[1],
            support_floor=opt._support_floor(True, off),
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = opt.optimize(
                case["basis"], y, **kwargs(case), config=opt.OptimizerConfig()
            )
        fit = np.asarray(res.theta, dtype=np.float64)
        old = [
            r
            for r in remeasure["records"]
            if r["case"] == name
            and r["solver"] == "auglag"
            and r["start"].startswith("package default")
        ]
        old_theta = np.asarray(old[0]["theta"], dtype=np.float64)
        pts = []
        for label, t in check_points(case, fit, start):
            v, g = negative_log_likelihood(t, case["basis"], y, gradient=True, **kwargs(case))
            S = score_matrix(t, case["basis"], y, **kwargs(case))
            pts.append(
                {
                    "label": label,
                    "theta": t.tolist(),
                    "nll": float(v),
                    "grad_nll": np.asarray(g).tolist(),
                    "scorei": np.asarray(S).tolist(),
                    "min_support_slack": float(support_rows(case, t).min()),
                }
            )
        out["designs"].append(
            {
                "name": name,
                "csv": csv.name,
                "csv_sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
                "f64": f64.name,
                "f64_sha256": hashlib.sha256(f64.read_bytes()).hexdigest(),
                "columns": list(cols),
                "n": int(y.n),
                "order": int(case["basis"].order),
                "support": [float(s) for s in case["basis"].support],
                "q_d": 0 if X is None else int(X.shape[1]),
                "q_s": int(xs.shape[1]),
                "package_start": start.tolist(),
                "mltpy_fit": {
                    "theta": fit.tolist(),
                    "nll": float(-res.log_likelihood),
                    "F": float(-res.log_likelihood / y.n),
                    "converged": bool(res.converged),
                    "verdict": (res.verification or {}).get("verdict"),
                    "reason": (res.verification or {}).get("reason"),
                    "message": str(res.solver_message)[:300],
                    "mu_ineq": None
                    if res.mu_ineq is None
                    else np.asarray(res.mu_ineq).tolist(),
                    "min_support_slack": float(support_rows(case, fit).min()),
                    "max_abs_dtheta_vs_remeasure": float(
                        np.max(np.abs(fit - old_theta))
                    ),
                    "warnings": sorted(
                        {f"{w.category.__name__}: {str(w.message)[:100]}" for w in caught}
                    ),
                },
                "check_points": pts,
            }
        )
        print(
            f"{name}: F={-res.log_likelihood / y.n:.12f} conv={res.converged} "
            f"verdict={(res.verification or {}).get('verdict')} "
            f"|dtheta vs remeasure|={np.max(np.abs(fit - old_theta)):.1e}",
            flush=True,
        )
    src = Path(mltpy.__file__).parent
    h = hashlib.sha256()
    for f in sorted(src.glob("*.py")):
        h.update(f.read_bytes())
    out["provenance"] = {
        "git_head": git("rev-parse", "HEAD"),
        "src_dirty": git("status", "--porcelain", "--", "src"),
        "library_source_sha256": h.hexdigest(),
        "design_data_sha256_remeasure_convention": data_sha,
        "check_seed": CHECK_SEED,
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
    }
    (DATA / "mltpy_side.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
