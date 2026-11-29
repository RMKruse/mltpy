"""Corpus record of the MFCQ certificate (ADR 0011).

Evidence for
[MFCQ certificate in the test checker](https://github.com/RMKruse/mltpy/issues/236).
Every point goes through ``accept`` in ``tests/_solver_checker.py``, which
records the strict verdict, the convex KKT certificate's and the MFCQ
certificate's, with the MFCQ margin t* at each activity threshold. Three sets:

``exp-offset``
    The 57 returned points of the four nonzero-offset exponential interval
    designs, as saved in ``research/exp-offset-remeasure/results.json`` and
    built by that harness (ADR 0011, Decision 7).
``sparse-support``
    The 36 frozen sparse-support cells, refitted on the code under test by the
    worker of ``research/sparse-support-acceptance/run.py`` (trust-constr, the
    frozen data and starts), as ``research/convex-kkt-certificate/replay.py``
    does.
``breadth``
    The 62 all-active scaled exponential fits of
    ``research/degenerate-support-mle/structure/breadth.json`` (classes C and
    D): each saved point, and a refit of each design on the code under test
    with ``breadth.py``'s own call. The checker problem is built independently
    of the library: the oracle, the monotonicity rows and the nonlinear support
    rows of ADR 0005, normalised at the package start.

This is recorded evidence, not acceptance of those fits; library reporting is
unchanged. Run from the repository root (about three minutes):

    env PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\
      VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \\
      PYTHONWARNINGS=ignore \\
      .venv/bin/python research/mfcq-certificate/replay.py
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
import warnings
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "research/degenerate-support-mle/structure"))

import _likelihood_oracle as O  # noqa: E402
import _solver_checker as S  # noqa: E402

import mltpy.optimizer as opt  # noqa: E402
from mltpy import ConditionalTransformationModel, OptimizerConfig  # noqa: E402
from mltpy.likelihood import negative_log_likelihood  # noqa: E402
from mltpy.variables import CensoredData  # noqa: E402

type Record = dict[str, Any]

EXP_OFFSET = ROOT / "research/exp-offset-remeasure"
BREADTH = ROOT / "research/degenerate-support-mle/structure/breadth.json"


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clean(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if np.isfinite(f) else str(f)
    if isinstance(v, (np.integer, np.bool_)):
        return v.item()
    return v


def verdicts(prob: S.Problem, theta: np.ndarray) -> Record:
    """All three verdicts at one point, with the MFCQ diagnostics."""
    out = S.accept(prob, theta)
    strict, convex, mfcq = out["strict"], out["convex"], out["mfcq"]
    return {
        "accepted": out["accepted"],
        "strict_verdict": strict["verdict"],
        "strict_reasons": strict["reasons"],
        "convex_verdict": convex["verdict"],
        "mfcq_verdict": mfcq["verdict"],
        "mfcq_reasons": mfcq["reasons"],
        "residual_pass": mfcq.get("residual_pass"),
        "t_star": mfcq.get("t_star"),
        "n_active": {
            tau: row["n_active"] for tau, row in strict.get("per_threshold", {}).items()
        },
        "rank": {
            tau: row["rank"] for tau, row in strict.get("per_threshold", {}).items()
        },
        "stationarity": {
            tau: row["stationarity"]
            for tau, row in strict.get("per_threshold", {}).items()
        },
    }


# ---------------------------------------------------------------------------
# The four nonzero-offset exponential interval designs (#212)
# ---------------------------------------------------------------------------


def exp_offset() -> list[Record]:
    harness = load(EXP_OFFSET / "run.py", "exp_offset_remeasure")
    problems = {}
    for case in harness.designs():
        basis, y = case["basis"], case["y"]
        design = O.Design(
            "exponential",
            basis.order,
            tuple(basis.support),
            y.exact,
            y.lower,
            y.upper,
            X=case["X"],
            Xs=case["scaling"],
            offset=case["offset"],
        )
        prob = harness.problem(case, harness.package_start(case))
        problems[case["name"]] = case, replace(prob, definition=design)
    saved = json.loads((EXP_OFFSET / "results.json").read_text())["records"]
    records = []
    for r in saved:
        if r.get("theta") is None:
            continue
        case, prob = problems[r["case"]]
        theta = np.array(r["theta"])
        p = case["basis"].order + 1
        vertex = max(
            float(np.abs(theta[0] + case["offset"]).max()),
            float(np.abs(theta[p:]).max()),
        )
        records.append(
            {
                "case": r["case"],
                "solver": r["solver"],
                "start": r["start"],
                "vertex_distance": vertex,
                **verdicts(prob, theta),
            }
        )
        print(r["case"], r["solver"], r["start"][:30], records[-1]["mfcq_verdict"])
    return records


# ---------------------------------------------------------------------------
# The 36 frozen sparse-support cells
# ---------------------------------------------------------------------------


def sparse_support() -> list[Record]:
    convex_replay = load(
        ROOT / "research/convex-kkt-certificate/replay.py", "convex_replay"
    )
    run = convex_replay.load_harness()
    checker, optimizer = run.S, run.opt
    captured: dict[str, Any] = {}
    original_check = checker.check

    def observed_check(prob: Any, theta: Any) -> Any:
        record = original_check(prob, theta)
        captured.update(prob=prob, theta=np.asarray(theta, dtype=float), record=record)
        return record

    records = []
    for job in convex_replay.frozen_jobs(run):
        saved_loop = optimizer._restart_loop
        captured.clear()
        checker.check = observed_check
        started = time.monotonic()
        try:
            run.worker(list(job))
            error = None
        except Exception as exc:  # recorded as evidence, the replay continues
            error = repr(exc)
        finally:
            optimizer._restart_loop = saved_loop
            checker.check = original_check
        entry: Record = {
            "job": list(job),
            "error": error,
            "wall_s": time.monotonic() - started,
        }
        if error is None:
            prob = replace(
                captured["prob"], definition=convex_replay.definition(run, job[0])
            )
            entry.update(verdicts(prob, captured["theta"]))
            if entry["strict_verdict"] != captured["record"]["verdict"]:
                raise RuntimeError(f"{job}: strict verdict not reproduced")
        records.append(entry)
        print(job, entry.get("strict_verdict"), entry.get("mfcq_verdict"), error or "")
    return records


# ---------------------------------------------------------------------------
# The 62 all-active scaled exponential fits (#225, fact 5)
# ---------------------------------------------------------------------------


def breadth_problem(d: Record) -> S.Problem:
    """Oracle, monotonicity rows and nonlinear support rows, without library rows.

    Support (ADR 0005): h(a|x_i) >= 0 at the support's lower end a, that is
    theta_0 * exp(0.5 x_s,i gamma) + x_i beta + offset_i >= 0.
    """
    basis, y = d["basis"], d["y"]
    cd = y if isinstance(y, CensoredData) else CensoredData.from_exact(y)
    X, xs = d["X"], d["scaling"]
    n = cd.n
    off = np.zeros(n) if d["offset"] is None else np.asarray(d["offset"], float)
    p = basis.order + 1
    qd = 0 if X is None else X.shape[1]
    n_theta = p + qd + xs.shape[1]
    design = O.Design(
        "exponential",
        basis.order,
        tuple(basis.support),
        cd.exact,
        cd.lower,
        cd.upper,
        X=X,
        Xs=xs,
        offset=d["offset"],
    )
    kwargs = dict(
        X=X,
        censoring=d["censoring"],
        base_distribution="exponential",
        offset=d["offset"],
        scaling=xs,
    )

    def F(t: Any) -> Any:
        return O.mean_nll(design, t)

    def independent(t: np.ndarray) -> tuple[float, np.ndarray]:
        return float(np.real(F(t))) * n, O.grad_complex_step(F, t) * n

    def library(t: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = negative_log_likelihood(t, basis, y, gradient=True, **kwargs)
        return float(v), np.asarray(g, dtype=np.float64)

    def support(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fac = np.exp(0.5 * (xs @ t[p + qd :]))
        J = np.zeros((n, n_theta))
        J[:, 0] = fac
        if qd:
            J[:, p : p + qd] = X
        J[:, p + qd :] = 0.5 * t[0] * fac[:, None] * xs
        shift = X @ t[p : p + qd] if qd else np.zeros(n)
        return t[0] * fac + shift + off, J

    A = np.zeros((p - 1, n_theta))
    A[:, :p] = np.diff(np.eye(p), axis=0)
    anchor = opt._initial_theta(
        p,
        X,
        q_s=xs.shape[1],
        support_floor=opt._support_floor(True, d["offset"]),
    )
    return S.Problem(
        float(n),
        library,
        independent,
        A,
        np.zeros(p - 1),
        np.zeros((0, n_theta)),
        np.zeros(0),
        anchor,
        nl=support,
        definition=design,
    )


def breadth() -> list[Record]:
    module = load(ROOT / "research/degenerate-support-mle/structure/breadth.py", "bd")
    saved = {
        (f["family"], f["name"]): f
        for f in json.loads(BREADTH.read_text())["fits"]
        if "structure" in f
    }
    if len(saved) != 62:
        raise RuntimeError(f"expected 62 all-active fits, found {len(saved)}")
    designs = [
        d
        for d in module.probe_designs()
        + module.shift_fixture_designs()
        + module.no_shift_designs()
        + module.misc_test_designs()
        + module.variation_designs()
        + module.conv_reporting_designs()
        if (d["family"], d["name"]) in saved
    ]
    if len(designs) != 62:
        raise RuntimeError(f"rebuilt {len(designs)} of the 62 designs")
    records = []
    for d in designs:
        before = saved[(d["family"], d["name"])]
        prob = breadth_problem(d)
        entry: Record = {
            "family": d["family"],
            "name": d["name"],
            "class": "C" if before["offset"] == "constant" else "D",
            "n": before["n"],
            "censoring": before["censoring"],
            "q_d": before["q_d"],
            "saved_t_star_library_rows": before["structure"]["mfcq_t_star"],
            "saved": verdicts(prob, np.array(before["theta"])),
        }
        model = ConditionalTransformationModel(
            d["basis"],
            censoring=d["censoring"],
            optimizer_config=OptimizerConfig(random_state=0),
            base_distribution="exponential",
            scaling=d["scaling"],
        )
        started = time.monotonic()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(d["y"], X=d["X"], offset=d["offset"])
        result = model.result_
        theta = np.asarray(result.theta, dtype=np.float64)
        entry["refit"] = {
            "wall_s": time.monotonic() - started,
            "converged": bool(result.converged),
            "library_verdict": (result.verification or {}).get("verdict"),
            "max_abs_change": float(np.max(np.abs(theta - before["theta"]))),
            **verdicts(prob, theta),
        }
        records.append(entry)
        print(
            entry["class"],
            d["name"][:44],
            entry["saved"]["mfcq_verdict"],
            entry["refit"]["mfcq_verdict"],
            f"{min(float(t) for t in entry['refit']['t_star'].values()):.3f}",
        )
    return records


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("results.json")
    )
    args = parser.parse_args()
    evidence: Record = {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "source_sha256": {
            str(p.relative_to(ROOT)): sha256(p)
            for p in (
                ROOT / "src/mltpy/optimizer.py",
                ROOT / "src/mltpy/_convergence.py",
                ROOT / "src/mltpy/likelihood.py",
                ROOT / "tests/_solver_checker.py",
                ROOT / "tests/_likelihood_oracle.py",
            )
        },
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
        "mfcq_floor": S.MFCQ_FLOOR,
        "slack_thresholds": S.SLACK_THRESHOLDS,
    }
    parts = {"exp-offset": exp_offset, "sparse-support": sparse_support}
    parts["breadth"] = breadth
    for name, part in parts.items():
        records = part()
        if name == "breadth":
            counts = {
                kind: dict(Counter(r[kind]["mfcq_verdict"] for r in records))
                for kind in ("saved", "refit")
            }
        else:
            counts = dict(
                Counter(
                    "raising" if r.get("error") else r["mfcq_verdict"] for r in records
                )
            )
        evidence[name] = {"counts": counts, "records": records}
        args.output.write_text(json.dumps(clean(evidence), indent=1) + "\n")
        print(name, counts)


if __name__ == "__main__":
    main()
