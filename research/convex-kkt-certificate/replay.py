"""Replay the 36 frozen sparse-support cells through the convex KKT certificate.

Evidence for
[Convex KKT certificate in the test checker](https://github.com/RMKruse/mltpy/issues/226)
(ADR 0009). Each cell is refitted on the code under test by the worker of
``research/sparse-support-acceptance/run.py`` (trust-constr, the frozen data and
starts), exactly as ``research/rank-aware-certificate/current-head/replay.py``
did. The worker's own ``check`` call is observed; its problem then receives the
problem definition, built independently from the same frozen data, and
``accept`` records both verdicts. The strict verdict must reproduce the observed
one. This is recorded evidence, not sparse-support acceptance.

Run from the repository root (about two minutes):

    env PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
      PYTHONWARNINGS=ignore \
      .venv/bin/python research/convex-kkt-certificate/replay.py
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
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / "research/sparse-support-acceptance/run.py"
BASELINE = ROOT / "research/rank-aware-certificate/current-head/results.json"


def load_harness() -> Any:
    spec = importlib.util.spec_from_file_location("sparse_support_run", HARNESS)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {HARNESS}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frozen_jobs(run: Any) -> list[tuple[str, str, int]]:
    jobs: list[tuple[str, str, int]] = []
    for kind in ("shift", "interaction"):
        for seed in range(3):
            path = run.CORPUS / "results" / f"joint_{kind}_13_s{seed}.json"
            payload = json.loads(path.read_text())
            jobs.extend(
                (payload["metadata"]["name"], r["start"], r["restarts"])
                for r in payload["records"]
                if r.get("outcome") == "memory limit"
            )
    if len(jobs) != 36:
        raise RuntimeError(
            f"expected the frozen 36 memory-limit cells, got {len(jobs)}"
        )
    return jobs


def definition(run: Any, name: str) -> Any:
    """The oracle design of a corpus cell, from its frozen data alone."""
    oracle = run.O
    with np.load(run.CORPUS / "data" / f"{name}.npz") as z:
        X, offset = z["X"], z["offset"]
        exact, lower, upper = z["y_exact"], z["y_lower"], z["y_upper"]
        weights = None if "interaction" in name else z["weights"]
    if "interaction" in name:
        a, ad = oracle.bernstein(exact, 8, (0.0, 1.0))
        bx, _ = oracle.bernstein(X[:, 0], 1, (0.0, 1.0))
        return oracle.InteractionDesign("exponential", a, ad, bx, offset=offset)
    return oracle.Design(
        "exponential",
        2,
        (0.0, 1.0),
        exact,
        lower,
        upper,
        X=X,
        offset=offset,
        weights=weights,
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("results.json")
    )
    args = parser.parse_args()

    run = load_harness()
    checker, optimizer = run.S, run.opt
    captured: dict[str, Any] = {}
    original_check = checker.check

    def observed_check(prob: Any, theta: Any) -> Any:
        record = original_check(prob, theta)
        captured.update(prob=prob, theta=np.asarray(theta, dtype=float), record=record)
        return record

    checker.check = observed_check
    baseline = {tuple(r["job"]): r for r in json.loads(BASELINE.read_text())["records"]}
    records: list[dict[str, Any]] = []
    evidence = {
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
                HARNESS,
            )
        },
        "environment": {
            "python": sys.version,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": platform.platform(),
        },
        "solver": "trust-constr",
        "records": records,
    }
    for job in frozen_jobs(run):
        saved_loop = optimizer._restart_loop
        captured.clear()
        started = time.monotonic()
        try:
            run.worker(list(job))
            error = None
        except Exception as exc:  # recorded as evidence, the replay continues
            error = repr(exc)
        finally:
            optimizer._restart_loop = saved_loop
        wall = time.monotonic() - started
        entry: dict[str, Any] = {"job": list(job), "error": error, "wall_s": wall}
        if error is None:
            checker.check = original_check
            prob = replace(captured["prob"], definition=definition(run, job[0]))
            out = checker.accept(prob, captured["theta"])
            checker.check = observed_check
            strict, convex = out["strict"], out["convex"]
            if strict["verdict"] != captured["record"]["verdict"]:
                raise RuntimeError(f"{job}: strict verdict not reproduced")
            entry.update(
                accepted=out["accepted"],
                strict_verdict=strict["verdict"],
                strict_reasons=strict["reasons"],
                convex_verdict=convex["verdict"],
                convex_reasons=convex["reasons"],
                residual_pass=convex.get("residual_pass"),
                min_observation_h=convex.get("min_observation_h"),
                stationarity={
                    tau: float(row["stationarity"])
                    for tau, row in strict.get("per_threshold", {}).items()
                },
                theta=captured["theta"].tolist(),
            )
        before = baseline.get(tuple(job), {})
        entry["baseline_residual_pass_every_threshold"] = before.get(
            "residual_pass_every_threshold"
        )
        entry["baseline_error"] = before.get("error")
        records.append(entry)
        args.output.write_text(json.dumps(evidence, indent=1) + "\n")
        print(
            job, entry.get("strict_verdict"), entry.get("convex_verdict"), error or ""
        )
    counts = Counter("raising" if r["error"] else r["convex_verdict"] for r in records)
    evidence["counts"] = dict(counts)
    args.output.write_text(json.dumps(evidence, indent=1) + "\n")
    print(dict(counts))


if __name__ == "__main__":
    main()
