"""Refit the 36 frozen sparse-support cells on current code; record every gate.

Evidence for
[Should a validated rank-aware certificate supplement sparse-support acceptance?](https://github.com/RMKruse/mltpy/issues/215).
Reuses the worker of ``research/sparse-support-acceptance/run.py`` in-process,
with the same frozen data and starts and trust-constr, but without its external
RSS monitor (resource compliance was already recorded there). The monkeypatched
``_restart_loop`` is restored after every job, so starts never leak between
cells. The unchanged test checker ``tests/_solver_checker.py`` is observed and
its complete per-threshold evidence kept. Nothing is certified here: the rank
veto still decides every verdict.

Run from the repository root:

    env PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
      PYTHONWARNINGS=ignore \
      .venv/bin/python research/rank-aware-certificate/current-head/replay.py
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
from pathlib import Path
from typing import Any

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[3]
HARNESS = ROOT / "research/sparse-support-acceptance/run.py"
THRESHOLDS = ("1e-08", "1e-07", "1e-06")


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


def summarise(per: dict[str, Any]) -> dict[str, Any]:
    return {
        tau: {
            "n_active": int(v["n_active"]),
            "rank": int(v["rank"]),
            "rank_x10": [int(k) for k in v["rank_x10"]],
            "n_columns": int(len(v["lambda_eq"]) + len(v["mu_ineq"])),
            "regular": bool(v["regular"]),
            "stationarity": float(v["stationarity"]),
            "dual_viol": float(v["dual_viol"]),
            "complementarity_sum": float(v["complementarity_sum"]),
            "complementarity_max": float(v["complementarity_max"]),
            "residual_pass": bool(v["pass"]),
        }
        for tau, v in per.items()
    }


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
        captured["record"] = record
        return record

    checker.check = observed_check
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
        "thresholds": list(THRESHOLDS),
        "records": records,
    }
    for job in frozen_jobs(run):
        saved_loop = optimizer._restart_loop
        captured.clear()
        started = time.monotonic()
        try:
            out, error = run.worker(list(job)), None
        except Exception as exc:  # recorded as evidence, the replay continues
            out, error = {}, repr(exc)
        finally:
            optimizer._restart_loop = saved_loop
        rec = captured.get("record", {})
        per = summarise(rec.get("per_threshold") or {})
        records.append(
            {
                "job": list(job),
                "error": error,
                "wall_s": time.monotonic() - started,
                "converged": out.get("converged"),
                "solver_message": out.get("message"),
                "data_sha256": out.get("data_sha256"),
                "verdict": rec.get("verdict"),
                "reasons": rec.get("reasons"),
                "primal_viol": rec.get("primal_viol"),
                "same_param_dF": rec.get("same_param_dF"),
                "grad_err_max": rec.get("grad_err_max"),
                "per_threshold": per,
                "residual_pass_every_threshold": bool(per)
                and all(v["residual_pass"] for v in per.values()),
                "theta": out.get("theta"),
            }
        )
        args.output.write_text(json.dumps(evidence, indent=1) + "\n")
        print(
            job,
            rec.get("verdict"),
            "".join("P" if per[t]["residual_pass"] else "." for t in per),
            error or "",
            flush=True,
        )


if __name__ == "__main__":
    main()
