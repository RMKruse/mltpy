"""Replay the 36 memory-limit cells using saved data/starts and ported gates.

Run with PYTHONPATH=src and one BLAS thread, using the dev environment.
The parent samples each isolated worker's RSS externally every 50 ms and
enforces the preregistered budgets. Each returned point is judged by the test
checker's ``accept`` (strict verdict, convex KKT certificate, MFCQ
certificate). The exit status checks the budgets, that all 36 cells are
accepted, and that the scaled probe does not report ``converged=True`` on a
point the checker does not accept. Historical audit artifacts are read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))

import _likelihood_oracle as O  # noqa: E402
import _solver_checker as S  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402

import mltpy.optimizer as opt  # noqa: E402
from mltpy import MLT, BernsteinBasis, InteractionBasis, OptimizerConfig  # noqa: E402
from mltpy.likelihood import negative_log_likelihood  # noqa: E402
from mltpy.variables import CensoredData, CensoringType  # noqa: E402

CORPUS = ROOT / "research/solver-mandatory-corpus"
STRICT_FIELDS = (
    "verdict",
    "reasons",
    "F_ind",
    "same_param_dF",
    "grad_err_max",
    "stationarity",
    "primal_viol",
    "complementarity",
)


def gate_record(prob, theta):
    """``accept``'s three verdicts, with the strict record's summary fields."""
    out = S.accept(prob, theta)
    strict, convex, mfcq = out["strict"], out["convex"], out["mfcq"]
    return dict(
        accepted=out["accepted"],
        **{k: strict.get(k) for k in STRICT_FIELDS},
        stationarity_per_threshold={
            tau: float(row["stationarity"])
            for tau, row in strict.get("per_threshold", {}).items()
        },
        convex_verdict=convex["verdict"],
        convex_reasons=convex["reasons"],
        mfcq_verdict=mfcq["verdict"],
        mfcq_reasons=mfcq["reasons"],
        mfcq_t_star=mfcq.get("t_star"),
    )


def worker(job):
    name, label, restarts = job
    if name in ("scaled_10000", "shift_100000"):
        n = 10000 if name.startswith("scaled") else 100000
        rng = np.random.default_rng(0)
        X = rng.normal(size=(n, 2 if n == 10000 else 3))
        Xs = rng.normal(size=(n, 1)) if n == 10000 else None
        eta = -0.3 * X[:, 0] + (0.3 * Xs[:, 0] if Xs is not None else 0.2 * X[:, 1])
        y = rng.exponential(scale=np.exp(eta))
        model = MLT(
            order=6,
            support=(0.0, float(y.max()) * 1.01),
            base_distribution="exponential",
            scaling=Xs,
            optimizer_config=OptimizerConfig(solver="trust-constr", random_state=0),
        )
        started = time.monotonic()
        model.fit(y, X)
        r = model.result_
        fit_s = time.monotonic() - started
        gate = None
        if Xs is not None:
            oracle = O.Design(
                "exponential", 6, model.basis.support, y, y, y, X=X, Xs=Xs
            )

            def F(t):
                return O.mean_nll(oracle, t)

            def library(t):
                return negative_log_likelihood(
                    t,
                    model.basis,
                    y,
                    X=X,
                    scaling=Xs,
                    base_distribution="exponential",
                    gradient=True,
                )

            def independent(t):
                return float(np.real(F(t))) * n, O.grad_complex_step(F, t) * n

            def nonlinear(t):
                fac = np.exp(0.5 * (Xs @ t[9:]))
                return t[0] * fac + X @ t[7:9], np.c_[
                    fac, np.zeros((n, 6)), X, 0.5 * t[0] * fac[:, None] * Xs
                ]

            anchor = np.r_[np.linspace(0.0, 1.0, 7), np.zeros(3)]
            A = np.c_[np.diff(np.eye(7), axis=0), np.zeros((6, 3))]
            prob = S.Problem(
                n,
                library,
                independent,
                A,
                np.zeros(6),
                np.zeros((0, 10)),
                np.zeros(0),
                anchor,
                nl=nonlinear,
                definition=oracle,
            )
            gate = gate_record(prob, r.theta)
        return dict(
            job=job,
            fit_s=fit_s,
            converged=r.converged,
            message=r.solver_message,
            log_likelihood=r.log_likelihood,
            theta=r.theta.tolist(),
            n_iter=r.n_iter,
            gate=gate,
        )

    data_path = CORPUS / "data" / (name + ".npz")
    z = np.load(data_path)
    X, offset = z["X"], z["offset"]
    y = CensoredData(exact=z["y_exact"], lower=z["y_lower"], upper=z["y_upper"])
    interaction = "interaction" in name
    if interaction:
        basis = InteractionBasis(
            BernsteinBasis(8, (0.0, 1.0)), BernsteinBasis(1, (0.0, 1.0))
        )
        a, ad = O.bernstein(y.exact, 8, (0.0, 1.0))
        bx, _ = O.bernstein(X[:, 0], 1, (0.0, 1.0))
        oracle = O.InteractionDesign("exponential", a, ad, bx, offset=offset)
        F = oracle.F
        A = np.vstack(
            [
                np.kron(np.diff(np.eye(9), axis=0), np.eye(2)),
                np.c_[bx, np.zeros((y.n, 16))],
            ]
        )
        weights = None
        censoring = CensoringType.NONE
    else:
        basis = BernsteinBasis(2, (0.0, 1.0))
        weights = z["weights"]
        oracle = O.Design(
            "exponential",
            2,
            (0.0, 1.0),
            y.exact,
            y.lower,
            y.upper,
            X=X,
            offset=offset,
            weights=weights,
        )

        def F(t):
            return O.mean_nll(oracle, t)

        A = np.vstack(
            [
                np.c_[np.diff(np.eye(3), axis=0), np.zeros(2)],
                np.c_[np.ones(y.n), np.zeros((y.n, 2)), X],
            ]
        )
        censoring = CensoringType.RIGHT

    kwargs = dict(
        X=X,
        offset=offset,
        weights=weights,
        censoring=censoring,
        base_distribution="exponential",
    )

    def library(t):
        return negative_log_likelihood(t, basis, y, gradient=True, **kwargs)

    def independent(t):
        return float(np.real(F(t))) * oracle.W, O.grad_complex_step(F, t) * oracle.W

    anchor = z["anchor"]
    prob = S.Problem(
        oracle.W,
        library,
        independent,
        A,
        np.r_[np.zeros(len(A) - y.n), -offset],
        np.zeros((0, len(anchor))),
        np.zeros(0),
        anchor,
        definition=oracle,
    )
    if label != "package default":
        saved_start = z["start_" + label]
        original = opt._restart_loop

        def injected(theta_init, *args, **kw):
            return original(saved_start.copy(), *args, **kw)

        opt._restart_loop = injected
    started = time.monotonic()
    result = opt.optimize(
        basis,
        y,
        config=OptimizerConfig(
            solver="trust-constr", max_restarts=restarts, random_state=0
        ),
        **kwargs,
    )
    fit_s = time.monotonic() - started
    return dict(
        job=job,
        fit_s=fit_s,
        converged=result.converged,
        message=result.solver_message,
        n_iter=result.n_iter,
        theta=result.theta.tolist(),
        data_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest(),
        gate=gate_record(prob, result.theta),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", help="JSON job, internal")
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("results.json")
    )
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(json.loads(args.worker))))
        return
    jobs = []
    for kind in ("shift", "interaction"):
        for seed in range(3):
            payload = json.loads(
                (CORPUS / "results" / f"joint_{kind}_13_s{seed}.json").read_text()
            )
            jobs.extend(
                (payload["metadata"]["name"], r["start"], r["restarts"])
                for r in payload["records"]
                if r.get("outcome") == "memory limit"
            )
    assert len(jobs) == 36, "Expected the frozen 36 memory-limit cells"
    jobs.extend(
        [(name, "package default", 3) for name in ("scaled_10000", "shift_100000")]
    )
    records = []
    evidence = dict(
        base=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        source_sha256={
            rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
            for rel in (
                "src/mltpy/optimizer.py",
                "src/mltpy/_polish.py",
                "src/mltpy/_convergence.py",
                "src/mltpy/likelihood.py",
                "tests/_solver_checker.py",
                "tests/_likelihood_oracle.py",
                "research/sparse-support-acceptance/run.py",
            )
        },
        environment=dict(
            python=sys.version,
            numpy=np.__version__,
            scipy=scipy.__version__,
            platform=platform.platform(),
        ),
        sample_s=0.05,
        records=records,
    )
    for job in jobs:
        budget = 2 * 1024**3 if job[0] == "shift_100000" else 1024**3
        started = time.monotonic()
        with args.output.with_suffix(".worker.log").open("w+") as stream:
            child = subprocess.Popen(
                [sys.executable, __file__, "--worker", json.dumps(job)],
                stdout=stream,
                stderr=stream,
            )
            peak, outcome = 0, "completed"
            try:
                while child.poll() is None:
                    sampled = subprocess.run(
                        ["ps", "-o", "rss=", "-p", str(child.pid)],
                        capture_output=True,
                        text=True,
                    )
                    rss = int(sampled.stdout.strip() or "0") * 1024
                    peak = max(peak, rss)
                    if peak > budget or time.monotonic() - started > 90:
                        outcome = "memory limit" if peak > budget else "timeout"
                        child.kill()
                    time.sleep(0.05)
            finally:
                if child.poll() is None:
                    child.kill()
                child.wait()
            stream.seek(0)
            output = stream.read()
        try:
            record = json.loads(output.splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            record = dict(job=job, error=output[-4000:])
        record.update(
            peak_rss_bytes=peak,
            wall_s=time.monotonic() - started,
            outcome="worker exception"
            if child.returncode and outcome == "completed"
            else outcome,
            returncode=child.returncode,
        )
        records.append(record)
        args.output.write_text(json.dumps(evidence, indent=2))
        print(
            job,
            round(record["wall_s"], 2),
            round(peak / 2**20, 1),
            outcome,
            (record.get("gate") or {}).get("accepted"),
            (record.get("gate") or {}).get("verdict"),
            (record.get("gate") or {}).get("convex_verdict"),
            (record.get("gate") or {}).get("mfcq_verdict"),
            record.get("converged"),
            flush=True,
        )
    cells = records[:36]
    scaled = records[36]
    evidence["summary"] = dict(
        cells_accepted=sum(bool((r.get("gate") or {}).get("accepted")) for r in cells),
        cells_converged=sum(r.get("converged") is True for r in cells),
        scaled_converged=scaled.get("converged"),
        scaled_accepted=(scaled.get("gate") or {}).get("accepted"),
        max_peak_rss_mib={
            "cells": max(r["peak_rss_bytes"] for r in cells) / 2**20,
            "scaled_10000": scaled["peak_rss_bytes"] / 2**20,
            "shift_100000": records[37]["peak_rss_bytes"] / 2**20,
        },
        max_wall_s={
            "cells": max(r["wall_s"] for r in cells),
            "scaled_10000": scaled["wall_s"],
            "shift_100000": records[37]["wall_s"],
        },
    )
    args.output.write_text(json.dumps(evidence, indent=2))
    print(evidence["summary"], flush=True)
    assert len(records) == 38 and all(
        r["outcome"] == "completed"
        and r["returncode"] == 0
        and 0
        < r["peak_rss_bytes"]
        < (2 if r["job"][0] == "shift_100000" else 1) * 1024**3
        and r["wall_s"] <= 90
        for r in records
    ), "Resource budgets failed; inspect results.json"
    assert all((r.get("gate") or {}).get("accepted") is True for r in cells), (
        "A memory-limit cell returned a point the checker does not accept"
    )
    assert scaled.get("converged") is not True or (
        (scaled.get("gate") or {}).get("accepted") is True
    ), "The scaled probe reports converged=True on a point the checker rejects"


if __name__ == "__main__":
    main()
