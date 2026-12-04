"""Re-run the #189 21-case matrix on current code, before building #211.

Issue #211 (widened trust-constr start for shift-path exponential support rows)
was justified by #189: from the package start, which puts every support row on
its bound, trust-constr was rejected on all 12 all-active cases. Since then the
fixed initial barrier of 1e-6 and the in-attempt active-set polish (ADR 0012,
#238), the per-attempt candidate rule and the MFCQ certificate (ADR 0011) have
landed. This script re-runs the same 21 designs through production
``optimize()`` with today's start and judges every returned point with the test
checker's ``accept`` (strict verdict, convex KKT certificate, MFCQ certificate).

Fits per case: trust-constr with ``max_restarts`` 0 and 3 (R0, R3), auglag R0
as comparator. Production routing is used unchanged (CSR above the #185
threshold, as production decides). Each fit runs in its own worker with a 90 s
kill and an external RSS sample every 50 ms, as in
``research/sparse-support-acceptance/run.py``.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    PYTHONPATH=src .venv/bin/python research/trust-constr-start-remeasure/run.py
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
from mltpy import BernsteinBasis, OptimizerConfig  # noqa: E402
from mltpy.likelihood import negative_log_likelihood  # noqa: E402

ORDER = 6
P = ORDER + 1
SEEDS = (0, 1, 2)
FITS = {
    "tc_R0": ("trust-constr", 0),
    "tc_R3": ("trust-constr", 3),
    "auglag_R0": ("auglag", 0),
}


def cases() -> list[tuple[str, str, int, int]]:
    """The #189 matrix, in its order."""
    out = [("scaled", "zero", n, s) for n in (1000, 2000, 10000) for s in SEEDS]
    out += [("scaled", o, 1000, s) for o in ("pos", "neg", "varying") for s in SEEDS]
    out += [("linear", "zero", 1000, s) for s in SEEDS]
    return out


def design(rows, offset, n, seed):
    """Bit-identical to ``research/trust-constr-scaled-convergence/common.py``."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    xs = rng.normal(size=(n, 1))
    y = rng.exponential(scale=np.exp(-0.3 * X[:, 0] + 0.3 * xs[:, 0]))
    off = {
        "zero": None,
        "pos": np.full(n, 0.5),
        "neg": np.full(n, -0.5),
        "varying": np.random.default_rng(1000 + seed).normal(0.0, 0.3, n),
    }[offset]
    return y, X, (xs if rows == "scaled" else None), off


def problem(y, X, Xs, off, support):
    """Checker problem built from the oracle, independent of library types."""
    n = y.size
    oracle = O.Design("exponential", ORDER, support, y, y, y, X=X, Xs=Xs, offset=off)
    o = np.zeros(n) if off is None else off
    qs = 0 if Xs is None else Xs.shape[1]
    k = P + 2 + qs

    def F(t):
        return O.mean_nll(oracle, t)

    def library(t):
        return negative_log_likelihood(
            t,
            BernsteinBasis(ORDER, support),
            y,
            X=X,
            scaling=Xs,
            offset=off,
            base_distribution="exponential",
            gradient=True,
        )

    def independent(t):
        return float(np.real(F(t))) * n, O.grad_complex_step(F, t) * n

    mono = np.c_[np.diff(np.eye(P), axis=0), np.zeros((P - 1, k - P))]
    anchor = np.r_[np.linspace(0.0, 1.0, P), np.zeros(k - P)]
    if Xs is None:
        support_rows = np.c_[np.ones(n), np.zeros((n, P - 1)), X]
        A = np.vstack([mono, support_rows])
        b = np.r_[np.zeros(P - 1), -o]
        nl = None
    else:
        A, b = mono, np.zeros(P - 1)

        def nl(t):
            fac = np.exp(0.5 * (Xs @ t[P + 2 :]))
            g = t[0] * fac + X @ t[P : P + 2] + o
            J = np.c_[fac, np.zeros((n, P - 1)), X, 0.5 * t[0] * fac[:, None] * Xs]
            return g, J

    return S.Problem(
        float(n),
        library,
        independent,
        A,
        b,
        np.zeros((0, k)),
        np.zeros(0),
        anchor,
        nl=nl,
        definition=oracle,
    )


def worker(job):
    rows, offset, n, seed, label = job
    solver, restarts = FITS[label]
    y, X, Xs, off = design(rows, offset, n, seed)
    support = (0.0, float(y.max()) * 1.01)
    started = time.monotonic()
    r = opt.optimize(
        BernsteinBasis(ORDER, support),
        y,
        X=X,
        scaling=Xs,
        offset=off,
        base_distribution="exponential",
        config=OptimizerConfig(solver=solver, max_restarts=restarts, random_state=0),
    )
    fit_s = time.monotonic() - started
    out = S.accept(problem(y, X, Xs, off, support), r.theta)
    strict = out["strict"]
    return dict(
        job=job,
        fit_s=fit_s,
        converged=bool(r.converged),
        raw_status=r.raw_status,
        message=r.solver_message,
        n_iter=r.n_iter,
        n_restarts=r.n_restarts,
        log_likelihood=float(r.log_likelihood),
        mean_nll=-float(r.log_likelihood) / n,
        theta=r.theta.tolist(),
        accepted=bool(out["accepted"]),
        strict=strict["verdict"],
        strict_reasons=strict.get("reasons"),
        convex=out["convex"]["verdict"],
        mfcq=out["mfcq"]["verdict"],
        mfcq_t_star=out["mfcq"].get("t_star"),
    )


def run_job(job, script=__file__):
    started = time.monotonic()
    child = subprocess.Popen(
        [sys.executable, script, "--worker", json.dumps(job)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    peak, outcome = 0, "completed"
    while child.poll() is None:
        sampled = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(child.pid)], capture_output=True, text=True
        )
        peak = max(peak, int(sampled.stdout.strip() or "0") * 1024)
        if peak > 1024**3 or time.monotonic() - started > 90:
            outcome = "memory limit" if peak > 1024**3 else "timeout"
            child.kill()
        time.sleep(0.05)
    stdout, stderr = child.communicate()
    try:
        record = json.loads(stdout.splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        record = dict(job=job, error=stderr[-4000:])
    if child.returncode and outcome == "completed":
        outcome = "worker exception"
    record.update(
        outcome=outcome,
        peak_rss_mib=peak / 2**20,
        wall_s=time.monotonic() - started,
        warnings=sorted({ln for ln in stderr.splitlines() if "Warning" in ln})[:6],
    )
    return record


def provenance_header():
    """Base commit, source hashes and environment of a run."""
    return dict(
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
                "research/trust-constr-start-remeasure/run.py",
                "research/trust-constr-start-remeasure/out_of_matrix.py",
            )
        },
        environment=dict(
            python=sys.version,
            numpy=np.__version__,
            scipy=scipy.__version__,
            platform=platform.platform(),
        ),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    ap.add_argument(
        "--output", type=Path, default=Path(__file__).with_name("results.json")
    )
    a = ap.parse_args()
    if a.worker:
        print(json.dumps(worker(json.loads(a.worker))))
        return
    records = []
    evidence = dict(provenance_header(), records=records)
    for rows, offset, n, seed in cases():
        for label in FITS:
            rec = run_job([rows, offset, n, seed, label])
            records.append(rec)
            a.output.write_text(json.dumps(evidence, indent=1))
            print(
                f"{rows}_{offset}_n{n}_s{seed}",
                label,
                rec["outcome"],
                round(rec["wall_s"], 1),
                round(rec["peak_rss_mib"]),
                rec.get("accepted"),
                rec.get("strict"),
                rec.get("mfcq"),
                rec.get("converged"),
                rec.get("mean_nll"),
                flush=True,
            )
    a.output.write_text(json.dumps(evidence, indent=1))


if __name__ == "__main__":
    main()
