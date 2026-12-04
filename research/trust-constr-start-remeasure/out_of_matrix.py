"""#211's pre-registered out-of-matrix set, with today's start.

The set from the ticket's acceptance criteria: orders 3, 10 and 20; shift
dimensions 1 and 5; 1 and 2 scale columns (scaled rows) or none (linear rows);
n = 100 and 1,000; zero and constant negative (-0.5) offsets; exact data (the
exact-Hessian route) and interval data (the BFGS route); seeds 0-2. Both of
those offsets put every support row on its bound at the package start.

Fits: trust-constr and auglag, both at production defaults (``max_restarts=3``,
``random_state=0``). Every returned point is judged with the test checker's
``accept``. Same worker protocol as ``run.py`` (90 s kill, external RSS).

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    PYTHONPATH=src .venv/bin/python research/trust-constr-start-remeasure/out_of_matrix.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import run as R  # noqa: E402

import mltpy.optimizer as opt  # noqa: E402
from mltpy import BernsteinBasis, OptimizerConfig  # noqa: E402
from mltpy.likelihood import negative_log_likelihood  # noqa: E402
from mltpy.variables import CensoredData, CensoringType  # noqa: E402

O, S = R.O, R.S
SOLVERS = ("trust-constr", "auglag")


def cases():
    out = []
    for rows, scale_dims in (("scaled", (1, 2)), ("linear", (0,))):
        for order in (3, 10, 20):
            for qd in (1, 5):
                for qs in scale_dims:
                    for n in (100, 1000):
                        for offset in ("zero", "neg"):
                            for data in ("exact", "interval"):
                                for seed in (0, 1, 2):
                                    out.append(
                                        [rows, order, qd, qs, n, offset, data, seed]
                                    )
    return out


def design(order, qd, qs, n, offset, data, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, qd))
    Xs = rng.normal(size=(n, qs)) if qs else None
    eta = -0.3 * X[:, 0] + (0.3 * Xs[:, 0] if Xs is not None else 0.0)
    y = rng.exponential(scale=np.exp(eta))
    off = None if offset == "zero" else np.full(n, -0.5)
    if data == "exact":
        lo = hi = y
        support = (0.0, float(y.max()) * 1.01)
    else:
        lo, hi = 0.9 * y, 1.1 * y
        support = (0.0, float(hi.max()) * 1.01)
    return y, lo, hi, X, Xs, off, support


def problem(order, y, lo, hi, X, Xs, off, support, data):
    n, p, qd = y.size, order + 1, X.shape[1]
    qs = 0 if Xs is None else Xs.shape[1]
    k = p + qd + qs
    exact = y if data == "exact" else np.full(n, np.nan)
    oracle = O.Design(
        "exponential", order, support, exact, lo, hi, X=X, Xs=Xs, offset=off
    )
    o = np.zeros(n) if off is None else off
    basis = BernsteinBasis(order, support)
    yy, cens = (
        (y, CensoringType.NONE)
        if data == "exact"
        else (CensoredData.interval_censored(lo, hi), CensoringType.INTERVAL)
    )

    def F(t):
        return O.mean_nll(oracle, t)

    def library(t):
        return negative_log_likelihood(
            t,
            basis,
            yy,
            X=X,
            scaling=Xs,
            offset=off,
            censoring=cens,
            base_distribution="exponential",
            gradient=True,
        )

    def independent(t):
        return float(np.real(F(t))) * n, O.grad_complex_step(F, t) * n

    mono = np.c_[np.diff(np.eye(p), axis=0), np.zeros((p - 1, k - p))]
    anchor = np.r_[np.linspace(0.0, 1.0, p), np.zeros(k - p)]
    nl = None
    if Xs is None:
        A = np.vstack([mono, np.c_[np.ones(n), np.zeros((n, p - 1)), X]])
        b = np.r_[np.zeros(p - 1), -o]
    else:
        A, b = mono, np.zeros(p - 1)

        def nl(t):
            fac = np.exp(0.5 * (Xs @ t[p + qd :]))
            g = t[0] * fac + X @ t[p : p + qd] + o
            J = np.c_[fac, np.zeros((n, p - 1)), X, 0.5 * t[0] * fac[:, None] * Xs]
            return g, J

    prob = S.Problem(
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
    return prob, basis, yy, cens


def worker(job):
    rows, order, qd, qs, n, offset, data, seed, solver = job
    y, lo, hi, X, Xs, off, support = design(order, qd, qs, n, offset, data, seed)
    prob, basis, yy, cens = problem(order, y, lo, hi, X, Xs, off, support, data)
    started = time.monotonic()
    r = opt.optimize(
        basis,
        yy,
        X=X,
        scaling=Xs,
        offset=off,
        censoring=cens,
        base_distribution="exponential",
        config=OptimizerConfig(solver=solver, random_state=0),
    )
    fit_s = time.monotonic() - started
    out = S.accept(prob, r.theta)
    return dict(
        job=job,
        fit_s=fit_s,
        converged=bool(r.converged),
        raw_status=r.raw_status,
        message=r.solver_message[:300],
        n_restarts=r.n_restarts,
        mean_nll=-float(r.log_likelihood) / n,
        theta=r.theta.tolist(),
        accepted=bool(out["accepted"]),
        strict=out["strict"]["verdict"],
        strict_reasons=out["strict"].get("reasons"),
        convex=out["convex"]["verdict"],
        mfcq=out["mfcq"]["verdict"],
        mfcq_reasons=out["mfcq"].get("reasons"),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    ap.add_argument("--output", type=Path, default=HERE / "out_of_matrix_results.json")
    a = ap.parse_args()
    if a.worker:
        print(json.dumps(worker(json.loads(a.worker))))
        return
    records = []
    evidence = dict(R.provenance_header(), records=records)
    for case in cases():
        for solver in SOLVERS:
            rec = R.run_job(case + [solver], script=__file__)
            records.append(rec)
            a.output.write_text(json.dumps(evidence, indent=1))
            print(
                *case,
                solver,
                rec["outcome"],
                round(rec["wall_s"], 1),
                rec.get("accepted"),
                rec.get("strict"),
                rec.get("mfcq"),
                rec.get("converged"),
                rec.get("mean_nll"),
                flush=True,
            )


if __name__ == "__main__":
    main()
