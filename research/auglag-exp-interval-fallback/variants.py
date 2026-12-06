"""Fit #211 grid designs with an auglag variant; judge each point with the checker.

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    PYTHONPATH=src .venv/bin/python research/auglag-exp-interval-fallback/variants.py \
        <variant> <jobs.json> <out.jsonl> [<rstart_dir>]

Variants, all at production defaults (``random_state=0``) otherwise:

- ``base`` / ``new``: production auglag (``new`` names the post-fix run);
- ``rho<x>``: ``AugLagOptions.rho_init = x``;
- ``maxls<k>``: inner L-BFGS-B ``maxls = k``;
- ``slsqp``: SLSQP instead of auglag;
- ``rstart``: auglag from R's data-driven start (``<rstart_dir>/<tag>.rstart``,
  written by ``r_starts.R``), through the private ``_optimize(theta_start=)``.

Each record holds the job, wall time, library status, the test checker's
``accept`` verdicts, mean NLL, the returned solver and whether the trust-constr
fallback (ADR 0016) ran. Appends to ``<out.jsonl>``.
"""

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "research" / "trust-constr-start-remeasure"))

import out_of_matrix as M  # noqa: E402

import mltpy.optimizer as opt  # noqa: E402
from mltpy import OptimizerConfig  # noqa: E402

variant, jobs_file, out_file = sys.argv[1:4]
rstart_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else None
jobs = json.loads(Path(jobs_file).read_text())

_orig = opt._fit_auglag_options


def _patched(config, *, rho_init=0.1):
    o = _orig(config, rho_init=rho_init)
    if variant.startswith("rho"):
        o = replace(o, rho_init=float(variant[3:]))
    elif variant.startswith("maxls"):
        o = replace(o, inner_options={**o.inner_options, "maxls": int(variant[5:])})
    return o


opt._fit_auglag_options = _patched

with open(out_file, "a") as out:
    for job in jobs:
        rows, order, qd, qs, n, offset, data, seed = job
        y, lo, hi, X, Xs, off, support = M.design(order, qd, qs, n, offset, data, seed)
        prob, basis, yy, cens = M.problem(order, y, lo, hi, X, Xs, off, support, data)
        kw = {}
        if variant == "rstart":
            tag = f"o{order}_q{qd}_s{qs}_n{n}_{offset}_{seed}"
            kw["theta_start"] = np.loadtxt(rstart_dir / f"{tag}.rstart")
        solver = "slsqp" if variant == "slsqp" else "auglag"
        started = time.monotonic()
        r = (opt._optimize if kw else opt.optimize)(
            basis,
            yy,
            X=X,
            scaling=Xs,
            offset=off,
            censoring=cens,
            base_distribution="exponential",
            config=OptimizerConfig(solver=solver, random_state=0),
            **kw,
        )
        fit_s = time.monotonic() - started
        a = M.S.accept(prob, r.theta)
        rec = dict(
            variant=variant,
            job=job,
            fit_s=fit_s,
            converged=bool(r.converged),
            accepted=bool(a["accepted"]),
            mean_nll=-float(r.log_likelihood) / n,
            n_restarts=r.n_restarts,
            message=r.solver_message[:200],
            solver=getattr(r, "solver", None),
            fallback=getattr(r, "fallback_search", None) is not None,
            strict=a["strict"]["verdict"],
            mfcq=a["mfcq"]["verdict"],
            theta=[float(v) for v in r.theta],
        )
        out.write(json.dumps(rec) + "\n")
        out.flush()
        print(variant, job, round(fit_s, 2), rec["converged"], rec["accepted"],
              round(rec["mean_nll"], 6), flush=True)
