"""Bounded, sequential performance evidence; never imported by the library.

Reuses the mandatory solver corpus and independent mathematical oracle. Run
with the five thread environment variables set to 1 before Python starts.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
import resource
import signal
import subprocess
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

IMPORT_STARTED = time.perf_counter()
import numpy as np  # noqa: E402
import psutil  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "research/solver-mandatory-corpus"))
import run as A  # noqa: E402

import mltpy.likelihood as likelihood  # noqa: E402
import mltpy.model as model  # noqa: E402
from mltpy.basis import BernsteinBasis, InteractionBasis  # noqa: E402
from mltpy.variables import CensoredData, CensoringType  # noqa: E402

IMPORT_S = time.perf_counter() - IMPORT_STARTED
POST_IMPORT_RSS = psutil.Process().memory_info().rss
SOLVERS = A.R.SOLVERS
POPULATIONS = ("prepared", "optimizer_zero", "optimizer", "public")
REPEATED = {
    "family_normal_exact",
    "family_normal_right",
    "family_normal_interval",
    "165_scaled",
    "160_offset_-0.5",
    "162_normal_corrected",
    "sizes_00_s0",
    "sizes_05_s0",
    "interactions_00_s0",
    "interactions_08_s0",
    "features_27_s1",
}
R_REPEATED = {"family_normal_exact", "family_normal_right", "165_scaled"}
THREADS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    return value


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(value), indent=1, allow_nan=False))
    temporary.replace(path)


def selection():
    rows = json.loads((A.HERE / "manifest.json").read_text())["cases"]
    selected = [
        r
        for r in rows
        if r["name"].startswith(
            (
                "sizes_",
                "interactions_",
                "features_27_",
                "joint_shift_13_",
                "joint_interaction_13_",
            )
        )
        or r["group"] == "contract"
    ]
    original = A.R._regression_cases() + A.R._family_cases() + A.R._interaction_cases()
    # The weight/pin adversaries are already correctness evidence, not a size grid.
    original = [
        c for c in original if c["group"] in ("regression", "family", "interaction")
    ]
    selected += [
        dict(name=c["name"], group="original", features={}, seed=None) for c in original
    ]
    assert len({r["name"] for r in selected}) == len(selected)
    return selected, {c["name"]: c for c in original}


def build(name):
    rows, originals = selection()
    row = next(r for r in rows if r["name"] == name)
    return originals[name] if row["group"] == "original" else A.build(row)


def kwargs(case):
    return {k: case[k] for k in A.R.SHIFT_KEYS if case.get(k) is not None}


def fresh_basis(basis):
    if isinstance(basis, InteractionBasis):
        xb = basis.x_basis
        xb = (
            BernsteinBasis(xb.order, xb.support)
            if isinstance(xb, BernsteinBasis)
            else type(xb)(K=xb.K)
        )
        return InteractionBasis(
            BernsteinBasis(basis.y_basis.order, basis.y_basis.support), xb
        )
    return BernsteinBasis(basis.order, basis.support)


class Captured(BaseException):
    pass


class Deadline(BaseException):
    pass


def deadline(_signum, _frame):
    raise Deadline


def prepare(case, solver, start):
    captured = {}

    def loop(theta_init, config, perturb_fn, run_fn, success_fn, nll_fn, **kw):
        captured.update(run=run_fn, success=success_fn, nll=nll_fn)
        raise Captured

    with patch.object(A.R.opt, "_restart_loop", loop):
        try:
            A.R.opt.optimize(
                case["basis"],
                case["y"],
                config=A.R.config_for(case, solver, 0),
                **kwargs(case),
            )
        except Captured:
            pass
    assert captured
    return lambda: captured["run"](start.copy())


def invoke(case, solver, population, prepared=None):
    if population == "prepared":
        return prepared()
    config = A.R.config_for(case, solver, 0 if population == "optimizer_zero" else 3)
    if population in ("optimizer", "optimizer_zero"):
        return A.R.opt.optimize(case["basis"], case["y"], config=config, **kwargs(case))
    fitted = model.ConditionalTransformationModel(
        fresh_basis(case["basis"]),
        censoring=case.get("censoring", CensoringType.NONE),
        optimizer_config=config,
        base_distribution=case["base_distribution"],
        scaling=case.get("scaling"),
    )
    fitted.fit(
        case["y"],
        X=case.get("X"),
        weights=case.get("weights"),
        offset=case.get("offset"),
    )
    return fitted.result_


def thin_null_space(matrix):
    _, s, vh = np.linalg.svd(matrix, full_matrices=matrix.shape[0] < matrix.shape[1])
    tol = np.finfo(float).eps * max(matrix.shape) * (s[0] if len(s) else 0)
    return vh[int(np.sum(s > tol)) :].T


A.ck.null_space = thin_null_space


def singleton_rows(case, theta):
    """Actual library singleton evaluations prevent cancellation hiding row errors."""
    cd = case["y"]
    if not isinstance(cd, CensoredData):
        cd = CensoredData.from_exact(cd)
    out = []
    for i in range(cd.n):
        one = CensoredData(
            **{
                k: None if getattr(cd, k) is None else getattr(cd, k)[i : i + 1]
                for k in ("exact", "lower", "upper", "trunc_lower", "trunc_upper")
            }
        )
        kw = {
            k: None if case.get(k) is None else case[k][i : i + 1]
            for k in ("X", "offset", "scaling")
        }
        out.append(
            -likelihood.negative_log_likelihood(
                theta,
                case["basis"],
                one,
                censoring=case.get("censoring", CensoringType.NONE),
                base_distribution=case["base_distribution"],
                **kw,
            )
        )
    return np.asarray(out)


def validate(case, prob, theta):
    rec = A.checked(prob, theta, curvature=False)
    g, J = prob.ineq(theta)
    rec["raw_linear_min"] = float(np.min(prob.A @ theta - prob.b, initial=0))
    rec["raw_equality_max"] = float(np.max(np.abs(prob.C @ theta - prob.d), initial=0))
    if rec["verdict"] != "accepted":
        return rec
    if any(
        t["rank_x10"] != [t["rank"], t["rank"]] for t in rec["per_threshold"].values()
    ):
        rec.update(
            verdict="inconclusive",
            reasons=rec["reasons"] + ["unstable active-row rank"],
        )
        return rec
    independent = A.independent_rows(case)[0](theta)
    actual = singleton_rows(case, theta)
    w = np.ones(len(actual)) if case.get("weights") is None else case["weights"]
    errors = np.abs(actual - independent)
    rec["mean_absolute_row_error"] = float(w @ errors / w.sum())
    rec["max_row_error"] = float(errors.max())
    if not np.all(np.isfinite(errors)) or rec["mean_absolute_row_error"] > 1e-9:
        rec.update(
            verdict="rejected", reasons=rec["reasons"] + ["per-row likelihood gate"]
        )
        return rec
    # Complex-capable independent likelihood calibrates curvature without using
    # the library Hessian. Nonlinear active support rows remain inconclusive.
    active = g <= 1e-7
    if prob.nl is not None and np.any(active[len(prob.b) :]):
        rec.update(
            verdict="inconclusive",
            reasons=rec["reasons"]
            + ["active nonlinear support curvature not certified"],
        )
        return rec
    if not prob.analytic and case["base_distribution"] != "exponential":
        rec.update(
            verdict="inconclusive",
            reasons=rec["reasons"] + ["curvature oracle unavailable"],
        )
        return rec

    def gradient(t):
        return A.O.grad_complex_step(prob.complex_mean, t)

    H = A.O.hess_richardson_of_grad(gradient, theta, h=1e-4)
    H2 = A.O.hess_richardson_of_grad(gradient, theta, h=5e-5)
    ratio = float(
        np.max(np.abs(H - H2) / (1e-6 + 1e-5 * np.maximum(np.abs(H), np.abs(H2))))
    )
    rec["curvature_calibration_ratio"] = ratio
    Z = (
        thin_null_space(np.vstack([prob.C, J[active]]))
        if active.any() or prob.C.size
        else np.eye(len(theta))
    )
    rec["reduced_curvature_min"] = (
        float(np.linalg.eigvalsh(Z.T @ ((H + H.T) / 2) @ Z).min())
        if Z.shape[1]
        else None
    )
    rec["directional_descent"] = False
    rng = np.random.default_rng(172)
    for direction in rng.normal(size=(5, len(theta))):
        direction /= np.linalg.norm(direction)
        for sign in (-1, 1):
            trial = theta + sign * 1e-4 * direction
            slack, _ = prob.ineq(trial)
            if (
                np.min(slack, initial=0) >= 0
                and prob.f_ind(trial) / prob.W < rec["F_ind"] - 1e-9
            ):
                rec["directional_descent"] = True
    if not np.isfinite(ratio) or ratio > 0.1:
        rec.update(
            verdict="inconclusive", reasons=rec["reasons"] + ["curvature resolution"]
        )
    elif rec["directional_descent"] or (
        rec["reduced_curvature_min"] is not None
        and rec["reduced_curvature_min"] < -1e-5
    ):
        rec.update(
            verdict="rejected",
            reasons=rec["reasons"] + ["independent descent/negative curvature"],
        )
    return rec


def theta_of(res):
    return np.asarray(res.theta if hasattr(res, "theta") else res.x)


def raw_of(res):
    return bool(res.converged if hasattr(res, "converged") else res.success)


def export_case(case, prob):
    cd = case["y"]
    if not isinstance(cd, CensoredData):
        cd = CensoredData.from_exact(cd)
    inter = isinstance(case["basis"], InteractionBasis)
    b = case["basis"].y_basis if inter else case["basis"]
    n = cd.n
    arrays = {
        k: case[k]
        for k in ("X", "scaling", "offset", "weights")
        if isinstance(case.get(k), np.ndarray)
    }
    arrays.update(
        {
            k: getattr(cd, k)
            for k in ("exact", "lower", "upper", "trunc_lower", "trunc_upper")
            if getattr(cd, k) is not None
        }
    )
    arrays.update(anchor=prob.anchor, A=prob.A, b=prob.b, C=prob.C, d=prob.d)
    for label, t in A.starts_for(prob):
        if t is not None:
            arrays[label] = t
    data = HERE / "data" / (case["name"] + ".npz")
    data.parent.mkdir(exist_ok=True)
    np.savez_compressed(data, **arrays)
    rows, B, D, bx = A.independent_rows(case)
    rdists = dict(
        normal="Normal",
        logistic="Logistic",
        exponential="Exponential",
        min_extreme_value="MinExtrVal",
        max_extreme_value="MaxExtrVal",
        laplace="Laplace",
    )
    payload = dict(
        name=case["name"],
        exact=cd.exact,
        lower=cd.lower,
        upper=cd.upper,
        trunc_lower=cd.trunc_lower,
        trunc_upper=cd.trunc_upper,
        X=case.get("X"),
        scaling=case.get("scaling"),
        weights=np.ones(n) if case.get("weights") is None else case["weights"],
        offset=np.zeros(n) if case.get("offset") is None else case["offset"],
        support=b.support,
        order=b.order,
        p=b.order + 1,
        q=case["basis"].n_x_params if inter else 0,
        interaction=inter,
        rdist=rdists[case["base_distribution"]],
        A=prob.A,
        b=prob.b,
        anchor=prob.anchor,
        bx=bx,
        independent_initial_rows=rows(prob.anchor),
        data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
    )
    if inter and isinstance(case["basis"].x_basis, BernsteinBasis):
        payload.update(
            xorder=case["basis"].x_basis.order, xsupport=case["basis"].x_basis.support
        )
    r_names = {
        j["case"]
        for j in json.loads((HERE / "manifest.json").read_text())["jobs"]
        if j["solver"] == "R"
    }
    if case["name"] in r_names:
        write(HERE / "data" / (case["name"] + ".json"), payload)
    else:
        (HERE / "data" / (case["name"] + ".json")).unlink(missing_ok=True)
    write(
        HERE / "data" / (case["name"] + ".meta.json"),
        dict(
            name=case["name"],
            data_sha256=payload["data_sha256"],
            n=n,
            parameters=prob.n_theta,
            r_exported=case["name"] in r_names,
            canonical_scales="D=I; shared anchor/normalized rows from prerequisite",
        ),
    )
    return payload


def r_worker(job, case, prob):
    destination = HERE / "runs" / (job["id"] + ".r.json")
    started = time.perf_counter()
    child = subprocess.run(
        [
            "Rscript",
            str(HERE / "reference.R"),
            str(HERE / "data" / (case["name"] + ".json")),
            str(destination),
            json.dumps(job),
        ],
        check=False,
    )
    startup_and_work = time.perf_counter() - started
    if child.returncode:
        result = [dict(job, outcome="R worker exception", exit_code=child.returncode)]
        write(HERE / "runs" / (job["id"] + ".json"), result)
        return result
    payload = json.loads(destination.read_text())
    initial_rows = np.asarray(payload["map"]["rows"], float)
    expected = A.independent_rows(case)[0](prob.anchor)
    w = np.ones(len(expected)) if case.get("weights") is None else case["weights"]
    mapping_error = float(w @ np.abs(initial_rows - expected) / w.sum())
    gradient_error = float(
        np.max(
            np.abs(
                np.asarray(payload["map"]["gradient"]) / prob.W
                - prob.f_lib(prob.anchor)[1] / prob.W
            )
        )
    )
    out = []
    for rec in payload["records"]:
        rec = dict(
            job,
            **rec,
            import_s=IMPORT_S,
            post_import_rss=POST_IMPORT_RSS,
            r_subprocess_total_s=startup_and_work,
            map_row_error=mapping_error,
            map_gradient_error=gradient_error,
        )
        if rec["outcome"] == "returned":
            theta = np.asarray(rec["theta"], float)
            start = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rec["validation"] = validate(case, prob, theta)
            independent = A.independent_rows(case)[0](theta)
            err = np.abs(np.asarray(rec["rows"], float) - independent)
            rec["r_mean_row_error"] = float(w @ err / w.sum())
            rec["r_max_row_error"] = float(err.max())
            rec["r_gradient_error"] = float(
                np.max(
                    np.abs(
                        np.asarray(rec["gradient"]) / prob.W
                        - prob.f_lib(theta)[1] / prob.W
                    )
                )
            )
            if (
                not np.isfinite(mapping_error)
                or mapping_error > 1e-9
                or not np.isfinite(gradient_error)
                or gradient_error > 1e-7
                or not np.all(np.isfinite(err))
                or rec["r_mean_row_error"] > 1e-9
            ):
                rec["validation"].update(
                    verdict="rejected",
                    reasons=rec["validation"]["reasons"]
                    + ["R same-parameter map/value gate"],
                )
            if (
                job["population"] == "r_public"
                and case["base_distribution"] == "exponential"
            ):
                rec["validation"].update(
                    verdict="inconclusive",
                    reasons=["native R solves a different feasible set"],
                )
            rec["validation_s"] = time.perf_counter() - start
            rec["time_to_accepted_s"] = (
                rec["fit_s"] + rec["validation_s"]
                if rec["validation"]["verdict"] == "accepted"
                else None
            )
        out.append(rec)
    write(HERE / "runs" / (job["id"] + ".json"), out)
    return out


def instrument(case, solver, population, prepared=None):
    """Separate observer run: exclusive phases and nested backend counters."""
    phases, counts, attempts, backend = defaultdict(float), Counter(), [], []
    stack = []

    def wrapped(fn, label, attempt=False):
        def call(*a, **kw):
            outer = stack[-1] if stack else "outside"
            counts[label + "@" + outer] += 1
            started = time.perf_counter()
            stack.append(label)
            try:
                res = fn(*a, **kw)
                if attempt:
                    attempts.append(dict(theta=theta_of(res), raw=raw_of(res)))
                if label == "backend":
                    backend.append(
                        {
                            k: getattr(res, k, None)
                            for k in (
                                "nfev",
                                "njev",
                                "nhev",
                                "nit",
                                "constr_nfev",
                                "constr_njev",
                                "constr_nhev",
                            )
                        }
                    )
                return res
            finally:
                stack.pop()
                dt = time.perf_counter() - started
                phases[label] += dt
                if stack:
                    phases[stack[-1]] -= dt

        return call

    orig_loop = A.R.opt._restart_loop

    def loop(t, config, perturb_fn, run_fn, success_fn, nll_fn, **kw):
        return orig_loop(
            t,
            config,
            perturb_fn,
            wrapped(run_fn, "solver_attempt", True),
            success_fn,
            nll_fn,
            **kw,
        )

    import mltpy._auglag as al

    with contextlib.ExitStack() as ctx:
        for module, name, label in (
            (A.R.opt, "_hessian", "polish_hessian"),
            (A.R.opt, "_hessian_interaction_fd", "interaction_hessian"),
            (A.R.opt, "_ncg_polish", "polish"),
            (model, "_hessian", "final_hessian"),
            (model, "_score_matrix", "score_matrix"),
            (model, "optimize", "optimizer"),
            (A.R.opt, "_negative_log_likelihood_from_dist", "value_gradient"),
            (A.R.opt, "_interaction_nll_and_grad", "value_gradient"),
            (A.R.opt, "_interaction_nll", "value_only"),
            (likelihood, "_interaction_nll", "fd_value_only"),
            (A.R.opt, "minimize", "backend"),
            (al, "minimize", "backend"),
        ):
            ctx.enter_context(
                patch.object(module, name, wrapped(getattr(module, name), label))
            )
        ctx.enter_context(patch.object(A.R.opt, "_restart_loop", loop))
        started = time.perf_counter()
        res = invoke(case, solver, population, prepared)
        elapsed = time.perf_counter() - started
    return res, dict(
        elapsed_s=elapsed,
        exclusive_s=dict(phases),
        calls=dict(counts),
        attempts=attempts,
        backend=backend,
    )


def worker(job, context=None):
    if "cells" in job:
        case = build(job["case"])
        prob = A.problem(case, A.anchor_for(case))
        common = A.starts_for(prob)[0][1]
        prepared = {s: prepare(case, s, common) for s in SOLVERS}
        rng = np.random.default_rng(172)
        for rep in range(-1, 10):
            for cell in rng.permutation(job["cells"]):
                worker(
                    dict(cell, single_rep=True, repetition=rep, progress_id=job["id"]),
                    (case, prob, prepared.get(cell["solver"])),
                )
        return
    case = build(job["case"]) if context is None else context[0]
    prob = A.problem(case, A.anchor_for(case)) if context is None else context[1]
    if job["solver"] == "R":
        return r_worker(job, case, prob)
    starts = A.starts_for(prob)
    start = starts[job.get("start_index", 0)][1]
    if start is None:
        return [{**job, "outcome": "not run: no feasible draw in 100"}]
    prepared = (
        (prepare(case, job["solver"], start) if context is None else context[2])
        if job["population"] == "prepared"
        else None
    )
    records = []
    if job.get("single_rep"):
        target = HERE / "runs" / (job["id"] + ".json")
        records = json.loads(target.read_text()) if target.exists() else []
    reps = 11 if job["kind"] == "warm" and not job.get("single_rep") else 1
    for rep in range(reps):
        rec = dict(
            job,
            repetition=rep - 1 if reps > 1 else job.get("repetition", 0),
            import_s=IMPORT_S,
            post_import_rss=POST_IMPORT_RSS,
            ready_rss=psutil.Process().memory_info().rss,
        )
        rec["warmup"] = (reps > 1 and rep == 0) or (
            job.get("single_rep") and job["repetition"] == -1
        )
        started = time.perf_counter()
        res = None
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            old_handler = signal.signal(signal.SIGALRM, deadline)
            signal.setitimer(signal.ITIMER_REAL, 90)
            write(
                HERE / "runs" / (job.get("progress_id", job["id"]) + ".progress.json"),
                dict(
                    start=time.monotonic(), phase="fit", repetition=rep, cell=job["id"]
                ),
            )
            try:
                if job["kind"] == "diagnostic":
                    res, rec["instrumentation"] = instrument(
                        case, job["solver"], job["population"], prepared
                    )
                else:
                    res = invoke(case, job["solver"], job["population"], prepared)
                rec["outcome"] = "returned"
            except Exception as exc:
                rec.update(outcome="exception", error=repr(exc))
            except Deadline:
                rec.update(outcome="timeout")
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, old_handler)
        rec["fit_s"] = time.perf_counter() - started
        rec["warnings"] = dict(
            Counter(f"{w.category.__name__}: {str(w.message)[:200]}" for w in caught)
        )
        if res is not None:
            theta = theta_of(res)
            rec.update(
                theta=theta,
                raw_success=raw_of(res),
                n_restarts=getattr(res, "n_restarts", 0),
                n_iter=getattr(res, "n_iter", getattr(res, "nit", None)),
                n_outer=getattr(res, "n_outer_iter", None),
                message=str(
                    getattr(res, "solver_message", getattr(res, "message", ""))
                ),
            )
            validation_start = time.perf_counter()
            write(
                HERE / "runs" / (job.get("progress_id", job["id"]) + ".progress.json"),
                dict(
                    start=time.monotonic(),
                    phase="validation",
                    repetition=rep,
                    cell=job["id"],
                ),
            )
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    rec["validation"] = validate(case, prob, theta)
            except Exception as exc:
                rec["validation"] = dict(
                    verdict="inconclusive", reasons=[f"validator exception: {exc!r}"]
                )
            rec["validation_s"] = time.perf_counter() - validation_start
            rec["time_to_accepted_s"] = (
                rec["fit_s"] + rec["validation_s"]
                if rec["validation"]["verdict"] == "accepted"
                else None
            )
            if job["kind"] == "diagnostic":
                for a in rec["instrumentation"]["attempts"]:
                    a["validation"] = A.checked(
                        prob, np.asarray(a["theta"]), curvature=False
                    )
        rec["os_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        records.append(rec)
        # Incremental output lets the external parent retain finished warm runs.
        write(HERE / "runs" / (job["id"] + ".json"), records)
    return records


def manifest():
    rows, _ = selection()
    jobs = []
    rng = np.random.default_rng(172)

    def add(case, solver, population, kind, repetition=0, start_index=0):
        jobs.append(
            dict(
                id=f"{len(jobs):05d}",
                case=case,
                solver=solver,
                population=population,
                kind=kind,
                repetition=repetition,
                start_index=start_index,
            )
        )

    # Balanced first pass before spending anything on repeated cells.
    for row in rows:
        for solver in rng.permutation(SOLVERS):
            for pop in POPULATIONS:
                add(row["name"], str(solver), pop, "cold")
        case = build(row["name"])
        inter = isinstance(case["basis"], InteractionBasis)
        r_eligible = not inter or isinstance(case["basis"].x_basis, BernsteinBasis)
        if r_eligible and (
            row["name"] in REPEATED or case["group"] in ("regression", "family")
        ):
            for pop in ("r_prepared", "r_public"):
                add(row["name"], "R", pop, "cold")
    for rep in (1, 2):
        for row in rows:
            if row["name"] in REPEATED:
                for solver in rng.permutation(SOLVERS):
                    for pop in POPULATIONS:
                        add(row["name"], str(solver), pop, "cold", rep)
                if row["name"] in R_REPEATED:
                    for pop in ("r_prepared", "r_public"):
                        add(row["name"], "R", pop, "cold", rep)
    # Warm repetitions are balanced by solver in rounds in the orchestrator.
    for row in rows:
        if row["name"] in REPEATED:
            for solver in rng.permutation(SOLVERS):
                for pop in POPULATIONS:
                    add(row["name"], str(solver), pop, "warm")
            if row["name"] in R_REPEATED:
                for pop in ("r_prepared", "r_public"):
                    add(row["name"], "R", pop, "warm")
    for row in rows:
        if row["name"] in REPEATED:
            for solver in rng.permutation(SOLVERS):
                for pop in POPULATIONS:
                    add(row["name"], str(solver), pop, "memory")
                    add(row["name"], str(solver), pop, "diagnostic")
            if row["name"] in R_REPEATED:
                for pop in ("r_prepared", "r_public"):
                    add(row["name"], "R", pop, "memory")
    for row in rows:
        name = row["name"]
        if name in REPEATED or name.startswith("coverage_interval_"):
            for i in range(1, 5):
                for solver in rng.permutation(SOLVERS):
                    add(name, str(solver), "prepared", "multistart", start_index=i)
    return dict(
        cases=rows,
        jobs=jobs,
        repeated=sorted(REPEATED),
        seed=172,
        gates=A.ck.GATES,
        limits=dict(campaign_s=3600, fit_s=90, rss_bytes=4 * 1024**3, sample_s=0.1),
    )


def monitored(command, logfile, remaining, progress=None):
    start = time.monotonic()
    with logfile.open("w") as stream:
        child = subprocess.Popen(
            command, stdout=stream, stderr=stream, start_new_session=True
        )
        peak, limit, per_process = 0, None, {}
        while child.poll() is None:
            try:
                parent = psutil.Process(child.pid)
                rss = 0
                for p in [parent, *parent.children(recursive=True)]:
                    if p.is_running():
                        value = p.memory_info().rss
                        rss += value
                        key = str(p.pid) + ":" + p.name()
                        per_process[key] = max(per_process.get(key, 0), value)
                peak = max(peak, rss)
                if rss > 4 * 1024**3:
                    limit = "memory limit"
            except psutil.Error:
                pass
            if time.monotonic() - start > remaining:
                limit = "campaign limit"
            phase = (
                json.loads(progress.read_text())
                if progress and progress.exists()
                else None
            )
            if phase and time.monotonic() - phase["start"] > 90.2:
                limit = "timeout" if phase["phase"] == "fit" else "validation timeout"
            if phase is None and time.monotonic() - start > 92:
                limit = "worker startup timeout"
            if limit:
                os.killpg(child.pid, signal.SIGKILL)
                break
            time.sleep(0.1)
        child.wait()
    return dict(
        elapsed_s=time.monotonic() - start,
        peak_tree_rss=peak,
        outcome=limit or ("completed" if child.returncode == 0 else "worker exception"),
        exit_code=child.returncode,
        peak_by_process=per_process,
    )


def environment():
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        np.show_config()
    return dict(
        provenance=A.R.provenance(),
        python=sys.version,
        platform=platform.platform(),
        cpu_count=os.cpu_count(),
        memory_bytes=psutil.virtual_memory().total,
        numpy_config=capture.getvalue(),
        threads={k: os.environ.get(k) for k in THREADS},
        actual_threadpools="threadpoolctl unavailable; Accelerate pool unverified",
        timer=str(time.get_clock_info("perf_counter")),
        hardware=subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip(),
        power_settings=subprocess.run(
            ["pmset", "-g", "custom"], capture_output=True, text=True
        ).stdout,
        load_average=os.getloadavg(),
        source_hashes={
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                ROOT / "research/solver-mandatory-corpus/run.py",
                ROOT / "research/solver-correctness-audit/checker.py",
                ROOT / "research/likelihood-math-audit/oracle.py",
                HERE / "reference.R",
            ]
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker")
    parser.add_argument("--manifest", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    if args.worker:
        worker(json.loads(args.worker))
        return
    m = manifest()
    write(HERE / "manifest.json", m)
    write(HERE / "environment.json", environment())
    if args.export:
        for row in m["cases"]:
            case = build(row["name"])
            export_case(case, A.problem(case, A.anchor_for(case)))
        print("exported", len(m["cases"]), "cases")
        return
    if args.manifest:
        print(len(m["cases"]), len(m["jobs"]))
        return
    started = time.monotonic()
    (HERE / "runs").mkdir(exist_ok=True)
    jobs = m["jobs"][:3] if args.smoke else m["jobs"]
    # A single warm process per case interleaves solver/population cells in
    # seeded rounds; each call still uses a fresh model and fresh coefficients.
    units, warm_cases = [], set()
    for job in jobs:
        if job["kind"] == "warm" and job["solver"] != "R":
            if job["case"] in warm_cases:
                continue
            warm_cases.add(job["case"])
            cells = [
                c
                for c in jobs
                if c["kind"] == "warm"
                and c["solver"] != "R"
                and c["case"] == job["case"]
            ]
            units.append(dict(job, cells=cells))
        else:
            units.append(job)
    for job in units:
        remaining = 3600 - (time.monotonic() - started)
        if remaining <= 0:
            break
        target = HERE / "runs" / (job["id"] + ".json")
        progress = HERE / "runs" / (job["id"] + ".progress.json")
        progress.unlink(missing_ok=True)
        monitor = monitored(
            [sys.executable, __file__, "--worker", json.dumps(job)],
            HERE / "runs" / (job["id"] + ".log"),
            remaining,
            progress,
        )
        if monitor["outcome"] != "completed":
            write(target, [dict(job, outcome=monitor["outcome"], monitor=monitor)])
        write(HERE / "runs" / (job["id"] + ".monitor.json"), monitor)
        print(
            job["id"],
            job["case"],
            job["solver"],
            job["population"],
            monitor["outcome"],
            round(monitor["elapsed_s"], 2),
            flush=True,
        )
    write(
        HERE / "campaign.json",
        dict(
            elapsed_s=time.monotonic() - started,
            jobs_attempted=job["id"],
            load_average=os.getloadavg(),
        ),
    )


if __name__ == "__main__":
    main()
