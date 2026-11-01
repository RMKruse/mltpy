"""#174 corpus run: every case x {auglag, slsqp, trust-constr} x {0, 3} restarts,
each attempt and the final point checked by ``checker.check``.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
      PYTHONPATH=src .venv/bin/python research/solver-correctness-audit/run_audit.py

Options: ``--case SUBSTR`` restricts the cases, ``--no-starts`` skips the
five-start diagnostic.  Writes ``results.json`` next to this file.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import signal
import subprocess
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import checker as ck  # noqa: E402

import mltpy  # noqa: E402
import mltpy.model as model_module  # noqa: E402
import mltpy.optimizer as opt  # noqa: E402
from mltpy.basis import BernsteinBasis, InteractionBasis  # noqa: E402
from mltpy.constraints import build_constraint_matrices_interaction  # noqa: E402
from mltpy.likelihood import negative_log_likelihood  # noqa: E402
from mltpy.optimizer import OptimizerConfig  # noqa: E402
from mltpy.variables import CensoredData, CensoringType  # noqa: E402

type Record = dict[str, Any]
SOLVERS = ("auglag", "slsqp", "trust-constr")
FIT_SECONDS = 90
BASELINE = "2659daca9057ca7aa4f77589565dcbe8bada1297"
SHIFT_KEYS = ("X", "censoring", "base_distribution", "weights", "offset", "scaling")


def _regression_cases() -> list[Record]:
    spec = importlib.util.spec_from_file_location(
        "regprobe", ROOT / "research/optimizer-regressions/probe.py"
    )
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    out = []
    for c in mod.cases():
        c = dict(c)
        c["group"] = "regression"
        out.append(c)
    return out


def _family_cases() -> list[Record]:
    rng = np.random.default_rng(0)
    n = 200
    X = rng.normal(size=(n, 2))
    y = np.exp((X @ np.array([0.8, -0.5]) + rng.logistic(size=n)) / 3.0)
    support = (0.0, float(y.max()) * 1.05)
    cens_t = rng.exponential(scale=float(np.quantile(y, 0.8)), size=n)
    obs, censored = np.minimum(y, cens_t), y > cens_t
    out = []
    for dist in (
        "normal", "logistic", "min_extreme_value", "max_extreme_value", "laplace",
        "exponential",
    ):  # fmt: skip
        out.append(dict(name=f"family_{dist}_exact", group="family",
                        basis=BernsteinBasis(6, support), y=y, X=X,
                        base_distribution=dist))  # fmt: skip
    for dist in ("normal", "min_extreme_value", "exponential"):
        out.append(dict(
            name=f"family_{dist}_right", group="family", basis=BernsteinBasis(6, support),
            y=CensoredData.right_censored(obs, censored), X=X,
            censoring=CensoringType.RIGHT, base_distribution=dist,
        ))  # fmt: skip
    grid = np.quantile(y, [0.2, 0.4, 0.6, 0.8])
    k = np.searchsorted(grid, y)
    lo, hi = np.r_[0.0, grid][k], np.r_[grid, np.inf][k]
    out.append(dict(
        name="family_normal_interval", group="family", basis=BernsteinBasis(4, support),
        y=CensoredData.interval_censored(lo, hi), X=X,
        censoring=CensoringType.INTERVAL, base_distribution="normal",
    ))  # fmt: skip
    # Weights: global multipliers, non-uniform and zero-weight rows.
    base = dict(basis=BernsteinBasis(6, support), y=y, X=X, base_distribution="normal")
    for mult in (1e-8, 1e8):
        out.append(dict(base, name=f"weights_global_{mult:g}", group="weights",
                        weights=np.full(n, mult)))  # fmt: skip
    wr = np.random.default_rng(1).gamma(2.0, 0.5, n)
    out.append(dict(base, name="weights_nonuniform", group="weights", weights=wr))
    wz = wr.copy()
    wz[::10] = 0.0
    out.append(dict(base, name="weights_zero_rows", group="weights", weights=wz))
    # Pins and boundary equalities.
    out.append(dict(base, name="pin_beta0", group="pins", fixed_params={7: 0.5}))
    out.append(dict(base, name="lower_upper", group="pins", lower=-3.0, upper=3.0))
    return out


def _exp_weighted_cases(reg: list[Record]) -> list[Record]:
    c = next(r for r in reg if r["name"] == "160_offset_-0.5")
    out = []
    for mult in (1e-8, 1e8):
        out.append(dict(c, name=f"160_offset_-0.5_weights_{mult:g}", group="weights",
                        weights=np.full(200, mult)))  # fmt: skip
    s = next(r for r in reg if r["name"] == "165_scaled")
    out.append(
        dict(s, name="165_scaled_pin_beta", group="pins", fixed_params={5: -0.6})
    )
    return out


def _interaction_cases() -> list[Record]:
    sup = (0.0, 1.0)
    out = []
    rng = np.random.default_rng(3)
    x = rng.uniform(0.0, 0.4, 200)
    y = rng.uniform(0.05, 0.95, 200)
    out.append(dict(
        name="interaction_exp_offset_cubic", group="interaction", kind="interaction",
        basis=InteractionBasis(BernsteinBasis(3, sup), BernsteinBasis(2, sup)),
        y=y, X=x[:, None], offset=-(x**3), base_distribution="exponential",
    ))  # fmt: skip
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 1.0, 300)
    yv = 1.0 / (1.0 + np.exp(-(2 * x - 1 + rng.normal(scale=0.5 + 0.5 * x))))
    out.append(dict(
        name="interaction_normal_bernstein", group="interaction", kind="interaction",
        basis=InteractionBasis(BernsteinBasis(4, sup), BernsteinBasis(2, sup)),
        y=yv, X=x[:, None], base_distribution="normal",
    ))  # fmt: skip
    return out


def _coxph_case() -> Record:
    ref = ROOT / "reference"
    ld = lambda s: np.loadtxt(ref / f"scaling_coxph_{s}.txt")  # noqa: E731
    calls: list[Record] = []
    orig = opt.optimize

    def spy(*a: Any, **k: Any) -> Any:
        import inspect

        bound = inspect.signature(orig).bind(*a, **k)
        bound.apply_defaults()
        calls.append(dict(bound.arguments))
        return orig(*a, **k)

    theta_r = ld("theta")
    support = tuple(ld("support"))
    p = len(theta_r) - 2
    m = mltpy.Coxph(support=support, order=p - 1, scaling=ld("x_s").reshape(-1, 1))
    saved = (opt.optimize, model_module.optimize)
    opt.optimize = model_module.optimize = spy
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(CensoredData.right_censored(ld("y"), ~ld("event").astype(bool)),
                  X=ld("x_d").reshape(-1, 1))  # fmt: skip
    finally:
        opt.optimize, model_module.optimize = saved
    kw = calls[0]
    case = {k: kw[k] for k in ("basis", "y", *SHIFT_KEYS)}
    cfg = kw["config"] or OptimizerConfig()
    case.update(name="coxph_scaled_R_parity", group="tram",
                fixed_params=cfg.fixed_params, lower=cfg.lower, upper=cfg.upper)  # fmt: skip
    # R point in the optimize() layout.  The fixture's β is already in this
    # layout: F(θ_R) reproduces R's logLik to 2e-15, whereas negating β (the
    # model-level convention in CLAUDE.md) gives F 0.18 worse (checked).
    case["r_theta"] = theta_r.copy()
    case["r_loglik"] = float(ld("loglik"))
    return case


def interaction_problem(case: Record, anchor: np.ndarray) -> ck.Problem:
    basis: InteractionBasis = case["basis"]
    X, y, off = case["X"], case["y"], case.get("offset")
    dist = case["base_distribution"]
    nonneg = dist == "exponential"
    cm = build_constraint_matrices_interaction(
        basis, q_s=0, nonneg_lower=nonneg, X=basis._coerce_x(X) if nonneg else None,
        offset=off if nonneg else None,
    )  # fmt: skip

    def f_lib(t: np.ndarray) -> tuple[float, np.ndarray]:
        v, g = negative_log_likelihood(t, basis, y, X, gradient=True,
                                       base_distribution=dist, offset=off)  # fmt: skip
        return float(v), np.asarray(g, dtype=np.float64)

    prob = ck.Problem(
        case["name"], basis.n_params, float(len(y)), f_lib, None,
        np.asarray(cm.A_ineq, float), np.asarray(cm.b_ineq, float),
        np.zeros((0, basis.n_params)), np.zeros(0), None, anchor, None,
        oracle="library likelihood and library-built interaction rows",
    )  # fmt: skip
    return prob


def config_for(case: Record, solver: str, restarts: int) -> OptimizerConfig:
    return OptimizerConfig(
        solver=solver, max_restarts=restarts, random_state=0,  # type: ignore[arg-type]
        fixed_params=case.get("fixed_params"), lower=case.get("lower"),
        upper=case.get("upper"),
    )  # fmt: skip


class _Timeout(Exception):
    pass


def _alarm(_s: int, _f: Any) -> None:
    raise _Timeout


def fit(case: Record, solver: str, restarts: int, start: np.ndarray | None = None,
        start_label: str = "package default") -> Record:  # fmt: skip
    """One optimize() call with every restart attempt captured and checked."""
    attempts: list[Record] = []
    inits: list[np.ndarray] = []
    orig_loop, orig_init = opt._restart_loop, opt._initial_theta

    def loop(theta_init, config, perturb_fn, run_fn, success_fn, nll_fn, **kw):  # type: ignore[no-untyped-def]
        def run2(t: np.ndarray) -> Any:
            attempts.append({"start": np.array(t, dtype=float)})
            r = run_fn(t)
            attempts[-1]["res"] = r
            attempts[-1]["success"] = bool(success_fn(r))
            return r

        return orig_loop(theta_init, config, perturb_fn, run2, success_fn, nll_fn, **kw)

    def init(*a: Any, **k: Any) -> np.ndarray:
        t = orig_init(*a, **k) if start is None else np.array(start, dtype=float)
        inits.append(np.array(t))
        return t

    kwargs = {k: case[k] for k in SHIFT_KEYS if case.get(k) is not None}
    if "censoring" not in kwargs:
        kwargs["censoring"] = CensoringType.NONE
    opt._restart_loop, opt._initial_theta = loop, init
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(FIT_SECONDS)
    rec: Record = {"case": case["name"], "group": case["group"], "solver": solver,
                   "restarts": restarts, "start": start_label}  # fmt: skip
    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = opt.optimize(case["basis"], case["y"], config=config_for(case, solver, restarts),
                               **kwargs)  # fmt: skip
        rec["outcome"] = "returned"
    except _Timeout:
        rec["outcome"] = "timeout"
        res = None
    except Exception as exc:  # classified, not hidden
        rec["outcome"] = f"exception: {exc!r}"
        res = None
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
        opt._restart_loop, opt._initial_theta = orig_loop, orig_init
    rec["elapsed_s"] = time.perf_counter() - t0
    if res is None:
        return rec
    rec["warnings"] = dict(
        Counter(f"{w.category.__name__}: {str(w.message)[:90]}" for w in caught)
    )
    is_inter = case.get("kind") == "interaction"
    anchor = inits[0] if inits else np.asarray(res.theta)
    if is_inter:
        anchor = np.asarray(attempts[0]["start"]) if attempts else anchor
    prob = (
        interaction_problem(case, anchor)
        if is_inter
        else ck.shift_problem(case, anchor)
    )
    final = ck.check(prob, res.theta)
    rec.update(
        converged=bool(res.converged), message=str(res.solver_message)[:300],
        n_restarts=int(res.n_restarts), reported_kkt=res.kkt_residual,
        reported_F=-res.log_likelihood / prob.W,
        reported_vs_independent_dF=abs(-res.log_likelihood / prob.W - final.get("F_ind", np.nan)),
        theta=np.asarray(res.theta).tolist(), final=final,
        returned_multiplier_residual=ck.returned_multiplier_residual(
            prob, np.asarray(res.theta), res.constraint_A_ineq, res.constraint_C_eq,
            res.mu_ineq, res.lambda_eq),
    )  # fmt: skip
    # Attempts: lift scipy's reduced x to the full layout when pins are used.
    fixed = case.get("fixed_params") or {}
    free = [j for j in range(prob.n_theta) if j not in fixed]
    att_out = []
    for a in attempts:
        r = a.get("res")
        if r is None:
            att_out.append({"outcome": "raised"})
            continue
        th = np.asarray(r.theta if hasattr(r, "theta") else r.x, dtype=float)
        if th.size != prob.n_theta:
            full = np.empty(prob.n_theta)
            full[free] = th
            for j, v in fixed.items():
                full[j] = v
            th = full
        chk = ck.check(prob, th, curvature=False)
        att_out.append({
            "success": a["success"], "verdict": chk["verdict"],
            "primal_viol": chk.get("primal_viol"), "stationarity": chk.get("stationarity"),
            "F_ind": chk.get("F_ind"), "theta": th.tolist(),
            "message": str(getattr(r, "message", ""))[:160],
            "start_primal_viol": ck.check(prob, a["start"], curvature=False).get("primal_viol"),
        })  # fmt: skip
    rec["attempts"] = att_out
    chosen = [i for i, a in enumerate(att_out) if a.get("theta") is not None
              and np.allclose(a["theta"], res.theta, rtol=0, atol=0)]  # fmt: skip
    rec["chosen_attempt"] = chosen[0] if chosen else None
    rec["polished_or_modified"] = not chosen
    acc = [a for a in att_out if a.get("verdict") == "accepted"]
    rec["better_attempt_discarded"] = bool(acc) and final["verdict"] != "accepted"
    if case.get("r_theta") is not None:
        rec["r_point"] = ck.check(prob, case["r_theta"])
        rec["r_point"]["reported_r_F"] = -case["r_loglik"] / prob.W
    return rec


def controlled_starts(
    case: Record, prob_anchor: np.ndarray
) -> list[tuple[str, np.ndarray]]:
    """Common start plus four feasible perturbations (seed 172, radii .1,.1,1,1)."""
    prob = ck.shift_problem(case, prob_anchor)
    rng = np.random.default_rng(172)
    out = [("common", prob_anchor.copy())]
    for k, rad in enumerate((0.1, 0.1, 1.0, 1.0)):
        for _ in range(100):
            cand = prob_anchor + rad * rng.normal(size=prob_anchor.size)
            for j, v in (case.get("fixed_params") or {}).items():
                cand[j] = v
            if case.get("lower") is not None:
                cand[0] = case["lower"]
            if case.get("upper") is not None:
                cand[case["basis"].order] = case["upper"]
            g, _ = prob.ineq(cand)
            if (g.size == 0 or g.min() > 0) and np.isfinite(
                prob.f_ind(cand) if prob.f_ind else 0
            ):
                out.append((f"perturbed_{k + 1}_r{rad:g}", cand))
                break
        else:
            out.append((f"perturbed_{k + 1}_r{rad:g}: no feasible draw in 100", None))  # type: ignore[arg-type]
    return out


def _clean(v: Any) -> Any:
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return _clean(v.tolist())
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return f if np.isfinite(f) else str(f)
    if isinstance(v, (np.integer, np.bool_)):
        return v.item()
    return v


def provenance() -> Record:
    src = Path(mltpy.__file__).parent
    h = hashlib.sha256()
    for f in sorted(src.glob("*.py")):
        h.update(f.read_bytes())
    git = lambda *a: subprocess.run(
        ["git", *a], capture_output=True, text=True, cwd=ROOT
    ).stdout.strip()  # noqa: E731
    return {
        "library_source_sha256": h.hexdigest(), "library_baseline": BASELINE,
        "evidence_checkout": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain")),
        "python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
        "platform": platform.platform(), "machine": platform.machine(),
        "threads": {k: __import__("os").environ.get(k) for k in
                    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
    }  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="")
    ap.add_argument("--no-starts", action="store_true")
    ap.add_argument("--out", default=str(HERE / "results.json"))
    args = ap.parse_args()
    reg = _regression_cases()
    cases = (
        reg
        + _family_cases()
        + _exp_weighted_cases(reg)
        + _interaction_cases()
        + [_coxph_case()]
    )
    cases = [c for c in cases if args.case in c["name"]]
    records: list[Record] = []
    for c in cases:
        for solver in SOLVERS:
            for restarts in (0, 3):
                r = fit(c, solver, restarts)
                records.append(r)
                fin = r.get("final", {})
                print(f"{c['name']:42s} {solver:12s} R{restarts} {r['outcome'][:30]:10s} "
                      f"conv={r.get('converged')!s:5s} verdict={fin.get('verdict')} "
                      f"stat={fin.get('stationarity', float('nan')):.2e} "
                      f"viol={fin.get('primal_viol', float('nan')):.1e} "
                      f"F={fin.get('F_ind', float('nan')):.9f} t={r['elapsed_s']:.1f}",
                      flush=True)  # fmt: skip
    if not args.no_starts:
        # Failure-prone shift cases: any non-accepted or failed coverage fit.
        prone = sorted({r["case"] for r in records
                        if r.get("final", {}).get("verdict") != "accepted" or not r.get("converged")})  # fmt: skip
        by_name = {c["name"]: c for c in cases}
        for name in prone:
            c = by_name[name]
            if c.get("kind") == "interaction":
                continue
            anchor = _anchor(c)
            for label, st in controlled_starts(c, anchor):
                for solver in SOLVERS:
                    if st is None:
                        records.append({"case": name, "group": c["group"], "solver": solver,
                                        "restarts": 0, "start": label, "outcome": "not run"})  # fmt: skip
                        continue
                    r = fit(c, solver, 0, start=st, start_label=label)
                    records.append(r)
                    fin = r.get("final", {})
                    print(f"  [{label}] {name:36s} {solver:12s} conv={r.get('converged')!s:5s} "
                          f"verdict={fin.get('verdict')} F={fin.get('F_ind', float('nan')):.9f}",
                          flush=True)  # fmt: skip
    for r in records:
        if "final" in r:
            r["final"].pop("per_threshold_raw", None)
    out = {"provenance": provenance(), "gates": ck.GATES, "records": records}
    Path(args.out).write_text(json.dumps(_clean(out), indent=1))


def _anchor(case: Record) -> np.ndarray:
    """The package's own shared start for this case (``_initial_theta``)."""
    captured: list[np.ndarray] = []
    orig = opt._initial_theta

    def spy(*a: Any, **k: Any) -> np.ndarray:
        t = orig(*a, **k)
        captured.append(np.array(t))
        raise _Timeout  # stop before fitting

    opt._initial_theta = spy
    try:
        kwargs = {k: case[k] for k in SHIFT_KEYS if case.get(k) is not None}
        opt.optimize(
            case["basis"], case["y"], config=config_for(case, "auglag", 0), **kwargs
        )
    except _Timeout:
        pass
    finally:
        opt._initial_theta = orig
    t = captured[0]
    for j, v in (case.get("fixed_params") or {}).items():
        t[j] = v
    return t


if __name__ == "__main__":
    main()
