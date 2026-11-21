"""#225 fact 5: how common is the rank-inconclusive scaled exponential fit?

Every design is fitted through the public API,
``ConditionalTransformationModel(basis, censoring, OptimizerConfig(random_state=0),
"exponential", scaling).fit(y, X, offset=offset)``: package defaults except a
fixed seed (the seed only drives failure-retry perturbations; K = 1 here).
The library gate's own rows are captured by wrapping
``mltpy.optimizer._verify_point`` (no production code is changed), and the
active set and rank are recomputed from them with the gate's rank rule.

Families:

- ``probe``: the scaled exponential cases of
  ``research/optimizer-regressions/probe.py`` (161, 163, 165, coverage).
- ``test:*``: designs built with the helpers of the scaled exponential test
  modules (the tests themselves are not run).
- ``conv_reporting``: the scaled datasets of
  ``tests/fixtures/convergence_reporting.json``, fitted for real.
- ``variation``: the #161 inspection-grid design (``_simulated`` +
  ``_inspection_grid``) with a constant offset of +/-0.2, a varying offset,
  or a zero offset with a shift block -- not a test fixture; it varies the
  coverage designs over seeds and grid quantiles.

    PYTHONPATH=src .venv/bin/python \
        research/degenerate-support-mle/structure/breadth.py [--family substr]

Writes ``breadth.json``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import signal
import sys
import time
import warnings
from collections import Counter
from typing import Any

import numpy as np
from common import HERE, ROOT, clean, provenance, rank_svd

sys.path.insert(0, str(ROOT / "tests"))

import mltpy.optimizer as opt  # noqa: E402
from mltpy import (  # noqa: E402
    BernsteinBasis,
    CensoredData,
    CensoringType,
    ConditionalTransformationModel,
    OptimizerConfig,
)
from mltpy._convergence import _canonical_rows  # noqa: E402

type Record = dict[str, Any]

REF = ROOT / "reference"
TAUS = (1e-8, 1e-7, 1e-6)
FIT_SECONDS = 600


def _load(stem: str) -> np.ndarray:
    return np.loadtxt(REF / f"{stem}.txt")


def _module(path: str, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def design(
    family: str,
    name: str,
    basis: BernsteinBasis,
    y: Any,
    scaling: np.ndarray,
    *,
    X: np.ndarray | None = None,
    offset: np.ndarray | None = None,
    censoring: CensoringType = CensoringType.NONE,
) -> Record:
    return dict(
        family=family,
        name=name,
        basis=basis,
        y=y,
        X=X,
        scaling=np.asarray(scaling, dtype=float).reshape(len(scaling), -1),
        offset=offset,
        censoring=censoring,
    )


def probe_designs() -> list[Record]:
    mod = _module("research/optimizer-regressions/probe.py", "regprobe")
    out = []
    for c in mod.cases():
        if c.get("base_distribution") != "exponential" or c.get("scaling") is None:
            continue
        out.append(
            design(
                "probe",
                c["name"],
                c["basis"],
                c["y"],
                c["scaling"],
                X=c.get("X"),
                offset=c.get("offset"),
                censoring=c.get("censoring", CensoringType.NONE),
            )
        )
    return out


def shift_fixture_designs() -> list[Record]:
    T = _module("tests/test_exponential_scaling_shift.py", "t_shift")
    s = "mlt_exponential_scaling_shift_"
    ref = {
        "y": _load(s + "y"),
        "x_d": _load(s + "xd").reshape(-1, 1),
        "x_s": _load(s + "xs").reshape(-1, 1),
        "offset": _load(s + "offset"),
        "support": _load(s + "support"),
    }
    basis = BernsteinBasis(4, tuple(ref["support"]))
    fam = "test:exponential_scaling_shift"
    out = [
        design(fam, "R_fixture_exact", basis, ref["y"], ref["x_s"], X=ref["x_d"],
               offset=ref["offset"]),
        design(fam, "R_fixture_scale_only_offset", basis, ref["y"], ref["x_s"],
               offset=ref["offset"]),
    ]
    for cens in (CensoringType.RIGHT, CensoringType.LEFT, CensoringType.INTERVAL):
        out.append(
            design(fam, f"R_fixture_{cens.name}", basis, T._censored(ref, cens),
                   ref["x_s"], X=ref["x_d"], offset=ref["offset"], censoring=cens)
        )
    return out


def no_shift_designs() -> list[Record]:
    T = _module("tests/test_exponential_scaling_no_shift.py", "t_noshift")
    ref = {
        "y": _load("mlt_exponential_scaling_y"),
        "x_s": _load("mlt_exponential_scaling_xs").reshape(-1, 1),
        "support": tuple(_load("mlt_exponential_scaling_support")),
    }
    n = len(ref["y"])
    basis = BernsteinBasis(4, ref["support"])
    fam = "test:exponential_scaling_no_shift"
    out = [design(fam, "R_fixture_exact", basis, ref["y"], ref["x_s"])]
    for v in (0.3, -0.3):
        out.append(design(fam, f"R_fixture_offset_{v:+}", basis, ref["y"], ref["x_s"],
                          offset=np.full(n, v)))
    for q_d in (1, 2):
        X = np.random.default_rng(q_d).normal(size=(n, q_d))
        out.append(design(fam, f"R_fixture_shift_qd{q_d}", basis, ref["y"],
                          ref["x_s"], X=X))
    for cens in (CensoringType.RIGHT, CensoringType.LEFT, CensoringType.INTERVAL):
        out.append(design(fam, f"R_fixture_{cens.name}", basis,
                          T._censored(ref, cens), ref["x_s"], censoring=cens))
    for seed in (0, 1, 2):
        y, xs = T._simulated(seed)
        for q in (0.5, 0.8, 0.95):
            cd, sup = T._right_at_c(y, q, censored_below=True)
            out.append(design(fam, f"sim{seed}_right_below_exact_q{q}",
                              BernsteinBasis(4, sup), cd, xs,
                              censoring=CensoringType.RIGHT))
            cd, sup = T._right_at_c(y, q, censored_below=False)
            out.append(design(fam, f"sim{seed}_typeI_right_q{q}",
                              BernsteinBasis(4, sup), cd, xs,
                              censoring=CensoringType.RIGHT))
            c = float(np.quantile(y, 1.0 - q))
            cd = CensoredData.left_censored(np.maximum(y, c), y < c)
            out.append(design(fam, f"sim{seed}_typeI_left_q{q}",
                              BernsteinBasis(4, (0.0, float(y.max()))), cd, xs,
                              censoring=CensoringType.LEFT))
            cd, sup = T._inspection_grid(y, q)
            out.append(design(fam, f"sim{seed}_inspection_grid_q{q}",
                              BernsteinBasis(4, sup), cd, xs,
                              censoring=CensoringType.INTERVAL))
    return out


def misc_test_designs() -> list[Record]:
    out = []
    # tests/test_scaling_distributions.py::test_exponential_with_scaling_and_shift
    D = _module("tests/test_scaling_distributions.py", "t_dist")
    y, x_d, x_s, _ = D._make_dataset()
    y_pos = y - y.min() + 0.01
    out.append(design("test:scaling_distributions", "exp_scaling_shift_slsqp_design",
                      BernsteinBasis(4, (0.0, float(y_pos.max() + 0.5))), y_pos, x_s,
                      X=x_d))
    # tests/test_optimizer_search.py "scaled_exponential"
    rng = np.random.default_rng(208)
    n = 40
    rng.uniform(0.05, 0.95, n)
    X = rng.normal(size=(n, 2))
    t = rng.exponential(1.0, n)
    off = rng.normal(0.0, 0.5, n)
    out.append(design("test:optimizer_search", "scaled_exponential",
                      BernsteinBasis(3, (0.0, float(t.max()) + 0.1)), t, X[:, 1:],
                      X=X[:, :1], offset=off))
    return out


def conv_reporting_designs() -> list[Record]:
    recs = json.loads((ROOT / "tests/fixtures/convergence_reporting.json").read_text())
    seen = set()
    out = []
    for r in recs:
        if r["rows"] != "scaled":
            continue
        key = (r["n"], r["seed"], r["offset"])
        if key in seen:
            continue
        seen.add(key)
        rng = np.random.default_rng(r["seed"])
        n = r["n"]
        X = rng.normal(size=(n, 2))
        xs = rng.normal(size=(n, 1))
        y = rng.exponential(scale=np.exp(-0.3 * X[:, 0] + 0.3 * xs[:, 0]))
        offset = {
            "zero": None,
            "pos": np.full(n, 0.5),
            "neg": np.full(n, -0.5),
            "varying": np.random.default_rng(1000 + r["seed"]).normal(0.0, 0.3, n),
        }[r["offset"]]
        out.append(design("conv_reporting", f"scaled_{r['offset']}_n{n}_s{r['seed']}",
                          BernsteinBasis(6, tuple(r["support"])), y, xs, X=X,
                          offset=offset))
    return out


def variation_designs() -> list[Record]:
    T = _module("tests/test_exponential_scaling_no_shift.py", "t_noshift2")
    xd_all = np.random.default_rng(50).uniform(size=(150, 1))  # probe.py's x_d
    out = []
    for seed in (0, 1, 2):
        y, xs = T._simulated(seed)
        for q in (0.5, 0.8, 0.95):
            cd, sup = T._inspection_grid(y, q)
            basis = BernsteinBasis(4, sup)
            varying = np.random.default_rng(1000 + seed).normal(0.0, 0.1, 150)
            for shift in (False, True):
                offs: list[tuple[str, np.ndarray | None]] = [
                    ("-0.2", np.full(150, -0.2)),
                    ("+0.2", np.full(150, 0.2)),
                    ("varying_sd0.1", varying),
                ]
                if shift:
                    offs.append(("0", None))
                for lab, off in offs:
                    out.append(design(
                        "variation",
                        f"sim{seed}_grid_q{q}_shift_{shift}_offset_{lab}",
                        basis, cd, xs, X=xd_all if shift else None, offset=off,
                        censoring=CensoringType.INTERVAL))
    return out


class _Timeout(Exception):
    pass


def _alarm(_s: int, _f: Any) -> None:
    raise _Timeout


def fit(d: Record) -> Record:
    captured: dict[str, Any] = {}
    real = opt._verify_point

    def spy(theta: Any, objective: Any, cm: Any, anchor: Any, *a: Any, **k: Any) -> Any:
        captured.update(theta=np.array(theta), cm=cm, anchor=np.array(anchor))
        return real(theta, objective, cm, anchor, *a, **k)

    y = d["y"]
    n = int(y.n) if isinstance(y, CensoredData) else len(y)
    rec: Record = {
        "family": d["family"],
        "name": d["name"],
        "n": n,
        "censoring": d["censoring"].name,
        "q_d": 0 if d["X"] is None else int(d["X"].shape[1]),
        "q_s": int(d["scaling"].shape[1]),
        "offset": "none"
        if d["offset"] is None
        else ("constant" if np.ptp(d["offset"]) == 0 else "varying"),
        "offset_value": None
        if d["offset"] is None or np.ptp(d["offset"]) != 0
        else float(d["offset"][0]),
        "order": int(d["basis"].order),
    }
    if isinstance(y, CensoredData):
        lo = np.asarray(y.lower)
        rec["rows_at_support_end_lower"] = int(
            np.sum((lo == d["basis"].support[0]) & np.isfinite(np.asarray(y.upper))
                   & np.isnan(np.asarray(y.exact)))
        )
    model = ConditionalTransformationModel(
        d["basis"],
        censoring=d["censoring"],
        optimizer_config=OptimizerConfig(random_state=0),
        base_distribution="exponential",
        scaling=d["scaling"],
    )
    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(FIT_SECONDS)
    opt._verify_point = spy  # type: ignore[assignment]
    t0 = time.perf_counter()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(y, X=d["X"], offset=d["offset"])
        rec["outcome"] = "returned"
    except _Timeout:
        rec["outcome"] = "timeout"
    except Exception as exc:  # recorded, not hidden
        rec["outcome"] = f"exception: {exc!r}"[:300]
    finally:
        opt._verify_point = real  # type: ignore[assignment]
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    rec["seconds"] = time.perf_counter() - t0
    if rec["outcome"] != "returned":
        return rec
    res = model.result_
    ver = res.verification or {}
    rec.update(
        converged=bool(res.converged),
        verdict=ver.get("verdict"),
        reason=ver.get("reason"),
        gate_ranks=ver.get("ranks"),
        gate_activity_threshold=ver.get("activity_threshold"),
        raw_success=res.raw_success,
        message=str(res.solver_message)[:200],
        F=-res.log_likelihood / n,
        theta=np.asarray(res.theta),
        warnings=dict(Counter(f"{w.category.__name__}" for w in caught)),
    )
    th, cm, anchor = captured["theta"], captured["cm"], captured["anchor"]
    rec["captured_theta_is_result"] = bool(np.array_equal(th, np.asarray(res.theta)))
    raw, g, J, _, _, C = _canonical_rows(th, cm, anchor)
    n_mono = d["basis"].order  # p - 1 forward-difference rows come first
    n_lin = cm.A_ineq.shape[0]
    rec["support_rows"] = int(g.size - n_mono)
    rec["support_form"] = (
        "nonlinear (n rows)" if cm.nonlinear_ineq is not None
        else f"linear ({n_lin - n_mono} rows)"
    )
    per: Record = {}
    for tau in TAUS:
        act = g <= tau
        M = np.hstack([C.T, J[act].T])
        r, ranks, sv = rank_svd(M) if M.shape[1] else (0, [0, 0, 0], np.zeros(0))
        per[f"{tau:g}"] = {
            "n_active": int(act.sum()),
            "n_active_support": int(act[n_mono:].sum()),
            "n_active_mono": int(act[:n_mono].sum()),
            "n_eq": int(C.shape[0]),
            "columns": int(M.shape[1]),
            "rank": r,
            "ranks": ranks,
            "full_rank": all(k == M.shape[1] for k in ranks),
        }
    rec["per_threshold"] = per
    rec["all_support_active_1e-7"] = per["1e-07"]["n_active_support"] == rec[
        "support_rows"
    ]
    p = d["basis"].order + 1
    qd = rec["q_d"]
    rec["gamma"] = th[p + qd :]
    rec["beta"] = th[p : p + qd]
    rec["theta0"] = float(th[0])
    if rec["all_support_active_1e-7"] and cm.nonlinear_ineq is not None:
        rec["structure"] = structure(d, th, cm, anchor, g, J, C, n)
    return rec


def structure(
    d: Record,
    th: np.ndarray,
    cm: Any,
    anchor: np.ndarray,
    g: np.ndarray,
    J: np.ndarray,
    C: np.ndarray,
    n: int,
) -> Record:
    """MFCQ, multiplier set and reduced Lagrangian Hessian, library derivatives.

    Library gradient/Hessian (validated against the analytic feasible-side
    Hessian on the coverage designs to 1e-15) and the library's own support
    rows and anchor normalisation; tau = 1e-7.
    """
    from kkt_structure import mfcq_lp, multiplier_lps

    from mltpy import hessian, negative_log_likelihood
    from mltpy.likelihood import _get_dist  # noqa: F401  (import check only)

    kw = dict(
        X=d["X"],
        censoring=d["censoring"],
        base_distribution="exponential",
        offset=d["offset"],
        scaling=d["scaling"],
    )
    nl = cm.nonlinear_ineq
    same_inputs = bool(
        np.array_equal(nl.X_scale, d["scaling"])
        and (d["X"] is None or np.array_equal(nl.X, d["X"]))
    )
    _, grad = negative_log_likelihood(th, d["basis"], d["y"], gradient=True, **kw)
    G = np.asarray(grad) / n
    HF = hessian(th, d["basis"], d["y"], **kw) / n
    if C.shape[0]:
        return {"skipped": "equality rows present"}
    act = g <= 1e-7
    Ja = J[act]
    r, ranks, _ = rank_svd(Ja.T)
    mf = mfcq_lp(Ja)
    ml = multiplier_lps(Ja, G, per_row=False)
    tight = ml["tight"]
    out: Record = {
        "same_inputs_as_gate": same_inputs,
        "n_active": int(act.sum()),
        "rank": r,
        "mfcq_t_star": mf["t_star"],
        "r_star": ml["r_star"],
        "sum_mu_range": [tight["sum_min"], tight["sum_max"]],
        "maxmin_t": tight["maxmin_t"],
        "gradient": G,
    }
    if tight["mu_maxmin"] is None:
        return out
    # nonlinear support scales at the anchor, as _canonical_rows uses them
    g0, J0 = nl(anchor)
    scale = np.maximum.reduce([np.ones(g0.size), np.abs(g0), np.abs(J0).sum(axis=1)])
    n_lin = cm.A_ineq.shape[0]
    idx = np.flatnonzero(act)
    mu = tight["mu_maxmin"]
    w = np.zeros(nl.n_rows)
    nlr = idx >= n_lin
    w[idx[nlr] - n_lin] = mu[nlr] / scale[idx[nlr] - n_lin]
    HL = HF - nl.hessian(th, w)
    positive = mu > 1e-12
    from common import null_space

    Z = null_space(Ja[positive])
    p = d["basis"].order + 1
    other = [0, *range(p, th.size)]
    eZ = np.linalg.eigvalsh(Z.T @ HL @ Z) if Z.size else np.zeros(0)
    out.update(
        all_rows_strongly_active=bool(positive.all()),
        dim_critical_subspace=int(Z.shape[1]),
        Z_weight_on_theta0_beta_gamma=float(np.max(np.abs(Z[other]), initial=0.0)),
        Z_weight_on_gamma=float(np.max(np.abs(Z[p + int(d["X"].shape[1] if d["X"] is not None else 0) :]), initial=0.0)),
        min_eig_reduced_lagrangian=float(eZ[0]) if eZ.size else None,
        eig_reduced_lagrangian=eZ,
        min_eig_full_lagrangian=float(np.linalg.eigvalsh(HL)[0]),
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="")
    args = ap.parse_args()
    designs = (
        probe_designs()
        + shift_fixture_designs()
        + no_shift_designs()
        + misc_test_designs()
        + variation_designs()
        + conv_reporting_designs()
    )
    designs = [d for d in designs if args.family in d["family"]]
    out = []
    for d in designs:
        r = fit(d)
        out.append(r)
        p = r.get("per_threshold", {}).get("1e-07", {})
        print(
            f"{r['family'][:22]:22s} {r['name'][:44]:44s} n={r['n']:5d} "
            f"{r.get('outcome', '')[:10]:10s} conv={r.get('converged')!s:5s} "
            f"{r.get('verdict')!s:12s} act_sup={p.get('n_active_support')}/"
            f"{r.get('support_rows')} rank={p.get('rank')}/{p.get('columns')} "
            f"t={r['seconds']:.1f}s",
            flush=True,
        )
    doc = {"provenance": provenance({"random_state": 0, "taus": TAUS}), "fits": out}
    suffix = f"_{args.family.replace(':', '_')}" if args.family else ""
    (HERE / f"breadth{suffix}.json").write_text(json.dumps(clean(doc), indent=1))


if __name__ == "__main__":
    main()
