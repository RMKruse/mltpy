"""Complete #180 using #174's fit observer/checker and #173's independent oracle.

Run with PYTHONPATH=src and single-thread BLAS settings. No library modifications.
The parent runs one case process at a time and enforces 4 GiB process-tree RSS.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
sys.path[:0] = [
    str(ROOT / "research/solver-correctness-audit"),
    str(ROOT / "research/likelihood-math-audit"),
]
import checker as ck  # noqa: E402
import oracle as O  # noqa: E402
import run_audit as R  # noqa: E402

from mltpy.basis import BernsteinBasis, InteractionBasis, OneHotBasis  # noqa: E402
from mltpy.likelihood import negative_log_likelihood  # noqa: E402
from mltpy.variables import CensoredData, CensoringType  # noqa: E402


class _Deadline(BaseException):
    """A fit deadline must survive polish's broad Exception handler."""


R._Timeout = _Deadline


def pairs(row):
    return set(itertools.combinations(sorted(row.items()), 2))


def covering_rows(levels, valid=lambda r: True):
    """Deterministic greedy set cover of ALL feasible pairs, with witnesses."""
    keys = list(levels)
    candidates = [
        dict(zip(keys, vals, strict=True))
        for vals in itertools.product(*levels.values())
    ]
    valid_rows = [r for r in candidates if valid(r)]
    sets = [pairs(r) for r in valid_rows]
    universe = set().union(*sets)
    remaining = universe.copy()
    chosen = []
    while remaining:
        i = max(range(len(sets)), key=lambda i: len(sets[i] & remaining))
        assert sets[i] & remaining
        chosen.append(valid_rows[i])
        remaining -= sets[i]
    all_pairs = set().union(*(pairs(r) for r in candidates))
    coverage = [
        {"pair": p, "witness": next(i for i, r in enumerate(chosen) if p in pairs(r))}
        for p in sorted(universe)
    ]
    excluded = [
        {
            "pair": p,
            "reason": "scaling/truncation gradient broken; separate contract probes",
        }
        for p in sorted(all_pairs - universe)
    ]
    assert set().union(*(pairs(r) for r in chosen)) == universe
    return chosen, {"levels": levels, "coverage": coverage, "excluded": excluded}


def manifest():
    # Separate covering arrays keep the corpus interpretable. Their union does
    # not claim cross-products between these tables or higher-order coverage.
    families, fc = covering_rows(
        {
            "link": list(R.ck._DISTS),
            "observation": [
                "exact",
                "right",
                "left",
                "interval",
                "trunc_left",
                "trunc_right",
                "trunc_two",
            ],
            "design": ["none", "shift", "scale", "shift_scale"],
            "offset": ["zero", "pos", "neg", "varying"],
            "weights": ["unit", "nonuniform"],
        },
        lambda r: (
            not (
                r["observation"].startswith("trunc")
                and r["design"] in ("scale", "shift_scale")
            )
        ),
    )
    sizes, sc = covering_rows(
        {
            "n": [100, 1000, 10000],
            "order": [2, 4, 8],
            "dimension": [1, 6],
            "conditioning": ["mild", "collinear"],
            "severity": ["mild", "heavy"],
            "scale": [False, True],
        }
    )
    interactions, ic = covering_rows(
        {
            "n": [100, 1000, 10000],
            "order": [2, 4, 8],
            "dimension": [2, 4],
            "scale": [False, True],
            "xbasis": ["bernstein", "categorical"],
        }
    )
    rows = []
    # Seed sensitivity is paired: every selected design is drawn for all 3 seeds.
    for group, selected in (
        ("features", families),
        ("sizes", sizes),
        ("interactions", interactions),
    ):
        for i, features in enumerate(selected):
            for seed in (0, 1, 2):
                rows.append(
                    dict(
                        name=f"{group}_{i:02d}_s{seed}",
                        group=group,
                        seed=seed,
                        features=features,
                    )
                )
    for path in ("scale", "interaction"):
        for trunc in ("trunc_left", "trunc_right", "trunc_two"):
            rows.append(
                dict(
                    name=f"contract_{path}_{trunc}",
                    group="contract",
                    seed=0,
                    features=dict(path=path, observation=trunc),
                )
            )
    # Preserve the actual existing interaction data, including the support adversary.
    for c in R._interaction_cases():
        rows.append(
            dict(
                name=c["name"], group="historical_interactions", seed=None, features={}
            )
        )
    extra = HERE / "extra_cases.json"
    if extra.exists():
        rows.extend(json.loads(extra.read_text()))
    return {
        "cases": rows,
        "pairwise": {"features": fc, "sizes": sc, "interactions": ic},
        "cross_table_scope": (
            "Pairs exhaustive within each table, not across tables. "
            "Seeds 0/1/2 repeat every row."
        ),
        "limits": {"fit_s": 90, "rss_bytes": 4 * 1024**3, "sample_s": 0.1},
        "gates": ck.GATES,
        "provenance": R.provenance(),
    }


def build(row):
    if row["group"] == "historical_interactions":
        return next(c for c in R._interaction_cases() if c["name"] == row["name"])
    f = row["features"]
    group = row["group"]
    rng = np.random.default_rng(row["seed"])
    n, order = f.get("n", 100), f.get("order", 4)
    # Same logistic latent-response generator as #174, on a bounded response
    # scale. Censor thresholds are fixed from the generated latent sample.
    q = f.get("dimension", 2)
    X = rng.normal(size=(n, q)) * 0.5
    if f.get("conditioning") == "collinear" and q > 1:
        X[:, -1] = X[:, 0] + 1e-7 * X[:, -1]
    elif f.get("conditioning") == "collinear":
        X *= 1e-7
    latent = 1 / (1 + np.exp(-(X[:, 0] + rng.logistic(size=n)) / 2))
    y = 0.05 + 0.9 * latent
    obs = f.get("observation", "right" if group == "sizes" else "exact")
    design = f.get("design", "shift_scale" if f.get("scale") else "shift")
    off = {
        "zero": np.zeros(n),
        "pos": np.full(n, 0.3),
        "neg": np.full(n, -0.3),
        "varying": 0.2 * X[:, 0],
    }[f.get("offset", "zero")]
    weights = None if f.get("weights", "unit") == "unit" else rng.uniform(0.2, 3, n)
    scaling = X[:, :1] if design in ("scale", "shift_scale") else None
    is_inter = group == "interactions" or f.get("path") == "interaction"
    if is_inter:
        x = rng.uniform(size=n)
        if f.get("xbasis") == "categorical":
            x = rng.integers(0, q, size=n).astype(float)
            xb = OneHotBasis(K=q)
        else:
            xb = BernsteinBasis(q - 1, (0.0, 1.0))
        basis = InteractionBasis(BernsteinBasis(order, (0.0, 1.0)), xb)
        X = x[:, None]
        scaling = rng.normal(size=(n, 1)) * 0.5 if f.get("scale") else None
    else:
        basis = BernsteinBasis(order, (0.0, 1.0))
        X = X if design in ("shift", "shift_scale") else None
    if f.get("path") == "scale":
        scaling = rng.normal(size=(n, 1)) * 0.5
    cd = CensoredData.from_exact(y)
    cens = CensoringType.NONE
    fraction = 0.8 if f.get("severity") == "heavy" else 0.2
    if obs == "right":
        threshold = float(np.quantile(y, 1 - fraction))
        cd = CensoredData.right_censored(np.minimum(y, threshold), y > threshold)
        cens = CensoringType.RIGHT
    elif obs == "left":
        threshold = float(np.quantile(y, fraction))
        cd = CensoredData.left_censored(np.maximum(y, threshold), y < threshold)
        cens = CensoringType.LEFT
    elif obs == "interval":
        grid = np.quantile(y, [0.2, 0.4, 0.6, 0.8])
        k = np.searchsorted(grid, y)
        cd = CensoredData.interval_censored(np.r_[0.0, grid][k], np.r_[grid, np.inf][k])
        cens = CensoringType.INTERVAL
    elif obs.startswith("trunc"):
        tl = np.full(n, 0.01) if obs in ("trunc_left", "trunc_two") else None
        tu = np.full(n, 0.99) if obs in ("trunc_right", "trunc_two") else None
        cd = CensoredData(
            exact=y.copy(),
            lower=y.copy(),
            upper=y.copy(),
            trunc_lower=tl,
            trunc_upper=tu,
        )
        # Finite windows contain every latent observation; no invalid encodings.
        assert (tl is None or np.all(y > tl)) and (tu is None or np.all(y < tu))
    case = dict(
        name=row["name"],
        group=group,
        basis=basis,
        y=cd,
        X=X,
        scaling=scaling,
        offset=off,
        weights=weights,
        censoring=cens,
        base_distribution=f.get("link", "normal"),
        latent=y,
    )
    if is_inter:
        case["kind"] = "interaction"
    return case


ORIG_SHIFT = ck.shift_problem


def independent_rows(case, branch=False):
    """Precompute independent polynomial matrices; complex-capable log rows."""
    b, cd = case["basis"], case["y"]
    cd = cd if isinstance(cd, CensoredData) else CensoredData.from_exact(cd)
    n = cd.n
    inter = case.get("kind") == "interaction"
    yb = b.y_basis if inter else b
    p = b.n_params if inter else yb.order + 1
    X, xs = case.get("X"), case.get("scaling")
    q = 0 if inter or X is None else X.shape[1]
    if inter:
        xb = b.x_basis
        xx = X[:, 0]
        bx = (
            np.eye(xb.K)[xx.astype(int)]
            if isinstance(xb, OneHotBasis)
            else O.bernstein(xx, xb.order, xb.support)[0]
        )

    def matrices(y):
        B, D = O.bernstein(
            np.clip(np.where(np.isfinite(y), y, yb.support[0]), *yb.support),
            yb.order,
            yb.support,
        )
        if inter:
            B = np.einsum("ij,ik->ijk", B, bx).reshape(n, -1)
            D = np.einsum("ij,ik->ijk", D, bx).reshape(n, -1)
        return B, D

    Be, De = matrices(cd.exact)
    Bl, _ = matrices(cd.lower)
    Bu, _ = matrices(cd.upper)
    tl, tu = cd.trunc_lower, cd.trunc_upper
    Btl = matrices(tl)[0] if tl is not None else None
    Btu = matrices(tu)[0] if tu is not None else None
    ex = np.isfinite(cd.exact)
    right = ~ex & np.isposinf(cd.upper)
    left = ~ex & np.isneginf(cd.lower)
    interval = ~ex & ~right & ~left
    off = 0.0 if case.get("offset") is None else case["offset"]
    link = case["base_distribution"]

    def logrows(t):
        fac = np.ones(n) if xs is None else np.exp(0.5 * (xs @ t[p + q :]))
        shift = off + (0.0 if inter or X is None else X @ t[p : p + q])

        def h(B):
            return (B @ t[:p]) * fac + shift

        ll = np.zeros(n, dtype=np.result_type(t, float))
        ll[ex] = O.logpdf(h(Be)[ex], link) + np.log((De @ t[:p] * fac)[ex])
        ll[right] = -h(Bl)[right] if branch else O.logsf(h(Bl)[right], link)
        ll[left] = O.logcdf(h(Bu)[left], link)
        lo, hi = h(Bl)[interval], h(Bu)[interval]
        ll[interval] = (
            -lo + np.log(-np.expm1(-(hi - lo)))
            if branch
            else O.log_interval(lo, hi, link)
        )
        if Btl is not None or Btu is not None:
            fl = np.isfinite(tl) if tl is not None else np.zeros(n, bool)
            fu = np.isfinite(tu) if tu is not None else np.zeros(n, bool)
            hl = h(Btl) if Btl is not None else np.zeros(n)
            hu = h(Btu) if Btu is not None else np.zeros(n)
            ll[fl & fu] -= O.log_interval(hl[fl & fu], hu[fl & fu], link)
            ll[fl & ~fu] -= O.logsf(hl[fl & ~fu], link)
            ll[fu & ~fl] -= O.logcdf(hu[fu & ~fl], link)
        return ll

    return logrows, Be, De, bx if inter else None


def problem(case, anchor):
    logrows, B, D, bx = independent_rows(case)
    cd = case["y"]
    n = cd.n if isinstance(cd, CensoredData) else len(cd)
    w = np.ones(n) if case.get("weights") is None else case["weights"]

    def f_ind(t):
        return -np.sum(w * logrows(t))

    if case.get("kind") != "interaction":
        prob = ORIG_SHIFT(case, anchor)
    else:
        b = case["basis"]
        p, q = b.n_y_params, b.n_x_params
        qs = 0 if case.get("scaling") is None else case["scaling"].shape[1]
        A = np.pad(np.kron(np.diff(np.eye(p), axis=0), np.eye(q)), ((0, 0), (0, qs)))
        rhs = np.zeros(len(A))
        if case["base_distribution"] == "exponential":
            support = np.zeros((n, p * q + qs))
            support[:, :q] = bx
            A = np.vstack([A, support])
            rhs = np.r_[rhs, np.broadcast_to(-np.asarray(case.get("offset", 0.0)), n)]

        def f_lib(t):
            return negative_log_likelihood(
                t,
                b,
                cd,
                case["X"],
                gradient=True,
                base_distribution=case["base_distribution"],
                offset=case.get("offset"),
                scaling=case.get("scaling"),
                weights=case.get("weights"),
            )

        prob = ck.Problem(
            case["name"],
            p * q + qs,
            float(w.sum()),
            f_lib,
            None,
            A,
            rhs,
            np.zeros((0, p * q + qs)),
            np.zeros(0),
            None,
            anchor,
        )
    prob.f_ind = lambda t: float(np.real(f_ind(t)))
    if case["base_distribution"] == "exponential":
        rows_branch = independent_rows(case, branch=True)[0]
        prob.f_grad = lambda t: float(-np.sum(w * rows_branch(t)))
    else:
        prob.f_grad = prob.f_ind
    prob.complex_mean = lambda t: f_ind(t) / prob.W
    prob.analytic = case["base_distribution"] in O.ANALYTIC
    prob.oracle = (
        "independent Bernstein/tensor and unclipped row likelihood; #174 KKT gates"
    )
    prob.nonsmooth = case["base_distribution"] == "laplace"
    if prob.nl is not None:
        # Controlled starts share the original anchor's nonlinear row units.
        common = anchor_for(case)
        g0, J0 = prob.nl(common)
        prob.s_nl = np.maximum.reduce(
            [np.ones(len(g0)), np.abs(g0), np.abs(J0).sum(axis=1)]
        )
    # Independent exact-data curvature on the unscaled normal tensor path.
    if (
        case.get("kind") == "interaction"
        and case.get("scaling") is None
        and case["base_distribution"] == "normal"
    ):
        prob.hess = lambda t: (
            B.T @ (w[:, None] * B) + D.T @ ((w / (D @ t) ** 2)[:, None] * D)
        )
    return prob


ORIG_CHECK = ck.check
ACTIVE = None


def progress(phase):
    if ACTIVE is not None:
        ACTIVE["phase"] = phase
        (HERE / "results" / (ACTIVE["case"] + ".progress.json")).write_text(
            json.dumps(ACTIVE)
        )


def checked(prob, theta, **kwargs):
    progress("independent validation")
    result = ORIG_CHECK(prob, theta, **kwargs)
    if result.get("same_param_dF", 0) > ck.GATES["same_param_F"]:
        result["verdict"] = "rejected"
        result["reasons"].append("same-parameter independent value gate failed")
    if result["verdict"] == "accepted":
        resolution = result.get("grad_oracle_resolution", np.inf)
        if prob.analytic:
            cs = O.grad_complex_step(prob.complex_mean, np.asarray(theta, float))
            fd = ck._fd_grad(prob.complex_mean, np.asarray(theta, float), 1e-4)
            result["gradient_calibration_error"] = float(np.max(np.abs(cs - fd)))
            resolution = max(resolution, result["gradient_calibration_error"])
        if resolution > 1e-8 or not np.isfinite(resolution):
            result["verdict"] = "inconclusive"
            result["reasons"].append("oracle resolution exceeds 1/10 gradient gate")
    return result


def anchor_for(case):
    if case.get("kind") != "interaction":
        return R._anchor(case)
    b = case["basis"]
    floor = (
        max(0.0, float(-np.min(case.get("offset", 0.0))))
        if case["base_distribution"] == "exponential"
        else 0.0
    )
    Th = np.outer(np.linspace(0.0, 1.0, b.n_y_params), np.ones(b.n_x_params)) + floor
    qs = 0 if case.get("scaling") is None else case["scaling"].shape[1]
    return np.r_[Th.ravel(), np.zeros(qs)]


def starts_for(prob):
    rng = np.random.default_rng(172)
    starts = [("common", prob.anchor.copy())]
    for i, radius in enumerate((0.1, 0.1, 1.0, 1.0)):
        for _ in range(100):
            t = prob.anchor + radius * rng.normal(size=prob.n_theta)
            g, _ = prob.ineq(t)
            if np.min(g, initial=0.0) >= 0 and np.isfinite(prob.f_ind(t)):
                starts.append((f"perturbed_{i + 1}_r{radius:g}", t))
                break
        else:
            starts.append((f"perturbed_{i + 1}_r{radius:g}", None))
    return starts


def fit(case, solver, restarts, start=None, label="package default"):
    global ACTIVE
    ACTIVE = dict(case=case["name"], solver=solver, restarts=restarts, start=label)
    progress("optimizer")
    original = R.opt._restart_loop

    def injected(theta_init, *a, **kw):
        return original(theta_init if start is None else start.copy(), *a, **kw)

    R.opt._restart_loop = injected
    try:
        result = R.fit(case, solver, restarts, start=start, start_label=label)
    finally:
        R.opt._restart_loop = original
    if "final" in result:
        f = result["final"]
        # #174 stored this error but did not enforce the independent value gate.
        if f.get("same_param_dF", 0) > ck.GATES["same_param_F"]:
            f["verdict"] = "rejected"
            f["reasons"].append("same-parameter independent value gate failed")
        elif (
            f["verdict"] == "accepted"
            and f.get("grad_oracle_resolution", np.inf) > 1e-8
        ):
            f["verdict"] = "inconclusive"
            f["reasons"].append(
                "finite-difference resolution exceeds 1/10 gradient gate"
            )
        result["five_verdicts"] = {
            "model_correctness": "restricted audited domain; contract probes explicit",
            "evaluation_consistency": "rejected"
            if f.get("same_param_dF", 0) > 1e-9
            else (
                "consistent on value/gradient" if f.get("grad_ok") else "inconclusive"
            ),
            "constrained_solution_validity": f["verdict"],
            "reference_parity": "not run (no new R optimization)",
            "solver_reliability": {
                "raw_converged": result["converged"],
                "n_restarts": result["n_restarts"],
            },
        }
    return result


def case_worker(row):
    case = build(row)
    anchor = anchor_for(case)
    prob = problem(case, anchor)
    R.interaction_problem = problem
    ck.shift_problem = problem
    ck.check = checked
    arrays = {k: v for k, v in case.items() if isinstance(v, np.ndarray)}
    cd = case["y"]
    if isinstance(cd, CensoredData):
        arrays.update(
            {
                "y_" + k: v
                for k in ("exact", "lower", "upper", "trunc_lower", "trunc_upper")
                if (v := getattr(cd, k)) is not None
            }
        )
    arrays["anchor"] = anchor
    starts = starts_for(prob)
    for label, t in starts:
        if t is not None:
            arrays["start_" + label] = t
    path = HERE / "data" / (row["name"] + ".npz")
    path.parent.mkdir(exist_ok=True)
    np.savez_compressed(path, **arrays)
    at_latent = dict(case, y=case.get("latent", case["y"]))
    _, B, _, _ = independent_rows(at_latent)
    design = B
    if case.get("scaling") is not None:
        qs = case["scaling"].shape[1]
        fac = np.exp(0.5 * case["scaling"] @ anchor[-qs:])
        design = B * fac[:, None]
    if case.get("kind") != "interaction" and case.get("X") is not None:
        design = np.c_[design, case["X"]]
    if case.get("scaling") is not None:
        design = np.c_[
            design, (0.5 * (B @ anchor[: B.shape[1]]) * fac)[:, None] * case["scaling"]
        ]
    singular = np.linalg.svd(design, compute_uv=False)
    meta = dict(
        row,
        evidence_source_sha256=SOURCE_SHA,
        parameters=len(anchor),
        n=len(B),
        data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        design_singular_values=singular,
        design_condition=float(singular[0] / singular[-1]),
        anchor_primal=float(np.max(-prob.ineq(anchor)[0], initial=0.0)),
        starts=[dict(label=label, feasible=t is not None) for label, t in starts],
        config={s: vars(R.config_for(case, s, 3)) for s in R.SOLVERS},
    )
    records = []
    target = HERE / "results" / (row["name"] + ".json")

    def save():
        target.write_text(
            json.dumps(R._clean(dict(metadata=meta, records=records)), indent=1)
        )

    save()
    # Rotate solver order deterministically, balancing the serial coverage pass.
    solvers = np.random.default_rng(172).permutation(R.SOLVERS)
    for solver in solvers:
        for budget in (0, 3):
            records.append(fit(case, str(solver), budget))
            save()
    # All nonlinear/nonconvex/degenerate/failure-prone paths get five starts.
    prone = (
        case.get("kind") == "interaction"
        or case.get("scaling") is not None
        or row["features"].get("conditioning") == "collinear"
        or any(
            r.get("final", {}).get("verdict") != "accepted" or not r.get("converged")
            for r in records
        )
    )
    for label, t in starts if prone else starts[:1]:
        for solver in solvers:
            if t is None:
                records.append(
                    dict(
                        case=case["name"],
                        solver=str(solver),
                        restarts=0,
                        start=label,
                        outcome="not run: no feasible draw in 100",
                    )
                )
            else:
                records.append(fit(case, str(solver), 0, t, label))
            save()
    out = dict(metadata=meta, records=records)
    (HERE / "results" / (row["name"] + ".json")).write_text(
        json.dumps(R._clean(out), indent=1)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int)
    parser.add_argument("--case", default="")
    parser.add_argument("--manifest-only", action="store_true")
    args = parser.parse_args()
    m = manifest()
    if args.worker is not None:
        case_worker(m["cases"][args.worker])
        return
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "manifest.json").write_text(json.dumps(R._clean(m), indent=1))
    if args.manifest_only:
        print(f"{len(m['cases'])} cases")
        return
    for i, row in enumerate(m["cases"]):
        name = row["name"]
        target = HERE / "results" / (name + ".json")
        if args.case not in name:
            continue
        if target.exists():
            previous = json.loads(target.read_text())
            if (
                previous.get("monitor", {}).get("outcome") == "completed"
                and previous["metadata"].get("evidence_source_sha256") == SOURCE_SHA
            ):
                continue
        started = time.monotonic()
        log = HERE / "results" / (name + ".log")
        with log.open("w") as stream:
            child = subprocess.Popen(
                [sys.executable, __file__, "--worker", str(i)],
                stdout=stream,
                stderr=stream,
                start_new_session=True,
            )
            peak = 0
            outcome = None
            while child.poll() is None:
                try:
                    tree = [
                        psutil.Process(child.pid),
                        *psutil.Process(child.pid).children(recursive=True),
                    ]
                    rss = sum(p.memory_info().rss for p in tree if p.is_running())
                    peak = max(peak, rss)
                    if rss > 4 * 1024**3:
                        outcome = "memory limit"
                        os.killpg(child.pid, signal.SIGKILL)
                    # Each optimizer has the existing 90s alarm; this also bounds
                    # independent verification and any native-code overrun.
                    elif time.monotonic() - started > 21 * 180:
                        outcome = "worker watchdog timeout"
                        os.killpg(child.pid, signal.SIGKILL)
                except psutil.NoSuchProcess:
                    pass
                time.sleep(0.1)
            child.wait()
        payload = (
            json.loads(target.read_text())
            if target.exists()
            else dict(metadata=row, records=[])
        )
        payload["monitor"] = dict(
            peak_process_tree_rss=peak,
            sample_s=0.1,
            wall_s=time.monotonic() - started,
            returncode=child.returncode,
            outcome=outcome
            or ("completed" if child.returncode == 0 else "worker exception"),
        )
        target.write_text(json.dumps(payload, indent=1))
        counts = {}
        for r in payload["records"]:
            v = r.get("final", {}).get("verdict", r["outcome"])
            counts[v] = counts.get(v, 0) + 1
        print(
            f"{i + 1}/{len(m['cases'])} {name} {counts} "
            f"{payload['monitor']['wall_s']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
